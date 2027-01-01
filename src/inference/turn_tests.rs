//! Weights stored turned (`candle_core::quantized::turn`; FUTURE_WORK #837, the Ternary
//! Bonsai models): a stored weight is `W·D·H`, `D` a sign a column and `H` a
//! Walsh-Hadamard transform a run of columns, so its product needs the input turned the
//! same way and a row read out of it has to be turned back.

use candle_core::quantized::gguf_file::{self, Value, ValueType};
use candle_core::quantized::turn::{Heads, Turn, Turns};
use candle_core::quantized::{GgmlDType, QMatMul, QTensor};
use candle_core::{Device, Module, Tensor};
use std::collections::HashMap;
use std::sync::Arc;

fn noise(seed: u32, count: usize) -> Vec<f32> {
    let mut s = seed;
    let next = |s: &mut u32| {
        *s ^= *s << 13;
        *s ^= *s >> 17;
        *s ^= *s << 5;
        *s
    };
    (0..count)
        .map(|_| (next(&mut s) % 20_001) as f32 / 10_000.0 - 1.0)
        .collect()
}

fn signs(width: usize) -> Vec<i8> {
    noise(0x51_6e, width)
        .iter()
        .map(|v| if *v < 0.0 { -1 } else { 1 })
        .collect()
}

/// Entry `(i, j)` of the transform, written out: -1 for every bit the two share.
fn hadamard(i: usize, j: usize, block: usize) -> f32 {
    let sign = if (i & j).count_ones() % 2 == 0 {
        1.0
    } else {
        -1.0
    };
    sign / (block as f32).sqrt()
}

/// `row · D · H` by its definition, each run of `block` columns apart.
fn turned(row: &[f32], signs: &[i8], block: usize) -> Vec<f32> {
    (0..row.len())
        .map(|to| {
            let run = to / block * block;
            (0..block)
                .map(|from| {
                    row[run + from] * f32::from(signs[run + from]) * hadamard(from, to - run, block)
                })
                .sum()
        })
        .collect()
}

fn flat(t: &Tensor) -> Vec<f32> {
    t.flatten_all().unwrap().to_vec1::<f32>().unwrap()
}

fn assert_near(got: &[f32], want: &[f32], within: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    let largest = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= within * largest,
            "{what}, {i}: {g} against {w}"
        );
    }
}

const WIDTH: usize = 512;
const BLOCK: usize = 256;

/// A weight of `rows` rows as the model has it, and as a file stores it.
fn weight(rows: usize, seed: u32) -> (Tensor, Tensor) {
    let plain = noise(seed, rows * WIDTH);
    let signs = signs(WIDTH);
    let stored: Vec<f32> = plain
        .as_chunks::<WIDTH>()
        .0
        .iter()
        .flat_map(|row| turned(row.as_slice(), &signs, BLOCK))
        .collect();
    let tensor = |v: Vec<f32>| Tensor::from_vec(v, (rows, WIDTH), &Device::Cpu).unwrap();
    (tensor(plain), tensor(stored))
}

fn the_turn() -> Arc<Turn> {
    Arc::new(Turn::new(&signs(WIDTH), BLOCK, None).unwrap())
}

#[test]
fn an_input_is_turned_by_the_definition_and_a_row_back() {
    let (turn, signs) = (the_turn(), signs(WIDTH));
    for rows in [1usize, 3, 9] {
        let x = noise(7, rows * WIDTH);
        let want: Vec<f32> = x
            .as_chunks::<WIDTH>()
            .0
            .iter()
            .flat_map(|row| turned(row.as_slice(), &signs, BLOCK))
            .collect();
        let mut got = turn.inputs(&x).unwrap();
        assert_near(&got, &want, 1e-5, "turned");
        turn.back(&mut got).unwrap();
        assert_near(&got, &x, 1e-5, "and back");
    }
    assert!(turn.inputs(&noise(7, WIDTH + 1)).is_err());
}

/// The value heads of a linear-attention layer's output: repeat by repeat in the input,
/// group by group in the weight.
#[test]
fn an_input_whose_heads_are_in_another_order_is_put_in_the_weights() {
    let (each, groups, repeats) = (32, 4, 4);
    let signs = signs(WIDTH);
    let turn = Turn::new(
        &signs,
        BLOCK,
        Some(Heads {
            each,
            groups,
            repeats,
        }),
    )
    .unwrap();
    let x = noise(9, WIDTH);
    let mut ordered = Vec::new();
    for group in 0..groups {
        for repeat in 0..repeats {
            let head = repeat * groups + group;
            ordered.extend_from_slice(&x[head * each..(head + 1) * each]);
        }
    }
    let mut got = turn.inputs(&x).unwrap();
    assert_near(
        &got,
        &turned(&ordered, &signs, BLOCK),
        1e-5,
        "ordered, then turned",
    );
    turn.back(&mut got).unwrap();
    assert_near(&got, &x, 1e-5, "and back in the input's order");
}

/// **A weight stored turned answers as the weight it was**: its products alone and in a
/// group, its rows, its dequantized values — and hands nobody its bytes, which are
/// another weight's (fails closed: a reader that forgets the turn gets an error, not
/// nonsense).
#[test]
fn a_turned_weight_answers_as_the_weight_it_was() {
    let cpu = Device::Cpu;
    let turn = the_turn();
    let stored_as = |rows: usize, seed: u32| {
        let (plain, stored) = weight(rows, seed);
        let q = QTensor::quantize(&stored, GgmlDType::Q8_0).unwrap();
        (plain, q.turned_by(Some(&turn)).unwrap())
    };
    let (plain, q) = stored_as(24, 11);
    assert_near(
        &flat(&q.dequantize(&cpu).unwrap()),
        &flat(&plain),
        0.02,
        "dequantized",
    );
    assert!(q.data().is_err() && q.rows_bytes(&[1]).is_err());
    let picked = q.rows_on(&[5, 2], &cpu).unwrap();
    let want = plain
        .index_select(&Tensor::new(&[5u32, 2], &cpu).unwrap(), 0)
        .unwrap();
    assert_near(
        &flat(&picked.dequantize(&cpu).unwrap()),
        &flat(&want),
        0.02,
        "two rows",
    );

    let (plain_b, q_b) = stored_as(40, 12);
    let joined = QTensor::rows_joined(&[&q, &q_b]).unwrap();
    let all = Tensor::cat(&[&plain, &plain_b], 0).unwrap();
    let (q, q_b) = (
        QMatMul::from_qtensor(q).unwrap(),
        QMatMul::from_qtensor(q_b).unwrap(),
    );
    let joined = QMatMul::from_qtensor(joined).unwrap();
    for rows in [1usize, 2, 6, 33] {
        let x = Tensor::from_vec(noise(13, rows * WIDTH), (1, rows, WIDTH), &cpu).unwrap();
        let by = |w: &Tensor| flat(&x.broadcast_matmul(&w.t().unwrap()).unwrap());
        let alone = flat(&q.forward(&x).unwrap());
        assert_near(&alone, &by(&plain), 0.02, "a product");
        assert_near(
            &flat(&joined.forward(&x).unwrap()),
            &by(&all),
            0.02,
            "two joined",
        );
        let both = QMatMul::forward_shared(&x, &[&q, &q_b]).unwrap();
        assert_eq!(flat(&both[0]), alone, "in a group, {rows} rows");
        assert_near(
            &flat(&both[1]),
            &by(&plain_b),
            0.02,
            "the second of a group",
        );
        let best = flat(&q.forward_likeliest(&x, 24).unwrap());
        assert_near(&best, &alone, 1e-5, "every score asked for");
    }
}

/// A header's word for turned weights, as `prism-ml/Ternary-Bonsai-2-2B-gguf` writes it.
fn said(weights: &[&str]) -> HashMap<String, Value> {
    let text = |v: &str| Value::String(v.into());
    let whole = |vs: &[i32]| Value::Array(vs.iter().map(|v| Value::I32(*v)).collect());
    let signs: Vec<i32> = signs(WIDTH).into_iter().map(i32::from).collect();
    [
        ("version", Value::U32(1)),
        ("block_size", Value::U32(BLOCK as u32)),
        ("transform", text("normalized-sylvester-walsh-hadamard")),
        ("axis", text("input-last-dimension")),
        ("sign_mode", text("explicit")),
        ("sign_widths", whole(&[WIDTH as i32])),
        ("sign_values", whole(&signs)),
        (
            "weight_names",
            Value::Array(weights.iter().map(|n| text(n)).collect()),
        ),
        (
            "inverse_weight_names",
            Value::Array(vec![text("token_embd.weight")]),
        ),
    ]
    .map(|(key, value)| (format!("prism.hadamard.{key}"), value))
    .into_iter()
    .collect()
}

#[test]
fn a_file_of_turned_weights_is_read_by_its_header() {
    let cpu = Device::Cpu;
    let (plain, stored) = weight(16, 21);
    let q = QTensor::quantize(&stored, GgmlDType::Q8_0).unwrap();
    let as_it_is = QTensor::quantize(&plain, GgmlDType::Q8_0).unwrap();
    let metadata = said(&["blk.0.attn_q.weight", "output.weight"]);
    let metadata: Vec<(&str, &Value)> = metadata.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let tensors = [
        ("blk.0.attn_q.weight", &q),
        ("token_embd.weight", &q),
        ("blk.0.nextn.eh_proj.weight", &as_it_is),
    ];
    let mut file = std::io::Cursor::new(Vec::new());
    gguf_file::write(&mut file, &metadata, &tensors).unwrap();
    file.set_position(0);
    let content = gguf_file::Content::read(&mut file).unwrap();
    assert!(candle_core::quantized::turn::is_said_in(&content.metadata));
    for (name, is_turned) in tensors.map(|(name, _)| (name, !name.contains("nextn"))) {
        let read = content.tensor(&mut file, name, &cpu).unwrap();
        assert_eq!(read.turn().is_some(), is_turned, "{name}");
        assert_near(
            &flat(&read.dequantize(&cpu).unwrap()),
            &flat(&plain),
            0.02,
            name,
        );
        // Written again its bytes would stand without what says how they are stored.
        let again = gguf_file::write(&mut std::io::Cursor::new(Vec::new()), &[], &[(name, &read)]);
        assert_eq!(again.is_err(), is_turned, "{name}");
    }
    // One turn for the two: a group of them turns its input once.
    let turns = ["blk.0.attn_q.weight", "token_embd.weight"]
        .map(|name| content.tensor_infos[name].turn().unwrap().unwrap().clone());
    assert!(Arc::ptr_eq(&turns[0], &turns[1]));
}

/// What is not understood is refused, and the header's other tensors with it: weights
/// read as they stand would answer nonsense.
#[test]
fn a_word_for_turned_weights_this_build_does_not_know_is_refused() {
    let good = || said(&["blk.0.attn_q.weight"]);
    assert!(Turns::read(&good()).unwrap().is_some());
    assert!(Turns::read(&HashMap::new()).unwrap().is_none());
    let text = |v: &str| Value::String(v.into());
    let wrong = [
        ("version", Some(Value::U32(3))),
        ("version", None),
        ("block_size", Some(Value::U32(96))),
        ("block_size", Some(Value::U32(1 << 20))),
        ("transform", Some(text("haar"))),
        ("axis", Some(text("output"))),
        ("sign_mode", Some(text("random"))),
        ("sign_values", None),
        ("sign_widths", Some(Value::Array(vec![Value::I32(1024)]))),
        (
            "weight_names",
            Some(Value::Array(vec![text("blk.0.ffn_gate_exps.weight")])),
        ),
        ("weight_names", None),
        (
            "inverse_weight_names",
            Some(Value::Array(vec![text("blk.0.attn_q.weight")])),
        ),
    ];
    for (key, value) in wrong {
        let mut metadata = good();
        metadata.remove(&format!("prism.hadamard.{key}"));
        if let Some(value) = &value {
            metadata.insert(format!("prism.hadamard.{key}"), value.clone());
        }
        assert!(Turns::read(&metadata).is_err(), "{key}: {value:?}");
    }
    // A tied head (version 2): the token table's rows are the output's too.
    let mut tied = good();
    tied.insert("prism.hadamard.version".into(), Value::U32(2));
    assert!(Turns::read(&tied).is_err());
    tied.insert("prism.hadamard.tied_output".into(), Value::Bool(true));
    assert!(Turns::read(&tied).unwrap().is_some());
    assert_eq!(Value::Bool(true).value_type(), ValueType::Bool);
}

/// **What a header's turned weights are made room for is bounded for the file, not a tensor**:
/// without signs of its own a header of some hundred bytes a tensor named a width for each, and
/// every one was made and kept. A model's own few widths are all read.
#[test]
fn a_header_has_room_made_for_a_models_widths_and_no_more() {
    use candle_core::quantized::turn::Stored;
    let names: Vec<String> = (0..200).map(|n| format!("blk.{n}.attn_q.weight")).collect();
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    let unsigned = || {
        let mut metadata = said(&names);
        let mode = Value::String("identity".into());
        metadata.insert("prism.hadamard.sign_mode".into(), mode);
        Turns::read(&metadata).unwrap().unwrap()
    };
    let made = |widths: &mut dyn Iterator<Item = usize>| -> usize {
        let mut turns = unsigned();
        let stored = names.iter().zip(widths).map(|(name, width)| {
            match turns.stored(name, &candle_core::Shape::from((1, width))) {
                Ok(Stored::Turned(_)) => width,
                _ => 0,
            }
        });
        stored.sum()
    };
    let largest = [2048usize, 5120, 6144, 17_408, 16_384, 53_248];
    assert_eq!(
        made(&mut largest.into_iter()),
        largest.iter().sum::<usize>()
    );
    let asked = made(&mut (1..).map(|n| n * BLOCK));
    assert!(asked <= 1 << 20, "{asked} columns made");
    assert_eq!(made(&mut std::iter::once(1 << 21)), 0);
}

/// **The card turns an input to the processor's bits, and multiplies as it does**: the
/// kernels PTQ1_0 has of its own (1 to 16 rows) and the ones every format shares, more
/// rows than a check of guesses has, a width of several blocks of threads, and a group.
/// A row's product is the same bits whatever rows are beside it, on the vector kernel and
/// from four rows on the tensor cores.
#[cfg(feature = "candle-cuda")]
#[test]
fn cuda_turned_weights_multiply_as_on_the_processor() {
    use candle_core::quantized::cuda::rows_tc_products;
    let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
    let Ok(card) = Device::new_cuda(0) else {
        eprintln!("SKIPPED: no card");
        return;
    };
    let cpu = Device::Cpu;
    for (width, block, heads) in [
        (5120usize, 1024usize, None),
        (1536, 512, None),
        // Half of a PTQ1_0 block: its scales are two of that block's four.
        (1536, 64, None),
        (4096, 4096, None),
        (
            6144,
            1024,
            Some(Heads {
                each: 128,
                groups: 16,
                repeats: 3,
            }),
        ),
    ] {
        let turn = Arc::new(Turn::new(&signs(width), block, heads).unwrap());
        let x = Tensor::from_vec(noise(31, 40 * width), (40, width), &cpu).unwrap();
        let there = x.to_device(&card).unwrap();
        let (here, there_turned) = (turn.of(&x).unwrap(), turn.of(&there).unwrap());
        assert_eq!(flat(&here), flat(&there_turned), "{width} by {block}");
        let back = turn.back_of(&there_turned).unwrap();
        assert_eq!(
            flat(&turn.back_of(&here).unwrap()),
            flat(&back),
            "{width} by {block}, back"
        );

        for dtype in [
            GgmlDType::Ptq1_0,
            GgmlDType::Pq2_0,
            GgmlDType::Q2_0,
            GgmlDType::Q4_0,
        ] {
            // 67 rows leave a last block short of its own. A tall weight goes to the tensor
            // cores at three rows, and in wider blocks from nine.
            let tall =
                (width == 1536 && block == 512 && dtype == GgmlDType::Ptq1_0).then_some(5187);
            for n in [67usize, 256].into_iter().chain(tall) {
                let w = Tensor::from_vec(noise(n as u32, n * width), (n, width), &cpu).unwrap();
                let here = QTensor::quantize(&w, dtype)
                    .unwrap()
                    .turned_by(Some(&turn))
                    .unwrap();
                let there = here.copied_to(&card, false).unwrap();
                let values = flat(&here.dequantize(&cpu).unwrap());
                let on_card = flat(&there.dequantize(&card).unwrap());
                assert_near(&on_card, &values, 1e-5, &format!("{dtype:?}'s values"));
                let (here, there) = [here, there]
                    .map(|q| QMatMul::from_qtensor(q).unwrap())
                    .into();
                let all = here.forward(&x).unwrap();
                // The vector kernel's rows and the tensor cores' (`ternary_rows_tc_takes`).
                let mut alone: [Option<Vec<f32>>; 2] = [None, None];
                for rows in [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 17, 40] {
                    let what = format!("{dtype:?}, {n} x {width}, {rows} rows");
                    let some = there_rows(&x, rows, &card);
                    let before = rows_tc_products();
                    let got = flat(&there.forward(&some).unwrap());
                    let want = flat(&all.narrow(0, 0, rows).unwrap());
                    // The card's Q4_0 takes its zero point off by the sum of the input's own
                    // values, not of the rounded ones it multiplied (ggml's `quantize_q8_1`):
                    // the block's rounding comes back eightfold, 2.4 times the processor's.
                    let off = if dtype == GgmlDType::Q4_0 {
                        0.03
                    } else {
                        0.012
                    };
                    assert_near(&got, &want, off, &what);
                    let few = (4..=16).contains(&rows) || (rows == 3 && n >= 5120);
                    let tc = few && width % 512 == 0;
                    if (rows <= 8 || tc) && dtype == GgmlDType::Ptq1_0 {
                        let ran = rows_tc_products() - before;
                        assert_eq!(ran, usize::from(tc), "{what}: on the tensor cores");
                        let first = alone[usize::from(tc)].get_or_insert_with(|| got[..n].to_vec());
                        assert_eq!(&got[..n], &first[..], "{what}: the first row");
                    }
                    let pair = QMatMul::forward_shared(&some, &[&there, &there]).unwrap();
                    assert_eq!(flat(&pair[0]), got, "{what}: in a group");
                    assert_eq!(flat(&pair[1]), got, "{what}: in a group, the second");
                }
            }
        }
    }
}

#[cfg(feature = "candle-cuda")]
fn there_rows(x: &Tensor, rows: usize, card: &Device) -> Tensor {
    x.narrow(0, 0, rows)
        .unwrap()
        .contiguous()
        .unwrap()
        .to_device(card)
        .unwrap()
}
