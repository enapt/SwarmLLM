//! Qwen4 against llama.cpp's own scores, on a tiny file with everything a real
//! one has: residual streams, joined matrices, experts, a table of word groups
//! (FUTURE_WORK #788).
//!
//! `tests/fixtures/qwen4exp_tiny.gguf` is `examples/make_tiny_qwen4exp_gguf.py`
//! with `SMALL=1 QUANT=f16` (random weights, 4 layers), and `….scores.f32` what
//! llama.cpp master (`4b1a27f`) scores [`TOKENS`] at, every position. One thing
//! altered in the file — a hash multiplier, the end-of-text token, the
//! convolution's oldest tap — and the worst position reads 0.07-0.4 on the same
//! comparison (2026-12-27), so these see each of them.
//!
//! `….top8.scores.f32` are its scores of the same file with a reading budget of
//! 8 positions instead of 256 ([`with_a_budget_of_8`]): from position 11 on an
//! attention layer reads two blocks of the three to eight that are whole, and
//! the last few positions. Reading everything there instead is 0.982-0.999.

use std::path::Path;
use std::sync::LazyLock;
use std::time::Duration;

use candle_core::{Device, IndexOp, Tensor};

use super::super::kv_cache::KvCacheStore;
use super::super::{BatchItem, GgufTensorMeta, KeptOffTheCard, SplitModel};
use crate::error::SwarmError;
use crate::inference::model_arch::unchecked_families_load_here;

const FILE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/qwen4exp_tiny.gguf"
);
/// Read when a test runs, not compiled in: the image builds hold no `tests/`.
static SCORES: LazyLock<Vec<u8>> = LazyLock::new(|| {
    std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/qwen4exp_tiny.scores.f32"
    ))
    .unwrap()
});

/// The same with a reading budget of 8 positions.
static SCORES_OF_8: LazyLock<Vec<u8>> = LazyLock::new(|| {
    std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/qwen4exp_tiny.top8.scores.f32"
    ))
    .unwrap()
});

/// 2 ends a text: inside it twice running, and once more after. The triple at
/// 26 was read before, at 15.
const TOKENS: [u32; 32] = [
    1, 287, 314, 294, 313, 318, 308, 288, 287, 2, 2, 296, 271, 270, 310, 291, 289, 299, 298, 309,
    270, 2, 287, 278, 268, 264, 291, 289, 299, 303, 299, 261,
];

/// The file as segments cut at `cuts`.
fn loaded(cuts: &[usize]) -> Vec<SplitModel> {
    loaded_from(Path::new(FILE), cuts)
}

/// The file with `attention.indexer.top_k` 8, where a long text's rows choose
/// what they read.
fn with_a_budget_of_8() -> tempfile::NamedTempFile {
    let mut bytes = std::fs::read(FILE).unwrap();
    let key = b"qwen4exp.attention.indexer.top_k";
    let at = bytes.windows(key.len()).position(|w| w == key).unwrap() + key.len();
    // Its type, a u32, then the value.
    assert_eq!(bytes[at..at + 8], [4, 0, 0, 0, 0, 1, 0, 0]);
    bytes[at + 4..at + 8].copy_from_slice(&8u32.to_le_bytes());
    let file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(file.path(), bytes).unwrap();
    file
}

fn loaded_from(file: &Path, cuts: &[usize]) -> Vec<SplitModel> {
    let _allowed = unchecked_families_load_here();
    let ends = [&[0], cuts, &[4]].concat();
    ends.windows(2)
        .map(|part| {
            let (start, end) = (part[0], part[1]);
            SplitModel::load_from_gguf(file, start, end, start == 0, end == 4, true).unwrap()
        })
        .collect()
}

fn ids(tokens: &[u32]) -> Tensor {
    Tensor::from_slice(tokens, (1, tokens.len()), &Device::Cpu).unwrap()
}

/// The scores of every position of `tokens`, read from `at` on.
fn read(
    segments: &mut [SplitModel],
    store: &KvCacheStore,
    request: &str,
    at: usize,
    tokens: &[u32],
) -> Tensor {
    let last = segments.len() - 1;
    let mut h = ids(tokens);
    for (i, segment) in segments.iter_mut().enumerate() {
        h = match (i == 0, i == last) {
            (true, true) => segment.forward_verify_all_positions(&h, at, store, request),
            (false, true) => {
                segment.forward_verify_all_positions_pre_embedded(&h, at, store, request)
            }
            (true, false) => segment.forward(&h, at, store, request),
            (false, false) => segment.forward_pre_embedded(&h, at, store, request),
        }
        .unwrap();
    }
    h.i(0).unwrap()
}

/// `ours`, one position's scores, are llama.cpp's at `position` — but for the
/// tokens this engine never writes, which it scores at minus infinity.
fn assert_llama_cpp_scores(what: &str, position: usize, ours: &Tensor) {
    let cosine = cosine_to(&SCORES, position, ours);
    assert!(cosine > 0.999, "{what}, position {position}: {cosine:.6}");
}

/// The same with a budget of 8, closer than reading everything comes.
fn assert_llama_cpp_scores_of_8(what: &str, position: usize, ours: &Tensor) {
    let cosine = cosine_to(&SCORES_OF_8, position, ours);
    assert!(cosine > 0.9999, "{what}, position {position}: {cosine:.6}");
}

fn cosine_to(scores: &[u8], position: usize, ours: &Tensor) -> f64 {
    let ours = ours.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    let theirs = scores.as_chunks::<4>().0;
    let theirs = theirs[position * ours.len()..]
        .iter()
        .map(|b| f32::from_le_bytes(*b));
    let (mut dot, mut a, mut b) = (0f64, 0f64, 0f64);
    for (x, y) in ours.iter().zip(theirs).filter(|(x, _)| x.is_finite()) {
        let (x, y) = (f64::from(*x), f64::from(y));
        dot += x * y;
        a += x * x;
        b += y * y;
    }
    dot / (a.sqrt() * b.sqrt())
}

fn store() -> KvCacheStore {
    KvCacheStore::new(Duration::from_secs(600))
}

/// Whole, split behind the layer that reads the words, and split further on;
/// at once, a word at a time, and in uneven pieces.
#[test]
fn qwen4_scores_as_llama_cpp_does_however_it_is_split_and_read() {
    for cuts in [&[][..], &[2], &[2, 3], &[3]] {
        let mut segments = loaded(cuts);
        for pieces in [vec![32], vec![1; 32], vec![7, 2, 1, 1, 13, 8]] {
            let (store, mut at) = (store(), 0);
            for len in pieces {
                let scores = read(&mut segments, &store, "r", at, &TOKENS[at..at + len]);
                for row in 0..len {
                    let what = format!("cut at {cuts:?}, {len} at {at}");
                    assert_llama_cpp_scores(&what, at + row, &scores.i(row).unwrap());
                }
                at += len;
            }
            assert_eq!(at, TOKENS.len());
        }
    }
}

/// The same scores on a card: every layer there, the last two on the
/// processor, and all there but two layers' experts. In pieces a step keeps
/// the rows of (2 to 32), which a card wrote from a view of a wider product
/// and refused until 2026-12-27.
#[cfg(feature = "candle-cuda")]
#[test]
fn qwen4_scores_as_llama_cpp_does_on_a_card() {
    use super::super::{CPU_EXPERT_LAYERS, GPU_LAYER_LIMIT};
    use std::sync::atomic::Ordering::Relaxed;
    let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
    if Device::new_cuda(0).is_err() {
        eprintln!("SKIPPED: no card");
        return;
    }
    let _allowed = unchecked_families_load_here();
    let limits = (
        GPU_LAYER_LIMIT.load(Relaxed),
        CPU_EXPERT_LAYERS.load(Relaxed),
    );
    // (…, layers on the card, layers whose experts stay here; 0: no limit, none).
    for (what, on_card, experts_here) in [
        ("whole", 0, 0),
        ("two layers here", 2, 0),
        ("two layers' experts here", 0, 2),
    ] {
        GPU_LAYER_LIMIT.store(on_card, Relaxed);
        CPU_EXPERT_LAYERS.store(experts_here, Relaxed);
        let model = SplitModel::load_from_gguf(Path::new(FILE), 0, 4, true, true, false);
        GPU_LAYER_LIMIT.store(limits.0, Relaxed);
        CPU_EXPERT_LAYERS.store(limits.1, Relaxed);
        let mut segments = [model.unwrap()];
        assert!(segments[0].device.is_cuda(), "{what}");
        assert_eq!(
            segments[0].layer_devices.is_empty(),
            on_card == 0,
            "{what}: layers where they were asked for"
        );
        for pieces in [vec![32], vec![1; 32], vec![7, 2, 1, 1, 13, 8]] {
            let (store, mut at) = (store(), 0);
            for len in pieces {
                let scores = read(&mut segments, &store, "r", at, &TOKENS[at..at + len]);
                let scores = scores.to_device(&Device::Cpu).unwrap();
                for row in 0..len {
                    let what = format!("{what}, {len} at {at}");
                    assert_llama_cpp_scores(&what, at + row, &scores.i(row).unwrap());
                }
                at += len;
            }
        }
    }
}

/// Past its reading budget a row reads the positions its layer's index chooses,
/// and llama.cpp's rows the same ones: at once, split, a word at a time, and in
/// pieces that begin inside a block; and again after five guesses of which two
/// were kept, or beside other requests.
#[test]
fn a_long_text_is_read_where_the_index_says() {
    let file = with_a_budget_of_8();
    for cuts in [&[][..], &[3]] {
        let mut segments = loaded_from(file.path(), cuts);
        for pieces in [vec![32], vec![1; 32], vec![7, 2, 1, 1, 13, 8]] {
            let (store, mut at) = (store(), 0);
            for len in pieces {
                let scores = read(&mut segments, &store, "r", at, &TOKENS[at..at + len]);
                for row in 0..len {
                    let what = format!("cut at {cuts:?}, {len} at {at}");
                    assert_llama_cpp_scores_of_8(&what, at + row, &scores.i(row).unwrap());
                }
                at += len;
            }
        }

        let store = store();
        read(&mut segments, &store, "r", 0, &TOKENS[..15]);
        let mut check = TOKENS[15..20].to_vec();
        check[2..].copy_from_slice(&[300, 301, 302]);
        read(&mut segments, &store, "r", 15, &check);
        for segment in &segments {
            let key = format!("{}-{}-4", segment.layer_start, segment.layer_end);
            store.truncate_request_to(&key, "r", 17).unwrap();
        }
        let scores = read(&mut segments, &store, "r", 17, &TOKENS[17..]);
        for row in 0..TOKENS.len() - 17 {
            let scores = scores.i(row).unwrap();
            assert_llama_cpp_scores_of_8("after the take-back", 17 + row, &scores);
        }
    }

    let mut model = loaded_from(file.path(), &[]).remove(0);
    let store = store();
    for (request, len) in [("a", 13), ("b", 18)] {
        model
            .forward(&ids(&TOKENS[..len]), 0, &store, request)
            .unwrap();
    }
    for step in 0..6 {
        let next = [13 + step, 18 + step].map(|at| (at, ids(&TOKENS[at..=at])));
        let items = [("a", &next[0]), ("b", &next[1])].map(|(request_id, (at, input))| BatchItem {
            input,
            index_pos: *at,
            request_id,
        });
        let scores = model.forward_batch(&items, &store).unwrap();
        for ((at, _), scores) in next.iter().zip(&scores) {
            assert_llama_cpp_scores_of_8("beside another request", *at, scores);
        }
    }
}

/// The same on a card.
#[cfg(feature = "candle-cuda")]
#[test]
fn a_long_text_is_read_where_the_index_says_on_a_card() {
    let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
    if Device::new_cuda(0).is_err() {
        eprintln!("SKIPPED: no card");
        return;
    }
    let _allowed = unchecked_families_load_here();
    let file = with_a_budget_of_8();
    let model = SplitModel::load_from_gguf(file.path(), 0, 4, true, true, false).unwrap();
    assert!(model.runs_entirely_on_card());
    let mut segments = [model];
    for pieces in [vec![32], vec![1; 32], vec![7, 2, 1, 1, 13, 8]] {
        let (store, mut at) = (store(), 0);
        for len in pieces {
            let scores = read(&mut segments, &store, "r", at, &TOKENS[at..at + len]);
            let scores = scores.to_device(&Device::Cpu).unwrap();
            for row in 0..len {
                let what = format!("{len} at {at}");
                assert_llama_cpp_scores_of_8(&what, at + row, &scores.i(row).unwrap());
            }
            at += len;
        }
    }
}

/// A drafter beside this model reads what an attention layer reads of the
/// streams (llama.cpp's `attn_input` tap), whole, in pieces, from requests read
/// together, and from the part of a split that runs that layer.
#[test]
fn a_drafters_rows_are_what_the_next_layer_reads_of_the_streams() {
    use crate::inference::residual_norm::Residual;
    use crate::inference::split::Capture;
    let mut parts = loaded(&[2]);
    let streams = parts[0].forward(&ids(&TOKENS), 0, &store(), "r").unwrap();
    let norm = match &parts[1].layers[0] {
        crate::inference::layers::LayerVariant::Qwen35Attn { attention_norm, .. }
        | crate::inference::layers::LayerVariant::Qwen35Ssm { attention_norm, .. } => {
            attention_norm.clone()
        }
        _ => panic!("a Qwen4 layer"),
    };
    let expected = norm.read(Residual::Ready(streams.clone())).unwrap().1;
    let same = |what: &str, rows: &Tensor, expected: &Tensor| {
        assert_eq!(rows.dims(), expected.dims(), "{what}");
        let off = (rows - expected).unwrap().abs().unwrap().max_all().unwrap();
        assert!(off.to_scalar::<f32>().unwrap() < 1e-4, "{what}: {off}");
    };

    // Layer 1's rows and the last layer's, which the output head's mix reads.
    let layers = [1, 3].into_iter().collect();
    let capture = |last| Capture {
        layers: &layers,
        last,
    };
    let mut whole = loaded(&[]).remove(0);
    let (_, kept) = whole
        .forward_keeping(&ids(&TOKENS), 0, &store(), "r", capture(64), false)
        .unwrap();
    same("whole", &kept[&1], &expected);
    assert_eq!(kept[&3].dim(2).unwrap(), streams.dim(2).unwrap());

    let store = store();
    whole
        .forward_keeping(&ids(&TOKENS[..29]), 0, &store, "p", capture(4), false)
        .unwrap();
    let (_, kept) = whole
        .forward_keeping(&ids(&TOKENS[29..]), 29, &store, "p", capture(2), false)
        .unwrap();
    same(
        "a later piece",
        &kept[&1],
        &expected.narrow(1, 30, 2).unwrap(),
    );

    // The first part runs layer 1 and holds nothing that reads its output.
    let holds = |part: &SplitModel| [0, 1, 2, 3].map(|l| part.keeps_the_rows_of(l));
    assert_eq!(holds(&parts[0]), [true, false, false, false]);
    assert_eq!(holds(&parts[1]), [false, true, true, true]);
    let (_, kept) = parts[1]
        .forward_verify_keeping(&streams, 0, &store, "s", true, capture(64))
        .unwrap();
    same("the part after the cut", &kept[&1], &expected);

    // Two requests' next word, read in one step.
    let next = ids(&TOKENS[31..]);
    for request in ["a", "b"] {
        whole
            .forward(&ids(&TOKENS[..31]), 0, &store, request)
            .unwrap();
    }
    let items = ["a", "b"].map(|request_id| BatchItem {
        request_id,
        input: &next,
        index_pos: 31,
    });
    for (_, kept) in whole
        .forward_batch_keeping(&items, &store, Some(capture(1)), false)
        .unwrap()
    {
        same(
            "read together",
            &kept[&1],
            &expected.narrow(1, 31, 1).unwrap(),
        );
    }
}

/// A drafter beside a model of several residual streams reads ONE row a word,
/// as wide as the drafter is, never the streams' four: the real 35B's stopped
/// at its first guess on `[1, 4, 8192]` (2026-12-27).
#[test]
fn a_drafter_reads_one_row_a_word_whatever_the_streams() {
    let model = loaded(&[]).remove(0);
    let streams = model.figures.streams.expect("the file has streams");
    assert!(streams > 1);
    for bare in [true, false] {
        let rows = model.embedded_for_a_drafter(&[287, 5], bare).unwrap();
        assert_eq!(rows.dims(), [1, 2, model.hidden_dim]);
        let first = model.embed_ids(&[287, 5]).unwrap();
        assert_eq!(first.dims(), [1, 2, model.hidden_dim * streams]);
        let one = first.narrow(2, 0, model.hidden_dim).unwrap();
        assert_eq!(
            rows.squeeze(0).unwrap().to_vec2::<f32>().unwrap(),
            one.squeeze(0).unwrap().to_vec2::<f32>().unwrap()
        );
    }
}

/// A check of five guesses keeps two: the words after them are read with the
/// words kept, not with the three the reply never took.
#[test]
fn a_check_taken_back_forgets_the_word_groups_it_read() {
    for cuts in [&[][..], &[2]] {
        let mut segments = loaded(cuts);
        let store = store();
        read(&mut segments, &store, "r", 0, &TOKENS[..15]);
        let mut check = TOKENS[15..20].to_vec();
        check[2..].copy_from_slice(&[300, 301, 302]);
        read(&mut segments, &store, "r", 15, &check);
        for segment in &segments {
            let key = format!("{}-{}-4", segment.layer_start, segment.layer_end);
            assert_eq!(store.request_positions(&key, "r"), 20);
            store.truncate_request_to(&key, "r", 17).unwrap();
        }
        let scores = read(&mut segments, &store, "r", 17, &TOKENS[17..]);
        for row in 0..TOKENS.len() - 17 {
            let what = format!("cut at {cuts:?}, after the take-back");
            assert_llama_cpp_scores(&what, 17 + row, &scores.i(row).unwrap());
        }
    }
}

/// Requests read in one step hash their own words and go on from their own
/// states, at the same place in their conversations or not: two prompts of one
/// length read together, a longer one alone, then a pass in which each has
/// another number of rows and every row's scores are asked for, as guesses are
/// checked, then all three a word at a time.
fn read_three_together(mut model: SplitModel) {
    let store = store();
    let prompt = ids(&TOKENS[..12]);
    let two = ["a", "b"].map(|request_id| BatchItem {
        input: &prompt,
        index_pos: 0,
        request_id,
    });
    for scores in model.forward_batch(&two, &store).unwrap() {
        assert_llama_cpp_scores("two prompts together", 11, &scores);
    }
    model.forward(&ids(&TOKENS[..25]), 0, &store, "c").unwrap();
    let rows = [("a", 12, 3), ("b", 12, 1), ("c", 25, 2)];
    let inputs = rows.map(|(_, at, n)| ids(&TOKENS[at..at + n]));
    let items = [0, 1, 2].map(|i| BatchItem {
        input: &inputs[i],
        index_pos: rows[i].1,
        request_id: rows[i].0,
    });
    let checked = model
        .forward_batch_keeping(&items, &store, None, true)
        .unwrap();
    for ((request, at, n), (scores, _)) in rows.into_iter().zip(&checked) {
        let scores = scores.to_device(&Device::Cpu).unwrap();
        assert_eq!(scores.dims()[..2], [1, n]);
        for row in 0..n {
            let what = format!("{request}'s row {row} of a shared check");
            assert_llama_cpp_scores(&what, at + row, &scores.i((0, row)).unwrap());
        }
    }
    for step in 0..5 {
        let next = [15, 13, 27].map(|at| (at + step, ids(&TOKENS[at + step..=at + step])));
        let items =
            [("a", &next[0]), ("b", &next[1]), ("c", &next[2])].map(|(request_id, (at, input))| {
                BatchItem {
                    input,
                    index_pos: *at,
                    request_id,
                }
            });
        let scores = model.forward_batch(&items, &store).unwrap();
        for ((at, _), scores) in next.iter().zip(&scores) {
            assert_llama_cpp_scores("beside other requests", *at, scores);
        }
    }
}

#[test]
fn requests_read_together_read_their_own_word_groups() {
    read_three_together(loaded(&[]).remove(0));
}

/// The same on a card, where the layers' projections are other kernels for
/// three rows than for one and each state is written in place.
#[cfg(feature = "candle-cuda")]
#[test]
fn requests_read_together_on_a_card_are_each_llama_cpps() {
    let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
    if Device::new_cuda(0).is_err() {
        eprintln!("SKIPPED: no card");
        return;
    }
    let _allowed = unchecked_families_load_here();
    let model = SplitModel::load_from_gguf(Path::new(FILE), 0, 4, true, true, false).unwrap();
    assert!(model.runs_entirely_on_card());
    read_three_together(model);
}

/// The layer that reads the words runs with the layers before it, from the
/// tokens: a part starting at it is refused at load, and hidden states with no
/// tokens are refused by the part that holds it.
#[test]
fn the_layer_that_reads_the_words_runs_only_from_the_tokens() {
    let _allowed = unchecked_families_load_here();
    let refused = SplitModel::load_from_gguf(Path::new(FILE), 1, 4, false, true, true)
        .err()
        .expect("a part starting at the layer that reads the words was loaded");
    assert!(matches!(refused, SwarmError::Validation(_)), "{refused:?}");

    let mut first = loaded(&[2]).remove(0);
    let rows = Tensor::zeros((1, 3, 32 * 4), candle_core::DType::F32, &Device::Cpu).unwrap();
    let refused = first
        .forward_pre_embedded(&rows, 0, &store(), "r")
        .expect_err("hidden states with no tokens were run");
    assert!(refused.to_string().contains("word groups"), "{refused}");
}

/// What the header says for a planner: the model splits, behind layer 1, and
/// its table is room on no computer.
#[test]
fn the_word_table_is_on_the_disk_and_no_part_of_what_a_computer_holds() {
    let meta = GgufTensorMeta::from_gguf_file(Path::new(FILE)).unwrap();
    // 408 rows of its four heads and 26 of padding, 8 values each, as f16.
    let on_disk = (408 + 26) * 8 * 2;
    assert_eq!(
        meta.kept_off_the_card(),
        KeptOffTheCard {
            in_memory: 0,
            on_disk
        }
    );
    assert!(!meta.runs_only_whole());
    assert_eq!(meta.first_cut(), 2);
    let all: u64 = meta.tensors.values().map(|t| t.size).sum();
    let weights = crate::inference::process_pool::ModelWeights::for_planning(&meta).unwrap();
    let whole = weights.segment((0, 4), true, true);
    assert_eq!((whole.total, whole.host_resident), (all - on_disk, 0));
}
