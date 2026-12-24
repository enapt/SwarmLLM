//! How many words a check keeps when the guesses come from the regression the reply teaches (`split::learned`, FUTURE_WORK #751), on a real
//! model held whole here: the real check, the real walk, the real rows. Not run by default:
//!
//! ```bash
//! LEARN_DIR=~/.local/share/swarmllm-test-models/qwen2.5-14b-instruct-q4-k-m \
//!   cargo test --release --features cuda --lib learned_guesses_probe -- --ignored --nocapture
//! ```
//! `LEARN_PROMPTS` a file of rendered prompts between lines `=====` (default: a code and a prose request in ChatML); `LEARN_TOKENS` (400);
//! `LEARN_CPU=1`; `LEARN_ARMS` a list of `pairs:ridge:nodes:per_step[:t<temperature>][:head][:late]` (`head`: words by the output head's
//! rows though the table is here, as a split's last segment has it; `late`: each tree grown before the check it follows is learned; `cold`: none of the prompt's
//! words are known, as at a split's far end today; `carry`: the guesser of the prompt before goes on learning).

use std::collections::HashSet;

use candle_core::{DType, Device, Tensor};

use crate::inference::coupled_noise::CoupledNoise;
use crate::inference::draft_tree::DraftTree;
use crate::inference::sampling;
use crate::inference::split::learned::{LearnedGuesser, LearnedShape};
use crate::inference::split::token_embedding::TokenEmbedding;
use crate::inference::split::{Capture, KvCacheStore, RowTree, SplitModel};
use crate::types::SamplingParams;

const PROMPTS: &str = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nWrite a Python function that reads a CSV file of orders with columns id, customer, amount and date, and returns the total amount per customer per month. Use type hints, a docstring, and handle malformed rows by skipping them with a warning.<|im_end|>\n<|im_start|>assistant\n
=====
<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nExplain to someone with no science background how a vaccine teaches the immune system to recognise a virus, in three short paragraphs.<|im_end|>\n<|im_start|>assistant\n";

fn model_in(dir: &std::path::Path) -> SplitModel {
    crate::inference::split::ensure_gguf_header(dir).unwrap();
    let manifest: crate::types::ModelManifest =
        serde_json::from_slice(&std::fs::read(dir.join("manifest.json")).unwrap()).unwrap();
    let mut shards = manifest.shards.clone();
    shards.sort_by_key(|s| s.index);
    let files = shards
        .iter()
        .map(|s| (s.index, dir.join(format!("shard_{:03}.bin", s.index))))
        .collect();
    let entries: Vec<_> = shards.iter().map(|s| s.tensors.clone()).collect();
    let load = if std::env::var("LEARN_CPU").is_ok() {
        SplitModel::load_from_shards_cpu
    } else {
        SplitModel::load_from_shards
    };
    let layers = manifest.num_layers as usize;
    load(
        dir,
        files,
        &entries,
        manifest.total_size_bytes,
        0,
        layers,
        true,
        true,
    )
    .unwrap()
}

struct Arm {
    name: String,
    shape: LearnedShape,
    tree: RowTree,
    temperature: f32,
    head: bool,
    late: bool,
    cold: bool,
    carry: bool,
}

fn arms() -> Vec<Arm> {
    std::env::var("LEARN_ARMS")
        .unwrap_or_else(|_| "2048:0.001:31:8".into())
        .split(',')
        .map(|a| {
            let mut parts = a.split(':');
            let mut number = || parts.next().unwrap().parse::<f64>().unwrap();
            let (pairs, ridge, nodes, per_step) = (number(), number(), number(), number());
            let rest: Vec<&str> = parts.collect();
            Arm {
                name: a.to_string(),
                shape: LearnedShape {
                    pairs: pairs as usize,
                    ridge,
                },
                tree: RowTree {
                    nodes: nodes as usize,
                    per_step: per_step as usize,
                },
                temperature: rest
                    .iter()
                    .find_map(|r| r.strip_prefix('t')?.parse().ok())
                    .unwrap_or(0.0),
                head: rest.contains(&"head"),
                late: rest.contains(&"late"),
                cold: rest.contains(&"cold"),
                carry: rest.contains(&"carry"),
            }
        })
        .collect()
}

/// What one reply's checks kept.
#[derive(Default)]
struct Told {
    words: Vec<u32>,
    /// Words each check wrote, its own draw included.
    checks: Vec<usize>,
    /// The guesses' ratings summed over every check: what the guesser expected to keep.
    rated: f64,
    grow_ms: f64,
    learn_ms: f64,
    fit_ms: f64,
}

fn told(
    model: &mut SplitModel,
    ids: &[u32],
    arm: &Arm,
    most: usize,
    before_it: &mut Option<LearnedGuesser>,
) -> Told {
    let store = KvCacheStore::new(std::time::Duration::from_secs(3600));
    let last = model.layer_end - 1;
    let layers = HashSet::from([last]);
    let trees = model.draft_tree_refusal().is_none();
    let table: TokenEmbedding = if arm.head {
        let head = model.output.as_ref().unwrap().quantized_weight().unwrap();
        TokenEmbedding::try_quantized(head, &head.device()).unwrap()
    } else {
        model.word_rows().expect("the words' rows")
    };
    let sampling = SamplingParams {
        temperature: arm.temperature,
        ..Default::default()
    };
    let noise = (arm.temperature > 0.0).then(|| CoupledNoise::new(0x5EED));
    let input = |t: &[u32]| {
        Tensor::from_vec(
            t.iter().map(|&t| i64::from(t)).collect::<Vec<_>>(),
            (1, t.len()),
            &Device::Cpu,
        )
        .unwrap()
    };
    let rows = |t: &Tensor| {
        t.reshape(((), t.dim(candle_core::D::Minus1).unwrap()))
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .to_vec2()
            .unwrap()
    };
    let mut out = Told::default();
    let (logits, caught) = model
        .forward_prompt_in_chunks_keeping(
            &input(ids),
            0,
            &store,
            "p",
            None,
            false,
            512,
            Some(Capture {
                layers: &layers,
                last: arm.shape.pairs / 2 + 1,
            }),
        )
        .unwrap();
    let states = model
        .mtp_hidden_from(&caught[&last])
        .unwrap()
        .squeeze(0)
        .unwrap();
    let states = states.to_dtype(DType::F32).unwrap();
    let n = states.dim(0).unwrap();
    let said = &ids[ids.len() - n..];
    let started = std::time::Instant::now();
    let words = model.rows_of_words(&table, said, states.device()).unwrap();
    let carried = before_it.take().filter(|_| arm.carry);
    let mut guesser =
        carried.unwrap_or_else(|| LearnedGuesser::scaled_to(&states, &words, arm.shape).unwrap());
    let part = |t: &Tensor, from: usize| t.narrow(0, from, n - 1).unwrap();
    if !arm.cold {
        guesser
            .learn(
                &part(&states, 0),
                &part(&words, 1),
                &part(&states, 1),
                &vec![true; n - 1],
            )
            .unwrap();
    }
    out.fit_ms = started.elapsed().as_secs_f64() * 1000.0;
    let mut before = states.narrow(0, n - 1, 1).unwrap();
    let mut pos = ids.len();
    let draw = noise.as_ref().map(|c| (c, pos as u64));
    let logits: Vec<Vec<f32>> = rows(&logits);
    let mut next =
        sampling::walk_verified_positions(&[], &logits, &sampling, &[], draw).unwrap()[0];
    out.words.push(next);
    // The last check, not learned yet (`late`).
    let mut waiting: Option<(Tensor, Vec<u32>, Tensor, Vec<bool>)> = None;
    while out.words.len() < most && !model.eos_tokens().contains(&next) {
        let learn = |guesser: &mut LearnedGuesser,
                     out: &mut Told,
                     w: (Tensor, Vec<u32>, Tensor, Vec<bool>)| {
            let started = std::time::Instant::now();
            let words = model.rows_of_words(&table, &w.1, w.2.device()).unwrap();
            guesser.learn(&w.0, &words, &w.2, &w.3).unwrap();
            out.learn_ms += started.elapsed().as_secs_f64() * 1000.0;
        };
        if !arm.late {
            if let Some(w) = waiting.take() {
                learn(&mut guesser, &mut out, w);
            }
        }
        let started = std::time::Instant::now();
        let shape = RowTree {
            per_step: if trees { arm.tree.per_step } else { 1 },
            ..arm.tree
        };
        let history = &out.words[..out.words.len() - 1];
        let grown = if guesser.pairs() == 0 {
            Default::default()
        } else {
            model
                .learned_tree(
                    (&guesser, &table),
                    next,
                    &before.unsqueeze(0).unwrap(),
                    pos,
                    shape,
                    (&sampling, history, noise.as_ref()),
                )
                .unwrap()
        };
        out.grow_ms += started.elapsed().as_secs_f64() * 1000.0;
        out.rated += grown
            .path_logp
            .iter()
            .map(|&p| f64::from(p).exp())
            .sum::<f64>();
        if let Some(w) = waiting.take() {
            learn(&mut guesser, &mut out, w);
        }
        let read: Vec<u32> = std::iter::once(next)
            .chain(grown.tokens.iter().copied())
            .collect();
        let wire: Vec<u16> = std::iter::once(0)
            .chain(grown.parents.iter().map(|p| p.map_or(1, |p| p + 2)))
            .collect();
        let tree = trees.then(|| DraftTree::from_wire(pos, &wire).unwrap());
        let capture = Capture {
            layers: &layers,
            last: usize::MAX,
        };
        let check = |m: &mut SplitModel| {
            m.forward_verify_keeping(&input(&read), pos, &store, "p", false, capture)
                .unwrap()
        };
        let (logits, caught) = match &tree {
            Some(t) => model.with_draft_tree(t.clone(), None, check).unwrap(),
            None => check(model),
        };
        let logits = rows(&logits.squeeze(0).unwrap());
        let draw = noise.as_ref().map(|c| (c, pos as u64 + 1));
        let walked = match &tree {
            Some(t) => {
                sampling::walk_verified_tree(t, &grown.tokens, &logits, &sampling, &out.words, draw)
            }
            None => sampling::walk_verified_positions(
                &grown.tokens,
                &logits,
                &sampling,
                &out.words,
                draw,
            ),
        }
        .unwrap();
        let kept =
            sampling::rows_a_walk_kept(tree.as_ref(), &grown.tokens, read.len(), &walked).unwrap();
        let states = model
            .mtp_hidden_from(&caught[&last])
            .unwrap()
            .squeeze(0)
            .unwrap();
        let states = states.to_dtype(DType::F32).unwrap();
        // The state before each row: the round's for the first, its parent's for a guess.
        let parents: Vec<u32> = (0..read.len())
            .map(|r| match r {
                0 => 0,
                _ => grown.parents[r - 1].map_or(1, |p| u32::from(p) + 2),
            })
            .collect();
        let befores = Tensor::cat(&[&before, &states], 0)
            .unwrap()
            .index_select(&Tensor::new(parents, states.device()).unwrap(), 0)
            .unwrap();
        waiting = Some((
            befores,
            read.clone(),
            states.clone(),
            (0..read.len()).map(|r| kept.contains(&r)).collect(),
        ));
        before = states.narrow(0, *kept.last().unwrap(), 1).unwrap();
        // The cache as the reply reads: the kept words again where they do not sit in place.
        let in_place = kept
            .iter()
            .enumerate()
            .take_while(|&(i, &r)| i == r)
            .count();
        store
            .truncate_request_to(model.kv_model_key(), "p", pos + in_place)
            .unwrap();
        if in_place < kept.len() {
            let again: Vec<u32> = kept[in_place..].iter().map(|&r| read[r]).collect();
            model
                .forward(&input(&again), pos + in_place, &store, "p")
                .unwrap();
        }
        pos += kept.len();
        out.checks.push(walked.len());
        out.words.extend_from_slice(&walked);
        next = *walked.last().unwrap();
    }
    *before_it = Some(guesser);
    out
}

/// What each part of a check's guessing takes: a pass that learns 64 pairs, the first ask after it, an ask, the head's scores, reading them.
#[test]
#[ignore = "needs a model: LEARN_DIR"]
fn learned_guesses_cost() {
    let dir = std::env::var("LEARN_DIR").expect("LEARN_DIR");
    let model = model_in(std::path::Path::new(&dir));
    let device = model.device().clone();
    let d = model.hidden_dim;
    let table = model.word_rows().unwrap();
    for pairs in [512usize, 1024, 2048] {
        let states = |n: usize| Tensor::randn(0f32, 1f32, (n, d), &device).unwrap();
        let ids: Vec<u32> = (0..1088).map(|i| i * 7 % 30_000).collect();
        let words = model.rows_of_words(&table, &ids, &device).unwrap();
        let shape = LearnedShape { pairs, ridge: 0.01 };
        let mut g = LearnedGuesser::scaled_to(&states(64), &words.narrow(0, 0, 64).unwrap(), shape)
            .unwrap();
        let part = |n: usize| words.narrow(0, 0, n).unwrap();
        for _ in 0..pairs / 64 + 2 {
            g.learn(
                &states(64),
                &part(64),
                &states(64),
                &(0..64).map(|i| i < 3).collect::<Vec<_>>(),
            )
            .unwrap();
        }
        let mut ms = [0f64; 5];
        const TIMES: usize = 20;
        for _ in 0..TIMES {
            let (a, b, from) = (states(64), states(64), states(16));
            device.synchronize().unwrap();
            let mut at = std::time::Instant::now();
            let mut lap = |i: usize| {
                device.synchronize().unwrap();
                ms[i] += at.elapsed().as_secs_f64() * 1000.0 / TIMES as f64;
                at = std::time::Instant::now();
            };
            g.learn(
                &a,
                &part(64),
                &b,
                &(0..64).map(|i| i < 3).collect::<Vec<_>>(),
            )
            .unwrap();
            lap(0);
            g.expect(&from, &part(16)).unwrap();
            lap(1);
            let next = g.expect(&from, &part(16)).unwrap();
            lap(2);
            let scores = model
                .logits_from(&next.unsqueeze(0).unwrap())
                .unwrap()
                .squeeze(0)
                .unwrap();
            lap(3);
            crate::inference::split::draft::StepScores::read(
                &scores,
                &SamplingParams {
                    temperature: 0.0,
                    ..Default::default()
                },
                false,
            )
            .unwrap();
            lap(4);
        }
        println!("{pairs} pairs: learn 64 {:.2} ms, first ask {:.2}, an ask {:.2}, scores {:.2}, read {:.2}", ms[0], ms[1], ms[2], ms[3], ms[4]);
    }
}

#[test]
#[ignore = "needs a model: LEARN_DIR"]
fn learned_guesses_probe() {
    let dir = std::env::var("LEARN_DIR").expect("LEARN_DIR");
    let mut model = model_in(std::path::Path::new(&dir));
    let text = std::env::var("LEARN_PROMPTS")
        .map(|p| std::fs::read_to_string(p).unwrap())
        .unwrap_or_else(|_| PROMPTS.into());
    let most: usize = std::env::var("LEARN_TOKENS").map_or(400, |v| v.parse().unwrap());
    println!(
        "{dir}: trees {:?}, table here {}",
        model.draft_tree_refusal(),
        model.tok_embeddings.is_some()
    );
    for arm in arms() {
        let (mut words, mut checks) = (0, 0);
        let mut before_it = None;
        for (i, prompt) in text.split("\n=====\n").enumerate() {
            let ids = model.encode_ids(prompt.trim_start_matches('\n'));
            let t = told(&mut model, &ids, &arm, most, &mut before_it);
            let c = t.checks.len().max(1) as f64;
            let half = t.checks.len() / 2;
            let mean = |s: &[usize]| s.iter().sum::<usize>() as f64 / s.len().max(1) as f64;
            println!(
                "{} | prompt {i} ({} ids) {} words in {} checks: {:.2} a check (first half {:.2}, second {:.2}), rated {:.2} | grow {:.1} ms, learn {:.1} ms, first fit {:.0} ms",
                arm.name,
                ids.len(),
                t.words.len(),
                t.checks.len(),
                mean(&t.checks),
                mean(&t.checks[..half]),
                mean(&t.checks[half..]),
                1.0 + t.rated / c,
                t.grow_ms / c,
                t.learn_ms / c,
                t.fit_ms,
            );
            if std::env::var("LEARN_SHOW").is_ok() {
                let pieces = model.vocabulary.as_ref().unwrap();
                let said: String = t
                    .words
                    .iter()
                    .map(|&w| pieces[w as usize].as_str())
                    .collect();
                println!(
                    "{}",
                    said.replace('Ġ', " ").replace('Ċ', "\n").replace('▁', " ")
                );
            }
            words += t.checks.iter().sum::<usize>();
            checks += t.checks.len();
        }
        println!(
            "{} | ALL {:.2} words a check over {checks}",
            arm.name,
            words as f64 / checks.max(1) as f64
        );
    }
}
