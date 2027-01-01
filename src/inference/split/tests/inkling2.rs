//! Inkling 2 against llama.cpp's own scores, on a tiny file with everything
//! Inkling-2-Mini has: residual blocks, distances told by a learned bias, short
//! convolutions, experts with a scale on both their inputs, a loop of three
//! passes, a table padded past its vocabulary (FUTURE_WORK #390).
//!
//! `tests/fixtures/inkling2_loop_tiny.gguf` is
//! `examples/make_tiny_inkling2_gguf.py` with `SMALL=1 QUANT=f16` (random
//! weights, 8 layers, the middle four run three times), and `….scores.f32` what
//! llama.cpp master scores [`TOKENS`] at, every position. Its windows are 6
//! positions and its distances reach 6 and 12, so 32 words go past both.

use std::path::Path;
use std::sync::LazyLock;
use std::time::Duration;

use candle_core::{Device, IndexOp, Tensor};

use super::super::kv_cache::KvCacheStore;
use super::super::{BatchItem, Capture, GgufTensorMeta, SplitModel};
use crate::inference::model_arch::unchecked_families_load_here;

const FILE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/inkling2_loop_tiny.gguf"
);
/// Read when a test runs, not compiled in: the image builds hold no `tests/`.
static SCORES: LazyLock<Vec<f32>> = LazyLock::new(|| {
    let file = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/inkling2_loop_tiny.scores.f32"
    );
    let bytes = std::fs::read(file).unwrap();
    let values = bytes.as_chunks::<4>().0.iter();
    values.map(|b| f32::from_le_bytes(*b)).collect()
});

/// The file's words; its table and head hold three rows more.
const WORDS: usize = 285;
const TOKENS: [u32; 32] = [
    1, 283, 264, 266, 270, 260, 275, 33, 262, 284, 265, 261, 277, 2, 88, 268, 271, 263, 274, 279,
    267, 45, 280, 281, 3, 276, 269, 282, 259, 273, 272, 278,
];

fn loaded(on_the_processor: bool) -> SplitModel {
    let _allowed = unchecked_families_load_here();
    SplitModel::load_from_gguf(Path::new(FILE), 0, 8, true, true, on_the_processor).unwrap()
}

fn store() -> KvCacheStore {
    KvCacheStore::new(Duration::from_secs(600))
}

fn ids(tokens: &[u32]) -> Tensor {
    Tensor::from_slice(tokens, (1, tokens.len()), &Device::Cpu).unwrap()
}

/// `scores`, one position's, are llama.cpp's at `position`, and the rows past
/// the vocabulary are never chosen.
fn assert_llama_cpp_scores(what: &str, position: usize, scores: &Tensor) {
    let ours: Vec<f32> = scores.flatten_all().unwrap().to_vec1().unwrap();
    let least = ours[..WORDS].iter().copied().fold(f32::INFINITY, f32::min);
    assert_eq!(ours.len(), WORDS + 3);
    assert!(ours[WORDS..].iter().all(|&x| x < least - 1e3), "{what}");
    let theirs = &SCORES[position * WORDS..][..WORDS];
    let (mut dot, mut a, mut b) = (0f64, 0f64, 0f64);
    for (&x, &y) in ours[..WORDS].iter().zip(theirs) {
        let (x, y) = (f64::from(x), f64::from(y));
        dot += x * y;
        a += x * x;
        b += y * y;
    }
    let cosine = dot / (a.sqrt() * b.sqrt());
    assert!(cosine > 0.9995, "{what}, position {position}: {cosine:.6}");
}

/// Reads `tokens` from `at` on and holds every position to llama.cpp's.
fn read(model: &mut SplitModel, store: &KvCacheStore, request: &str, at: usize, tokens: &[u32]) {
    let scores = model
        .forward_verify_all_positions(&ids(tokens), at, store, request)
        .and_then(|s| {
            s.to_device(&Device::Cpu)
                .map_err(crate::error::SwarmError::internal)
        })
        .unwrap();
    for (row, word) in tokens.iter().enumerate() {
        if TOKENS.get(at + row) != Some(word) {
            break;
        }
        let what = format!("{} at {at}", tokens.len());
        assert_llama_cpp_scores(&what, at + row, &scores.i((0, row)).unwrap());
    }
}

fn read_in_pieces(model: &mut SplitModel) {
    for pieces in [vec![32], vec![1; 32], vec![7, 2, 1, 1, 13, 8]] {
        let (store, mut at) = (store(), 0);
        for len in pieces {
            read(model, &store, "r", at, &TOKENS[at..at + len]);
            at += len;
        }
        assert_eq!(at, TOKENS.len());
    }
}

/// At once, a word at a time and in uneven pieces.
#[test]
fn inkling_scores_as_llama_cpp_does_however_it_is_read() {
    read_in_pieces(&mut loaded(true));
}

/// A drafter names a pass of the loop, not a layer of the file, and of the last pass it reads
/// what the head does: every stream mixed and normed (llama.cpp's `t_layer_inp[n_layer]`).
#[test]
fn a_drafter_reads_the_passes_and_of_the_last_what_the_head_reads() {
    let mut model = loaded(true);
    assert_eq!((model.total_layers, model.layers_as_run()), (8, 0..16));
    assert!(model.keeps_the_rows_of(15) && !model.keeps_the_rows_of(16));
    let (store, passes) = (store(), std::collections::HashSet::from([3, 9, 15]));
    let capture = Capture {
        layers: &passes,
        last: TOKENS.len(),
    };
    let (scores, kept) = model
        .forward_verify_keeping(&ids(&TOKENS), 0, &store, "r", false, capture)
        .unwrap();
    assert_eq!(kept.len(), passes.len());
    let of = |t: &Tensor| t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    let from_the_kept = model.logits_from(&kept[&15]).unwrap();
    assert!((of(&scores).iter().zip(of(&from_the_kept))).all(|(a, b)| (a - b).abs() < 1e-4));
    assert!(of(&kept[&9]).iter().all(|v| v.is_finite()));
}

/// The rows a table and head are padded with are nothing a drafter may guess, so its
/// selector need not name them.
#[test]
fn a_drafter_guesses_words_the_model_can_write() {
    let model = loaded(true);
    assert_eq!(model.words_a_drafter_looks_up(), Some(WORDS + 3));
    assert_eq!(model.words_a_drafter_may_guess().unwrap(), WORDS);
}

/// The same on a card.
#[cfg(feature = "candle-cuda")]
#[test]
fn inkling_scores_as_llama_cpp_does_on_a_card() {
    let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
    if Device::new_cuda(0).is_err() {
        eprintln!("SKIPPED: no card");
        return;
    }
    let mut model = loaded(false);
    assert!(model.runs_entirely_on_card());
    read_in_pieces(&mut model);
}

/// Five guesses of which two hold, then the text goes on; and two
/// conversations stepped together.
#[test]
fn a_guess_taken_back_and_a_neighbour_change_nothing() {
    let mut model = loaded(true);
    let store = store();
    read(&mut model, &store, "r", 0, &TOKENS[..15]);
    let mut check = TOKENS[15..20].to_vec();
    check[2..].copy_from_slice(&[260, 261, 262]);
    read(&mut model, &store, "r", 15, &check);
    let key = model.kv_model_key.clone();
    store.truncate_request_to(&key, "r", 17).unwrap();
    read(&mut model, &store, "r", 17, &TOKENS[17..]);

    for (request, len) in [("a", 13), ("b", 18)] {
        read(&mut model, &store, request, 0, &TOKENS[..len]);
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
            assert_llama_cpp_scores("beside another request", *at, scores);
        }
    }
}

/// A looped layer counts once in the file and three times in what a word reads
/// and what a conversation keeps; no part of the model is taken alone, and none
/// of it without being asked for by name until a real file's reply is checked.
#[test]
fn a_looped_model_is_weighed_by_its_passes_and_kept_whole() {
    let meta = GgufTensorMeta::from_gguf_file(Path::new(FILE)).unwrap();
    assert_eq!((meta.block_count, meta.head_count), (8, 2));
    assert!(meta.runs_only_whole());
    let layout = meta.kv_layout.as_ref().unwrap();
    let passes: Vec<usize> = (0..8).map(|layer| layout.passes(layer)).collect();
    assert_eq!(passes, [1, 1, 3, 3, 3, 3, 1, 1]);
    // Layers 1 and 3 read everything, layer 3 three times over.
    let price = |layer: usize| layout.growth(layer, layer + 1, false).bytes_for(4_096);
    assert_eq!(price(3), 3 * price(1));

    let part = {
        let _allowed = unchecked_families_load_here();
        SplitModel::load_from_gguf(Path::new(FILE), 0, 4, true, false, true)
    };
    let why = part.err().map(|e| e.to_string()).unwrap_or_default();
    assert!(why.contains("only whole"), "{why}");
    // Nor cut from a copy that is loaded.
    let model = loaded(true);
    for (start, end) in [(0, 4), (4, 8), (2, 8)] {
        assert!(model.view_of(start, end).is_none(), "{start}..{end}");
    }
}
