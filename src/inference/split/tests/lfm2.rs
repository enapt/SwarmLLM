//! LFM2 against llama.cpp's own scores, on a tiny file with everything LFM2.5-24B-A2B
//! has: layers that are a gated convolution of three taps and attend nothing, others with
//! normed queries and keys, sigmoid-routed experts from the third layer on, a tied head
//! behind a norm the file calls `token_embd_norm` (FUTURE_WORK #390).
//!
//! `tests/fixtures/lfm2moe_tiny.gguf` is `examples/make_tiny_lfm2_gguf.py` with
//! `SMALL=1 QUANT=f16` (random weights, six layers, the third and the last attend), and
//! `….scores.f32` what llama.cpp master scores [`TOKENS`] at, every position.

use std::path::Path;
use std::sync::LazyLock;
use std::time::Duration;

use candle_core::{Device, IndexOp, Tensor};

use super::super::kv_cache::KvCacheStore;
use super::super::{BatchItem, GgufTensorMeta, SplitModel};
use crate::inference::model_arch::unchecked_families_load_here;

const FILE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/lfm2moe_tiny.gguf"
);
/// Read when a test runs, not compiled in: the image builds hold no `tests/`.
static SCORES: LazyLock<Vec<f32>> = LazyLock::new(|| {
    let file = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/lfm2moe_tiny.scores.f32"
    );
    let bytes = std::fs::read(file).unwrap();
    let values = bytes.as_chunks::<4>().0.iter();
    values.map(|b| f32::from_le_bytes(*b)).collect()
});

const WORDS: usize = 288;
const TOKENS: [u32; 32] = [
    1, 283, 264, 266, 270, 260, 275, 33, 262, 284, 265, 261, 277, 2, 88, 268, 271, 263, 274, 279,
    267, 45, 280, 281, 3, 276, 269, 282, 259, 273, 272, 278,
];

fn loaded(on_the_processor: bool) -> SplitModel {
    let _allowed = unchecked_families_load_here();
    SplitModel::load_from_gguf(Path::new(FILE), 0, 6, true, true, on_the_processor).unwrap()
}

fn store() -> KvCacheStore {
    KvCacheStore::new(Duration::from_secs(600))
}

fn ids(tokens: &[u32]) -> Tensor {
    Tensor::from_slice(tokens, (1, tokens.len()), &Device::Cpu).unwrap()
}

/// `scores`, one position's, are llama.cpp's at `position`.
fn assert_llama_cpp_scores(what: &str, position: usize, scores: &Tensor) {
    let ours: Vec<f32> = scores.flatten_all().unwrap().to_vec1().unwrap();
    assert_eq!(ours.len(), WORDS);
    let theirs = &SCORES[position * WORDS..][..WORDS];
    let (mut dot, mut a, mut b) = (0f64, 0f64, 0f64);
    for (&x, &y) in ours.iter().zip(theirs) {
        let (x, y) = (f64::from(x), f64::from(y));
        dot += x * y;
        a += x * x;
        b += y * y;
    }
    let cosine = dot / (a.sqrt() * b.sqrt());
    assert!(cosine > 0.9999, "{what}, position {position}: {cosine:.6}");
}

/// Reads `tokens` from `at` on and holds every position to llama.cpp's, up to the first
/// word that is not the text's.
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
    for pieces in [vec![32], vec![1; 32], vec![7, 2, 1, 1, 3, 10, 8]] {
        let (store, mut at) = (store(), 0);
        for len in pieces {
            read(model, &store, "r", at, &TOKENS[at..at + len]);
            at += len;
        }
        assert_eq!(at, TOKENS.len());
    }
}

/// At once, a word at a time and in uneven pieces, some shorter than a convolution.
#[test]
fn lfm2_scores_as_llama_cpp_does_however_it_is_read() {
    read_in_pieces(&mut loaded(true));
}

/// The same on a card.
#[cfg(feature = "candle-cuda")]
#[test]
fn lfm2_scores_as_llama_cpp_does_on_a_card() {
    let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
    if Device::new_cuda(0).is_err() {
        eprintln!("SKIPPED: no card");
        return;
    }
    let mut model = loaded(false);
    assert!(model.runs_entirely_on_card());
    read_in_pieces(&mut model);
    take_guesses_back(&mut model);
}

/// Of a check of five guesses every count may hold, and the text goes on from there as if
/// the others had never been read; and two conversations step beside each other.
#[test]
fn a_guess_taken_back_and_a_neighbour_change_nothing() {
    take_guesses_back(&mut loaded(true));
}

fn take_guesses_back(model: &mut SplitModel) {
    let key = model.kv_model_key.clone();
    for held in 0..=5 {
        let store = store();
        read(model, &store, "r", 0, &TOKENS[..15]);
        let mut check = TOKENS[15..20].to_vec();
        check[held..].iter_mut().for_each(|word| *word = 260);
        read(model, &store, "r", 15, &check);
        store.truncate_request_to(&key, "r", 15 + held).unwrap();
        read(model, &store, "r", 15 + held, &TOKENS[15 + held..]);
    }
    // One conversation through check after check, a different count held each time.
    let (one, mut at) = (store(), 6);
    read(model, &one, "r", 0, &TOKENS[..at]);
    for held in [1, 3, 0, 2, 4, 1, 2] {
        let mut check = TOKENS[at..at + 4].to_vec();
        check[held..].iter_mut().for_each(|word| *word = 260);
        read(model, &one, "r", at, &check);
        one.truncate_request_to(&key, "r", at + held).unwrap();
        at += held;
        read(model, &one, "r", at, &TOKENS[at..=at]);
        at += 1;
    }
    let store = store();
    for (request, len) in [("a", 13), ("b", 18)] {
        read(model, &store, request, 0, &TOKENS[..len]);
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

/// **A split's computers each read the model from their own parts alone**: the one that
/// ends it holds neither the token table nor the part it is in, and still finds the last
/// norm, which the file calls the table's. The first computer's layers attend nothing, so
/// its position is its states' alone.
#[test]
fn the_parts_of_a_split_answer_as_the_whole() {
    let _allowed = unchecked_families_load_here();
    let meta = GgufTensorMeta::from_gguf_file(Path::new(FILE)).unwrap();
    let whole = std::fs::read(FILE).unwrap();
    let layouts = crate::inference::split::compute_layer_shard_layouts(&meta, 3);
    let ends: Vec<u32> = layouts.iter().map(|l| l.layer_end).collect();
    assert_eq!(ends.last(), Some(&6));
    let load = |parts: &[usize], first: bool, last: bool| {
        let dir = tempfile::tempdir().unwrap();
        let header = &whole[..meta.tensor_data_offset as usize];
        std::fs::write(
            dir.path().join(crate::model::shard::HEADER_FILENAME),
            header,
        )
        .unwrap();
        let mut files = Vec::new();
        let mut tables = Vec::new();
        for &part in parts {
            let bytes: Vec<u8> = (layouts[part].tensors.iter())
                .flat_map(|(_, at, size)| &whole[*at as usize..(at + size) as usize])
                .copied()
                .collect();
            let file = dir.path().join(format!("shard_{part:03}.bin"));
            std::fs::write(&file, bytes).unwrap();
            files.push((part as u32, file));
            tables.push(layouts[part].tensor_entries());
        }
        if last && !first {
            let table = &meta.tensors["token_embd.weight"];
            let at = (meta.tensor_data_offset + table.offset) as usize;
            let head = &whole[at..at + table.size as usize];
            let name = crate::inference::split::TIED_OUTPUT_FILENAME;
            std::fs::write(dir.path().join(name), head).unwrap();
        }
        let range = (
            layouts[parts[0]].layer_start as usize,
            layouts[*parts.last().unwrap()].layer_end as usize,
        );
        SplitModel::load_from_shards_cpu(
            dir.path(),
            files,
            &tables,
            whole.len() as u64,
            range.0,
            range.1,
            first,
            last,
        )
        .unwrap()
    };
    let (mut near, mut far) = (load(&[0], true, false), load(&[1, 2], false, true));
    let (stores, mut at) = ([store(), store()], 0);
    for len in [9, 1, 2, 1, 19] {
        let words = ids(&TOKENS[at..at + len]);
        let rows = near.forward(&words, at, &stores[0], "r").unwrap();
        let scores = far
            .forward_verify_all_positions(&rows, at, &stores[1], "r")
            .unwrap();
        for row in 0..len {
            assert_llama_cpp_scores("in parts", at + row, &scores.i((0, row)).unwrap());
        }
        at += len;
    }
}

/// Only its attending layers are charged for what a conversation keeps, and it is offered
/// to nobody until a real file's reply is checked.
#[test]
fn a_layer_without_attention_is_not_charged_for_a_cache() {
    let meta = GgufTensorMeta::from_gguf_file(Path::new(FILE)).unwrap();
    assert_eq!(meta.layers_keeping_kv(0, 6), 2);
    let layout = meta.kv_layout.as_ref().unwrap();
    let price = |layer: usize| layout.growth(layer, layer + 1, false).bytes_for(256);
    let charged: Vec<bool> = (0..6).map(|layer| price(layer) > 0).collect();
    assert_eq!(charged, [false, false, true, false, false, true]);
    assert!(!meta.runs_only_whole() && meta.unbuilt_part.is_none());
}
