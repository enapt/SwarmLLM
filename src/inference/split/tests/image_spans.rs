//! A picture whose rows attend both ways (#115 (2b), llama.cpp's non-causal
//! image decode for Gemma 3) through a whole forward: what changes, what may
//! not, and how a chunked prompt pass keeps each picture in one chunk.

use super::common::*;
use crate::inference::split::kv_cache::KvCacheStore;
use candle_core::{Device, IndexOp, Tensor};

fn rows(t: &Tensor, range: std::ops::Range<usize>) -> Tensor {
    t.i((.., range, ..)).unwrap().contiguous().unwrap()
}

/// The mechanism fires, and only where it should: the rows inside the
/// picture differ from a causal pass (they now see the picture's later rows),
/// the text BEFORE it is untouched (it sees nothing new), and the text after
/// it differs (it reads the picture's changed rows).
#[test]
fn a_pictures_rows_see_each_other_and_the_text_before_it_is_untouched() {
    let hidden_dim = 64;
    let mut model = make_test_split_model(2, hidden_dim);
    let store = KvCacheStore::new(std::time::Duration::from_secs(600));
    let input = Tensor::randn(0f32, 1.0, (1, 12, hidden_dim), &Device::Cpu).unwrap();
    let picture = 3..8;

    let causal = model.forward(&input, 0, &store, "causal").unwrap();
    let both_ways = model
        .with_image_spans(std::slice::from_ref(&picture), |m| {
            m.forward(&input, 0, &store, "both-ways")
        })
        .unwrap();

    assert_tensors_close(
        &rows(&both_ways, 0..3),
        &rows(&causal, 0..3),
        1e-6,
        "the text before the picture sees nothing it did not see before",
    );
    let largest_difference = |a: &Tensor, b: &Tensor| {
        (a - b)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap()
    };
    assert!(
        largest_difference(&rows(&both_ways, 3..7), &rows(&causal, 3..7)) > 1e-4,
        "a picture's rows before its last see its later rows"
    );
    // A second-order effect: only the second layer's keys move, and this
    // model's weights are small (0.02), so it is ~1e-4 (200 runs on
    // 2026-10-19: 7.4e-5 to 3.0e-4 — a 1e-4 bar failed one run in 33, CI
    // included). The text before the picture is the noise floor, and it is
    // exactly 0, so any difference at all is the picture's.
    assert!(
        largest_difference(&rows(&both_ways, 8..12), &rows(&causal, 8..12)) > 1e-6,
        "the text after the picture reads the picture's changed rows"
    );
    assert!(
        model.image_spans.is_empty(),
        "the spans are forgotten after the call"
    );
}

/// A prompt pass in chunks gives the answer the whole pass gives when a
/// picture sits across a chunk boundary: the chunk runs on to the picture's
/// end. Without that, the picture's first rows would be computed before its
/// last ones exist.
#[test]
fn a_chunked_prompt_pass_keeps_each_picture_in_one_chunk() {
    let hidden_dim = 64;
    let mut model = make_test_split_model(2, hidden_dim);
    let store = KvCacheStore::new(std::time::Duration::from_secs(600));
    let input = Tensor::randn(0f32, 1.0, (1, 14, hidden_dim), &Device::Cpu).unwrap();
    // Chunks of 4 would end at 4, 8 and 12: the first picture spans 4 → it
    // runs 0..7; the second spans 8 and 12 → it runs 7..13, then 13..14.
    let pictures = [2..7, 9..13];

    let whole = model
        .with_image_spans(&pictures, |m| m.forward(&input, 0, &store, "whole"))
        .unwrap();
    let chunked = model
        .with_image_spans(&pictures, |m| {
            m.forward_prompt_in_chunks(&input, 0, &store, "chunked", None, false, 4)
        })
        .unwrap();
    assert_tensors_close(
        &chunked,
        &whole,
        1e-4,
        "a chunked pass with pictures must return what the whole pass returns",
    );

    let next = Tensor::randn(0f32, 1.0, (1, 1, hidden_dim), &Device::Cpu).unwrap();
    let after_whole = model.forward(&next, 14, &store, "whole").unwrap();
    let after_chunked = model.forward(&next, 14, &store, "chunked").unwrap();
    assert_tensors_close(
        &after_chunked,
        &after_whole,
        1e-4,
        "and leave the same cache behind for the reply",
    );
}

/// A forward that would cut a picture in two is refused, never run with half
/// a picture's rows unable to see the other half.
#[test]
fn a_forward_that_cuts_a_picture_in_two_is_refused() {
    let hidden_dim = 64;
    let mut model = make_test_split_model(1, hidden_dim);
    let store = KvCacheStore::new(std::time::Duration::from_secs(600));
    let input = Tensor::randn(0f32, 1.0, (1, 5, hidden_dim), &Device::Cpu).unwrap();
    let err = model
        .with_image_spans(&[std::ops::Range { start: 3, end: 9 }], |m| {
            m.forward(&input, 0, &store, "cut")
        })
        .unwrap_err();
    assert!(err.to_string().contains("cuts the picture"), "{err}");
}

/// A forward refused before its first layer — a picture cut in two here; on a
/// card, the masks it could find no memory for — has written nothing, and
/// gives the request's caches back as it took them. A prompt's first chunk
/// refused that way and run again (the rerun after the card's saved prompts
/// go, #367 (d) (3b)) then reads the start: left with the lists taken out,
/// the run indexed them empty and panicked the worker. A conversation refused
/// that way mid-reply keeps its positions.
#[test]
fn a_forward_refused_before_its_first_layer_gives_the_caches_back() {
    let hidden_dim = 64;
    let mut model = make_test_split_model(2, hidden_dim);
    let store = KvCacheStore::new(std::time::Duration::from_secs(600));
    let input = Tensor::randn(0f32, 1.0, (1, 5, hidden_dim), &Device::Cpu).unwrap();
    let cut = [std::ops::Range { start: 3, end: 9 }];
    assert!(model
        .with_image_spans(&cut, |m| m.forward(&input, 0, &store, "first"))
        .is_err());
    assert_eq!(
        store.positions_in_place(model.kv_model_key(), "first", 2),
        Some(0)
    );
    model.forward(&input, 0, &store, "first").unwrap();

    model.forward(&input, 0, &store, "later").unwrap();
    let later_cut = [std::ops::Range { start: 8, end: 12 }];
    assert!(model
        .with_image_spans(&later_cut, |m| m.forward(&input, 5, &store, "later"))
        .is_err());
    assert_eq!(
        store.positions_in_place(model.kv_model_key(), "later", 2),
        Some(5)
    );
    model.forward(&input, 5, &store, "later").unwrap();
}

/// Gemma 4 reads a picture both ways only in its windowed layers, whether the
/// window keeps anything out yet or not; its other layers read it in order
/// (llama.cpp's `LLAMA_NON_CAUSAL_TYPE_SWA_ONLY`).
#[test]
fn gemma_4_reads_a_picture_both_ways_in_its_windowed_layers_only() {
    use crate::inference::split::LayerVariant;
    let hidden_dim = 64;
    let mut model = make_test_split_model(1, hidden_dim);
    model.arch = crate::inference::model_arch::ModelArch::Gemma4;
    let input = Tensor::randn(0f32, 1.0, (1, 12, hidden_dim), &Device::Cpu).unwrap();
    let mut moved_by_the_picture = |window: Option<usize>| {
        match &mut model.layers[0] {
            LayerVariant::Dense(lw) => lw.sliding_window = window,
            _ => unreachable!("the test model is dense"),
        }
        let store = KvCacheStore::new(std::time::Duration::from_secs(600));
        let in_order = model.forward(&input, 0, &store, "in order").unwrap();
        let both_ways = model
            .with_image_spans(&[std::ops::Range { start: 3, end: 8 }], |m| {
                m.forward(&input, 0, &store, "both ways")
            })
            .unwrap();
        (rows(&both_ways, 3..7) - rows(&in_order, 3..7))
            .and_then(|d| d.abs()?.max_all()?.to_scalar::<f32>())
            .unwrap()
    };
    assert_eq!(moved_by_the_picture(None), 0.0, "a layer without a window");
    assert!(moved_by_the_picture(Some(64)) > 1e-4, "a window of 64");
    assert!(moved_by_the_picture(Some(6)) > 1e-4, "one that binds");
}
