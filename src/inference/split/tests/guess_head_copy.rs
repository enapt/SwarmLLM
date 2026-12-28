//! A split's guess head in the machine's memory lends its guesses a copy of
//! its block and hot rows on the card (#481 (3c), `split::mtp::CardCopy`). Here
//! the copy is made on the processor: what it computes, whose budget it is
//! charged to and when it goes are the same question on either device.

use super::super::mtp::{head_rows, HeadRows, MtpHead};
use super::super::token_embedding::TokenEmbedding;
use super::super::{Activation, FfnVariant, LayerVariant, Mlp, Qwen35AttnWeights};
use super::common::{make_rms_norm_dim, make_test_split_model_with_window};
use crate::inference::split::kv_budget::KvGrowth;
use crate::inference::split::kv_cache::KvCacheStore;
use crate::inference::split::{GuessOver, MtpCache, QMatMul, SplitModel};
use candle_core::quantized::{GgmlDType, QTensor};
use candle_core::{DType, Device, Tensor};

const HIDDEN: usize = 64;
/// Words the fixture's output head scores, and how many of them are hot.
const WORDS: usize = 32;
const HOT: usize = 24;

fn weight(from: usize, to: usize) -> QMatMul {
    let w = Tensor::randn(0f32, 0.2, (to, from), &Device::Cpu).unwrap();
    QMatMul::from_qtensor(QTensor::quantize(&w, GgmlDType::Q8_0).unwrap()).unwrap()
}

/// A split's first segment of two layers with a guess head that runs: its
/// block, its hot rows, the borrowed output head and the token table, and
/// `budget` bytes for conversations of `per_position` a position.
pub(crate) fn first_segment_that_guesses(per_position: u64, budget: u64) -> SplitModel {
    let mut model = make_test_split_model_with_window(2, HIDDEN, 8192);
    let LayerVariant::Dense(layer) = &model.layers[0] else {
        panic!("fixture: dense layers");
    };
    let (cos, sin) = (layer.cos.clone(), layer.sin.clone());
    let head = weight(HIDDEN, WORDS);
    model.mtp = Some(guess_head(&head, cos, sin));
    model.drafter_head = Some(head);
    let table = Tensor::randn(0f32, 1.0, (WORDS, HIDDEN), &Device::Cpu).unwrap();
    model.tok_embeddings = Some(TokenEmbedding::Dense(candle_nn::Embedding::new(
        table, HIDDEN,
    )));
    model.kv_growth = KvGrowth::flat(per_position);
    model.kv_budget_bytes = Some(budget);
    model
}

impl SplitModel {
    /// Its card holds `bytes` for conversations.
    pub(crate) fn a_card_of(&mut self, bytes: u64) {
        self.kv_budget_bytes = Some(bytes);
    }

    /// The model key its caches and saved prompts are kept under.
    pub(crate) fn keeps_its_caches_as(&mut self, key: &str) {
        self.kv_model_key = key.into();
    }

    /// A range beside the one that guesses.
    pub(crate) fn guesses_nothing(&mut self) {
        self.mtp = None;
    }
}

/// A guess head of random weights that runs, its hot rows `head`'s first, its
/// gate and up slices of one weight, as the loader reads them.
fn guess_head(head: &QMatMul, cos: Tensor, sin: Tensor) -> MtpHead {
    let norm = || make_rms_norm_dim(HIDDEN, &Device::Cpu);
    let apart = [weight(HIDDEN, 2 * HIDDEN), weight(HIDDEN, 2 * HIDDEN)];
    let one = QMatMul::joined(&[&apart[0], &apart[1]]).unwrap().unwrap();
    let [gate, up] = <[QMatMul; 2]>::try_from(one).ok().unwrap();
    MtpHead {
        eh_proj: weight(2 * HIDDEN, HIDDEN),
        enorm: norm(),
        hnorm: norm(),
        head_norm: norm(),
        attn: Qwen35AttnWeights {
            wq_gate: weight(HIDDEN, 2 * HIDDEN),
            wk: weight(HIDDEN, HIDDEN),
            wv: weight(HIDDEN, HIDDEN),
            wo: weight(HIDDEN, HIDDEN),
            q_norm: norm(),
            k_norm: norm(),
            n_head: 1,
            n_kv_head: 1,
            head_dim: HIDDEN,
            cos,
            sin,
            rope_dim: HIDDEN,
            index: None,
        },
        ffn: FfnVariant::Dense(Mlp {
            ffn_gate: Some(gate),
            ffn_down: weight(2 * HIDDEN, HIDDEN),
            ffn_up: up,
            activation: Activation::SiLU,
        }),
        attention_norm: norm(),
        post_attention_norm: norm(),
        hot: Some(head_rows(head, HeadRows::First(HOT)).unwrap()),
        trunk_norm: Some(norm()),
        device: Device::Cpu,
    }
}

/// Rows as the trunk's last layer sends them back.
pub(crate) fn trunk_rows(n: usize) -> Tensor {
    Tensor::randn(0f32, 1.0, (1, n, HIDDEN), &Device::Cpu).unwrap()
}

/// The copy guesses the words the head guesses: the same bytes, bit for bit
/// the same rows, over the hot rows and a reply's own words alike. Read with
/// the head beside it swapped for another, so rows the head made would differ;
/// given back, they do.
#[test]
fn a_guess_heads_copy_guesses_what_the_head_guesses() {
    let mut model = first_segment_that_guesses(1, u64::MAX / 4);
    let own_ids = [27u32, 30];
    let own = model.mtp_rows_of(&own_ids).unwrap();
    let hidden = trunk_rows(5);
    let step = trunk_rows(1);
    let run = |model: &SplitModel| {
        let mut cache = MtpCache::default();
        let (rows, last) = model
            .mtp_forward(&mut cache, &[1, 2, 3, 4, 5], &hidden, 512, true)
            .unwrap();
        let first = model
            .mtp_guess(&last, GuessOver::HotAnd(Some((&own, &own_ids[..]))))
            .unwrap();
        let (_, last) = model
            .mtp_forward(&mut cache, &[first], &step, 512, true)
            .unwrap();
        let second = model.mtp_guess(&last, GuessOver::HotAnd(None)).unwrap();
        let bits = |t: &Tensor| {
            t.flatten_all()
                .and_then(|t| t.to_dtype(DType::F32))
                .and_then(|t| t.to_vec1::<f32>())
                .unwrap()
        };
        (bits(&rows), bits(&last), first, second, cache.on_card())
    };
    let head = run(&model);
    assert!(!head.4, "the head itself guessed");
    model.put_a_guess_head_copy_on(&Device::Cpu).unwrap();
    let LayerVariant::Dense(layer) = &model.layers[0] else {
        panic!("fixture: dense layers");
    };
    let other = guess_head(&weight(HIDDEN, WORDS), layer.cos.clone(), layer.sin.clone());
    model.mtp = Some(other);
    let copy = run(&model);
    assert!(copy.4, "the copy guessed");
    assert_eq!((&head.0, &head.1), (&copy.0, &copy.1), "the same rows");
    assert_eq!((head.2, head.3), (copy.2, copy.3), "the same words");
    model.give_back_the_guess_copy().unwrap();
    let swapped = run(&model);
    assert!(!swapped.4);
    assert_ne!(head.0, swapped.0, "control: the head beside it was another");
}

/// The copy's room comes off the conversation budget while it is held — of the
/// model, of a run cut from it that guesses, of one from a later layer that has
/// no guess head, and of another range the process loads — and is there again
/// for them all the moment any gives it back.
#[test]
fn a_guess_heads_copy_is_lent_room_not_kept_room() {
    let budget = 1 << 30;
    let model = first_segment_that_guesses(1, budget);
    let home = model.kv_home();
    assert_eq!(model.guess_copy_lent_in(home), 0);
    assert_eq!(model.give_back_the_guess_copy(), None);
    // Both cut before a copy is made: a reply's start makes one again.
    let guessing = model.view_of(0, 1).expect("a run from its first layer");
    let later = model.view_of(1, 2).expect("a run from a later layer");
    assert!(guessing.mtp.is_some() && later.mtp.is_none(), "fixture");
    let mut beside = make_test_split_model_with_window(2, HIDDEN, 8192);
    beside.kv_growth = KvGrowth::flat(1);
    beside.kv_budget_bytes = Some(budget);
    beside.share_the_guess_copy(model.guess_copy_cell());
    let all = [&model, &guessing, &later, &beside];

    model.put_a_guess_head_copy_on(&Device::Cpu).unwrap();
    let takes = model.guess_copy_lent_in(home);
    let block = 227 * HIDDEN * HIDDEN / 100;
    assert!(takes as usize > block, "the block's weights: {takes}");
    for m in all {
        assert_eq!(m.kv_budget(home).0, Some(budget - takes));
        assert_eq!(m.guess_copy_lent_in(home), takes);
    }
    assert!(guessing.guess_head_runs_on_a_card());
    assert!(!later.guess_head_runs_on_a_card(), "it guesses nothing");

    assert_eq!(later.give_back_the_guess_copy(), Some(takes));
    for m in all {
        assert_eq!(m.kv_budget(home).0, Some(budget));
        assert_eq!(m.guess_copy_lent_in(home), 0);
        assert!(!m.guess_head_runs_on_a_card());
    }
    assert!(model.mtp.is_some(), "the head itself stays");
}

/// A reply growing past what its prompt reserved takes the copy's room back
/// mid-reply and goes on. Control: the same budget with no copy to give back
/// refuses that step.
#[test]
fn a_reply_growing_past_its_reserve_takes_back_a_guess_heads_copy() {
    let words = Tensor::zeros((1, 600), DType::U32, &Device::Cpu).unwrap();
    let runs = |model: &mut SplitModel, kv: &KvCacheStore, from: usize, to: usize| {
        let mut pos = from;
        while pos < to {
            let len = if pos < 500 { 64.min(500 - pos) } else { 1 };
            let step = words.narrow(1, pos, len).unwrap();
            if model.forward(&step, pos, kv, "r").is_err() {
                return false;
            }
            pos += len;
        }
        true
    };
    let store = || KvCacheStore::new(std::time::Duration::from_secs(600));
    let held = |positions: usize| {
        let mut model = first_segment_that_guesses(1, u64::MAX / 4);
        let kv = store();
        assert!(runs(&mut model, &kv, 0, positions));
        kv.occupancy().allocated_bytes
    };
    let (one, two) = (held(500), held(600));
    assert!(two > one, "fixture: past 512 positions the cache grows");
    // Room for the first quantum beside the copy; the second fits only where
    // the copy is gone, and not at all without the copy's own bytes.
    let copy = {
        let model = first_segment_that_guesses(1, 0);
        model.put_a_guess_head_copy_on(&Device::Cpu).unwrap();
        model.guess_copy_lent_in(model.kv_home())
    };
    let beside = two.saturating_sub(copy.min(two - one)).max(one);
    assert!(
        beside < two,
        "fixture: the second quantum does not fit beside"
    );

    let mut model = first_segment_that_guesses(1, beside + copy);
    model.put_a_guess_head_copy_on(&Device::Cpu).unwrap();
    let kv = store();
    assert!(runs(&mut model, &kv, 0, 500), "the prompt fits beside it");
    let home = model.kv_home();
    assert!(model.guess_copy_lent_in(home) > 0, "and leaves it");
    assert!(runs(&mut model, &kv, 500, 600), "the reply takes its room");
    assert_eq!(model.guess_copy_lent_in(home), 0, "given back");

    let mut without = first_segment_that_guesses(1, beside);
    let kv = store();
    assert!(runs(&mut without, &kv, 0, 500));
    assert!(!runs(&mut without, &kv, 500, 600), "control: refused");
}

/// A step the card ran out of memory for gets the copy's room first, the saved
/// prompts' once there is no copy, and nothing after that.
#[test]
fn a_step_without_room_takes_the_copy_before_the_saved_prompts() {
    let model = first_segment_that_guesses(1, u64::MAX / 4);
    let kv = std::sync::Arc::new(KvCacheStore::new(std::time::Duration::from_secs(60)));
    let home = model.kv_home();
    kv.set_external_reserved(home, 700);
    let store = std::sync::Arc::downgrade(&kv);
    kv.set_external_evictor(Box::new(move |_, home| {
        store.upgrade().unwrap().set_external_reserved(home, 0);
        700
    }));
    model.put_a_guess_head_copy_on(&Device::Cpu).unwrap();
    let copy = model.guess_copy_lent_in(home);
    assert_eq!(
        model.let_lent_room_go(&kv),
        Some(("the guess head's copy", copy))
    );
    assert_eq!(kv.occupancy().external_in(home), 700, "they stay");
    assert_eq!(
        model.let_lent_room_go(&kv),
        Some(("the saved prompts", 700))
    );
    assert_eq!(model.let_lent_room_go(&kv), None);
}
