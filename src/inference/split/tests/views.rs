//! A loaded model serves any run of its layers from its own weights (#449,
//! `split::view`).

use super::super::LayerVariant;
use super::common::make_test_split_model;
use crate::inference::split::kv_cache::KvCacheStore;
use crate::inference::split::view::shares_weights_with;
use candle_core::{Device, Tensor};

fn store() -> KvCacheStore {
    KvCacheStore::new(std::time::Duration::from_secs(600))
}

/// A view of layers 1-2 of a loaded 0-3 runs THOSE layers — the loaded
/// copy's own weights, not a copy and not its first two — and answers bit for
/// bit what the loaded copy answers with its other layers passed over, for a
/// prompt and for a step on the cache that prompt left.
#[test]
fn a_view_runs_its_layers_of_the_loaded_copy() {
    let hidden = 64;
    let mut parent = make_test_split_model(4, hidden);
    let mut view = parent.view_of(1, 3).expect("a run inside the loaded range");
    assert_eq!((view.layer_start, view.layer_end), (1, 3));
    assert_eq!(view.layers.len(), 2);
    assert_eq!(view.viewed_from(), Some((0, 4)));
    assert!(shares_weights_with(&view, &parent), "the loaded weights");
    // The fixture is a middle segment (`total_layers` past its end), so the
    // view keeps the model's total in its key.
    assert_eq!(
        view.kv_model_key(),
        format!("1-3-{}", parent.total_layers),
        "a cache of its own"
    );

    let skip = [true, false, false, true];
    let (parents, views) = (store(), store());
    let prompt = Tensor::randn(0f32, 1.0, (1, 3, hidden), &Device::Cpu).unwrap();
    let want = parent
        .forward_with_skip_mask(&prompt, 0, &parents, "r", &skip)
        .unwrap();
    let got = view.forward(&prompt, 0, &views, "r").unwrap();
    assert_eq!(
        want.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
        got.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
        "the prompt pass"
    );
    let step = Tensor::randn(0f32, 1.0, (1, 1, hidden), &Device::Cpu).unwrap();
    let want = parent
        .forward_with_skip_mask(&step, 3, &parents, "r", &skip)
        .unwrap();
    let got = view.forward(&step, 3, &views, "r").unwrap();
    assert_eq!(
        want.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
        got.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
        "a step on the cache the prompt left"
    );

    // The loaded copy's first two layers answer differently: the view ran
    // the right ones, not the first ones.
    let mut first_two = parent.view_of(0, 2).unwrap();
    let other = first_two.forward(&prompt, 0, &store(), "r").unwrap();
    assert_ne!(
        other.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
        view.forward(&prompt, 0, &store(), "q")
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
    );
}

/// A guess head beside a split's first segment, of placeholder weights — the
/// tests ask where it sits, never what it guesses.
pub(super) fn placeholder_guess_head(hidden: usize) -> super::super::mtp::MtpHead {
    use super::super::{Activation, FfnVariant, Mlp, Qwen35AttnWeights};
    use super::common::{make_qmatmul, make_rms_norm_dim};
    let d = Device::Cpu;
    let q = |i, o| make_qmatmul(i, o, &d);
    let n = || make_rms_norm_dim(hidden, &d);
    let empty = Tensor::zeros((1, 1), candle_core::DType::F32, &d).unwrap();
    super::super::mtp::MtpHead {
        eh_proj: q(2 * hidden, hidden),
        enorm: n(),
        hnorm: n(),
        head_norm: n(),
        attn: Qwen35AttnWeights {
            wq_gate: q(hidden, 2 * hidden),
            wk: q(hidden, hidden),
            wv: q(hidden, hidden),
            wo: q(hidden, hidden),
            q_norm: n(),
            k_norm: n(),
            n_head: 1,
            n_kv_head: 1,
            head_dim: hidden,
            cos: empty.clone(),
            sin: empty,
            rope_dim: hidden,
            index: None,
        },
        ffn: FfnVariant::Dense(Mlp {
            ffn_gate: None,
            ffn_down: q(hidden, hidden),
            ffn_up: q(hidden, hidden),
            activation: Activation::SiLU,
        }),
        attention_norm: n(),
        post_attention_norm: n(),
        hot: None,
        trunk_norm: Some(n()),
        device: d,
    }
}

/// A split's first segment with both guessers beside it, as the shard loader
/// and `attach_block_drafter` leave one: its own layers `[0..4)` of a 6-layer
/// model, the borrowed output head, the guess head reading the last layer.
fn first_segment_with_guessers(hidden: usize) -> crate::inference::split::SplitModel {
    let mut first = make_test_split_model(4, hidden);
    assert_eq!((first.layer_start, first.total_layers), (0, 6));
    first.drafter_head = Some(super::common::make_qmatmul(hidden, 32, &Device::Cpu));
    first.drafter_head_bytes = 1 << 20;
    first.mtp = Some(placeholder_guess_head(hidden));
    first.mtp_card_bytes = 1 << 20;
    first.block_drafter = Some(std::sync::Arc::new(
        super::super::block_drafter::BlockDrafter::placeholder(hidden, vec![1, 3, 5]),
    ));
    first.block_drafter_state = swarmllm_types::BlockDrafterState::Attached;
    first
}

/// A first segment served from a longer one loaded here runs with ITS guess
/// head and block drafter — the same ones, nothing loaded again — so a split
/// planned short of what this computer loaded still guesses. On 2026-12-01 a
/// 27B's `[0..9)` served from `[0..18)` guessed nothing and said nothing
/// (`docs/plans/faster_than_local.md` § 17). A run from a later layer has no
/// guessers to run, and is given none.
#[test]
fn a_first_segment_served_from_a_longer_one_keeps_its_guessers() {
    let hidden = 64;
    let first = first_segment_with_guessers(hidden);
    assert_eq!(
        first.split_head_reads_layer(),
        Some(5),
        "the fixture's head"
    );

    let view = first.view_of(0, 2).expect("a run inside the loaded range");
    assert_eq!(view.split_head_reads_layer(), Some(5), "the guess head");
    assert!(
        std::sync::Arc::ptr_eq(
            view.block_drafter.as_ref().expect("the block drafter"),
            first.block_drafter.as_ref().unwrap()
        ),
        "the same drafter, not a second"
    );
    assert!(view.drafter_head.is_some(), "the head they read through");
    assert_eq!(
        view.block_drafter_state(),
        swarmllm_types::BlockDrafterState::Attached
    );
    assert!(!first.guessers_left_behind(&view));
    // Counted once, with the instance that loaded them.
    assert_eq!(
        (view.drafter_head_bytes, view.mtp_card_bytes),
        (0, 0),
        "a view charges nothing"
    );
    assert_eq!(view.guessers_card_bytes(), 0);

    let later = first.view_of(1, 3).unwrap();
    assert!(later.mtp.is_none() && later.block_drafter.is_none());
    assert!(later.drafter_head.is_none());
    assert!(
        !first.guessers_left_behind(&later),
        "nothing to run from layer 1"
    );
}

/// A first segment cut from a model loaded WHOLE here guesses too: its guess
/// head, which beside the whole model read the trunk through the model's own
/// output norm, reads the trunk's last rows from the peer through a copy of
/// that norm, and the guessers read through the model's own head. Without
/// the norm to lend, the head stays behind and the worker says so
/// (`guessers_left_behind`).
#[test]
fn a_first_segment_cut_from_a_whole_model_guesses_through_its_head() {
    let hidden = 64;
    let mut whole = first_segment_with_guessers(hidden);
    whole.total_layers = 4;
    whole.output = whole.drafter_head.take();
    whole.norm = Some(super::common::make_rms_norm_dim(hidden, &Device::Cpu).into());
    whole.mtp.as_mut().unwrap().trunk_norm = None;
    assert_eq!(
        whole.split_head_reads_layer(),
        None,
        "beside the whole model"
    );

    let view = whole.view_of(0, 2).unwrap();
    assert!(
        view.output.is_none() && view.norm.is_none(),
        "not the model's end"
    );
    assert_eq!(view.split_head_reads_layer(), Some(3), "the trunk's last");
    assert!(view.drafter_head.is_some(), "the model's own head");
    assert!(std::sync::Arc::ptr_eq(
        view.block_drafter.as_ref().expect("the block drafter"),
        whole.block_drafter.as_ref().unwrap()
    ));
    assert!(!whole.guessers_left_behind(&view));

    whole.norm = None;
    let short = whole.view_of(0, 2).unwrap();
    assert!(short.mtp.is_none(), "no norm to read the trunk through");
    assert!(short.block_drafter.is_some(), "the drafter needs none");
    assert!(whole.guessers_left_behind(&short));
}

/// A run that ends the model, cut from one that ends it too, keeps the drafter at that end while it still runs a layer the drafter reads; a
/// run past the last of them, or one short of the end, has none (#772).
#[test]
fn a_run_that_ends_the_model_keeps_the_drafter_at_its_end() {
    let hidden = 64;
    let bare = super::a_split_end(None);
    assert!(bare.ends_a_split() && !bare.drafts_at_the_end());
    assert!(bare.end_drafter_layers().is_empty());
    // What other computers are told of it (`ResidentModelLayers::end_guesser`).
    use swarmllm_types::BlockDrafterState::{Attached, NoRoom, NotHeld};
    let mut told = bare;
    assert_eq!(told.guesser_at_the_end(), Some(NotHeld));
    told.block_drafter_state = NoRoom;
    assert_eq!(told.guesser_at_the_end(), Some(NoRoom));
    let mut end = super::a_split_end(Some(vec![1, 3, 5, 6]));
    let drafter = end.block_drafter.as_mut().and_then(std::sync::Arc::get_mut);
    drafter.expect("its own").bytes = 700;
    assert_eq!(end.end_drafter_layers(), [5, 6]);

    let view = end.view_of(6, 8).expect("a run inside the loaded range");
    assert!(view.drafts_at_the_end());
    assert_eq!(
        (end.guessers_machine_bytes(), view.guessers_machine_bytes()),
        (700, 0),
        "one drafter in memory, charged once however many runs it guesses for"
    );
    assert_eq!(view.end_drafter_layers(), [6]);
    assert_eq!(end.guesser_at_the_end(), Some(Attached));
    assert_eq!(view.guesser_at_the_end(), None, "the loaded copy tells it");
    assert_eq!(
        view.block_drafter_state(),
        swarmllm_types::BlockDrafterState::Attached
    );
    let past = end.view_of(7, 8).unwrap();
    assert!(!past.drafts_at_the_end() && past.block_drafter.is_none());
    let short = end.view_of(4, 7).unwrap();
    assert!(!short.ends_a_split() && short.block_drafter.is_none());

    // A whole model's drafter is not one at a split's end.
    let mut whole = first_segment_with_guessers(hidden);
    whole.total_layers = 4;
    whole.output = whole.drafter_head.take();
    assert!(!whole.ends_a_split() && !whole.drafts_at_the_end());
    assert_eq!(whole.guesser_at_the_end(), None, "it starts the model too");
    assert!(whole.end_drafter_layers().is_empty());
    assert!(whole.view_of(2, 4).unwrap().block_drafter.is_none());
}

/// What a view is never made of: the range itself, a range reaching outside
/// it, an empty one — and a model whose layers read each other's caches,
/// which runs only whole.
#[test]
fn a_view_is_only_a_run_inside_a_model_that_may_be_cut() {
    let mut parent = make_test_split_model(4, 64);
    assert!(parent.view_of(0, 4).is_none(), "the range itself");
    assert!(parent.view_of(2, 5).is_none(), "outside it");
    assert!(parent.view_of(2, 2).is_none(), "empty");
    assert!(parent.view_of(0, 1).is_some());
    if let LayerVariant::Dense(w) = &mut parent.layers[3] {
        w.kv_source = Some(1);
    }
    assert!(
        parent.view_of(0, 2).is_none(),
        "a layer lending or borrowing a cache runs only whole"
    );
}
