//! The in-engine drafter (`SplitModel::draft_after`) on a tiny whole model on
//! the processor: its incremental calls — cache cut back to what a check
//! confirmed, only the new tokens read — must guess exactly what the model
//! guesses reading the whole sequence from nothing, over the round shapes the
//! coordinator produces (`pipeline::engine_drafter`).

use super::super::token_embedding::TokenEmbedding;
use super::super::*;
use super::common::*;
use candle_core::{Device, Tensor};

const VOCAB: usize = 256;

/// A whole model — embedding, 3 dense layers, final norm, output head — with
/// random weights and logits spread wide enough that a batched and a
/// one-position pass agree on every argmax.
pub(crate) fn whole_model() -> SplitModel {
    let hidden = 128;
    let mut m = make_test_split_model(3, hidden);
    let table = Tensor::randn(0f32, 1.0, (VOCAB, hidden), &Device::Cpu).unwrap();
    m.tok_embeddings = Some(TokenEmbedding::Dense(candle_nn::Embedding::new(
        table, hidden,
    )));
    m.norm = Some(make_rms_norm_dim(hidden, &Device::Cpu).into());
    let w = (Tensor::randn(0f32, 1.0, (VOCAB, hidden), &Device::Cpu).unwrap() * 0.5).unwrap();
    m.output = Some(
        QMatMul::from_qtensor(
            candle_core::quantized::QTensor::quantize(&w, candle_core::quantized::GgmlDType::F32)
                .unwrap(),
        )
        .unwrap(),
    );
    m.total_layers = 3;
    m.layer_end = 3;
    m.kv_model_key = "0-3-3".into();
    // Its words are random: one of them ending the reply failed a test that
    // reads on 20 times in 600 (2026-12-25). A test about the end sets its own.
    m.eos_tokens = Vec::new();
    m
}

fn greedy() -> crate::types::SamplingParams {
    crate::types::SamplingParams {
        temperature: 0.0,
        ..Default::default()
    }
}

/// What the model guesses reading `seq` from an empty cache.
fn fresh(model: &mut SplitModel, seq: &[u32], gamma: usize) -> Vec<u32> {
    let kv = KvCacheStore::new(std::time::Duration::from_secs(60));
    model
        .draft_after(&kv, "fresh", 0, seq, gamma, &greedy(), &[], None, 0, None)
        .unwrap()
}

/// No tree to grow on.
static NO_SEED: crate::inference::draft_tree::GrownTree = crate::inference::draft_tree::GrownTree {
    tokens: Vec::new(),
    parents: Vec::new(),
    path_logp: Vec::new(),
};

/// `rows` guesses grown from nothing, `per_step` a forward, with no time limit.
fn grow(rows: usize, per_step: usize) -> TreeGrowth<'static> {
    TreeGrowth {
        seed: &NO_SEED,
        rows,
        per_step,
        grow_for: None,
    }
}

fn cache_len(model: &SplitModel, kv: &KvCacheStore, req: &str) -> usize {
    kv.get_or_create_keyed(&KvCacheStore::cache_key(model.kv_model_key(), req), 3)
        .layers[0]
        .as_ref()
        .map_or(0, |l| l.current_seq_len())
}

/// A forward that skips layers reports only the processor layers it RUNS to
/// the decode-thread calibration (`SplitModel::cpu_layers_run`, read where
/// every forward picks its pool). A card guess skips all of them; reported as
/// a full processor token (7-13 ms against ~150 for a real one) it taught the
/// calibration that one thread was as fast as four, and a 14B split's every
/// later step ran on one (2026-10-28).
#[test]
fn a_skipped_layer_is_not_reported_as_processor_work() {
    let model = make_test_split_model(4, 128);
    assert_eq!(model.cpu_layers_run(None), 4);
    assert_eq!(model.cpu_layers_run(Some(&[false, true, true, false])), 2);
    assert_eq!(model.cpu_layers_run(Some(&[true; 4])), 0, "a card guess");
    // A mask shorter than the model skips nothing past its end.
    assert_eq!(model.cpu_layers_run(Some(&[true])), 3);
}

#[test]
fn incremental_drafting_guesses_what_a_fresh_read_guesses() {
    let mut model = whole_model();
    let kv = KvCacheStore::new(std::time::Duration::from_secs(60));
    let prompt: Vec<u32> = vec![3, 17, 99, 250, 7, 41, 12];

    // Round 1: the prompt and the first reply token, four guesses.
    let mut seq = prompt.clone();
    seq.push(5);
    let d1 = model
        .draft_after(&kv, "r", 0, &seq, 4, &greedy(), &[], None, 0, None)
        .unwrap();
    assert_eq!(d1, fresh(&mut model, &seq, 4));
    assert_eq!(cache_len(&model, &kv, "r"), seq.len() + 3);

    // The check kept two and sampled something else third: the cache keeps
    // what it read of those two, and the next call reads only the sample.
    let valid = seq.len() + 2;
    seq.extend_from_slice(&d1[..2]);
    let sample = (d1[2] + 1) % VOCAB as u32;
    seq.push(sample);
    kv.truncate_request_to(model.kv_model_key(), "r", valid)
        .unwrap();
    let d2 = model
        .draft_after(
            &kv,
            "r",
            valid,
            &seq[valid..],
            3,
            &greedy(),
            &[],
            None,
            0,
            None,
        )
        .unwrap();
    assert_eq!(d2, fresh(&mut model, &seq, 3));

    // Every guess kept: the last one was never read, so it is read now with
    // the check's sample after it.
    let valid = seq.len() + 2;
    seq.extend_from_slice(&d2);
    seq.push((d2[2] + 7) % VOCAB as u32);
    kv.truncate_request_to(model.kv_model_key(), "r", valid)
        .unwrap();
    assert_eq!(seq.len() - valid, 2, "the unread last guess and the sample");
    let d3 = model
        .draft_after(
            &kv,
            "r",
            valid,
            &seq[valid..],
            2,
            &greedy(),
            &[],
            None,
            0,
            None,
        )
        .unwrap();
    assert_eq!(d3, fresh(&mut model, &seq, 2));
    assert_eq!(cache_len(&model, &kv, "r"), seq.len() + 1);
}

/// An unsure guess ends the round after itself: a floor no guess can reach
/// gives exactly one, and the cache then holds what was read and nothing guessed.
#[test]
fn a_guess_below_the_confidence_floor_ends_the_round_after_itself() {
    let mut model = whole_model();
    let kv = KvCacheStore::new(std::time::Duration::from_secs(60));
    let seq: Vec<u32> = vec![4, 8, 15, 16, 23, 42];
    let one = model
        .draft_after(&kv, "c", 0, &seq, 5, &greedy(), &[], None, 0, Some(1.01))
        .unwrap();
    assert_eq!(one.len(), 1);
    assert_eq!(one, fresh(&mut model, &seq, 1));
    assert_eq!(cache_len(&model, &kv, "c"), seq.len());
    let kv2 = KvCacheStore::new(std::time::Duration::from_secs(60));
    let all = model
        .draft_after(&kv2, "d", 0, &seq, 5, &greedy(), &[], None, 0, Some(0.0))
        .unwrap();
    assert_eq!(all.len(), 5, "a floor of 0 stops nothing");
}

#[test]
fn with_shared_noise_a_guess_is_the_draw_plain_sampling_makes() {
    // At T > 0 a guess is drawn with the noise of the position it will occupy,
    // so it equals what sampling that position with the same seed draws.
    let mut model = whole_model();
    let s = crate::types::SamplingParams {
        temperature: 0.9,
        top_k: 0,
        top_p: 1.0,
        ..Default::default()
    };
    let noise = crate::inference::coupled_noise::CoupledNoise::new(0xD2AF7);
    let seq: Vec<u32> = vec![9, 8, 7, 6, 5];
    let kv = KvCacheStore::new(std::time::Duration::from_secs(60));
    let guesses = model
        .draft_after(&kv, "n", 0, &seq, 3, &s, &[], Some(&noise), 0, None)
        .unwrap();

    let kv2 = KvCacheStore::new(std::time::Duration::from_secs(60));
    let mut logits = model
        .forward(&model.tensor_from_ids(&seq).unwrap(), 0, &kv2, "p")
        .unwrap();
    let mut drawn = vec![];
    let mut ctx = crate::inference::sampling::SamplingContext::new(0);
    for j in 0..3 {
        let mut row: Vec<f32> = logits.flatten_all().unwrap().to_vec1().unwrap();
        let t = crate::inference::sampling::sample_token_coupled(
            &mut row,
            &s,
            &drawn,
            &mut ctx,
            &noise,
            (seq.len() + j) as u64,
        );
        drawn.push(t);
        logits = model
            .forward(&model.token_tensor(t).unwrap(), seq.len() + j, &kv2, "p")
            .unwrap();
    }
    assert_eq!(guesses, drawn);
}

/// A call that continues a context this worker no longer holds is refused —
/// the entry expired, or the worker was replaced — never read on top of an
/// empty or shorter cache, which would guess from a context never written and
/// fail nothing.
#[test]
fn a_call_continuing_a_context_the_cache_no_longer_holds_is_refused() {
    let mut model = whole_model();
    let kv = KvCacheStore::new(std::time::Duration::from_secs(60));
    let seq: Vec<u32> = vec![3, 1, 4, 1, 5, 9, 2, 6];
    let d1 = model
        .draft_after(&kv, "g", 0, &seq, 3, &greedy(), &[], None, 0, None)
        .unwrap();
    // The check kept one guess and sampled the next token itself.
    let valid = seq.len() + 1;
    let append = [d1[1] ^ 1];

    kv.truncate_request_to(model.kv_model_key(), "g", 4)
        .unwrap();
    let shorter = model.draft_after(&kv, "g", valid, &append, 2, &greedy(), &[], None, 0, None);
    assert!(matches!(
        shorter,
        Err(crate::error::SwarmError::ServiceUnavailable(_))
    ));

    kv.clear_request(model.kv_model_key(), "g");
    let gone = model.draft_after(&kv, "g", valid, &append, 2, &greedy(), &[], None, 0, None);
    assert!(matches!(
        gone,
        Err(crate::error::SwarmError::ServiceUnavailable(_))
    ));
}

/// A first read starts from nothing, whatever an earlier call that failed
/// part-way left in the request's cache.
#[test]
fn a_first_read_starts_from_nothing_whatever_an_earlier_call_left() {
    let mut model = whole_model();
    let kv = KvCacheStore::new(std::time::Duration::from_secs(60));
    model
        .draft_after(
            &kv,
            "s",
            0,
            &[1, 2, 3, 4, 5],
            4,
            &greedy(),
            &[],
            None,
            0,
            None,
        )
        .unwrap();
    let seq: Vec<u32> = vec![9, 8, 7, 6, 200, 17];
    let again = model
        .draft_after(&kv, "s", 0, &seq, 3, &greedy(), &[], None, 0, None)
        .unwrap();
    assert_eq!(again, fresh(&mut model, &seq, 3));
    assert_eq!(cache_len(&model, &kv, "s"), seq.len() + 2);
}

/// The card's loop — each token chosen where the logits are, the next step fed
/// from there, every guess read back at once — guesses what the host loop
/// guesses, and cuts after the same unsure guess. It is ordinary tensor code,
/// so it runs here on the processor as it would on a card.
#[test]
fn guesses_chosen_where_the_logits_are_match_the_host_loop() {
    let mut model = whole_model();
    let seq: Vec<u32> = vec![3, 17, 99, 250, 7, 41, 12, 5];
    for floor in [
        None,
        Some(1.01f32),
        Some(0.0),
        Some(0.3),
        Some(0.6),
        Some(0.9),
    ] {
        let kv = KvCacheStore::new(std::time::Duration::from_secs(60));
        let host = model
            .draft_after(&kv, "h", 0, &seq, 5, &greedy(), &[], None, 0, floor)
            .unwrap();
        let kv2 = KvCacheStore::new(std::time::Duration::from_secs(60));
        let logits = model
            .forward(&model.tensor_from_ids(&seq).unwrap(), 0, &kv2, "c")
            .unwrap();
        let card = model
            .argmax_guesses_on_card(&kv2, "c", seq.len(), logits, 5, 0.0, floor, None)
            .unwrap();
        assert_eq!(card, host, "floor {floor:?}");
    }
}

/// A read-ahead asks the card path for NO guesses — the prompt read is the
/// whole call — and must get none back, as the host loop does, not an error:
/// every read-ahead on a card failed with "stack expects at least one tensor"
/// (review of e437b1e0, seen on the 2026-09-30 rigs) and the first round then
/// read the prompt again.
#[test]
fn a_read_ahead_asks_the_card_path_for_nothing_and_gets_nothing() {
    let mut model = whole_model();
    let seq: Vec<u32> = vec![3, 17, 99, 250, 7, 41, 12, 5];
    let kv = KvCacheStore::new(std::time::Duration::from_secs(60));
    let logits = model
        .forward(&model.tensor_from_ids(&seq).unwrap(), 0, &kv, "r")
        .unwrap();
    let guesses = model
        .argmax_guesses_on_card(&kv, "r", seq.len(), logits, 0, 0.0, Some(0.4), None)
        .unwrap();
    assert!(guesses.is_empty());
    assert_eq!(
        kv.request_positions(model.kv_model_key(), "r"),
        seq.len(),
        "the prompt stays in the cache for the first round"
    );
}

/// A tree of guesses (#134, `draft_tree_after`): every guess is read along its
/// own path, so the followers it is given are the ones the model guesses after
/// that path read from nothing; its likeliest path is laid out first and is
/// the chain `draft_after` guesses; ratings never rise along a path; and the
/// cache keeps the context alone.
#[test]
fn a_grown_tree_guesses_after_each_path_what_a_fresh_read_guesses() {
    let mut model = whole_model();
    let kv = KvCacheStore::new(std::time::Duration::from_secs(60));
    let prompt: Vec<u32> = vec![3, 17, 99, 250, 7, 41, 12, 5];
    let grown = model
        .draft_tree_after(&kv, "t", 0, &prompt, grow(24, 4), &greedy(), &[], None, 0)
        .unwrap();
    assert_eq!(grown.tokens.len(), 24);
    assert_eq!(grown.parents.len(), 24);
    assert_eq!(
        kv.request_positions(model.kv_model_key(), "t"),
        prompt.len()
    );

    let path_to = |row: usize| -> Vec<u32> {
        let mut path = vec![grown.tokens[row]];
        let mut at = grown.parents[row];
        while let Some(p) = at {
            path.push(grown.tokens[usize::from(p)]);
            at = grown.parents[usize::from(p)];
        }
        path.reverse();
        path
    };
    // The likeliest path: row 0, then each row the one before's child.
    let trunk = 1
        + (1..24)
            .take_while(|&r| grown.parents[r] == Some(r as u16 - 1))
            .count();
    assert!(trunk >= 2, "a trunk of {trunk}");
    assert_eq!(
        &grown.tokens[..trunk],
        &fresh(&mut model, &prompt, trunk)[..],
        "the trunk is the greedy chain"
    );
    for row in 0..24 {
        if let Some(p) = grown.parents[row] {
            assert!(grown.path_logp[row] <= grown.path_logp[usize::from(p)] + 1e-6);
        }
        // The likeliest of the followers it was given is what a fresh read of
        // its path guesses next.
        let best_child = (0..24)
            .filter(|&c| grown.parents[c] == Some(row as u16))
            .max_by(|&a, &b| grown.path_logp[a].total_cmp(&grown.path_logp[b]));
        if let Some(c) = best_child {
            let mut seq = prompt.clone();
            seq.extend(path_to(row));
            assert_eq!(
                grown.tokens[c],
                fresh(&mut model, &seq, 1)[0],
                "row {row}'s likeliest follower"
            );
        }
    }
    // The same call again, from the cache it left, grows the same tree.
    let again = model
        .draft_tree_after(
            &kv,
            "t",
            prompt.len() - 1,
            &prompt[prompt.len() - 1..],
            grow(24, 4),
            &greedy(),
            &[],
            None,
            0,
        )
        .unwrap();
    assert_eq!(
        (&again.tokens, &again.parents),
        (&grown.tokens, &grown.parents)
    );
    // The last token read alone rather than in the prompt's batch: the same
    // ratings to rounding.
    for (a, b) in again.path_logp.iter().zip(&grown.path_logp) {
        assert!((a - b).abs() < 1e-4, "{a} vs {b}");
    }
}

/// Every row's path from the last token read, as a set: two trees holding
/// the same guesses in another order are the same tree.
fn paths_of(
    tree: &crate::inference::draft_tree::GrownTree,
) -> std::collections::BTreeSet<Vec<u32>> {
    (0..tree.tokens.len())
        .map(|row| {
            let mut path = vec![tree.tokens[row]];
            let mut at = tree.parents[row];
            while let Some(p) = at {
                path.push(tree.tokens[usize::from(p)]);
                at = tree.parents[usize::from(p)];
            }
            path.reverse();
            path
        })
        .collect()
}

/// A call growing on the tree an earlier call grew (the round loop's growth
/// beside a check, `pipeline::dsd_tree`) goes on where that one stopped: six
/// guesses, then six more on them, are the twelve one call grows — none of
/// the seed's guesses is queued again, and none it left out is lost.
#[test]
fn a_tree_grown_on_an_earlier_one_is_the_tree_one_call_grows() {
    let mut model = whole_model();
    let kv = KvCacheStore::new(std::time::Duration::from_secs(60));
    let prompt: Vec<u32> = vec![3, 17, 99, 250, 7, 41, 12, 5];
    let last = prompt.len() - 1;
    let whole = model
        .draft_tree_after(&kv, "s", 0, &prompt, grow(12, 1), &greedy(), &[], None, 0)
        .unwrap();
    let first = model
        .draft_tree_after(
            &kv,
            "s",
            last,
            &prompt[last..],
            grow(6, 1),
            &greedy(),
            &[],
            None,
            0,
        )
        .unwrap();
    let more = model
        .draft_tree_after(
            &kv,
            "s",
            last,
            &prompt[last..],
            TreeGrowth {
                seed: &first,
                rows: 6,
                per_step: 1,
                grow_for: None,
            },
            &greedy(),
            &[],
            None,
            0,
        )
        .unwrap();
    assert_eq!(more.tokens.len(), 12);
    assert_eq!(paths_of(&more), paths_of(&whole));
    assert!(paths_of(&first).is_subset(&paths_of(&more)));
    assert_eq!(
        kv.request_positions(model.kv_model_key(), "s"),
        prompt.len(),
        "the cache holds the context alone"
    );
    // A seed whose row names a later row as its parent is refused, and the
    // cache is left as it was.
    let mut backwards = first.clone();
    backwards.parents[0] = Some(1);
    let refused = model.draft_tree_after(
        &kv,
        "s",
        last,
        &prompt[last..],
        TreeGrowth {
            seed: &backwards,
            rows: 6,
            per_step: 1,
            grow_for: None,
        },
        &greedy(),
        &[],
        None,
        0,
    );
    assert!(matches!(
        refused,
        Err(crate::error::SwarmError::Validation(_))
    ));
    assert_eq!(
        kv.request_positions(model.kv_model_key(), "s"),
        prompt.len()
    );
}

/// Past the time it was given, a call adds the guesses already rated and
/// reads nothing more: with no time at all, one step of the root's likeliest
/// followers.
#[test]
fn a_call_out_of_time_adds_one_step_it_does_not_read() {
    let mut model = whole_model();
    let kv = KvCacheStore::new(std::time::Duration::from_secs(60));
    let prompt: Vec<u32> = vec![3, 17, 99, 250, 7, 41, 12, 5];
    let grown = model
        .draft_tree_after(
            &kv,
            "o",
            0,
            &prompt,
            TreeGrowth {
                grow_for: Some(std::time::Duration::ZERO),
                ..grow(24, 4)
            },
            &greedy(),
            &[],
            None,
            0,
        )
        .unwrap();
    assert_eq!(grown.tokens.len(), 4);
    assert!(grown.parents.iter().all(Option::is_none));
    assert_eq!(grown.tokens[0], fresh(&mut model, &prompt, 1)[0]);
}

/// Row `row`'s path in a tree that flows, from its row 0.
fn flow_path(tree: &crate::inference::draft_tree::FlowTree, row: usize) -> Vec<u32> {
    let mut path = vec![tree.tokens()[row]];
    let mut at = tree.tree().parent(row);
    while let Some(p) = at {
        path.push(tree.tokens()[p]);
        at = tree.tree().parent(p);
    }
    path.reverse();
    path
}

/// Each proposal, in order, follows a live row, carries a token none of that
/// row's followers carries, and is among the likeliest followers a fresh read
/// of its row's whole path ranks — the context before the tree, then the
/// path; then it is made a row, as the requester makes every proposal one.
fn take_flow_proposals(
    model: &mut SplitModel,
    tree: &mut crate::inference::draft_tree::FlowTree,
    context: &[u32],
    proposed: &[(u16, u32)],
) {
    for &(parent, token) in proposed {
        let parent = usize::from(parent);
        assert!(tree.is_live(parent), "a proposal after lost row {parent}");
        assert!(
            !tree.has_child(parent, token),
            "row {parent} carries {token}"
        );
        let mut seq = context.to_vec();
        seq.extend(flow_path(tree, parent));
        let kv = KvCacheStore::new(std::time::Duration::from_secs(60));
        let input = model.tensor_from_ids(&seq).unwrap();
        let out = model
            .forward_verify_all_positions(&input, 0, &kv, "fresh")
            .unwrap();
        let logits = out
            .squeeze(0)
            .unwrap()
            .to_vec2::<f32>()
            .unwrap()
            .pop()
            .unwrap();
        let mut ranked = logits.clone();
        ranked.sort_by(|a, b| b.total_cmp(a));
        assert!(
            logits[token as usize] >= ranked[super::super::draft::TREE_CHILDREN - 1] - 1e-3,
            "{token} after row {parent} is not among its likeliest followers"
        );
        tree.push(parent, token).unwrap();
    }
}

/// A tree that FLOWS (#134 (b), `SplitModel::grow_flow`), grown over several
/// calls while the requester changes it — proposals made rows, the walk moved
/// down, a draw no row carried added, the tree rebased onto the walk's row —
/// proposes only what a fresh read of each row's path ranks likeliest, only
/// after live rows; one call grows a branch as many rows deep as it has
/// levels; its cache holds exactly the rows it has read; and a cache that no
/// longer holds them is refused.
/// A copied row (`FlowOp::Copy`) is a row as a push is, but rated by the
/// drafter's own guess once its parent is read. Copied with a token the
/// drafter does not list after the root, its followers come after every one of
/// the root's own; a push — as sure as its parent — would put its followers
/// among them.
#[test]
fn a_copied_row_is_rated_by_the_drafters_own_guess() {
    use super::super::draft::TREE_CHILDREN;
    use crate::inference::draft_tree::FlowOp;
    let mut model = whole_model();
    let kv = KvCacheStore::new(std::time::Duration::from_secs(60));
    let prompt: Vec<u32> = vec![3, 17, 99, 250, 7, 41, 12, 5];
    let context = prompt[..7].to_vec();
    let grow_flow =
        |model: &mut SplitModel, session: &mut FlowGrowth, ops: &[FlowOp], rows: usize| {
            model
                .grow_flow(
                    &kv,
                    "c",
                    session,
                    FlowStep {
                        ops,
                        rows,
                        levels: 1,
                        live_most: 128,
                        depth_floor: None,
                    },
                    &greedy(),
                    None,
                    0,
                )
                .unwrap()
        };
    // The root's own followers, from a session of their own.
    let mut probe = model
        .start_flow(&kv, "c-probe", 0, &context, prompt[7], 0)
        .unwrap();
    let listed: Vec<u32> = model
        .grow_flow(
            &kv,
            "c-probe",
            &mut probe,
            FlowStep {
                ops: &[],
                rows: TREE_CHILDREN,
                levels: 1,
                live_most: 128,
                depth_floor: None,
            },
            &greedy(),
            None,
            0,
        )
        .unwrap()
        .into_iter()
        .map(|(_, t)| t)
        .collect();
    assert_eq!(listed.len(), TREE_CHILDREN);
    let unlisted = (0..VOCAB as u32).find(|t| !listed.contains(t)).unwrap();

    // The first call reads the root and proposes nothing; then a copied row
    // the drafter does not list, and a call taking as many rows as the root has
    // followers.
    let mut session = model
        .start_flow(&kv, "c", 0, &context, prompt[7], 0)
        .unwrap();
    assert!(grow_flow(&mut model, &mut session, &[], 0).is_empty());
    let grown = grow_flow(
        &mut model,
        &mut session,
        &[FlowOp::Copy {
            parent: 0,
            token: unlisted,
        }],
        TREE_CHILDREN,
    );
    assert_eq!(grown.len(), TREE_CHILDREN);
    assert!(
        grown.iter().all(|&(parent, _)| parent == 0),
        "the copied row's followers came before the root's own: {grown:?}"
    );
    let mut theirs: Vec<u32> = grown.iter().map(|&(_, t)| t).collect();
    let mut listed = listed;
    theirs.sort_unstable();
    listed.sort_unstable();
    assert_eq!(theirs, listed);
}

#[test]
fn a_tree_that_flows_proposes_what_a_fresh_read_of_each_path_ranks_likeliest() {
    use crate::inference::draft_tree::{FlowOp, FlowTree};
    let mut model = whole_model();
    let kv = KvCacheStore::new(std::time::Duration::from_secs(60));
    let prompt: Vec<u32> = vec![3, 17, 99, 250, 7, 41, 12, 5];
    let mut context = prompt[..7].to_vec();
    let mut session = model
        .start_flow(&kv, "f", 0, &context, prompt[7], 0)
        .unwrap();
    let mut mine = FlowTree::new(context.len(), prompt[7]).unwrap();
    let grow_flow = |model: &mut SplitModel,
                     session: &mut FlowGrowth,
                     ops: &[FlowOp],
                     rows: usize,
                     levels: usize| {
        model
            .grow_flow(
                &kv,
                "f",
                session,
                FlowStep {
                    ops,
                    rows,
                    levels,
                    live_most: 128,
                    depth_floor: None,
                },
                &greedy(),
                None,
                0,
            )
            .unwrap()
    };

    // The first call reads the root and proposes its followers, the greedy
    // guess first.
    let first = grow_flow(&mut model, &mut session, &[], 6, 1);
    assert_eq!(first.len(), 6);
    assert!(first.iter().all(|&(p, _)| p == 0));
    assert_eq!(first[0].1, fresh(&mut model, &prompt, 1)[0]);
    take_flow_proposals(&mut model, &mut mine, &context, &first);
    assert_eq!(kv.request_positions(model.kv_model_key(), "f"), 8);

    // Its proposals are rows of both trees; the next call reads them and
    // proposes on.
    let second = grow_flow(&mut model, &mut session, &[], 12, 1);
    assert_eq!(second.len(), 12);
    take_flow_proposals(&mut model, &mut mine, &context, &second);
    assert_eq!(kv.request_positions(model.kv_model_key(), "f"), 7 + 7);

    // The walk takes row 1, whose draw no row carried: that draw is a row of
    // its own and the walk stands on it, so every proposal follows it. Three
    // levels of TREE_CHILDREN: the first takes every follower the draw has,
    // so the second can only follow the first's rows — one call grows the
    // branch more than one row deep.
    let mut ops = vec![FlowOp::Advance { row: 1 }];
    mine.advance(1).unwrap();
    let missed = (0..VOCAB as u32).find(|&t| !mine.has_child(1, t)).unwrap();
    let bonus = mine.push(1, missed).unwrap();
    mine.advance(bonus).unwrap();
    ops.extend([
        FlowOp::Push {
            parent: 1,
            token: missed,
        },
        FlowOp::Advance { row: bonus as u16 },
    ]);
    let children = super::super::draft::TREE_CHILDREN;
    let third = grow_flow(&mut model, &mut session, &ops, children, 3);
    assert_eq!(third.len(), 3 * children);
    let level_one = bonus + 1..bonus + 1 + children;
    assert!(third[..children]
        .iter()
        .all(|&(p, _)| usize::from(p) == bonus));
    assert!(
        third[children..2 * children]
            .iter()
            .all(|&(p, _)| level_one.contains(&usize::from(p))),
        "the second level follows the first's rows"
    );
    take_flow_proposals(&mut model, &mut mine, &context, &third);
    // The last level is read by the next call.
    assert_eq!(
        kv.request_positions(model.kv_model_key(), "f"),
        mine.base() + mine.len() - children
    );

    // Rebased onto a row below the draw: the path before it is context, and
    // the next call proposes after the kept rows as a fresh read of the whole
    // sequence does.
    let next = level_one.start;
    let ops = [FlowOp::Advance { row: next as u16 }, FlowOp::Rebase];
    mine.advance(next).unwrap();
    let rebased = mine.rebase().unwrap();
    context.extend(&rebased.path);
    assert_eq!(rebased.path.len(), 3, "row 0, row 1 and the draw");
    assert_eq!(mine.base(), 10);
    let fourth = grow_flow(&mut model, &mut session, &ops, 8, 1);
    assert_eq!(fourth.len(), 8);
    take_flow_proposals(&mut model, &mut mine, &context, &fourth);
    assert_eq!(
        (session.flow().base(), session.flow().tokens()),
        (mine.base(), mine.tokens())
    );
    assert_eq!(
        kv.request_positions(model.kv_model_key(), "f"),
        mine.base() + mine.len() - fourth.len()
    );

    // A cache that lost the rows is refused, never read from.
    kv.truncate_request_to(model.kv_model_key(), "f", 4)
        .unwrap();
    let refused = model.grow_flow(
        &kv,
        "f",
        &mut session,
        FlowStep {
            ops: &[],
            rows: 4,
            levels: 1,
            live_most: 128,
            depth_floor: None,
        },
        &greedy(),
        None,
        0,
    );
    assert!(matches!(
        refused,
        Err(crate::error::SwarmError::ServiceUnavailable(_))
    ));
}

/// A call grows a level past the first only while the level it last proposed
/// is likely enough to be reached (`FlowStep::depth_floor`): asked for three
/// levels with a floor no level can reach — above 1, since a level's chance
/// of being reached is a sum of path probabilities — it proposes the first
/// level alone (the rows an ungated call proposes first), and with a floor
/// every level clears, all three, as ungated. Red without the gate: the
/// floored call proposes three levels. A floor of 0.999 failed on CI: a
/// random model's first level can carry nearly all the probability, and its
/// weights are drawn afresh each run.
#[test]
fn a_flowing_call_stops_growing_where_its_last_level_is_unlikely_to_be_reached() {
    let children = super::super::draft::TREE_CHILDREN;
    // One model for the three calls: `whole_model` draws its weights afresh.
    let mut model = whole_model();
    let mut grown = |floor: Option<f32>| {
        let kv = KvCacheStore::new(std::time::Duration::from_secs(60));
        let prompt: [u32; 8] = [3, 17, 99, 250, 7, 41, 12, 5];
        let mut session = model
            .start_flow(&kv, "g", 0, &prompt[..7], prompt[7], 0)
            .unwrap();
        model
            .grow_flow(
                &kv,
                "g",
                &mut session,
                FlowStep {
                    ops: &[],
                    rows: children,
                    levels: 3,
                    live_most: 128,
                    depth_floor: floor,
                },
                &greedy(),
                None,
                0,
            )
            .unwrap()
    };
    let every = grown(None);
    assert_eq!(every.len(), 3 * children);
    assert_eq!(
        grown(Some(2.0)),
        every[..children].to_vec(),
        "a floor the first level cannot reach stops the call after it"
    );
    assert_eq!(grown(Some(1e-30)), every);
}

/// A RECURRENT drafter guesses in rounds (`dsd_flow::SmallModelGuesses`): its
/// state goes back to before a run of guesses, whatever the check kept of them,
/// and the next run is the one a model that never guessed makes. Red without
/// `keep_to_come_back`: the second round's cut is refused.
///
/// Needs a real file, as `a_recurrent_drafter_grows_a_tree_that_flows` does.
#[test]
#[ignore = "needs a GGUF in SWARMLLM_GUESS_TEST_GGUF"]
fn a_recurrent_drafter_guesses_in_rounds() {
    let Ok(path) = std::env::var("SWARMLLM_GUESS_TEST_GGUF") else {
        eprintln!("SWARMLLM_GUESS_TEST_GGUF not set — skipped");
        return;
    };
    let mut model =
        SplitModel::load_from_gguf(std::path::Path::new(&path), 0, 999, true, true, true)
            .expect("load the file");
    assert!(model.carries_recurrent_state(), "the file is not recurrent");
    let mut said = model.encode_ids(
        "fn fibonacci(n: u64) -> u64 {\n    match n {\n        0 => 0,\n        1 => 1,\n",
    );
    let kv = KvCacheStore::new(std::time::Duration::from_secs(600));
    let mut read = 0;
    for kept in [2usize, 0, 5, 1] {
        let guesses = model
            .draft_after(
                &kv,
                "rounds",
                read,
                &said[read..],
                6,
                &greedy(),
                &[],
                None,
                0,
                None,
            )
            .unwrap();
        let fresh = KvCacheStore::new(std::time::Duration::from_secs(60));
        let alone = model
            .draft_after(&fresh, "alone", 0, &said, 6, &greedy(), &[], None, 0, None)
            .unwrap();
        assert_eq!(guesses, alone, "after {} words", said.len());
        read = said.len();
        // What the check kept, and a word of its own.
        said.extend(&guesses[..kept]);
        said.push(guesses[(kept + 3) % 6]);
    }
}

/// A RECURRENT drafter grows a tree that flows (`docs/plans/recurrent_flow.md`
/// stage 3 (b)): each read carries the walk's row, so a Qwen 3.5 drafter reads
/// rows whose parents an earlier call read from its checkpoint there. Every
/// proposal is among the likeliest followers of its parent's row as the SAME
/// tree read whole in one forward ranks them — over calls whose rows follow
/// earlier calls' rows, the walk moved onto a draw no row carried, and a
/// rebase. (Not each path read alone: the processor's attention rounds a
/// tree row's gapped keys otherwise, gotcha #1160.) Red without the walk: the
/// second call's forward is refused.
///
/// Needs a real file: `SWARMLLM_GUESS_TEST_GGUF=~/swarmllm-ref/qwen35/Qwen3.5-0.8B-Q8_0.gguf
/// cargo dev-test --lib recurrent_drafter -- --ignored --nocapture`.
#[test]
#[ignore = "needs a GGUF in SWARMLLM_GUESS_TEST_GGUF"]
fn a_recurrent_drafter_grows_a_tree_that_flows() {
    use super::super::draft::TREE_CHILDREN;
    use crate::inference::draft_tree::{FlowOp, FlowTree};
    let Ok(path) = std::env::var("SWARMLLM_GUESS_TEST_GGUF") else {
        eprintln!("SWARMLLM_GUESS_TEST_GGUF not set — skipped");
        return;
    };
    let mut model =
        SplitModel::load_from_gguf(std::path::Path::new(&path), 0, 999, true, true, true)
            .expect("load the file");
    assert!(model.carries_recurrent_state(), "the file is not recurrent");
    let ids = model.encode_ids(
        "fn fibonacci(n: u64) -> u64 {\n    match n {\n        0 => 0,\n        1 => 1,\n",
    );
    let mut context: Vec<u32> = ids[..ids.len() - 1].to_vec();
    let kv = KvCacheStore::new(std::time::Duration::from_secs(600));
    let mut session = model
        .start_flow(&kv, "f", 0, &context, ids[ids.len() - 1], 0)
        .unwrap();
    // The tree read whole in one forward after `context`, from nothing.
    let whole = |model: &mut SplitModel, context: &[u32], tree: &FlowTree| -> Vec<Vec<f32>> {
        assert_eq!(context.len(), tree.base());
        let kv = KvCacheStore::new(std::time::Duration::from_secs(60));
        let opening = model.tensor_from_ids(context).unwrap();
        model.forward(&opening, 0, &kv, "whole").unwrap();
        let input = model.tensor_from_ids(tree.tokens()).unwrap();
        model
            .with_draft_tree(tree.tree().clone(), None, |m| {
                m.forward_verify_all_positions(&input, tree.base(), &kv, "whole")
            })
            .unwrap()
            .unwrap()
            .squeeze(0)
            .unwrap()
            .to_vec2::<f32>()
            .unwrap()
    };
    let mut checked = 0;
    let mut check = |want: &[Vec<f32>], proposed: &[(u16, u32)]| {
        for &(parent, token) in proposed {
            let row = &want[usize::from(parent)];
            let mut ranked = row.clone();
            ranked.sort_by(|a, b| b.total_cmp(a));
            assert!(
                row[token as usize] >= ranked[TREE_CHILDREN - 1],
                "{token} after row {parent} is not among its likeliest followers in the tree read whole"
            );
            checked += 1;
        }
    };
    let grow = |model: &mut SplitModel,
                session: &mut FlowGrowth,
                ops: &[FlowOp],
                rows: usize,
                levels: usize| {
        model
            .grow_flow(
                &kv,
                "f",
                session,
                FlowStep {
                    ops,
                    rows,
                    levels,
                    live_most: 128,
                    depth_floor: None,
                },
                &greedy(),
                None,
                0,
            )
            .unwrap()
    };

    // The root's followers, then theirs: the second call reads rows whose
    // parent the first read.
    let first = grow(&mut model, &mut session, &[], 4, 1);
    let second = grow(&mut model, &mut session, &[], 6, 1);
    let want = whole(&mut model, &context, session.flow());
    check(&want, &first);
    check(&want, &second);

    // The walk takes row 1; its draw no row carried becomes a row and the
    // walk stands on it, read with the call's first level.
    let missed = (0..model.embedding_rows().unwrap() as u32)
        .find(|&t| !session.flow().has_child(1, t))
        .unwrap();
    let bonus = session.flow().len() as u16;
    let ops = [
        FlowOp::Advance { row: 1 },
        FlowOp::Push {
            parent: 1,
            token: missed,
        },
        FlowOp::Advance { row: bonus },
    ];
    let third = grow(&mut model, &mut session, &ops, 4, 2);
    let want = whole(&mut model, &context, session.flow());
    check(&want, &third);
    assert!(
        session.flow().len() <= 32,
        "the whole read is one tree check"
    );

    // Rebased onto the bonus row's first follower: the path before it is
    // context, and the kept rows are read again after it.
    assert_eq!(third[0].0, bonus, "the first level follows the walk's row");
    let row = bonus + 1;
    let mut mine = session.flow().clone();
    mine.advance(usize::from(row)).unwrap();
    context.extend(mine.rebase().unwrap().path);
    let fourth = grow(
        &mut model,
        &mut session,
        &[FlowOp::Advance { row }, FlowOp::Rebase],
        6,
        2,
    );
    assert_eq!(session.flow().base(), context.len());
    let want = whole(&mut model, &context, session.flow());
    check(&want, &fourth);
    eprintln!("{checked} proposals, each among its parent's likeliest in the tree read whole");
    assert_eq!(checked, 4 + 6 + 8 + 12);
}

/// A first segment of one layer, with the token table, and a last of one
/// layer, with the output head, of a three-layer model whose middle layer
/// runs on another computer — a chain this node starts and ends.
fn chain_ends() -> (SplitModel, SplitModel) {
    let hidden = 128;
    let mut first = make_test_split_model(1, hidden);
    let table = Tensor::randn(0f32, 1.0, (VOCAB, hidden), &Device::Cpu).unwrap();
    first.tok_embeddings = Some(TokenEmbedding::Dense(candle_nn::Embedding::new(
        table, hidden,
    )));
    first.total_layers = 3;
    first.layer_end = 1;
    first.kv_model_key = "0-1-3".into();
    let mut last = make_test_split_model(1, hidden);
    last.norm = Some(make_rms_norm_dim(hidden, &Device::Cpu).into());
    let w = (Tensor::randn(0f32, 1.0, (VOCAB, hidden), &Device::Cpu).unwrap() * 0.5).unwrap();
    last.output = Some(
        QMatMul::from_qtensor(
            candle_core::quantized::QTensor::quantize(&w, candle_core::quantized::GgmlDType::F32)
                .unwrap(),
        )
        .unwrap(),
    );
    last.total_layers = 3;
    last.layer_start = 2;
    last.layer_end = 3;
    last.kv_model_key = "2-3-3".into();
    (first, last)
}

/// A guess at the head of such a chain reads exactly what its two ends read
/// a token at a time with the stand-in between them — each guess the greedy
/// pick or, in a sampled reply, the word drawn there with the reply's shared
/// noise at the place the check's row draws (#686) — read back in for the next
/// — and leaves both ends' caches where the reply is
/// (`guesses_through_far_run`).
#[test]
fn a_guess_through_a_far_run_is_the_two_ends_read_step_by_step() {
    let (mut first, mut last) = chain_ends();
    let bridge = SkipBridge::Shift {
        run_end: 2,
        shift: (Tensor::randn(0f32, 1.0, (128,), &Device::Cpu).unwrap() * 0.3).unwrap(),
    };
    let step = |first: &mut SplitModel,
                last: &mut SplitModel,
                kv: &KvCacheStore,
                ids: &[u32],
                at: usize|
     -> Vec<f32> {
        let input = first.tensor_from_ids(ids).unwrap();
        let h = first.forward(&input, at, kv, "r").unwrap();
        let h = bridge.apply(&h).unwrap();
        last.forward(&h, at, kv, "r")
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap()
    };
    let noise = crate::inference::coupled_noise::CoupledNoise::new(11);
    let sampling = crate::types::SamplingParams {
        temperature: 4.0,
        top_p: 1.0,
        top_k: 0,
        ..Default::default()
    };
    // The word after a row at `at`: its greedy pick, or its draw there.
    let pick = |mut row: Vec<f32>, at: usize, drawn: bool| {
        if !drawn {
            return crate::inference::sampling::argmax(&row);
        }
        let mut ctx = crate::inference::sampling::SamplingContext::new(0);
        crate::inference::sampling::sample_token_coupled(
            &mut row,
            &sampling,
            &[],
            &mut ctx,
            &noise,
            at as u64 + 1,
        )
    };
    let prompt = [3u32, 17, 42, 9, 101];
    let mut both = Vec::new();
    for drawn in [false, true] {
        let kv = KvCacheStore::new(std::time::Duration::from_secs(60));
        let row = step(&mut first, &mut last, &kv, &prompt, 0);
        let next = pick(row, prompt.len() - 1, false);
        let coupled = drawn.then_some(CoupledGuessing {
            noise: &noise,
            sampling: &sampling,
            place: prompt.len() as u64 + 1,
            history: &[],
        });
        let got = guesses_through_far_run(
            &mut first,
            &mut last,
            &bridge,
            &kv,
            "r",
            prompt.len(),
            next,
            4,
            coupled,
        )
        .unwrap();
        for key in ["0-1-3", "2-3-3"] {
            assert_eq!(
                kv.request_positions(key, "r"),
                prompt.len(),
                "{key} cut back"
            );
        }
        let fresh = KvCacheStore::new(std::time::Duration::from_secs(60));
        step(&mut first, &mut last, &fresh, &prompt, 0);
        let mut want = Vec::new();
        let mut token = next;
        for at in prompt.len()..prompt.len() + 4 {
            let row = step(&mut first, &mut last, &fresh, &[token], at);
            token = pick(row, at, drawn);
            want.push(token);
        }
        assert_eq!(got, want, "drawn {drawn}");
        both.push(got);
    }
    assert_ne!(both[0], both[1], "control: the draws are not the picks");
}

/// A flowing forward this segment's memory refuses ends the TREE, never the
/// reply: the coordinator finishes it in tree rounds from the tree's start
/// (`dsd_flow::rounds_may_finish`, `rounds_take_over`), so the refusal keeps
/// the conversation where the flow found it, and the cut back to the tree's
/// start reads on exactly as a conversation that never flowed. Red when the
/// refusal clears the request as a request-ending refusal does: the cut finds
/// no conversation (2026-11-22, a 9B reply TH↔AU failed outright that way).
///
/// Needs a real file: `SWARMLLM_GUESS_TEST_GGUF=~/swarmllm-ref/qwen35/Qwen3.5-0.8B-Q8_0.gguf
/// cargo dev-test --lib refused_for_memory -- --ignored --nocapture`.
#[test]
#[ignore = "needs a GGUF in SWARMLLM_GUESS_TEST_GGUF"]
fn a_flowing_forward_refused_for_memory_keeps_the_conversation() {
    use crate::inference::draft_tree::DraftTree;
    let Ok(path) = std::env::var("SWARMLLM_GUESS_TEST_GGUF") else {
        eprintln!("SWARMLLM_GUESS_TEST_GGUF not set — skipped");
        return;
    };
    let mut model =
        SplitModel::load_from_gguf(std::path::Path::new(&path), 0, 999, true, true, true)
            .expect("load the file");
    assert!(model.carries_recurrent_state(), "the file is not recurrent");
    let ids = model.encode_ids(
        "fn fibonacci(n: u64) -> u64 {\n    match n {\n        0 => 0,\n        1 => 1,\n",
    );
    let (context, rows) = ids.split_at(ids.len() - 6);
    let p = context.len();
    let parents: Vec<Option<u16>> = vec![None, Some(0), Some(1), Some(0), Some(2), Some(4)];
    let read = |model: &mut SplitModel, kv: &KvCacheStore, tokens: &[u32], at: usize| {
        let input = model.tensor_from_ids(tokens).unwrap();
        model.forward_verify_all_positions(&input, at, kv, "f")
    };
    let flowing =
        |model: &mut SplitModel, kv: &KvCacheStore, sent: std::ops::Range<usize>, walk: u32| {
            let shape = DraftTree::new(p, parents[..sent.end].to_vec()).unwrap();
            let input = model.tensor_from_ids(&rows[sent.clone()]).unwrap();
            model
                .with_draft_tree(shape, Some(walk), |m| {
                    m.forward_verify_all_positions(&input, p + sent.start, kv, "f")
                })
                .map_err(|e| e.to_string())?
                .map_err(|e| e.to_string())
        };
    let kv = KvCacheStore::new(std::time::Duration::from_secs(600));
    read(&mut model, &kv, context, 0).unwrap();
    flowing(&mut model, &kv, 0..2, 0).expect("a flowing forward with room");
    flowing(&mut model, &kv, 2..4, 0).expect("a second flowing forward with room");
    // No room for anything more: the next flowing forward's walk moves two
    // rows (0 → 1 → 2), and the state it makes past the one it gives back is
    // claimed. A walk that moves nothing into a store with room claims nothing
    // and is never refused (`FlowRows::bytes_the_walk_adds`).
    model.kv_budget_bytes = Some(0);
    let refused = flowing(&mut model, &kv, 4..6, 2).expect_err("a flowing forward past the budget");
    assert!(refused.contains("Not enough free memory"), "{refused}");
    model.kv_budget_bytes = None;
    // The take-over: every cache cut to the tree's start, the reply's tokens
    // past it read again as a chain.
    kv.truncate_request_to(model.kv_model_key(), "f", p)
        .expect("the refusal kept the conversation");
    let path = [rows[0], rows[1], rows[2]];
    let got = read(&mut model, &kv, &path, p).expect("the take-over reads on");
    let fresh = KvCacheStore::new(std::time::Duration::from_secs(60));
    read(&mut model, &fresh, context, 0).unwrap();
    let want = read(&mut model, &fresh, &path, p).unwrap();
    assert_eq!(
        got.to_vec3::<f32>().unwrap(),
        want.to_vec3::<f32>().unwrap(),
        "the conversation read on from the tree's start is not the one that never flowed"
    );
}

/// A flowing level of a recurrent drafter captured as a CUDA graph reads what
/// the same level read op by op does — and WAS captured, the decode graph's own
/// count says so. Seven levels of 8 rows from a real Qwen 3.5 file on the card,
/// each row a child of a row of the level before: the first level is a shape's
/// first forward and the walk stands on one of its own rows (both run the
/// ordinary way), the fifth finds its store full and is given room before its
/// capture (`FlowRows::make_room` in `stage_level`), and
/// at the fourth the walk moves down a row the levels before kept, so its
/// replay runs before the capture (`SsmState::stage_flowing_level`). Every
/// other level reads rows of earlier ones on its lines through tables staged
/// ahead of the capture; a table missed there refuses the capture
/// (`qwen35::rows_on`), which `refused` counts. The seventh reads none, and
/// its graph is still the one the others updated in place (`made`).
///
/// Needs a real file and a card, the capture not switched off
/// (`SWARMLLM_FLOW_GRAPH=0`, `qwen35::flowing_levels_captured`):
/// `SWARMLLM_GUESS_TEST_GGUF=~/swarmllm-ref/qwen35/Qwen3.5-0.8B-Q8_0.gguf
/// cargo test --features cuda --lib captured_flowing_level -- --ignored --nocapture --test-threads=1`.
#[cfg(feature = "candle-cuda")]
#[test]
#[ignore = "needs a GGUF in SWARMLLM_GUESS_TEST_GGUF and a card"]
fn a_captured_flowing_level_reads_as_the_ordinary_one() {
    captured_flowing_levels_read_as_the_ordinary_ones(crate::inference::cuda_graph::MAX_POSITIONS);
}

/// The same at 16 rows a forward — a flowing forward that carries a whole
/// drafter call of two 8-row levels, captured since `MAX_TREE_POSITIONS`
/// (`SplitModel::wide_tree_may_be_captured`). Past 8 rows the file's quantized
/// products are MMQ's and its gates go through the matmuls; the capture must
/// read what they read op by op, and never be refused. Same file, card and
/// switches, and `SWARMLLM_TREE_GRAPH_WIDE` not `0`.
#[cfg(feature = "candle-cuda")]
#[test]
#[ignore = "needs a GGUF in SWARMLLM_GUESS_TEST_GGUF and a card"]
fn a_captured_wide_flowing_level_reads_as_the_ordinary_one() {
    assert_ne!(
        std::env::var("SWARMLLM_TREE_GRAPH_WIDE").as_deref(),
        Ok("0"),
        "a forward past 8 rows is never captured under SWARMLLM_TREE_GRAPH_WIDE=0: run without it"
    );
    captured_flowing_levels_read_as_the_ordinary_ones(
        crate::inference::cuda_graph::MAX_TREE_POSITIONS,
    );
}

/// [`a_captured_flowing_level_reads_as_the_ordinary_one`] with `width` rows a
/// level: the walk's line is row `width + 1`'s (level 1's child of row 1), its
/// fifth level's row `5 * width + 1`.
#[cfg(feature = "candle-cuda")]
fn captured_flowing_levels_read_as_the_ordinary_ones(width: usize) {
    use crate::inference::cuda_graph::DecodeGraphSlot;
    use crate::inference::draft_tree::DraftTree;
    let Ok(path) = std::env::var("SWARMLLM_GUESS_TEST_GGUF") else {
        eprintln!("SKIPPED captured flowing level: SWARMLLM_GUESS_TEST_GGUF not set");
        return;
    };
    assert_ne!(
        std::env::var("SWARMLLM_FLOW_GRAPH").as_deref(),
        Ok("0"),
        "a flowing level is never captured under SWARMLLM_FLOW_GRAPH=0: run without it"
    );
    // A refused capture says why only at `info!` (`DecodeGraph::step`).
    if let Ok(filter) = std::env::var("SWARMLLM_GUESS_TEST_LOG") {
        let _ = tracing_subscriber::fmt()
            .with_env_filter(tracing_subscriber::EnvFilter::new(filter))
            .with_writer(std::io::stderr)
            .try_init();
    }
    let mut model =
        SplitModel::load_from_gguf(std::path::Path::new(&path), 0, 999, true, true, false)
            .expect("load the file");
    if !model.device.is_cuda() {
        eprintln!("SKIPPED captured flowing level: the model is not on a card");
        return;
    }
    assert!(model.carries_recurrent_state(), "the file is not recurrent");
    let context = model.encode_ids("The tide came in over the flats while the gulls");
    let p = context.len();
    // Level 0: row 0 then its seven children; each later level's row i a
    // child of the level before's row i. The walk stands on row 0, then from
    // the fourth level on row 9 (level 1's child of row 1). The last level's
    // rows are all children of row 41 (row 9's line, level 5) with the walk
    // there: they read no earlier row, and their graph must still be the
    // others' (five gathers a layer fewer refused every update, 2026-11-23).
    const LEVELS: usize = 7;
    let mut parents: Vec<Option<u16>> = Vec::new();
    for i in 0..width {
        parents.push((i > 0).then_some(0));
    }
    for level in 1..LEVELS - 1 {
        for i in 0..width {
            parents.push(Some(((level - 1) * width + i) as u16));
        }
    }
    parents.extend(std::iter::repeat_n(Some((5 * width + 1) as u16), width));
    let walk_at = |level: usize| match level {
        0..3 => 0,
        6 => (5 * width + 1) as u32,
        _ => (width + 1) as u32,
    };
    let run = |model: &mut SplitModel, rid: &str| -> Vec<Vec<f32>> {
        let kv = KvCacheStore::new(std::time::Duration::from_secs(600));
        let prompt = model.tensor_from_ids(&context).unwrap();
        model
            .forward_verify_all_positions(&prompt, 0, &kv, rid)
            .unwrap();
        let mut rows = Vec::new();
        for level in 0..LEVELS {
            let sent = level * width..(level + 1) * width;
            let tokens: Vec<u32> = sent.clone().map(|i| (i * 37 % 900 + 11) as u32).collect();
            let shape = DraftTree::new(p, parents[..sent.end].to_vec()).unwrap();
            let input = model.tensor_from_ids(&tokens).unwrap();
            let out = model
                .with_draft_tree(shape, Some(walk_at(level)), |m| {
                    m.forward_verify_all_positions(&input, p + sent.start, &kv, rid)
                })
                .unwrap()
                .unwrap();
            let out = out.to_device(&Device::Cpu).unwrap();
            rows.extend(out.squeeze(0).unwrap().to_vec2::<f32>().unwrap());
        }
        // Captured levels write ONE scratch pair, every layer's
        // (`FlowRows::stage_level`): one a layer was 114 MB over the 27B's
        // far card's 35 recurrent layers (2026-11-27).
        if rid == "captured" {
            let key = KvCacheStore::cache_key(model.kv_model_key(), rid);
            let entry = kv.get_entry(&key).expect("the captured run's caches");
            let pairs: std::collections::HashSet<_> = entry
                .ssm_states
                .iter()
                .flatten()
                .filter_map(|state| state.flow_scratch())
                .map(|scratch| scratch.recurrent_state.id())
                .collect();
            assert_eq!(
                pairs.len(),
                1,
                "a flow's layers wrote {} scratch pairs",
                pairs.len()
            );
        }
        rows
    };
    model.decode_graph = DecodeGraphSlot::Off;
    let ordinary = run(&mut model, "op-by-op");
    model.decode_graph = DecodeGraphSlot::Unchecked;
    let _ = model.widths_to_record();
    model.set_recording_widths(true);
    let captured = run(&mut model, "captured");
    model.set_recording_widths(false);
    let DecodeGraphSlot::On(graph) = &model.decode_graph else {
        panic!("the card model's decode steps were not to be captured");
    };
    let (launched, refused) = graph.launches();
    let (made, updated) = graph.made_and_updated();
    eprintln!(
        "captured flowing levels: {launched} launched, {refused} refused, \
         {made} graphs made, {updated} updated in place"
    );
    assert_eq!(refused, 0, "a captured flowing level was refused");
    assert_eq!(made, 1, "a captured flowing level's graph was made again");
    assert!(
        launched >= 3,
        "the flow's later levels were not captured ({launched} launched)"
    );
    assert_eq!(ordinary.len(), captured.len());
    let mut worst_of_all = 0f32;
    for (i, (a, b)) in ordinary.iter().zip(&captured).enumerate() {
        let worst = a
            .iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max);
        assert!(worst < 1e-3, "row {i}: captured differs by {worst}");
        worst_of_all = worst_of_all.max(worst);
    }
    eprintln!("captured flowing levels: worst logit difference {worst_of_all}");
}

/// A DENSE file's checks of 4, 8, 12 and 16 rows, and its trees of 16,
/// captured (#523, `SplitModel::wide_check_may_be_captured`) read what the
/// same forwards read op by op — and WERE captured, with none refused. Past 8
/// rows the file's quantized products are MMQ's, at 2-8 the tensor-core row
/// kernel's (a Q8_0 file of any width a copy fits since #525: a
/// Qwen2.5-0.5B's 896 copies 8 bytes at a time), and a chain's attention the
/// tiled tree kernel's (`layers::chain_visibility_on`), so both runs read the
/// same kernels. Each chain is a rejected check, cut back to its first
/// position as a reply cuts one; each tree a level of siblings and children
/// read at the conversation's end, then cut back off. Red under
/// `SWARMLLM_CHECK_GRAPH_WIDE=0` (nothing past 8 rows launched). A recurrent
/// file (Qwen 3.5's layers) reads the same, each check cut back into its layers'
/// states; its trees red under `SWARMLLM_CHECK_TREE_GRAPH=0`.
///
/// Needs a file whose feed-forwards are dense and a card:
/// `SWARMLLM_CHECK_TEST_GGUF=…/qwen2.5-0.5b-instruct-q8_0.gguf cargo test --release --features cuda --lib
/// captured_wide_check -- --ignored --nocapture --test-threads=1`.
#[cfg(feature = "candle-cuda")]
#[test]
#[ignore = "needs a dense GGUF in SWARMLLM_CHECK_TEST_GGUF and a card"]
fn a_captured_wide_check_of_a_dense_file_reads_as_the_ordinary_one() {
    use crate::inference::cuda_graph::{DecodeGraphSlot, MAX_TREE_POSITIONS};
    use crate::inference::draft_tree::DraftTree;
    let Ok(path) = std::env::var("SWARMLLM_CHECK_TEST_GGUF") else {
        eprintln!("SKIPPED captured wide check: SWARMLLM_CHECK_TEST_GGUF not set");
        return;
    };
    let mut model =
        SplitModel::load_from_gguf(std::path::Path::new(&path), 0, 999, true, true, false)
            .expect("load the file");
    if !model.device.is_cuda() {
        eprintln!("SKIPPED captured wide check: the model is not on a card");
        return;
    }
    assert_eq!(
        model.widest_captured_check(),
        MAX_TREE_POSITIONS,
        "the file's wide checks are not captured (SWARMLLM_CHECK_GRAPH_WIDE=0?)"
    );
    let context = model.encode_ids("fn parse_date(text: &str) -> Option<Date> { let parts");
    let token = |i: usize| (i * 37 % 900 + 11) as u32;
    let run = |model: &mut SplitModel, rid: &str| -> Vec<Vec<f32>> {
        let kv = KvCacheStore::new(std::time::Duration::from_secs(600));
        let prompt = model.tensor_from_ids(&context).unwrap();
        model.forward(&prompt, 0, &kv, rid).unwrap();
        let mut at = context.len();
        let mut rows = Vec::new();
        let mut keep = |out: Tensor| {
            let out = out.to_device(&Device::Cpu).unwrap();
            rows.extend(out.squeeze(0).unwrap().to_vec2::<f32>().unwrap());
        };
        // A step, then rejected checks: each width three times, so the
        // second and third update the graph the first was recorded into.
        let step = model.tensor_from_ids(&[token(1)]).unwrap();
        model.forward(&step, at, &kv, rid).unwrap();
        at += 1;
        for width in [4, 8, 12, MAX_TREE_POSITIONS].repeat(3) {
            let ids: Vec<u32> = (0..width).map(|i| token(at + i)).collect();
            let input = model.tensor_from_ids(&ids).unwrap();
            keep(
                model
                    .forward_verify_all_positions(&input, at, &kv, rid)
                    .unwrap(),
            );
            kv.truncate_request_to(model.kv_model_key(), rid, at + 1)
                .unwrap();
            at += 1;
        }
        // Trees of 16: siblings of the context's end, then each row a child
        // of the row before's sibling — read and cut back, three times.
        for round in 0..3 {
            let parents: Vec<Option<u16>> = (0..MAX_TREE_POSITIONS)
                .map(|i| (i >= 4).then(|| (i - 4) as u16))
                .collect();
            let tree = DraftTree::new(at, parents).unwrap();
            let ids: Vec<u32> = (0..MAX_TREE_POSITIONS)
                .map(|i| token(round * 97 + i))
                .collect();
            let input = model.tensor_from_ids(&ids).unwrap();
            keep(
                model
                    .with_draft_tree(tree, None, |m| {
                        m.forward_verify_all_positions(&input, at, &kv, rid)
                    })
                    .unwrap()
                    .unwrap(),
            );
            // Two words down a branch kept, and the next tree read after them: what it reads
            // is what the path left.
            kv.keep_the_path(model.kv_model_key(), rid, at, &[1, 5])
                .unwrap();
            at += 2;
        }
        rows
    };
    model.decode_graph = DecodeGraphSlot::Off;
    let ordinary = run(&mut model, "op-by-op");
    model.decode_graph = DecodeGraphSlot::Unchecked;
    let _ = model.widths_to_record();
    model.set_recording_widths(true);
    let captured = run(&mut model, "captured");
    model.set_recording_widths(false);
    let DecodeGraphSlot::On(graph) = &model.decode_graph else {
        panic!("the card model's decode steps were not to be captured");
    };
    let (launched, refused) = graph.launches();
    let (made, updated) = graph.made_and_updated();
    eprintln!(
        "captured wide checks: {launched} launched, {refused} refused, \
         {made} graphs made, {updated} updated in place"
    );
    assert_eq!(refused, 0, "a captured wide check was refused");
    // 4, 8, 12 and 16 rows twice each after their first, and two trees of 16.
    assert!(
        launched >= 10,
        "the later wide checks were not captured ({launched} launched)"
    );
    assert_eq!(ordinary.len(), captured.len());
    let mut worst_of_all = 0f32;
    for (i, (a, b)) in ordinary.iter().zip(&captured).enumerate() {
        let worst = a
            .iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max);
        assert!(worst < 1e-3, "row {i}: captured differs by {worst}");
        worst_of_all = worst_of_all.max(worst);
    }
    eprintln!("captured wide checks: worst logit difference {worst_of_all}");
}

/// #524: a check of 16 rows reads a short context on the tiled kernel alone
/// and a long one on flash too (`decode_attn::past_runs`, past
/// `PAST_FLASH_FROM`) — two graph topologies of one width. A group keeps a
/// graph of each (`cuda_graph::topologies_a_group`), so checks that alternate
/// between a short conversation and a long one are updated in place once both
/// are made, where one graph a group was rebuilt at every switch. Red under
/// `SWARMLLM_GRAPH_TOPOLOGIES=1`; vacuous unless the long checks read flash,
/// which it asserts.
///
/// Needs a dense file and a card:
/// `SWARMLLM_CHECK_TEST_GGUF=…/qwen2.5-0.5b-instruct-q8_0.gguf cargo test --release --features cuda --lib
/// crosses_the_flash_depth_line -- --ignored --nocapture --test-threads=1`.
#[cfg(feature = "candle-cuda")]
#[test]
#[ignore = "needs a dense GGUF in SWARMLLM_CHECK_TEST_GGUF and a card"]
fn a_check_that_crosses_the_flash_depth_line_updates_both_of_its_graphs() {
    use crate::inference::cuda_graph::{DecodeGraphSlot, MAX_TREE_POSITIONS};
    let Ok(path) = std::env::var("SWARMLLM_CHECK_TEST_GGUF") else {
        eprintln!("SKIPPED flash depth line: SWARMLLM_CHECK_TEST_GGUF not set");
        return;
    };
    let mut model =
        SplitModel::load_from_gguf(std::path::Path::new(&path), 0, 999, true, true, false)
            .expect("load the file");
    if !model.device.is_cuda() {
        eprintln!("SKIPPED flash depth line: the model is not on a card");
        return;
    }
    assert_eq!(
        model.widest_captured_check(),
        MAX_TREE_POSITIONS,
        "the dense file's wide checks are not captured (SWARMLLM_CHECK_GRAPH_WIDE=0?)"
    );
    let token = |i: usize| (i * 37 % 900 + 11) as u32;
    let kv = KvCacheStore::new(std::time::Duration::from_secs(600));
    model.decode_graph = DecodeGraphSlot::Unchecked;
    let _ = model.widths_to_record();
    model.set_recording_widths(true);
    // A short conversation and one ~1,100 positions deep: 16 rows of a
    // 0.5B's 64-wide heads cross the line at ~684.
    let mut at = Vec::new();
    for (rid, len) in [("short", 20usize), ("long", 1_100)] {
        let ids: Vec<u32> = (0..len).map(|i| token(i + 3)).collect();
        let prompt = model.tensor_from_ids(&ids).unwrap();
        model.forward(&prompt, 0, &kv, rid).unwrap();
        let step = model.tensor_from_ids(&[token(len)]).unwrap();
        model.forward(&step, len, &kv, rid).unwrap();
        at.push((rid, len + 1));
    }
    // A rejected check of 16, cut back to its first position as a reply cuts
    // one, in each conversation by turns.
    let check = |model: &mut SplitModel, rid: &str, pos: &mut usize| {
        let ids: Vec<u32> = (0..MAX_TREE_POSITIONS).map(|i| token(*pos + i)).collect();
        let input = model.tensor_from_ids(&ids).unwrap();
        model
            .forward_verify_all_positions(&input, *pos, &kv, rid)
            .unwrap();
        kv.truncate_request_to(model.kv_model_key(), rid, *pos + 1)
            .unwrap();
        *pos += 1;
    };
    let made_after = |model: &SplitModel| match &model.decode_graph {
        DecodeGraphSlot::On(graph) => graph.made_and_updated(),
        _ => panic!("the card model's checks were not to be captured"),
    };
    // Two turns each make both graphs (a conversation's first check may
    // grow its cache and run uncaptured; a topology's first capture may be
    // refused once); the six after them must only update.
    let flash_before = crate::inference::decode_attn::past_on_flash_calls();
    for _ in 0..2 {
        for (rid, pos) in &mut at {
            check(&mut model, rid, pos);
        }
    }
    let (made_warm, updated_warm) = made_after(&model);
    for _ in 0..6 {
        for (rid, pos) in &mut at {
            check(&mut model, rid, pos);
        }
    }
    model.set_recording_widths(false);
    let (made, updated) = made_after(&model);
    let on_flash = crate::inference::decode_attn::past_on_flash_calls() - flash_before;
    eprintln!(
        "flash depth line: {made_warm} made / {updated_warm} updated after two turns, \
         {made} / {updated} after eight; {on_flash} attention calls read the context on flash"
    );
    assert!(
        on_flash > 0,
        "no check read its context on flash — the long conversation never crossed the line"
    );
    assert!(
        updated >= updated_warm + 10,
        "the alternating checks were not updated in place ({updated_warm} → {updated})"
    );
    assert_eq!(
        made,
        made_warm,
        "an alternating check rebuilt its graph: {} made after both topologies were",
        made - made_warm
    );
}

/// What a flowing level of a recurrent drafter costs on the card captured
/// against op by op, over a flow long enough to fill its store several times:
/// eight lines of 8-row levels, the walk one row down a line each level, as a
/// drafter's flow keeps one row a level. Prints each run's milliseconds a level
/// (median and the slowest) and the decode graph's counts; asserts nothing
/// about speed, only that no level was refused inside its capture — run it
/// at `SWARMLLM_PACE_ROWS=4` too, where a refusal surfaces. Same file, card
/// and switch as the test above.
///
/// Each level's rows are read as the drafter reads them: ranked on the card,
/// their eight likeliest copied back (`tree_rank::ranked_on_the_card`, what
/// `draft::likeliest_rows_where_they_are` takes). Until 2026-11-24 the probe
/// copied every row back whole — 8 rows of a 248K vocabulary, 7.9 MB, ~2.5 ms
/// of every 0.8B level the drafter never spends (nsys: one
/// `cuMemcpyDtoHAsync` a level); `SWARMLLM_PACE_READ=whole` still does, to
/// compare with figures taken so.
#[cfg(feature = "candle-cuda")]
#[test]
#[ignore = "a timing probe: needs a GGUF in SWARMLLM_GUESS_TEST_GGUF and a card"]
fn flowing_levels_pace_captured_and_op_by_op() {
    use crate::inference::cuda_graph::{DecodeGraphSlot, MAX_POSITIONS as LEVEL};
    use crate::inference::draft_tree::DraftTree;
    let Ok(path) = std::env::var("SWARMLLM_GUESS_TEST_GGUF") else {
        eprintln!("SKIPPED flowing levels pace: SWARMLLM_GUESS_TEST_GGUF not set");
        return;
    };
    assert_ne!(
        std::env::var("SWARMLLM_FLOW_GRAPH").as_deref(),
        Ok("0"),
        "a flowing level is never captured under SWARMLLM_FLOW_GRAPH=0: run without it"
    );
    if let Ok(filter) = std::env::var("SWARMLLM_GUESS_TEST_LOG") {
        let _ = tracing_subscriber::fmt()
            .with_env_filter(tracing_subscriber::EnvFilter::new(filter))
            .with_writer(std::io::stderr)
            .try_init();
    }
    let mut model =
        SplitModel::load_from_gguf(std::path::Path::new(&path), 0, 999, true, true, false)
            .expect("load the file");
    if !model.device.is_cuda() {
        eprintln!("SKIPPED flowing levels pace: the model is not on a card");
        return;
    }
    let context = model.encode_ids("The tide came in over the flats while the gulls");
    let p = context.len();
    let levels: usize = std::env::var("SWARMLLM_PACE_LEVELS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(40);
    // Rows a level (`SWARMLLM_PACE_ROWS`, 2-16): the link's drafter runs levels
    // of 1-8 rows, and a refusal inside the capture surfaced only below the
    // quantized matmul's 7-row line (2026-11-23); a target's flowing forward
    // carries a whole call, 16 rows (`cuda_graph::MAX_TREE_POSITIONS`).
    let width: usize = std::env::var("SWARMLLM_PACE_ROWS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(LEVEL)
        .clamp(2, crate::inference::cuda_graph::MAX_TREE_POSITIONS);
    let mut parents: Vec<Option<u16>> = (0..width).map(|i| (i > 0).then_some(0)).collect();
    for level in 1..levels {
        for i in 0..width {
            parents.push(Some(((level - 1) * width + i) as u16));
        }
    }
    // The walk: row 0, then one row down line 1 each level, two levels behind.
    let walk_at = |level: usize| match level {
        0..3 => 0,
        _ => ((level - 2) * width + 1) as u32,
    };
    let read_whole = std::env::var("SWARMLLM_PACE_READ").as_deref() == Ok("whole");
    let run = |model: &mut SplitModel, rid: &str| -> Vec<f64> {
        let kv = KvCacheStore::new(std::time::Duration::from_secs(600));
        let prompt = model.tensor_from_ids(&context).unwrap();
        model
            .forward_verify_all_positions(&prompt, 0, &kv, rid)
            .unwrap();
        let mut ms = Vec::new();
        for level in 0..levels {
            let sent = level * width..(level + 1) * width;
            let tokens: Vec<u32> = sent.clone().map(|i| (i * 37 % 900 + 11) as u32).collect();
            let shape = DraftTree::new(p, parents[..sent.end].to_vec()).unwrap();
            let input = model.tensor_from_ids(&tokens).unwrap();
            let began = std::time::Instant::now();
            let out = model
                .with_draft_tree(shape, Some(walk_at(level)), |m| {
                    m.forward_verify_all_positions(&input, p + sent.start, &kv, rid)
                })
                .unwrap()
                .unwrap();
            if read_whole {
                let _ = out.to_device(&Device::Cpu).unwrap();
            } else {
                let vocab = out.dim(candle_core::D::Minus1).unwrap();
                let rows = out.reshape((out.elem_count() / vocab, vocab)).unwrap();
                let ranked = crate::inference::tree_rank::ranked_on_the_card(
                    &rows,
                    1.0,
                    super::super::draft::TREE_CHILDREN,
                )
                .unwrap();
                assert!(
                    matches!(ranked, crate::inference::tree_rank::CardRanking::Ranked(_)),
                    "the card ranked the level"
                );
            }
            ms.push(began.elapsed().as_secs_f64() * 1e3);
        }
        ms
    };
    let say = |name: &str, ms: &[f64]| {
        let mut sorted = ms[4..].to_vec();
        sorted.sort_by(f64::total_cmp);
        let list: Vec<String> = ms.iter().map(|m| format!("{m:.1}")).collect();
        eprintln!(
            "flowing levels pace {name}: median {:.2} ms, slowest {:.2} ms a level (after 4); each: {}",
            sorted[sorted.len() / 2],
            sorted[sorted.len() - 1],
            list.join(" ")
        );
    };
    // `SWARMLLM_PACE_RELAUNCH=<n>`: each captured level is launched n times
    // more, unchanged, where it was recorded — the floor a replayed level
    // could reach, and whether its output keeps the recorded bits
    // (`docs/plans/level_replay.md` Stage 0 (b)(c)). Its levels' own times
    // then include the relaunches: read the relaunch line, not "captured".
    let relaunches: usize = std::env::var("SWARMLLM_PACE_RELAUNCH")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    for round in 0..2 {
        model.decode_graph = DecodeGraphSlot::Off;
        let ordinary = run(&mut model, &format!("op-by-op-{round}"));
        say("op by op", &ordinary);
        model.decode_graph = DecodeGraphSlot::Unchecked;
        let _ = model.widths_to_record();
        model.set_recording_widths(true);
        use crate::inference::cuda_graph::relaunch_probe;
        relaunch_probe::TIMES.store(relaunches, std::sync::atomic::Ordering::Relaxed);
        relaunch_probe::SEEN.lock().unwrap().clear();
        let captured = run(&mut model, &format!("captured-{round}"));
        relaunch_probe::TIMES.store(0, std::sync::atomic::Ordering::Relaxed);
        model.set_recording_widths(false);
        say("captured", &captured);
        let seen = relaunch_probe::SEEN.lock().unwrap().clone();
        if relaunches > 0 && seen.len() > 4 {
            let mut ms: Vec<f64> = seen[4..].iter().map(|r| r.ms).collect();
            let mut host: Vec<f64> = seen[4..].iter().map(|r| r.host_ms).collect();
            ms.sort_by(f64::total_cmp);
            host.sort_by(f64::total_cmp);
            let identical = seen.iter().filter(|r| r.identical).count();
            let worst = seen.iter().map(|r| r.worst).fold(0f32, f32::max);
            eprintln!(
                "flowing levels pace relaunched ×{relaunches}: median {:.2} ms (host {:.2}), \
                 slowest {:.2} ms a level (after 4); {identical} of {} levels' outputs \
                 bit-identical, worst difference {worst}",
                ms[ms.len() / 2],
                host[host.len() / 2],
                ms[ms.len() - 1],
                seen.len()
            );
        }
        // The levels that skipped the device reading (`KvCacheStore::leased_flow_budget`;
        // `SWARMLLM_FLOW_ROOM=per-level` reads it at every level, so stays 0).
        eprintln!(
            "flowing levels pace: {} levels weighed against a leased budget so far this process",
            super::super::kv_cache::flow_levels_leased()
        );
        // Stores grown, a layer each (`FlowRows::make_room`): a store that
        // writes its freed slots again grows only past them
        // (`SWARMLLM_FLOW_SLOTS=compacted` grows it whenever it is full).
        eprintln!(
            "flowing levels pace: {} flow stores grown (a layer each) so far this process",
            crate::inference::layers::flow_store_growths()
        );
        if let DecodeGraphSlot::On(graph) = &model.decode_graph {
            let (launched, refused) = graph.launches();
            let (made, updated) = graph.made_and_updated();
            eprintln!(
                "flowing levels pace: {launched} launched, {refused} refused, {made} made, {updated} updated in place"
            );
            // A level whose staging replaced a buffer (the walk moved) once
            // freed it inside the capture; below 7 rows the refusal surfaced
            // (`SsmState::flow_from`, 2026-11-23).
            assert_eq!(
                refused, 0,
                "a flowing level of {width} rows was refused inside its capture"
            );
        }
    }
}

/// A model that guesses for one of another vocabulary (#752, `guessing_in`)
/// guesses the same TEXT as it does in its own words — a chain, a tree, a tree
/// that flows — named by the other's numbers. Here the other lists the same
/// words in another order.
#[test]
fn a_model_guessing_in_anothers_words_guesses_the_same_text() {
    use crate::inference::draft_tree::FlowOp;
    let word = |own: usize| format!("w{own:03}");
    let listed = |words: Vec<String>| GgufTokenizerMeta {
        token_types: vec![1; words.len()],
        vocab: words,
        tokenizer_model: "gpt2".into(),
        ..Default::default()
    };
    // The other's word `t` is this model's word `own(t)`.
    let own = |t: u32| (t * 37 + 11) % VOCAB as u32;
    let theirs = |mine: u32| (0..VOCAB as u32).find(|&t| own(t) == mine).unwrap();
    let words = std::sync::Arc::new(SpelledWords::between(
        &listed((0..VOCAB as u32).map(|t| word(own(t) as usize)).collect()),
        &listed((0..VOCAB).map(word).collect()),
    ));
    assert_eq!(words.alike(), VOCAB);

    let mut model = whole_model();
    let mine: Vec<u32> = vec![3, 17, 99, 250, 7, 41, 12, 5];
    let prompt: Vec<u32> = mine.iter().map(|&w| theirs(w)).collect();
    let kv = KvCacheStore::new(std::time::Duration::from_secs(60));
    let chain = |model: &mut SplitModel, key: &str, ids: &[u32], floor: Option<f32>| {
        model
            .draft_after(&kv, key, 0, ids, 5, &greedy(), &[], None, 0, floor)
            .unwrap()
    };
    let expected = chain(&mut model, "own", &mine, None);
    let guessed = model.guessing_in(Some(words.clone()), |m| chain(m, "c", &prompt, None));
    let own_words = |ids: &[u32]| ids.iter().map(|&t| own(t)).collect::<Vec<_>>();
    assert_eq!(own_words(&guessed), expected);
    assert_eq!(
        chain(&mut model, "own", &mine, None),
        expected,
        "the words last one call"
    );
    // The confidence floor reads the same chance.
    let floor = Some(0.5);
    let sure = chain(&mut model, "own", &mine, floor);
    let guessed = model.guessing_in(Some(words.clone()), |m| chain(m, "c", &prompt, floor));
    assert_eq!(own_words(&guessed), sure);

    let tree = |model: &mut SplitModel, key: &str, ids: &[u32]| {
        model
            .draft_tree_after(&kv, key, 0, ids, grow(6, 1), &greedy(), &[], None, 0)
            .unwrap()
    };
    let expected = tree(&mut model, "own", &mine);
    let grown = model.guessing_in(Some(words.clone()), |m| tree(m, "t", &prompt));
    assert_eq!(own_words(&grown.tokens), expected.tokens);
    assert_eq!(grown.parents, expected.parents);
    for (a, b) in grown.path_logp.iter().zip(&expected.path_logp) {
        assert!((a - b).abs() < 1e-3, "rated {a}, in its own words {b}");
    }

    let flow = |model: &mut SplitModel, key: &str, ids: &[u32]| {
        let mut session = model.start_flow(&kv, key, 0, &ids[..7], ids[7], 0).unwrap();
        let mut step = |ops: &[FlowOp]| {
            let step = FlowStep {
                ops,
                rows: 2,
                levels: 2,
                live_most: 64,
                depth_floor: None,
            };
            model
                .grow_flow(&kv, key, &mut session, step, &greedy(), None, 0)
                .unwrap()
        };
        // The walk moves to the first proposal, and the tree starts there.
        let mut all = step(&[]);
        all.extend(step(&[FlowOp::Advance { row: 1 }, FlowOp::Rebase]));
        all
    };
    let expected = flow(&mut model, "own", &mine);
    let proposed = model.guessing_in(Some(words), |m| flow(m, "f", &prompt));
    assert!(expected.len() >= 6, "{expected:?}");
    let proposed: Vec<(u16, u32)> = proposed.iter().map(|&(p, t)| (p, own(t))).collect();
    assert_eq!(proposed, expected);
}

/// A word the other model writes in two (#752) is guessed in two, the second
/// part as sure as a word already begun is — inside a chain, a tree and a tree
/// that flows, over a rebase, and from one call to the next.
#[test]
fn a_word_the_other_model_writes_in_two_goes_on_wherever_it_is_guessed() {
    use crate::inference::draft_tree::FlowOp;
    let listed = |words: Vec<String>| GgufTokenizerMeta {
        token_types: vec![1; words.len()],
        vocab: words,
        tokenizer_model: "gpt2".into(),
        ..Default::default()
    };
    let prompt: Vec<u32> = vec![3, 17, 99, 250, 7, 41, 12, 5];
    let kv = KvCacheStore::new(std::time::Duration::from_secs(60));
    let chain = |model: &mut SplitModel, key: &str, keep: usize, ids: &[u32], gamma: usize| {
        model
            .draft_after(&kv, key, keep, ids, gamma, &greedy(), &[], None, 0, None)
            .unwrap()
    };
    // The other's words are this model's but for its first guess, which it
    // writes as `begin` + `end`. A guess the prompt holds too would change what
    // the prompt says in the other's words: one random model in 250 failed on
    // it (2026-12-29, 47 of 12,000, every one with such a guess).
    let (mut model, guess) = (0..)
        .find_map(|i| {
            let mut model = whole_model();
            let guess = chain(&mut model, &format!("own{i}"), 0, &prompt, 1)[0];
            (!prompt.contains(&guess)).then_some((model, guess))
        })
        .unwrap();
    let word = |w: usize| format!("w{w:03}");
    let own: Vec<String> = (0..VOCAB).map(word).collect();
    let mut theirs = own.clone();
    let (first, last) = own[guess as usize].split_at(2);
    theirs[guess as usize] = "elsewhere".into();
    theirs.extend([first.to_string(), last.to_string()]);
    let (begin, end) = (VOCAB as u32, VOCAB as u32 + 1);
    let words = std::sync::Arc::new(SpelledWords::between(&listed(theirs), &listed(own)));
    let n = prompt.len();

    model.guessing_in(Some(words), |m| {
        assert_eq!(chain(m, "chain", 0, &prompt, 2), [begin, end]);
        // One call guesses the beginning, the next one goes on from it.
        assert_eq!(chain(m, "calls", 0, &prompt, 1), [begin]);
        assert_eq!(chain(m, "calls", n, &[begin], 1), [end]);
        // The beginning read behind the word before it.
        assert_eq!(chain(m, "calls", n - 1, &[prompt[n - 1], begin], 1), [end]);

        let grown = m
            .draft_tree_after(&kv, "tree", 0, &prompt, grow(6, 1), &greedy(), &[], None, 0)
            .unwrap();
        assert_eq!(grown.tokens[..2], [begin, end], "{grown:?}");
        assert_eq!(grown.parents[..2], [None, Some(0)]);
        assert!((grown.path_logp[1] - grown.path_logp[0]).abs() < 1e-3);

        let mut flow = |key: &str, rebased: bool| {
            let mut session = m
                .start_flow(&kv, key, 0, &prompt[..n - 1], prompt[n - 1], 0)
                .unwrap();
            let mut step = |ops: &[FlowOp]| {
                let step = FlowStep {
                    ops,
                    rows: 1,
                    levels: 1,
                    live_most: 64,
                    depth_floor: None,
                };
                m.grow_flow(&kv, key, &mut session, step, &greedy(), None, 0)
                    .unwrap()
            };
            assert_eq!(step(&[]), [(0, begin)]);
            let onto = [FlowOp::Advance { row: 1 }, FlowOp::Rebase];
            match rebased {
                // The tree starts at the beginning, not read yet.
                true => assert_eq!(step(&onto), [(0, end)]),
                false => assert_eq!(step(&onto[..1]), [(1, end)]),
            }
        };
        flow("flow", false);
        flow("rebased", true);
        // A flow whose first row is the word's beginning.
        let mut session = m.start_flow(&kv, "within", 0, &prompt, begin, 0).unwrap();
        let step = FlowStep {
            ops: &[],
            rows: 1,
            levels: 1,
            live_most: 64,
            depth_floor: None,
        };
        let proposed = m
            .grow_flow(&kv, "within", &mut session, step, &greedy(), None, 0)
            .unwrap();
        assert_eq!(proposed, [(0, end)]);
    });
}

/// The rows a drafter is handed beside a model that norms its embeddings
/// (Muse Glimmer): the table's own, or — every other drafter — what the first
/// layer reads, normed to a mean square of 1.
#[test]
fn a_drafter_can_be_handed_the_tables_own_rows() {
    let (mut model, hidden) = (whole_model(), 128);
    let table = Tensor::randn(0f32, 3.0, (VOCAB, hidden), &Device::Cpu).unwrap();
    model.tok_embeddings = Some(TokenEmbedding::Dense(candle_nn::Embedding::new(
        table, hidden,
    )));
    let ones = Tensor::ones(hidden, candle_core::DType::F32, &Device::Cpu).unwrap();
    model.figures.embedding_norm = Some(crate::inference::residual_norm::RmsNorm::new(ones, 1e-5));
    let rows = |bare| {
        let t = model.embedded_for_a_drafter(&[1, 3], bare).unwrap();
        t.squeeze(0).unwrap().to_vec2::<f32>().unwrap()
    };
    let power = |row: &[f32]| row.iter().map(|v| v * v).sum::<f32>() / row.len() as f32;
    for (own, normed) in rows(true).iter().zip(&rows(false)) {
        assert!((power(normed) - 1.0).abs() < 1e-3, "{}", power(normed));
        let by = power(own).sqrt();
        assert!(by > 2.0, "already normed: {by}");
        assert!(own
            .iter()
            .zip(normed)
            .all(|(o, n)| (o / by - n).abs() < 1e-3));
    }
}
