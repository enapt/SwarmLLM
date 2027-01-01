use std::collections::BinaryHeap;

use tokio::sync::{mpsc, oneshot, watch};

use super::types::{InferenceOutput, QueuedRequest, RouterCommand};
use super::InferenceRouter;
use crate::types::{ChatMessage, InferenceRequest, ModelId, PriorityTier, Role, SamplingParams};

fn make_test_shared_state(
    config: crate::config::Config,
) -> (
    std::sync::Arc<crate::daemon::SharedState>,
    tempfile::TempDir,
) {
    use crate::daemon::SharedState;
    use crate::identity::Identity;
    use crate::inference::executor::ModelExecutor;
    use crate::storage::db::Database;
    use std::sync::Arc;
    use tokio::sync::Mutex;

    let identity = Identity::generate();
    let temp = tempfile::tempdir().unwrap();
    let db = Database::open(temp.path()).unwrap();
    let executor = Arc::new(Mutex::new(ModelExecutor::new()));
    let (shared_state, _, _) = SharedState::new(config, identity, db, executor, None);
    (shared_state, temp)
}

fn make_test_router(
    config: crate::config::Config,
) -> (
    InferenceRouter,
    mpsc::Sender<RouterCommand>,
    tempfile::TempDir,
) {
    let (shared_state, temp) = make_test_shared_state(config);
    let (cmd_tx, cmd_rx) = mpsc::channel(64);
    let (net_tx, _net_rx) = mpsc::channel(64);
    let (_shutdown_tx, shutdown_rx) = watch::channel(false);
    let router = InferenceRouter::new(shared_state, cmd_rx, cmd_tx.clone(), net_tx, shutdown_rx);
    (router, cmd_tx, temp)
}

fn make_request(priority: PriorityTier) -> InferenceRequest {
    InferenceRequest {
        id: uuid::Uuid::new_v4(),
        model_id: ModelId("test".into()),
        messages: vec![ChatMessage {
            role: Role::User,
            content: "hello".into(),
            images: vec![],
            tool: Default::default(),
        }],
        sampling_params: SamplingParams::default(),
        stream: false,
        requester: crate::types::NodeId([0u8; 32]),
        priority,
        created_at: chrono::Utc::now(),
        session_id: None,
        lora_adapter: None,
        tools: None,
        template_vars: None,
        cancel: None,
        route_override: None,
        continuation: None,
        keep: Default::default(),
        requested_by: Default::default(),
    }
}

fn make_request_with_model(priority: PriorityTier, model: &str) -> InferenceRequest {
    InferenceRequest {
        id: uuid::Uuid::new_v4(),
        model_id: ModelId(model.into()),
        messages: vec![ChatMessage {
            role: Role::User,
            content: "hello".into(),
            images: vec![],
            tool: Default::default(),
        }],
        sampling_params: SamplingParams::default(),
        stream: false,
        requester: crate::types::NodeId([0u8; 32]),
        priority,
        created_at: chrono::Utc::now(),
        session_id: None,
        lora_adapter: None,
        tools: None,
        template_vars: None,
        cancel: None,
        route_override: None,
        continuation: None,
        keep: Default::default(),
        requested_by: Default::default(),
    }
}

#[test]
fn priority_ordering() {
    let (tx_a, _) = oneshot::channel();
    let (tx_b, _) = oneshot::channel();
    let (tx_c, _) = oneshot::channel();

    let mut queue = BinaryHeap::new();
    queue.push(QueuedRequest {
        request: make_request(PriorityTier::Bronze),
        result_tx: tx_a,
        token_tx: None,
        trace: std::sync::Arc::new(crate::inference::trace::RequestTrace::new(
            uuid::Uuid::new_v4(),
            "test-model",
            "chat",
        )),
    });
    queue.push(QueuedRequest {
        request: make_request(PriorityTier::Platinum),
        result_tx: tx_b,
        token_tx: None,
        trace: std::sync::Arc::new(crate::inference::trace::RequestTrace::new(
            uuid::Uuid::new_v4(),
            "test-model",
            "chat",
        )),
    });
    queue.push(QueuedRequest {
        request: make_request(PriorityTier::Silver),
        result_tx: tx_c,
        token_tx: None,
        trace: std::sync::Arc::new(crate::inference::trace::RequestTrace::new(
            uuid::Uuid::new_v4(),
            "test-model",
            "chat",
        )),
    });

    // Highest priority should come out first
    let first = queue.pop().unwrap();
    assert_eq!(first.request.priority, PriorityTier::Platinum);
    let second = queue.pop().unwrap();
    assert_eq!(second.request.priority, PriorityTier::Silver);
    let third = queue.pop().unwrap();
    assert_eq!(third.request.priority, PriorityTier::Bronze);
}

#[test]
fn collect_batch_groups_same_model() {
    let mut config = crate::config::Config::default();
    config.inference.max_batch_size = 4;
    let (mut router, _cmd_tx, _temp) = make_test_router(config);

    // Add 3 requests for model "alpha", 2 for model "beta"
    for _ in 0..3 {
        let (tx, _) = oneshot::channel();
        router.queue.push(QueuedRequest {
            request: make_request_with_model(PriorityTier::Silver, "alpha"),
            result_tx: tx,
            token_tx: None,
            trace: std::sync::Arc::new(crate::inference::trace::RequestTrace::new(
                uuid::Uuid::new_v4(),
                "test-model",
                "chat",
            )),
        });
    }
    for _ in 0..2 {
        let (tx, _) = oneshot::channel();
        router.queue.push(QueuedRequest {
            request: make_request_with_model(PriorityTier::Silver, "beta"),
            result_tx: tx,
            token_tx: None,
            trace: std::sync::Arc::new(crate::inference::trace::RequestTrace::new(
                uuid::Uuid::new_v4(),
                "test-model",
                "chat",
            )),
        });
    }

    // Collect batch of max 4 — should get all from one model
    let batch = router.collect_batch(4);
    // All items in the batch should have the same model
    let model = &batch[0].request.model_id;
    assert!(batch.iter().all(|q| &q.request.model_id == model));
    // The remaining queue should have the other model's requests
    assert!(!router.queue.is_empty());
}

#[test]
fn collect_batch_single_returns_one() {
    let config = crate::config::Config::default(); // max_batch_size = 1
    let (mut router, _cmd_tx, _temp) = make_test_router(config);

    // Add 3 requests
    for _ in 0..3 {
        let (tx, _) = oneshot::channel();
        router.queue.push(QueuedRequest {
            request: make_request(PriorityTier::Silver),
            result_tx: tx,
            token_tx: None,
            trace: std::sync::Arc::new(crate::inference::trace::RequestTrace::new(
                uuid::Uuid::new_v4(),
                "test-model",
                "chat",
            )),
        });
    }

    // With max_batch_size=1, should only get 1
    let batch = router.collect_batch(1);
    assert_eq!(batch.len(), 1);
    assert_eq!(router.queue.len(), 2);
}

#[test]
fn collect_batch_respects_max_size() {
    let mut config = crate::config::Config::default();
    config.inference.max_batch_size = 2;
    let (mut router, _cmd_tx, _temp) = make_test_router(config);

    // Add 5 requests all same model
    for _ in 0..5 {
        let (tx, _) = oneshot::channel();
        router.queue.push(QueuedRequest {
            request: make_request(PriorityTier::Silver),
            result_tx: tx,
            token_tx: None,
            trace: std::sync::Arc::new(crate::inference::trace::RequestTrace::new(
                uuid::Uuid::new_v4(),
                "test-model",
                "chat",
            )),
        });
    }

    // With max_batch_size=2, should only get 2
    let batch = router.collect_batch(2);
    assert_eq!(batch.len(), 2);
    assert_eq!(router.queue.len(), 3);
}

#[test]
fn collect_batch_empty_queue() {
    let (mut router, _cmd_tx, _temp) = make_test_router(crate::config::Config::default());

    let batch = router.collect_batch(4);
    assert!(batch.is_empty());
}

#[test]
fn default_batch_config() {
    // Batching is ON by default, measured at about 40% more aggregate
    // throughput under concurrency with no cost to a single request. The
    // subject here is that the value reaches the router at all, not what it
    // happens to be — see `InferenceConfig::max_batch_size`.
    let config = crate::config::Config::default();
    assert_eq!(config.inference.max_batch_size, 8);
    assert_eq!(config.inference.batch_timeout_ms, 50);
}

// --- retry classification -------------------------------------------------
//
// A peer whose worker is broken reports `ServiceUnavailable`. That must be
// retryable against a different holder, but ONLY when a remote segment was
// actually involved — the identical wording from our own worker is terminal.

#[test]
fn peer_service_unavailable_is_retryable() {
    use crate::error::SwarmError;
    // Observed live from a third-party node: a worker binary that could not be
    // spawned. `assemblies=1` — the request failed with no second attempt.
    let err = SwarmError::ServiceUnavailable("spawn worker: No such file or directory".into());
    assert!(super::remote_peer_could_not_serve(&err));

    // Also matches when the peer's message arrives already stringified through
    // the network layer rather than as a typed variant.
    let relayed =
        SwarmError::Inference("Service unavailable: worker closed connection mid-generate".into());
    assert!(super::remote_peer_could_not_serve(&relayed));
}

#[test]
fn ordinary_failures_are_not_treated_as_peer_unavailable() {
    use crate::error::SwarmError;
    // Our own bug: retrying cannot help, and charging a peer would be wrong.
    assert!(!super::remote_peer_could_not_serve(&SwarmError::Internal(
        "shape mismatch in rms-norm".into()
    )));
    // Bad input: identical on every retry.
    assert!(!super::remote_peer_could_not_serve(
        &SwarmError::Validation("max_tokens must be positive".into())
    ));
    assert!(!super::remote_peer_could_not_serve(
        &SwarmError::ModelNotAvailable(ModelId("llama-3.2-1b".into()))
    ));
}

#[test]
fn peer_unavailable_is_kept_out_of_the_transient_classifier() {
    use crate::error::SwarmError;
    // `is_transient_remote_failure` is consulted without knowing whether the
    // attempt used a remote segment, so it must NOT match on wording our own
    // worker also produces. The remote-only case is gated separately by the
    // caller on `trace.remote_segments() > 0`.
    let err = SwarmError::ServiceUnavailable("spawn worker: No such file or directory".into());
    assert!(!super::is_transient_remote_failure(&err));

    // The genuinely remote-only signals stay matched.
    assert!(super::is_transient_remote_failure(&SwarmError::Inference(
        "peer never acknowledged the request".into()
    )));

    // The typed variant the remote-generate fast path raises for a silent
    // peer must keep its single re-routed retry — reclassifying it away from
    // `PipelineError` (for the 503) must not cost the retry.
    assert!(super::is_transient_remote_failure(
        &SwarmError::PeerUnresponsive(
            "remote-generate: peer never acknowledged request_id=x (silent drop or disconnect)"
                .into()
        )
    ));
    assert!(super::is_transient_remote_failure(
        &SwarmError::PeerUnresponsive(
            "remote-generate timed out waiting for token (first=true)".into()
        )
    ));
}

/// The coordinator matches a peer's failure as TEXT off the wire, while the
/// retry decision matches a typed error. Both go through one predicate, so a
/// message that triggers the retry must also bar the peer from it — otherwise
/// the retry re-picks the node that just failed, which is what happened live
/// (`assemblies=2`, same node id both times).
#[test]
fn the_retry_and_the_blacklist_agree_on_what_counts() {
    use crate::error::SwarmError;
    let wire_message = "Service unavailable: worker closed connection mid-generate";
    assert!(super::message_means_peer_cannot_serve(wire_message));
    assert!(super::remote_peer_could_not_serve(&SwarmError::Inference(
        wire_message.to_string()
    )));

    // A peer failing for a reason of its own is not barred: retrying elsewhere
    // would not have helped and the node is still good for later segments.
    assert!(!super::message_means_peer_cannot_serve(
        "Validation error: max_tokens must be positive"
    ));
}

/// The error single-peer delegation actually produces when its one peer goes
/// away. Both delegation shapes are assembled with no standby by design, on the
/// stated reasoning that the retry re-routes and "the request can always come
/// home" — and the error a lost peer raises there, `SegmentFailoverExhausted`,
/// was on neither of the retry gate's two lists (gotcha #456).
#[test]
fn a_segment_that_ran_out_of_machines_is_retryable() {
    use crate::error::SwarmError;
    let err = SwarmError::SegmentFailoverExhausted(
        "Segment 0 failed with no standby available: Peer departed: its connection closed and \
         it could not be reached again"
            .into(),
    );
    assert!(super::segment_ran_out_of_machines(&err));

    // Deliberately kept out of the two existing predicates. It is gated by the
    // caller on a remote segment having been involved, exactly like
    // `remote_peer_could_not_serve` — a purely local pipeline that exhausted
    // its standbys has nothing new to route to.
    assert!(!super::is_transient_remote_failure(&err));
    assert!(!super::remote_peer_could_not_serve(&err));
}

/// The negative control: everything else keeps its old verdict, so the new arm
/// cannot be turning terminal failures into doubled work.
#[test]
fn ordinary_failures_do_not_look_like_an_exhausted_segment() {
    use crate::error::SwarmError;
    for err in [
        SwarmError::Internal("shape mismatch in rms-norm".into()),
        SwarmError::Validation("prompt is 41000 tokens, the limit is 8192".into()),
        SwarmError::ModelNotAvailable(ModelId("llama-3.2-1b".into())),
        SwarmError::ServiceUnavailable("spawn worker: No such file or directory".into()),
    ] {
        assert!(
            !super::segment_ran_out_of_machines(&err),
            "{err} is not an exhausted segment"
        );
    }
}

/// The whole retry decision, as four terms rather than four reads of one long
/// condition.
#[test]
fn the_retry_gate_weighs_every_term() {
    use crate::error::SwarmError;
    let departed = SwarmError::SegmentFailoverExhausted(
        "Segment 0 failed with no standby available: Peer departed".into(),
    );

    // The case these fixes are about: a delegated peer vanished, a remote
    // segment was involved, nothing has been streamed, the client is waiting.
    assert!(super::should_retry_after(&departed, true, false, false));

    // A purely local pipeline that exhausted its standbys has nowhere new to
    // go — the same gating `remote_peer_could_not_serve` already carries.
    assert!(!super::should_retry_after(&departed, false, false, false));

    // The client has gone (gotcha #445).
    assert!(!super::should_retry_after(&departed, true, true, false));

    // Text has already reached the client. A retry restarts generation, so the
    // reader would watch the reply begin a second time.
    assert!(!super::should_retry_after(&departed, true, false, true));

    // The streamed guard binds every class, not just the new one — a silent
    // drop mid-reply is the same hazard.
    let silent = SwarmError::PeerUnresponsive(
        "remote-generate: peer never acknowledged request_id=x (silent drop or disconnect)".into(),
    );
    assert!(super::should_retry_after(&silent, true, false, false));
    assert!(!super::should_retry_after(&silent, true, false, true));

    // And a terminal failure is still terminal on every combination.
    let ours = SwarmError::Internal("shape mismatch in rms-norm".into());
    for remote in [true, false] {
        assert!(!super::should_retry_after(&ours, remote, false, false));
    }
}

/// A peer that sat on a segment for its whole deadline is retried on a fresh
/// plan — by TYPE, since the deadline's wording matches none of the prose the
/// transient classifier knows — and only when a remote segment was involved,
/// because the variant can come back reclassified off the wire.
#[test]
fn a_segment_deadline_is_retried_only_with_a_remote_segment_involved() {
    use crate::error::SwarmError;
    let silent = SwarmError::PeerUnresponsive(
        "Timed out waiting for segment result (296s, 28 layers)".into(),
    );
    // The wording alone never qualified it — that is the gap this closes.
    assert!(!super::is_transient_remote_failure(&silent));
    assert!(super::should_retry_after(&silent, true, false, false));
    assert!(
        !super::should_retry_after(&silent, false, false, false),
        "with no remote segment there is nothing different to route to"
    );
    // The streamed and cancelled guards bind it like every other class.
    assert!(!super::should_retry_after(&silent, true, false, true));
    assert!(!super::should_retry_after(&silent, true, true, false));
}

/// A whole-model peer refusing a conversation longer than IT serves is
/// re-planned — by type, with a remote segment involved — and a plain
/// `Validation` (the caller's own mistake, or a refusal at the model's declared
/// limit, which never takes the variant) is not. #111's whole-model half.
#[test]
fn a_peers_context_refusal_is_re_planned_and_the_callers_own_mistake_is_not() {
    use crate::error::SwarmError;
    let peer_limit = SwarmError::LongerThanPeerServes("9000 tokens, at most 8192".into());
    assert!(super::should_retry_after(&peer_limit, true, false, false));
    assert!(
        !super::should_retry_after(&peer_limit, false, false, false),
        "only a remote peer produces it; nothing local to route around"
    );
    assert!(!super::should_retry_after(&peer_limit, true, false, true));
    assert!(!super::should_retry_after(&peer_limit, true, true, false));
    // A fast, explicit refusal whose peer is barred earns the further re-plan a
    // second short-context holder would need.
    let quick = std::time::Duration::from_millis(300);
    assert!(super::a_further_replan_is_earned(
        &peer_limit,
        true,
        quick,
        false
    ));

    let callers_own = SwarmError::Validation(
        "This conversation is too long for m: 40000 tokens of prompt against a limit of \
         32768, which leaves no room for a reply."
            .into(),
    );
    assert!(!super::should_retry_after(&callers_own, true, false, false));
    assert!(!super::a_further_replan_is_earned(
        &callers_own,
        true,
        quick,
        false
    ));

    // To the caller it is still a 400 about length.
    assert_eq!(
        crate::error::classify_error(&peer_limit).0,
        axum::http::StatusCode::BAD_REQUEST
    );
}

/// When the re-plan after a peer's context refusal fails too, the caller hears
/// the re-plan's own answer only if it is one they can act on.
#[test]
fn a_failed_re_plan_after_a_context_refusal_reports_the_limit_not_the_search() {
    use crate::error::SwarmError;
    let first = || SwarmError::LongerThanPeerServes("the peer's limit".into());
    // "No route" is about a search the caller never asked for.
    let no_route = SwarmError::SegmentFailoverExhausted("no standby".into());
    assert!(matches!(
        super::report_after_a_replan(first(), no_route, "m", None, false),
        SwarmError::LongerThanPeerServes(_)
    ));
    // This node's own worker refusing at ITS limit is the better answer: its
    // advice to raise the setting here is then correct.
    let ours = SwarmError::Validation("too long for m … against a limit of 8192".into());
    assert!(matches!(
        super::report_after_a_replan(first(), ours, "m", None, false),
        SwarmError::Validation(_)
    ));
    // Our own memory shortfall is always what is reported: it names the
    // footprint and what to raise, whatever the re-plan then hit.
    let shortfall = || SwarmError::LocalMemoryUnavailable("short by 900 MB".into());
    for later in [
        SwarmError::SegmentFailoverExhausted("no standby".into()),
        SwarmError::Validation("some 400".into()),
        SwarmError::LongerThanPeerServes("a peer's limit".into()),
    ] {
        assert!(matches!(
            super::report_after_a_replan(shortfall(), later, "m", None, false),
            SwarmError::LocalMemoryUnavailable(_)
        ));
    }
}

/// A peer that turned a request down, followed by a re-plan that found nobody
/// else, was reported as "the peer that held that piece has gone" — the
/// re-plan's coverage walk, with the refusing peer barred (FUTURE_WORK #218).
/// The three refusals below are the ones the live swarm gave on 2026-10-04,
/// word for word up to the numbers: a whole-model hand-off, and a segment
/// refused mid-pipeline (which arrives wrapped).
#[test]
fn a_holder_that_said_no_is_not_reported_as_gone() {
    use crate::error::SwarmError;
    let gone = || SwarmError::ModelIncompleteInSwarm {
        model_id: "m".into(),
        layer: 12,
        span: crate::error::describe_missing_layers(12, 22),
    };
    let hand_off = || {
        SwarmError::ServiceUnavailable(
            "Not enough free memory on this node for a 43-token prompt (0 MB of conversation \
             memory in use, 0 MB available for conversations once this model's weights are \
             accounted for, short by 22 MB)."
                .into(),
        )
    };
    let mid_pipeline = || {
        SwarmError::SegmentFailoverExhausted(
            "Segment 1 failed with no standby available (last failure: Worker: Service \
             unavailable: 10 layers 12..22 of m need about 330 MB more than this node has left \
             (its worker is already holding 742 MB) — another holder will have to take that part)"
                .into(),
        )
    };

    // Each is a refusal the loop keeps — when a peer was involved.
    for refusal in [hand_off(), mid_pipeline()] {
        assert!(
            super::a_refusal_the_caller_should_hear(&refusal, true),
            "{refusal}"
        );
        assert!(
            !super::a_refusal_the_caller_should_hear(&refusal, false),
            "the same words from OUR worker are not a peer saying no: {refusal}"
        );
    }

    for later in [
        gone(),
        SwarmError::InsufficientCapacity(crate::types::ModelId("m".into())),
    ] {
        match super::report_after_a_replan(hand_off(), later, "m", None, false) {
            SwarmError::HoldersDeclined {
                model_id, reason, ..
            } => {
                assert_eq!(model_id, "m");
                assert_eq!(reason, "it has no room for this 43-token conversation");
            }
            other => panic!("a holder that said no was reported as {other}"),
        }
    }
    // The wrapped refusal is read past its wrappers, and told in our words —
    // its figures, never "this node has left" of another computer (#483 (b)).
    match super::report_after_a_replan(mid_pipeline(), gone(), "m", None, false) {
        SwarmError::HoldersDeclined { reason, .. } => assert_eq!(
            reason,
            "it has no room left to load layers 12..22 of the model it was sent"
        ),
        other => panic!("reported as {other}"),
    }
    // A second holder saying no in the re-plan: ITS refusal is the last one.
    match super::report_after_a_replan(mid_pipeline(), hand_off(), "m", None, false) {
        SwarmError::HoldersDeclined { reason, .. } => {
            assert!(reason.contains("43-token conversation"), "{reason}")
        }
        other => panic!("reported as {other}"),
    }
}

/// A peer that took the request and went silent, followed by a re-plan with
/// nobody else to ask — the silent peer is barred — was reported as the model
/// having GONE, of a computer still connected (#430 (c): a 27B read a
/// 4,110-token prompt for ten minutes on its only holder, 2026-11-08). It is
/// reported as what it was.
#[test]
fn a_silent_holder_that_was_the_only_route_is_not_reported_as_gone() {
    use crate::error::SwarmError;
    let silent = || {
        SwarmError::PeerUnresponsive(
            "remote-generate timed out waiting for token (first=true)".into(),
        )
    };
    assert!(super::a_refusal_the_caller_should_hear(&silent(), true));
    assert!(
        !super::a_refusal_the_caller_should_hear(&silent(), false),
        "no peer took part: the variant came back some other way"
    );
    for later in [
        SwarmError::ModelIncompleteInSwarm {
            model_id: "m".into(),
            layer: 0,
            span: crate::error::describe_missing_layers(0, 64),
        },
        SwarmError::InsufficientCapacity(crate::types::ModelId("m".into())),
    ] {
        let reported = super::report_after_a_replan(silent(), later, "m", None, false);
        assert!(
            matches!(reported, SwarmError::PeerUnresponsive(_)),
            "a silent holder was reported as {reported}"
        );
        let (key, _) = crate::error::error_hint_with_key(&reported).expect("a hint");
        assert_eq!(key, "peer_unresponsive");
    }
    // A re-plan that failed some other way is reported as itself.
    let elsewhere =
        SwarmError::SegmentFailoverExhausted("Segment 1 failed with no standby available".into());
    assert!(matches!(
        super::report_after_a_replan(silent(), elsewhere, "m", None, false),
        SwarmError::SegmentFailoverExhausted(_)
    ));
}

/// When the refused plan had gone past the memory the holders offered, the
/// swarm has no room for the model and retrying will not find any — the
/// Qwen3-30B-A3B shape: four holders offering room for 17 of its 48 layers.
#[test]
fn a_refused_plan_past_the_holders_offers_is_a_swarm_short_of_memory() {
    use crate::error::SwarmError;
    let refusal = SwarmError::ServiceUnavailable(
        "m needs about 18719 MB of memory: … This node's budget allows 13107 MB".into(),
    );
    let gone = SwarmError::ModelIncompleteInSwarm {
        model_id: "m".into(),
        layer: 3,
        span: crate::error::describe_missing_layers(3, 5),
    };
    let offered = crate::daemon::state::OfferedMemory {
        layers: Some(17),
        num_layers: 48,
        holders: Vec::new(),
    };
    let reported = super::report_after_a_replan(refusal, gone, "m", Some(offered), false);
    assert!(
        matches!(reported, SwarmError::SwarmShortOfMemory { .. }),
        "got {reported}"
    );
    assert!(
        reported.to_string().contains("about 17 of its 48 layers"),
        "{reported}"
    );
    // Retrying cannot help, and the advice says so.
    let (key, hint) = crate::error::error_hint_with_key(&reported).expect("a hint");
    assert_eq!(key, "swarm_short_of_memory");
    assert!(hint.contains("won't help"), "{hint}");

    // Offers that add up to the whole model: the room exists, no route lined
    // it up. Never "room for about 50 of its 48 layers" — the holders declined.
    let enough = crate::daemon::state::OfferedMemory {
        layers: Some(50),
        num_layers: 48,
        holders: Vec::new(),
    };
    let reported = super::report_after_a_replan(
        SwarmError::ServiceUnavailable("short of memory".into()),
        SwarmError::InsufficientCapacity(crate::types::ModelId("m".into())),
        "m",
        Some(enough),
        false,
    );
    assert!(
        matches!(reported, SwarmError::HoldersDeclined { .. }),
        "got {reported}"
    );
}

/// **A shortfall at a holder running another model is the holders' moment, not
/// the swarm's size** (#479, the 2026-11-18 tier run): a 70B was refused "room
/// for about 73 of its 80 layers … trying again won't help" 19 s after its
/// Australian holder had served another model; the next ask, 69 s later,
/// planned 80 layers there and ran. That holder's worker of the other model
/// had not given its memory back yet, and its capability said so.
#[test]
fn a_shortfall_at_a_holder_running_another_model_is_the_holders_declining() {
    use crate::error::{HolderRoom, SwarmError};
    let holder = |name: &str, holds: u32, room: u32, busy: bool| HolderRoom {
        holder: name.into(),
        holds,
        room: Some(room),
        room_held_by_other_models: busy,
        paused: None,
    };
    let refused = || {
        SwarmError::ServiceUnavailable(
            "22 layers 0..22 of m need about 11858 MB more than this node has left".into(),
        )
    };
    let exhausted = || {
        SwarmError::SegmentFailoverExhausted(
            "Segment 0 failed with no standby available (last failure: Worker: Service \
             unavailable: 22 layers 0..22 of m need about 11858 MB more than this node has left)"
                .into(),
        )
    };
    let offered = |busy: bool| crate::daemon::state::OfferedMemory {
        layers: Some(73),
        num_layers: 80,
        holders: vec![
            holder("aa3d1e660b736e6f", 80, 34, busy),
            holder("99aafc41184e0fd4", 39, 16, false),
        ],
    };

    let reported =
        super::report_after_a_replan(refused(), exhausted(), "m", Some(offered(true)), false);
    let SwarmError::HoldersDeclined { reason, .. } = &reported else {
        panic!("got {reported}");
    };
    assert_eq!(
        reason, "it has no room left to load layers 0..22 of the model it was sent",
        "the holder's refusal, in our words (#483 (b))"
    );
    let (key, hint) = crate::error::error_hint_with_key(&reported).expect("a hint");
    assert_eq!(key, "holders_declined");
    assert!(!hint.contains("won't help"), "{hint}");

    // The control: the same shortfall with no other model there IS the
    // swarm's size, and the advice still says retrying cannot help.
    let reported =
        super::report_after_a_replan(refused(), exhausted(), "m", Some(offered(false)), false);
    assert!(
        matches!(reported, SwarmError::SwarmShortOfMemory { .. }),
        "got {reported}"
    );
    let (key, _) = crate::error::error_hint_with_key(&reported).expect("a hint");
    assert_eq!(key, "swarm_short_of_memory");

    // A busy holder that had room for all it holds is not why the plan was
    // short: the swarm's shortfall stands.
    let mut roomy = offered(false);
    roomy.holders.push(holder("225e6fe7", 28, 28, true));
    let reported = super::report_after_a_replan(refused(), exhausted(), "m", Some(roomy), false);
    assert!(
        matches!(reported, SwarmError::SwarmShortOfMemory { .. }),
        "got {reported}"
    );
}

/// **A re-plan's "short of memory" describes the re-plan, not the swarm**
/// (2026-10-22). A peer refused a 42-token prompt up front (`layers_that_fit`
/// 0, a busy moment); the re-plan held it to 0 layers, the planner found no
/// plan within the holders' ceilings and said the swarm could never hold the
/// model — "trying again won't help". The next request, 10 s later, ran. The
/// first plan had stayed within what the holders offered, so the holders
/// declined, in their own words; past those offers it is the swarm's shortfall,
/// at the FIRST plan's figure.
#[test]
fn a_re_plans_shortfall_after_a_peer_said_no_is_the_holders_declining() {
    use crate::error::SwarmError;
    let refusal = || {
        SwarmError::ServiceUnavailable(
            "the prompt's cache does not fit beside the conversations held here".into(),
        )
    };
    let re_plan = || SwarmError::SwarmShortOfMemory {
        model_id: "m".into(),
        room: crate::error::describe_offered_room(None, 28),
        other_build: String::new(),
    };
    let reported = super::report_after_a_replan(refusal(), re_plan(), "m", None, false);
    let SwarmError::HoldersDeclined { reason, .. } = &reported else {
        panic!("got {reported}");
    };
    assert!(reason.contains("does not fit beside"), "{reason}");
    let (key, hint) = crate::error::error_hint_with_key(&reported).expect("a hint");
    assert_ne!(key, "swarm_short_of_memory");
    assert!(!hint.contains("won't help"), "{hint}");

    let offered = crate::daemon::state::OfferedMemory {
        layers: Some(17),
        num_layers: 28,
        holders: Vec::new(),
    };
    let reported = super::report_after_a_replan(refusal(), re_plan(), "m", Some(offered), false);
    assert!(
        reported.to_string().contains("about 17 of its 28 layers"),
        "{reported}"
    );
}

/// **A re-plan held to refusals that counted the layers that LOAD is the
/// swarm's room, told in this node's words** (#483 (b) E, 2026-11-20). Llama
/// 3.3 70B: the Australian card could load 54 of the 60 layers asked, nobody
/// else held 25-28, the re-plan found no chain of the holders that fits — and
/// the caller was told the holders "turned it down", in that computer's words:
/// "this node's budget allows 22120 MB … Raise `resources.max_ram_mb`", ITS
/// setting. Now the re-plan's shortfall is reported, the refusal itself names
/// the computer and its figures, and no other computer's advice reaches the
/// caller. The controls: a refusal that counted caches (#931's busy moment)
/// and a holder short while another model's worker held its memory (#479)
/// still read as the holders declining.
#[test]
fn a_re_plan_held_to_what_loads_reports_the_swarms_room_in_our_words() {
    use crate::error::SwarmError;
    let refusal = |counted| crate::inference::pipeline::prompt_admission::PeerRefusal {
        node_id: crate::types::NodeId([0xAA; 32]),
        message: "llama needs about 25862 MB of memory but this node's budget allows 22120 \
                  MB and 0 MB is already in use. Raise `resources.max_ram_mb`, or free memory \
                  by unloading another model. Of layers 20..80 of the model, 54 would load here."
            .into(),
        layers_that_fit: 54,
        from: 20,
        asked_layers: 60,
        counted,
    };
    let first = |counted| SwarmError::ServiceUnavailable(refusal(counted).in_our_words());
    let re_plan = || SwarmError::SwarmShortOfMemory {
        model_id: "llama".into(),
        room: "the computers holding it have room for all 80 of its layers between them, but \
               not in pieces one chain of them can run in turn"
            .into(),
        other_build: String::new(),
    };
    let covered = |busy| crate::daemon::state::OfferedMemory {
        layers: Some(80),
        num_layers: 80,
        holders: vec![crate::error::HolderRoom {
            holder: "aaaaaaaaaaaaaaaa".into(),
            holds: 80,
            room: Some(60),
            room_held_by_other_models: busy,
            paused: None,
        }],
    };
    let no_advice_but_ours = |reported: &SwarmError| {
        let text = reported.to_string();
        assert!(
            !text.contains("max_ram_mb"),
            "another computer's setting: {text}"
        );
        assert!(
            !text.contains("this node"),
            "another computer's 'this node': {text}"
        );
    };

    let reported = super::report_after_a_replan(
        first(swarmllm_types::LayersCounted::Loading),
        re_plan(),
        "llama",
        Some(covered(false)),
        true,
    );
    assert!(
        matches!(reported, SwarmError::SwarmShortOfMemory { .. }),
        "got {reported}"
    );
    assert!(
        reported.to_string().contains("not in pieces one chain"),
        "{reported}"
    );
    no_advice_but_ours(&reported);

    // A refusal that may be a moment, or a holder busy with another model:
    // the holders declined — in this node's words for the refusal.
    for (counted, loads, busy) in [
        (swarmllm_types::LayersCounted::Caches, false, false),
        (swarmllm_types::LayersCounted::Loading, true, true),
    ] {
        let reported = super::report_after_a_replan(
            first(counted),
            re_plan(),
            "llama",
            Some(covered(busy)),
            loads,
        );
        let SwarmError::HoldersDeclined { reason, .. } = &reported else {
            panic!("got {reported}");
        };
        assert!(reason.contains("computer aaaaaaaaaaaaaaaa"), "{reason}");
        no_advice_but_ours(&reported);
    }
    let loading = refusal(swarmllm_types::LayersCounted::Loading).in_our_words();
    assert!(
        loading.contains("has room to load 54 of the 60 layers") && loading.contains("layer 20"),
        "{loading}"
    );
}

/// **A refusal at a FORWARD reaches the caller in our words too** (#483 (b),
/// the residual of E). A forward refused after its "go ahead", or by a peer
/// predating the up-front question, carries the peer's own text, worded for
/// ITS owner — another computer's "Raise `resources.max_ram_mb`" and "this
/// node has left" reached the caller under "turned it down". Each writer's
/// phrasing is told with its figures; what a peer addresses to whoever asked
/// ("this machine …") passes as it is; anything else naming "this node" gets
/// our generic words, never the peer's.
#[test]
fn a_holders_refusal_at_a_forward_reaches_the_caller_in_our_words() {
    use crate::error::SwarmError;
    let gone = || SwarmError::ModelIncompleteInSwarm {
        model_id: "m".into(),
        layer: 20,
        span: crate::error::describe_missing_layers(20, 80),
    };
    let told = |words: &str| match super::report_after_a_replan(
        SwarmError::SegmentFailoverExhausted(format!(
            "Segment 1 failed with no standby available (last failure: Worker: Service \
             unavailable: {words})"
        )),
        gone(),
        "m",
        None,
        false,
    ) {
        SwarmError::HoldersDeclined { reason, .. } => reason,
        other => panic!("reported as {other}"),
    };
    for (theirs, ours) in [
        (
            "llama needs about 25862 MB of memory but this node's budget allows 22120 MB and 0 \
             MB is already in use. Raise `resources.max_ram_mb`, or free memory by unloading \
             another model. Of layers 20..80 of the model, 54 would load here.",
            "it has room to load 54 of the 60 layers of the model it was sent, from layer 20",
        ),
        (
            "llama needs about 25862 MB of memory but this node's budget allows 22120 MB and 0 \
             MB is already in use. Raise `resources.max_ram_mb`, or free memory by unloading \
             another model. Of layers 20..80 of the model, 0 would load here.",
            "it has no room to load the 60 layers of the model it was sent, from layer 20",
        ),
        (
            "llama needs about 25862 MB of memory but this node's budget allows 22120 MB and 0 \
             MB is already in use. Raise `resources.max_ram_mb`, or free memory by unloading \
             another model.",
            "it has no room in its memory to load the part of the model it was sent",
        ),
        (
            "34 layers 0..34 of gemma need about 12012 MB more of this computer's memory than it \
             has left, beside what the graphics card can take (this model already holds 7979 MB \
             of it) — another holder will have to take that part",
            "it has no room left to load layers 0..34 of the model it was sent",
        ),
        (
            "Not enough free memory on this node for a 4035-token prompt (900 MB of conversation \
             memory in use, 1000 MB available for conversations once this model's weights are \
             accounted for, short by 120 MB). Shorter conversations still work — up to about \
             3100 tokens with this model here; free memory on this node (close other programs, \
             or raise its memory budget) to raise this.",
            "it has no room for this 4035-token conversation — it takes conversations of up to \
             about 3100 tokens",
        ),
        (
            "Not enough free memory on this node for a 45-token prompt right now: other \
             conversations on this node are using 700 MB of the 800 MB available for \
             conversations once this model's weights are accounted for, short by 12 MB. It fits \
             once they finish, so try again in a moment; a shorter prompt will not help.",
            "it has no room for this 45-token conversation while its memory is in use; try \
             again in a moment",
        ),
        (
            "this node lost its graphics card",
            "it could not take the part of the model it was sent; its reason is in this \
             computer's log",
        ),
    ] {
        let reason = told(theirs);
        assert_eq!(reason, ours, "from: {theirs}");
        assert!(
            !reason.contains("this node") && !reason.contains("max_ram_mb"),
            "{reason}"
        );
    }
    // Addressed to whoever asked: as it is.
    for theirs in [
        "this machine is cooling down, so it is not taking new work for other machines — try \
         another",
        "this machine runs requests for computers that share at least 2 model parts with the \
         swarm, and yours shares 0 — turn on Auto-Download Models in Settings so it fetches some",
    ] {
        assert_eq!(told(theirs), theirs);
    }
}

/// The controls: what is not a holder saying no keeps its own report.
#[test]
fn a_re_plan_that_failed_another_way_is_reported_as_itself() {
    use crate::error::SwarmError;
    let peer_said_no = || SwarmError::ServiceUnavailable("short of memory".into());
    // A different failure in the re-plan — a peer went quiet — is that failure.
    assert!(matches!(
        super::report_after_a_replan(
            peer_said_no(),
            SwarmError::PeerUnresponsive("never acknowledged".into()),
            "m",
            None,
            false
        ),
        SwarmError::PeerUnresponsive(_)
    ));
    // Something the caller can act on wins.
    assert!(matches!(
        super::report_after_a_replan(
            peer_said_no(),
            SwarmError::Validation("x".into()),
            "m",
            None,
            false
        ),
        SwarmError::Validation(_)
    ));
    // Our own loader refusing the re-plan names a shortfall on THIS machine.
    assert!(matches!(
        super::report_after_a_replan(
            peer_said_no(),
            SwarmError::LocalMemoryUnavailable("short by 900 MB".into()),
            "m",
            None,
            false
        ),
        SwarmError::LocalMemoryUnavailable(_)
    ));
    // A peer that DIED mid-pipeline did not say no — "has gone" is then right,
    // so its failure is not kept as a refusal at all.
    let departed = SwarmError::SegmentFailoverExhausted(
        "Segment 1 failed with no standby available (last failure: connection closed)".into(),
    );
    assert!(!super::a_refusal_the_caller_should_hear(&departed, true));
}

/// This node's own memory refusal is re-planned with no remote segment
/// involved — the one local failure that is.
///
/// Its `ServiceUnavailable` sibling deliberately is not: a dead worker or a
/// failed spawn re-plans to the identical route, so retrying it fails twice.
/// This one is different only because the re-plan is handed a fact it did not
/// have (`note_local_memory_refusal`), which is what stops it repeating itself.
#[test]
fn a_local_memory_refusal_is_replanned_and_its_siblings_are_not() {
    use crate::error::SwarmError;
    let out_of_memory = SwarmError::LocalMemoryUnavailable(
        "qwen2.5-14b needs about 10374 MB of memory but this node's budget allows 8890 MB".into(),
    );
    // No remote segment, nothing streamed, client still there: re-plan.
    assert!(super::should_retry_after(
        &out_of_memory,
        false,
        false,
        false
    ));

    // The control that matters. The same 503 shape from a dead worker is NOT
    // re-planned without a remote segment — retrying our own worker failure
    // just fails twice, which is why the memory case needed its own variant
    // rather than a widening of this one.
    let dead_worker = SwarmError::ServiceUnavailable("worker is dead".into());
    assert!(!super::should_retry_after(
        &dead_worker,
        false,
        false,
        false
    ));

    // And every other term still binds: a client that has gone, and a reply
    // that has already started, are not re-planned whatever the failure.
    assert!(!super::should_retry_after(
        &out_of_memory,
        false,
        true,
        false
    ));
    assert!(!super::should_retry_after(
        &out_of_memory,
        false,
        false,
        true
    ));
}

/// A wallet that could not be READ is not a wallet that is EMPTY.
///
/// `credit_balance` is a writer-fair `RwLock`, so `try_read` fails whenever a
/// writer is merely queued — an inbound credit transaction, a penalty, an escrow
/// expiry. The router used to substitute `0` for that, which is the single most
/// damaging value the wallet could hold: the request was refused and the caller
/// was told their balance was too low, from evidence that only said a lock was
/// busy for an instant. The spec line above the read has always said credit
/// errors degrade the tier and never block.
#[test]
fn an_unreadable_balance_never_refuses_the_request() {
    use super::refuse_for_insufficient_credit;

    // The case that regressed: floor active, balance unknown.
    assert!(
        !refuse_for_insufficient_credit(false, None, 100),
        "an unread balance must fall through, not be counted as below the floor"
    );

    // A balance we actually read, and which is actually below the floor, still
    // refuses — the fix must not disable the check it is protecting.
    assert!(refuse_for_insufficient_credit(false, Some(99), 100));
    assert!(!refuse_for_insufficient_credit(false, Some(100), 100));

    // Local requests are never refused, read or not.
    assert!(!refuse_for_insufficient_credit(true, Some(-5000), 100));
    assert!(!refuse_for_insufficient_credit(true, None, 100));

    // Credits are dormant: a zero floor gates nothing, whatever the balance.
    assert!(!refuse_for_insufficient_credit(false, Some(-5000), 0));
    assert!(!refuse_for_insufficient_credit(false, None, 0));
}

/// A request that generated real tokens and then lost its peer hands those
/// tokens to the caller rather than nothing.
///
/// Report #028: a 4m43s reply on a 14B, already decoding, was discarded
/// outright when the tail peer's connection dropped. The retry is still tried
/// first — a complete answer beats a truncated one — but when nothing else can
/// serve the request, the work that was done is strictly better than a 503.
#[test]
fn a_reply_generated_before_the_failure_reaches_the_caller() {
    use crate::error::SwarmError;

    let (state, _tmp) = make_test_shared_state(crate::config::Config::default());
    let id = uuid::Uuid::new_v4();

    state.note_salvaged_reply(id, salvage(id, "the first half of an answer"));

    let out = super::salvaged_reply_if_lost(
        &state,
        id,
        Err(SwarmError::SegmentFailoverExhausted(
            "tail peer gone".into(),
        )),
    );

    let out = out.expect("a failure with something salvaged returns the salvage");
    assert_eq!(out.content, "the first half of an answer");
    assert_eq!(
        out.finish_reason,
        crate::inference::FINISH_REASON_INTERRUPTED,
        "the caller must be able to tell this reply is unfinished"
    );

    // Taken, not copied — a second delivery would double-report the request.
    assert!(state.take_salvaged_reply(id).is_none());
}

/// The control: a failure with nothing generated keeps its error.
///
/// This is the half that makes the change safe. The error carries the class,
/// the hint and the peer attribution; replacing it with an empty `200` would be
/// gotcha #433's lie pointing the other way — a failure dressed as a reply.
#[test]
fn a_failure_with_nothing_generated_keeps_its_error() {
    use crate::error::SwarmError;

    let (state, _tmp) = make_test_shared_state(crate::config::Config::default());
    let id = uuid::Uuid::new_v4();

    // Nothing recorded at all.
    let out = super::salvaged_reply_if_lost(
        &state,
        id,
        Err(SwarmError::SegmentFailoverExhausted("no standby".into())),
    );
    assert!(matches!(out, Err(SwarmError::SegmentFailoverExhausted(_))));

    // And an empty reply is refused at the recording end, so it can never
    // become a salvage later.
    state.note_salvaged_reply(id, salvage(id, ""));
    assert!(
        state.take_salvaged_reply(id).is_none(),
        "an empty salvage is not a salvage"
    );
}

/// A successful reply is never replaced, even when a salvage happens to exist.
///
/// The first attempt can fail and record a partial while the retry succeeds in
/// full; the complete answer must win.
#[test]
fn a_successful_reply_is_never_replaced_by_a_salvage() {
    let (state, _tmp) = make_test_shared_state(crate::config::Config::default());
    let id = uuid::Uuid::new_v4();

    state.note_salvaged_reply(id, salvage(id, "half an answer"));

    let mut complete = salvage(id, "the whole answer");
    complete.finish_reason = "stop".to_string();

    let out = super::salvaged_reply_if_lost(&state, id, Ok(complete))
        .expect("an Ok is returned untouched");
    assert_eq!(out.content, "the whole answer");
    assert_eq!(out.finish_reason, "stop");
}

/// Both attempts can salvage; the one that got further is the useful one.
#[test]
fn the_longer_of_two_salvaged_attempts_is_the_one_kept() {
    let (state, _tmp) = make_test_shared_state(crate::config::Config::default());
    let id = uuid::Uuid::new_v4();

    state.note_salvaged_reply(id, salvage(id, "twelve tokens in"));
    state.note_salvaged_reply(id, salvage(id, "four"));
    assert_eq!(
        state.take_salvaged_reply(id).unwrap().content,
        "twelve tokens in",
        "a shorter second attempt must not overwrite a longer first one"
    );

    // ...and in the other order, so this is about length rather than arrival.
    state.note_salvaged_reply(id, salvage(id, "four"));
    state.note_salvaged_reply(id, salvage(id, "twelve tokens in"));
    assert_eq!(
        state.take_salvaged_reply(id).unwrap().content,
        "twelve tokens in"
    );
}

/// A salvage is per-request state and is released with the rest of it.
///
/// Left behind, it would be handed to nobody and held for the daemon's life —
/// the leak `release_request_state` exists to prevent.
#[test]
fn a_salvage_is_released_with_the_rest_of_the_requests_state() {
    let (state, _tmp) = make_test_shared_state(crate::config::Config::default());
    let id = uuid::Uuid::new_v4();

    state.note_salvaged_reply(id, salvage(id, "something"));
    state.release_request_state(&id);
    assert!(state.take_salvaged_reply(id).is_none());
}

/// Which failures may keep their partial reply at all.
#[test]
fn only_an_unstreamed_reply_with_tokens_may_be_salvaged() {
    use crate::inference::pipeline::distributed::may_salvage;

    assert!(
        may_salvage(false, &[1, 2, 3]),
        "the reported case: not streamed, tokens generated, all of it discarded"
    );
    assert!(
        !may_salvage(false, &[]),
        "nothing generated — the error is the better answer"
    );
    assert!(
        !may_salvage(true, &[1, 2, 3]),
        "a streamed reply already reached the client, and turning this into an \
         Ok would make the OpenAI encoder re-emit the whole reply (gotcha #414)"
    );
    assert!(!may_salvage(true, &[]));
}

fn salvage(request_id: uuid::Uuid, content: &str) -> super::InferenceOutput {
    super::InferenceOutput {
        request_id,
        content: content.to_string(),
        reasoning: None,
        prompt_tokens: 7,
        cached_prompt_tokens: None,
        completion_tokens: content.split_whitespace().count() as u32,
        finish_reason: crate::inference::FINISH_REASON_INTERRUPTED.to_string(),
        session_id: None,
        token_logprobs: Vec::new(),
        matched_stop_sequence: None,
        trace: None,
    }
}

/// A second re-plan is earned by a peer that refused promptly, and by nothing
/// else.
///
/// Measured on the live node 2026-09-16 (request `9e601e66`, Qwen2.5-14B, of
/// which this node holds 1 of 16 shards): the first attempt spent 135.6 s on a
/// peer that took the work and went silent, the re-plan was handed to a peer
/// that refused the whole model for memory in 1.6 s, and the request then had
/// no attempt left. The scheduler rung that produced that second plan logs
/// "a peer may refuse and the request will re-plan" — a promise nothing kept.
///
/// The three terms are asserted separately because each rules out a different
/// way this could go wrong: retrying our own worker's identical wording,
/// looping on a peer that was never barred, and turning "one wasted timeout"
/// into two.
#[test]
fn only_a_prompt_peer_refusal_earns_a_second_replan() {
    use crate::error::SwarmError;
    use std::time::Duration;

    let refused = SwarmError::ServiceUnavailable(
        "qwen2.5-14b-instruct-q4-k-m needs about 10362 MB of memory".into(),
    );
    let quick = Duration::from_millis(1636);

    // The measured case: a remote segment, an explicit refusal, one round trip.
    assert!(super::a_further_replan_is_earned(
        &refused, true, quick, false
    ));

    // The same wording from OUR OWN worker, with no remote segment in the
    // attempt. `remote_peer_could_not_serve`'s own doc requires this pairing —
    // without it a local memory refusal would re-plan into itself.
    assert!(!super::a_further_replan_is_earned(
        &refused, false, quick, false
    ));

    // A refusal is only cheap if it actually was. This is the term that stops
    // "one wasted timeout" becoming "N wasted timeouts" — the risk
    // `docs/FUTURE_WORK_ARCHIVE.md` § "Per-request holder blacklist on retry" names as
    // the cost of going past a single retry.
    assert!(!super::a_further_replan_is_earned(
        &refused,
        true,
        Duration::from_secs(135),
        false
    ));

    // A peer that went silent is retryable ONCE, by `should_retry_after`, but
    // never earns the extra attempt: waiting out a second deadline is exactly
    // what the budget exists to prevent.
    let silent = SwarmError::PeerUnresponsive(
        "remote-generate timed out waiting for token (first=true)".into(),
    );
    assert!(super::should_retry_after(&silent, true, false, false));
    assert!(!super::a_further_replan_is_earned(
        &silent, true, quick, false
    ));
}

/// A chain of fast refusals, each a fact the next plan reads, is followed to
/// the route the facts allow (#446). Gemma 4 31B on 2026-11-12, a 4,304-token
/// prompt: the whole-model peer refused (0.2 s), the split after it was refused
/// by the same peer (0.7 s), the next by another (0.6 s) — and with only two
/// re-plans the request failed 2.2 s in, with the fourth plan never tried.
#[test]
fn a_chain_of_fast_refusals_is_planned_through_to_the_cap() {
    use crate::error::SwarmError;
    use std::time::Duration;

    let refused = SwarmError::ServiceUnavailable(
        "Not enough free memory on this node for a 4304-token prompt".into(),
    );
    let fast = [
        Duration::from_millis(224),
        Duration::from_millis(742),
        Duration::from_millis(631),
    ];
    // Each of the measured refusals earns the next plan: the third earns the
    // fourth attempt, which two re-plans never reached.
    for (replans, took) in fast.iter().enumerate() {
        assert!(
            super::another_replan_is_due(replans as u32, &refused, true, *took, false),
            "re-plan {} after a {took:?} refusal",
            replans + 1
        );
    }
    // The cap still ends it: a peer that refuses every plan quickly costs
    // MAX_REPLANS round trips, never an unbounded walk.
    let quick = Duration::from_millis(600);
    for replans in 0..super::MAX_REPLANS {
        assert!(super::another_replan_is_due(
            replans, &refused, true, quick, false
        ));
    }
    assert!(!super::another_replan_is_due(
        super::MAX_REPLANS,
        &refused,
        true,
        quick,
        false
    ));

    // A slow failure gets the one unconditional re-plan and nothing after it,
    // however many re-plans the cap would allow.
    let silent = SwarmError::PeerUnresponsive(
        "remote-generate timed out waiting for token (first=true)".into(),
    );
    let deadline = Duration::from_secs(600);
    assert!(super::another_replan_is_due(
        0, &silent, true, deadline, false
    ));
    assert!(!super::another_replan_is_due(
        1, &silent, true, deadline, false
    ));
    assert!(!super::another_replan_is_due(
        1, &refused, true, deadline, false
    ));
    // Our own worker's identical wording earns nothing past the first.
    assert!(!super::another_replan_is_due(
        1, &refused, false, quick, false
    ));
}

/// A refusal that says how much would fit earns the plan that reads it, though
/// the attempt around it was slow (#768): Qwen3.6 35B on 2026-12-26, a peer's
/// "10 of the 11 layers" after 60 s spent at the computer asked to lead. The
/// same answer twice is not new, silence still earns nothing, and the cap holds.
#[test]
fn a_slow_refusal_that_said_what_fits_is_planned_with_it() {
    use crate::daemon::state::PeerPromptFit;
    use crate::error::SwarmError;
    use std::time::Duration;

    let refused = SwarmError::ServiceUnavailable(
        "computer 9594e1ffaa2d8156 has room to load 10 of the 11 layers of the model it was \
         asked for, from layer 21"
            .into(),
    );
    let slow = Duration::from_millis(59_867);
    let (state, _dir) = make_test_shared_state(crate::config::Config::default());
    let request = uuid::Uuid::new_v4();
    let peer = crate::types::NodeId([9; 32]);
    let said = |layers| PeerPromptFit {
        from: 21,
        layers,
        counted: swarmllm_types::LayersCounted::Loading,
    };
    let mut before = state.peer_prompt_fits(request);
    let mut taught_by = |layers: Option<u32>| {
        if let Some(layers) = layers {
            state.note_peer_prompt_refusal(request, &peer, said(layers));
        }
        let now = state.peer_prompt_fits(request);
        let taught = now != before;
        before = now;
        taught
    };

    let first = taught_by(Some(10));
    assert!(first && super::another_replan_is_due(1, &refused, true, slow, first));
    let again = taught_by(Some(10));
    assert!(!super::another_replan_is_due(
        2, &refused, true, slow, again
    ));
    let tighter = taught_by(Some(7));
    assert!(super::another_replan_is_due(
        2, &refused, true, slow, tighter
    ));
    assert!(!super::another_replan_is_due(
        super::MAX_REPLANS,
        &refused,
        true,
        slow,
        true
    ));

    let nothing_said = taught_by(None);
    let silent = SwarmError::PeerUnresponsive("timed out waiting for token (first=true)".into());
    assert!(!super::another_replan_is_due(
        1,
        &silent,
        true,
        slow,
        nothing_said
    ));
    assert!(!super::another_replan_is_due(1, &silent, true, slow, true));
}

/// A request's peers are told it is over once, when it is over (#238): one
/// `CancelInference` per peer any attempt ran a segment on, this node never,
/// and nothing for a second call — the record is taken. A peer serving a
/// segment is told nothing else, and kept the conversation's cache while its
/// timers allowed (report #005).
#[tokio::test]
async fn a_finished_request_tells_each_of_its_peers_once() {
    use crate::types::{NetworkCommand, NodeId, SwarmMessage};
    let (state, _temp) = make_test_shared_state(crate::config::Config::default());
    let (a, b) = (NodeId([0xA1; 32]), NodeId([0xB2; 32]));
    state.peer_id_map.insert(a.clone(), vec![1, 2, 3]);
    state.peer_id_map.insert(b.clone(), vec![4, 5, 6]);
    let me = state.identity.node_id().clone();
    // Resolvable, so only the exclusion keeps this node from being told.
    state.peer_id_map.insert(me.clone(), vec![9, 9, 9]);
    let rid = uuid::Uuid::new_v4();
    // Two attempts: the first ran on a and here, the retry on b and a.
    state.note_request_peers(rid, [a.clone(), me]);
    state.note_request_peers(rid, [b.clone(), a.clone()]);

    let (tx, mut rx) = mpsc::channel(8);
    super::distributed_exec::release_request_on_peers(&state, &tx, rid, None);
    let mut told = Vec::new();
    while let Ok(cmd) = rx.try_recv() {
        match cmd {
            NetworkCommand::SendDirectMessage {
                target_peer_bytes,
                message: SwarmMessage::CancelInference(c),
                ..
            } => {
                assert_eq!(c.request_id, rid);
                told.push(target_peer_bytes);
            }
            other => panic!("unexpected command {other:?}"),
        }
    }
    told.sort();
    assert_eq!(
        told,
        vec![vec![1, 2, 3], vec![4, 5, 6]],
        "each peer once, never this node"
    );

    super::distributed_exec::release_request_on_peers(&state, &tx, rid, None);
    assert!(rx.try_recv().is_err(), "told once: the record was taken");
}

/// What `continuation_after` continues, and what it leaves ended (FUTURE_WORK
/// #236). A reply under way whose machine failed in a way another route could
/// answer is continued from what its reader received — and never when nothing
/// was sent, the caller left, the budget is spent, the cap is reached, or the
/// failure is one no route fixes.
#[test]
fn a_reply_under_way_is_continued_only_when_another_route_could_answer() {
    use super::continuation_after;
    use crate::error::SwarmError;
    use crate::types::ReplyContinuation;
    let sent = || ReplyContinuation {
        text: "The capital of".into(),
        tokens: 4,
    };
    let went_silent = || {
        Err(SwarmError::PeerUnresponsive(
            "timed out waiting for token".into(),
        ))
    };
    let refused = || {
        Err(SwarmError::ServiceUnavailable(
            "Not enough free memory on this node to continue this conversation".into(),
        ))
    };

    assert_eq!(
        continuation_after(&went_silent(), sent(), true, false, 0, 64),
        Some(sent())
    );
    assert_eq!(
        continuation_after(&refused(), sent(), true, false, 0, 64),
        Some(sent())
    );
    assert!(
        continuation_after(
            &Err(SwarmError::ReplyTruncated("3 of 9".into())),
            sent(),
            true,
            false,
            0,
            64
        )
        .is_some(),
        "tokens lost in transit: continuing from what the reader saw is exactly right"
    );
    assert!(
        continuation_after(
            &Err(SwarmError::LocalMemoryUnavailable("ours".into())),
            sent(),
            false,
            false,
            0,
            64
        )
        .is_some(),
        "our own memory refusing mid-reply re-plans onto peers"
    );

    // Nothing left to resume from, or nobody to resume for.
    let nothing = ReplyContinuation::default();
    assert!(continuation_after(&went_silent(), nothing, true, false, 0, 64).is_none());
    assert!(continuation_after(&went_silent(), sent(), true, true, 0, 64).is_none());
    assert!(
        continuation_after(&went_silent(), sent(), true, false, 0, 4).is_none(),
        "budget spent"
    );
    assert!(continuation_after(
        &went_silent(),
        sent(),
        true,
        false,
        super::MAX_CONTINUATIONS,
        64
    )
    .is_none());
    // A failure no route fixes, a peer's word with no peer in the plan, and success.
    assert!(continuation_after(
        &Err(SwarmError::Validation("bad".into())),
        sent(),
        true,
        false,
        0,
        64
    )
    .is_none());
    assert!(continuation_after(&refused(), sent(), false, false, 0, 64).is_none());
    assert!(
        continuation_after(
            &Err(SwarmError::LongerThanPeerServes("8192".into())),
            sent(),
            true,
            false,
            0,
            64
        )
        .is_none(),
        "a continuation is longer still"
    );
}

/// The token channel records text the reader was HANDED — and nothing that
/// failed to reach it, or a continuation would resume past words never shown.
#[tokio::test]
async fn the_token_channel_records_only_what_reached_the_reader() {
    use super::types::{StreamingTokenEvent, StreamingTokenTx};
    let trace = std::sync::Arc::new(crate::inference::trace::RequestTrace::new(
        uuid::Uuid::new_v4(),
        "m",
        "chat",
    ));
    let (tx, mut rx) = StreamingTokenTx::channel(1);
    let tx = tx.with_trace(trace.clone());
    let ev = |t: &str| StreamingTokenEvent {
        text: t.into(),
        finish_reason: None,
        matched_stop_sequence: None,
    };
    tx.send(ev("Paris")).await.unwrap();
    assert!(
        tx.try_send(ev(" is")).is_err(),
        "fixture: the one slot is full"
    );
    let _ = rx.recv().await;
    tx.try_send(ev(" big")).unwrap();
    let so_far = trace.streamed_so_far();
    assert_eq!(so_far.text, "Paris big");
    assert_eq!(so_far.tokens, 2);

    // Gone when the request finishes: a finished reply is continued no more.
    trace.mark_finished(crate::inference::trace::Outcome::Ok, 0, 0);
    assert_eq!(
        trace.streamed_so_far(),
        crate::types::ReplyContinuation::default()
    );
}

/// Field report 2026-10-15: Qwen3-Embedding-0.6B was offered as a chat model,
/// streamed one word for 30 s and was logged as an error with no tokens. A
/// model whose header here names a pooling type is refused before it is
/// queued, in words that say what it is.
#[tokio::test]
async fn an_embedding_model_is_refused_before_it_is_queued() {
    let (mut router, _cmd_tx, _temp) = make_test_router(crate::config::Config::default());
    let model = ModelId("qwen3-embedding-0.6b-q8-0".into());
    router
        .shared_state
        .model_registry
        .register_manifest(crate::types::ModelManifest {
            id: model.clone(),
            name: "Qwen3 Embedding 0.6B".into(),
            architecture: crate::types::ModelArchitecture::Qwen2,
            num_layers: 28,
            num_params_billions: 0.6,
            quantization: crate::types::Quantization::Q8_0,
            total_size_bytes: 1,
            shard_count: 0,
            shards: vec![],
            tokenizer_hash: [0u8; 32],
            manifest_hash: [0u8; 32],
            publisher: crate::types::NodeId([0u8; 32]),
            publish_date: chrono::Utc::now(),
            license: "apache-2.0".into(),
            mmproj: None,
            context_length: None,
            header: None,
        });
    let state = router.shared_state.clone();
    let header_says = |pooling_type: u32| {
        state.gguf_meta.insert(
            model.clone(),
            crate::inference::split::GgufTensorMeta {
                tensors: Default::default(),
                tensor_data_offset: 0,
                model_name: None,
                head_count: 16,
                head_count_kv: 8,
                block_count: 28,
                embedding_length: 1024,
                head_dim: 128,
                rope_dim: 128,
                rope_freq_base: 1_000_000.0,
                rms_norm_eps: 1e-6,
                expert_count: 0,
                expert_used_count: 0,
                architecture: "qwen3".into(),
                context_length: 32_768,
                pooling_type,
                kv_layout: None,
                unbuilt_part: None,
                turned: false,
                shared_kv_layers: 0,
            },
        );
    };

    header_says(3);
    let (tx, mut rx) = oneshot::channel();
    router.handle_submit(
        make_request_with_model(PriorityTier::Bronze, &model.0),
        tx,
        None,
        None,
    );
    // Answered at once, or not at all: a queued request answers only once it
    // runs, which this test never lets it do.
    let refused = rx
        .try_recv()
        .expect("refused at submission, not queued to run");
    match refused {
        Err(crate::error::SwarmError::Validation(msg)) => {
            assert!(msg.contains("embedding model"), "{msg}")
        }
        other => panic!("expected a 400 naming an embedding model, got {other:?}"),
    }
    assert!(router.queue.is_empty(), "nothing was queued for it");

    // Control: the same model with no pooling type is a chat model and queues.
    header_says(0);
    let (tx, _rx) = oneshot::channel();
    router.handle_submit(
        make_request_with_model(PriorityTier::Bronze, &model.0),
        tx,
        None,
        None,
    );
    assert_eq!(router.queue.len(), 1, "a chat model is queued as before");
}

/// A reply its reader stopped part-way comes back from every coordinator as an
/// `Ok` with what was written so far. Recorded as finished, its length priced
/// the model's next split and its time went into the latency figures; and Stop
/// pressed before the first word showed its reader "Inference failed" (#724).
#[tokio::test]
async fn a_reply_its_reader_stopped_is_not_a_finished_one_nor_a_failure() {
    use crate::inference::trace::{Outcome, RequestTrace};
    use std::sync::atomic::{AtomicBool, Ordering};

    let (state, _temp) = make_test_shared_state(crate::config::Config::default());
    let half = |tokens: u32| -> Result<InferenceOutput, crate::error::SwarmError> {
        Ok(InferenceOutput {
            request_id: uuid::Uuid::new_v4(),
            content: "The tide comes".into(),
            reasoning: None,
            prompt_tokens: 9,
            cached_prompt_tokens: None,
            completion_tokens: tokens,
            finish_reason: "stop".into(),
            session_id: None,
            token_logprobs: vec![],
            matched_stop_sequence: None,
            trace: None,
        })
    };
    let mut events = state.events.activity_tx.subscribe();
    let mut finish =
        async |request: &InferenceRequest,
               output: &Result<InferenceOutput, crate::error::SwarmError>| {
            let trace = std::sync::Arc::new(RequestTrace::new(request.id, "m", "chat"));
            trace.finish_from(request, output);
            state.publish_request_trace(&trace);
            super::finalize_request(&state, None, request, output, None).await;
            let mut told = vec![];
            while let Ok(event) = events.try_recv() {
                told.push(event.kind);
            }
            (trace.snapshot(), told)
        };

    let mut stopped = make_request(PriorityTier::Bronze);
    stopped.cancel = Some(std::sync::Arc::new(AtomicBool::new(true)));
    let (snap, _) = finish(&stopped, &half(3)).await;
    assert_eq!(snap.outcome, Outcome::Cancelled);
    assert_eq!(snap.completion_tokens, 3);
    assert_eq!(
        state.metrics.reply_lengths.expected("m"),
        None,
        "a reply cut at 3 tokens says nothing of how long this model's replies run"
    );
    let (snap, told) = finish(
        &stopped,
        &Err(crate::inference::cancel::request_abandoned()),
    )
    .await;
    assert_eq!(snap.outcome, Outcome::Cancelled);
    assert!(
        !told.contains(&"inference_failed"),
        "the reader who pressed Stop was told that it failed: {told:?}"
    );

    // The controls: a finished reply is one, and a failure is announced.
    let asked = make_request(PriorityTier::Bronze);
    let before = state
        .metrics
        .inference_requests_total
        .load(Ordering::Relaxed);
    let (snap, _) = finish(&asked, &half(3)).await;
    assert_eq!(snap.outcome, Outcome::Ok);
    assert!(state.metrics.reply_lengths.expected("m").is_some());
    assert_eq!(
        state
            .metrics
            .inference_requests_total
            .load(Ordering::Relaxed)
            - before,
        1,
        "one request, counted once"
    );
    let (_, told) = finish(
        &asked,
        &Err(crate::error::SwarmError::Internal("boom".into())),
    )
    .await;
    assert!(told.contains(&"inference_failed"));
}

/// Field report 2026-10-15: a tester pressed Stop after 30 s of output. The
/// node logged `outcome=error tokens=0` and listed the request among its
/// inference failures as "served peer <this node's own id>".
#[tokio::test]
async fn a_request_its_reader_left_is_cancelled_with_what_it_was_shown() {
    use super::types::{StreamingTokenEvent, StreamingTokenTx};
    use crate::inference::trace::{Outcome, RequestTrace};
    use crate::types::{NodeId, PipelineAssignment, PipelineSegment, ShardId};

    // A trace whose reader was shown three tokens.
    let shown_three = || async {
        let trace = std::sync::Arc::new(RequestTrace::new(uuid::Uuid::new_v4(), "m", "chat"));
        let (tx, _rx) = StreamingTokenTx::channel(8);
        let tx = tx.with_trace(trace.clone());
        for text in ["IP", " address", " IP"] {
            tx.send(StreamingTokenEvent {
                text: text.into(),
                finish_reason: None,
                matched_stop_sequence: None,
            })
            .await
            .unwrap();
        }
        trace
    };

    let left = shown_three().await;
    let asked = make_request(PriorityTier::Bronze);
    left.finish_from(&asked, &Err(crate::inference::cancel::request_abandoned()));
    let snap = left.snapshot();
    assert_eq!(
        snap.outcome,
        Outcome::Cancelled,
        "the reader left; nothing failed"
    );
    assert_eq!(snap.completion_tokens, 3, "the tokens the reader was shown");

    let failed = shown_three().await;
    failed.finish_from(
        &asked,
        &Err(crate::error::SwarmError::Internal("boom".into())),
    );
    let snap = failed.snapshot();
    assert!(matches!(snap.outcome, Outcome::Error(_)));
    assert_eq!(
        snap.completion_tokens, 3,
        "a failure still counts what was shown"
    );

    // The failure list: a request its reader left is not on it.
    let (shared_state, _temp) = make_test_shared_state(crate::config::Config::default());
    let request = make_request(PriorityTier::Bronze);
    let boom = crate::error::SwarmError::Internal("boom".into());
    assert!(super::failure_worth_listing(
        &shared_state,
        &request,
        &crate::inference::cancel::request_abandoned(),
        32_821
    )
    .is_none());

    // A plan run here names no peer; one a peer took part in names the peer.
    let me = shared_state.identity.node_id().clone();
    let peer = NodeId([9u8; 32]);
    let plan = |nodes: Vec<NodeId>| PipelineAssignment {
        request_id: request.id,
        segments: nodes
            .into_iter()
            .map(|node_id| PipelineSegment {
                node_id,
                shard_id: ShardId {
                    model_id: request.model_id.clone(),
                    index: 0,
                },
                layer_range: (0, 28),
                fresh_slice: false,
            })
            .collect(),
        standbys: vec![],
        tp_groups: vec![],
        supports_speculative: false,
    };
    shared_state
        .active_pipelines
        .insert(request.id, plan(vec![me.clone()]));
    let listed = super::failure_worth_listing(&shared_state, &request, &boom, 1)
        .expect("a real failure is listed");
    assert_eq!(listed.served_by, None, "this node is not a peer of its own");
    shared_state
        .active_pipelines
        .insert(request.id, plan(vec![me, peer.clone()]));
    let listed = super::failure_worth_listing(&shared_state, &request, &boom, 1).unwrap();
    assert_eq!(listed.served_by, Some(peer.to_string()));
    assert!(
        !listed.peer_may_be_at_fault,
        "our own bug names nobody else"
    );

    // This node's memory refusing its own segment of a split still names the
    // peer it ran through — and is not that peer's doing (field report
    // 2026-10-16: "suspect that peer" for two of this node's refusals).
    let refused = crate::error::SwarmError::LocalMemoryUnavailable(
        "8 layers 40..48 of m need about 3016 MB more than this node has left".into(),
    );
    let listed = super::failure_worth_listing(&shared_state, &request, &refused, 1).unwrap();
    assert_eq!(listed.served_by, Some(peer.to_string()));
    assert!(!listed.peer_may_be_at_fault);
    let silent = crate::error::SwarmError::PeerUnresponsive("went silent".into());
    let listed = super::failure_worth_listing(&shared_state, &request, &silent, 1).unwrap();
    assert!(
        listed.peer_may_be_at_fault,
        "a peer that went silent may be"
    );
}

/// A re-plan's "not enough memory" beside a holder PAUSED for heat (#483 (b)):
/// the 70B's 16 GB laptop was cooling, the other holders' room covered 40 of
/// its 80 layers, and the caller was told retrying would not help. Where the
/// paused holder's layers close the gap it is the holders' moment, said in our
/// words with who and why; where they could not, the shortfall names it.
#[test]
fn a_re_plan_short_while_a_holder_cools_is_the_holders_moment() {
    use crate::error::{HolderPause, HolderRoom, SwarmError};
    let first = || {
        SwarmError::ServiceUnavailable(
            "computer aaaaaaaaaaaaaaaa has room for 40 of the 80 layers asked".into(),
        )
    };
    let re_plan = || SwarmError::SwarmShortOfMemory {
        model_id: "llama".into(),
        room: "the computers holding it have room for about 40 of its 80 layers".into(),
        other_build: String::new(),
    };
    let offered = |paused_holds: u32| crate::daemon::state::OfferedMemory {
        layers: Some(40),
        num_layers: 80,
        holders: vec![
            HolderRoom {
                holder: "aaaaaaaaaaaaaaaa".into(),
                holds: 80,
                room: Some(40),
                room_held_by_other_models: false,
                paused: None,
            },
            HolderRoom {
                holder: "5bfbd36e5bfbd36e".into(),
                holds: paused_holds,
                room: Some(0),
                room_held_by_other_models: false,
                paused: Some(HolderPause::Cooling),
            },
        ],
    };
    let reported =
        super::report_after_a_replan(first(), re_plan(), "llama", Some(offered(80)), true);
    let SwarmError::HoldersDeclined { reason, .. } = &reported else {
        panic!("a cooling holder of all 80 layers is a moment: {reported}");
    };
    assert!(
        reason.contains("5bfbd36e5bfbd36e") && reason.contains("is cooling down"),
        "{reason}"
    );

    // It holds 20: back at work the holders still lack 20 — the swarm's size.
    let reported =
        super::report_after_a_replan(first(), re_plan(), "llama", Some(offered(20)), true);
    // The re-plan's own verdict, which names the paused holder where the
    // scheduler weighed it (`short_of_memory_beside_paused`).
    assert!(
        matches!(reported, SwarmError::SwarmShortOfMemory { .. }),
        "a gap the paused holder could not close: {reported}"
    );
}

/// A re-planned request gives back what its refused attempt holds on this
/// node's workers BEFORE the next attempt runs, never only when the request
/// ends (#562): held, the worker that refused stays in use, cannot be shrunk
/// or replaced for the re-plan, and a peer leading the new plan is refused the
/// same layers beside "the copy a conversation is using here". Read off the
/// loop's own source: between the re-plan's decision and the attempt it starts.
/// Taking the release out turns it red.
#[test]
fn a_re_plan_gives_back_what_the_refused_attempt_held_here_first() {
    let src = include_str!("mod.rs");
    let decided = src
        .find("re-planning with \\\n")
        .expect("the re-plan's log line has moved — follow it");
    let rest = &src[decided..];
    let next_attempt = rest
        .find("output = execute_request(")
        .expect("the re-plan's next attempt");
    let between: String = rest[..next_attempt]
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect();
    assert!(
        between.contains(".release_request_kv(request.id)"),
        "the re-plan starts its next attempt with the refused attempt still holding this node's worker"
    );
}

/// **What a refused load says would fit is read from the refusal's own words**,
/// as their writers write them (2026-12-26). The live case: a Mac sent 12 of
/// Qwen3.6 35B's layers needed 6,076 MB and allowed itself 5,460, so it has
/// room for ten.
#[test]
fn a_refused_load_says_how_many_layers_have_room() {
    use super::{a_worker_had_no_room_to_grow, layers_a_refused_load_has_room_for as room};
    use crate::inference::process_pool::{growth_refusal_words, ram_refusal_words};
    use crate::model::auto_manage::vram::{
        describe_cpu_refusal, describe_experts_refusal, ContextSource, ResidentFootprint,
    };
    const MB: u64 = 1024 * 1024;
    let itemised = |note: &str, budget_mb: u64, in_use_mb: u64| {
        let f = ResidentFootprint {
            weights_bytes: 5775 * MB,
            embedding_bytes: 38 * MB,
            kv_bytes: 12 * MB,
            rope_bytes: 0,
            kv_context: 4096,
            weights_expanded: false,
        };
        let said = describe_cpu_refusal(
            "m",
            &f,
            131_072,
            ContextSource::Override,
            budget_mb,
            note,
            in_use_mb,
        );
        format!("Worker: Service unavailable: {said}")
    };
    // The Mac's words, its budget's note naming other figures on the way.
    let note = "auto-sized to 13107 MB from 16384 MB of RAM; right now 7853 MB of memory is free \
                and SwarmLLM uses at most 70% of that (5460 MB) so loading a model cannot push \
                the machine into swap";
    assert_eq!(room(&itemised(note, 5460, 0), (4, 16)), Some(10));
    // What other models hold has left the memory that is free already.
    assert_eq!(room(&itemised(note, 5460, 3000), (4, 16)), Some(10));
    assert_eq!(room(&itemised(note, 5460, 6000), (4, 16)), Some(10));
    // It is part of a cap on everything together, and so not room.
    let cap = "`resources.max_ram_mb` is 5460 MB";
    assert_eq!(room(&itemised(cap, 5460, 3000), (4, 16)), Some(4));
    assert_eq!(
        room(&itemised("", 5460, 5460), (4, 16)),
        None,
        "no room at all"
    );
    // The shorter words of a spawn with no itemised footprint.
    let short = ram_refusal_words("m", 10_374, 8_890, 0);
    assert_eq!(room(&short, (0, 48)), Some(41));
    // Refused by a hair, or by a figure that rounds to it: fewer than asked.
    assert_eq!(
        room(&ram_refusal_words("m", 1000, 1000, 0), (0, 8)),
        Some(7)
    );
    assert_eq!(room(&ram_refusal_words("m", 1000, 900, 0), (0, 1)), None);
    // A count the peer gave itself is taken as given, for the run it is about.
    let counted = format!("{short} Of layers 4..16 of the model, 9 would load here.");
    assert_eq!(room(&counted, (4, 16)), Some(9));
    assert_eq!(room(&counted, (0, 16)), None);

    // No count to be had: another kind of memory, or no refusal of a load.
    let experts = describe_experts_refusal("m", 9000, 30, 6000, "", 0);
    assert_eq!(room(&experts, (0, 40)), None);
    let grow = growth_refusal_words("m", (0, 16), 5263, 7078);
    assert_eq!(room(&grow, (0, 16)), None);
    assert!(a_worker_had_no_room_to_grow(&grow));
    for other in [
        "Worker: Service unavailable: CUDA_ERROR_OUT_OF_MEMORY",
        "Service unavailable: spawn worker: No such file or directory",
        "Not enough free memory on this node for a 30-token prompt right now",
    ] {
        assert_eq!(room(other, (0, 16)), None, "{other}");
        assert!(!a_worker_had_no_room_to_grow(other), "{other}");
    }
}
