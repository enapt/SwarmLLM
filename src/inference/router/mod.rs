//! Inference router: owns the request queue, priority/tier gating,
//! multi-turn KV cache bookkeeping, and batch-vs-single dispatch.
//!
//! The router event loop lives in this file. Per-path execution (local
//! batched, distributed batched, per-request) lives in sibling modules.

mod batch;
mod distributed_exec;
mod local_exec;
pub(in crate::inference) mod picture_reader;
mod spot_check;
#[cfg(test)]
mod tests;
mod types;

use std::collections::BinaryHeap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use tokio::sync::{mpsc, watch};

use crate::credit::priority;
use crate::daemon::SharedState;
use crate::error::SwarmError;
use crate::inference::kv_cache::KvCacheManager;
use crate::types::{InferenceRequest, NetworkCommand, SwarmMessage};

use batch::execute_batch;
use distributed_exec::{execute_request, finalize_request};
use types::{deliver_result, QueuedRequest};

pub use types::{
    InferenceOutput, InferenceResultTx, PromptCounts, RouterCommand, StreamingTokenEvent,
    StreamingTokenRx, StreamingTokenTx, TokenLogProbEntry,
};

/// What a failed request leaves in the diagnostics' list of recent failures,
/// or `None` when nothing failed: its reader left
/// (`cancel::is_request_abandoned`) — pressed Stop, closed the tab. A tester
/// who stopped a reply after 30 s found it listed as an inference failure
/// (field report 2026-10-15).
///
/// The serving peer is the single most useful field: it is what separates
/// "this node is broken" from "one peer is broken", a distinction we have
/// repeatedly had to reconstruct by correlating two machines' logs. Read from
/// `active_pipelines`, so asked before `finalize_request` clears it: the first
/// segment a PEER ran, absent when every segment ran here. The plan's first
/// segment alone named this node as the "peer" of a local request.
///
/// Whether that peer can have caused it is the penalty's answer
/// (`failure_is_penalty_worthy`), not a second reading of the error: a split
/// whose LOCAL segment was refused for memory still names the peer it ran
/// through, and the diagnostics told a tester to "suspect that peer" for two of
/// this node's own refusals (field report 2026-10-16).
pub(crate) fn failure_worth_listing(
    shared_state: &crate::daemon::SharedState,
    request: &crate::types::InferenceRequest,
    err: &SwarmError,
    elapsed_ms: u64,
) -> Option<crate::daemon::state::RequestFailure> {
    if crate::inference::cancel::reader_left(request, Some(err)) {
        return None;
    }
    let me = shared_state.identity.node_id();
    let served_by = shared_state
        .active_pipelines
        .get(&request.id)
        .and_then(|a| {
            a.segments
                .iter()
                .find(|s| &s.node_id != me)
                .map(|s| s.node_id.to_string())
        });
    let peer_may_be_at_fault =
        distributed_exec::failure_is_penalty_worthy(err, served_by.is_some());
    Some(crate::daemon::state::RequestFailure {
        at: chrono::Utc::now(),
        request_id: request.id.to_string(),
        model: request.model_id.0.clone(),
        served_by,
        peer_may_be_at_fault,
        error: err.to_string(),
        elapsed_ms,
    })
}

/// Did a REMOTE peer tell us it could not serve the request?
///
/// A peer whose model worker is dead, cannot be spawned, or dropped the
/// connection reports `ServiceUnavailable` — "this server cannot serve" — which
/// is exactly the case where another holder should be tried. It was treated as
/// terminal, so a single peer with a broken worker failed every request routed
/// to it. Observed live: `Service unavailable: spawn worker: No such file or
/// directory` from a third-party node, `assemblies=1`, no second attempt.
///
/// Deliberately NOT part of [`is_transient_remote_failure`]: the same wording
/// arises when OUR OWN worker fails, and retrying that just fails twice. The
/// caller pairs this with evidence that a remote segment was actually involved.
fn remote_peer_could_not_serve(err: &SwarmError) -> bool {
    matches!(err, SwarmError::ServiceUnavailable(_))
        || message_means_peer_cannot_serve(&err.to_string())
}

/// String-level half of [`remote_peer_could_not_serve`].
///
/// A peer's failure reaches us as text on the wire, not as a typed error, so
/// the coordinator matches on the message when deciding to bar that peer from
/// the retry. Both sides go through this one predicate so the retry decision
/// and the blacklist cannot disagree about what counts.
pub(crate) fn message_means_peer_cannot_serve(msg: &str) -> bool {
    msg.contains("Service unavailable")
}

/// [`is_transient_remote_failure`] for tests outside this module.
///
/// The pipeline's own tests assert that a failure it constructs is one the
/// router will retry — which is the whole point of carrying the cause into the
/// message, and cannot be checked from inside `router` because that is not
/// where the message is built.
#[cfg(test)]
pub(crate) fn is_transient_remote_failure_for_test(err: &SwarmError) -> bool {
    is_transient_remote_failure(err)
}

/// Classify a router error as a transient remote failure that warrants a
/// single retry with a fresh pipeline assembly.
///
/// Targets:
/// - "peer never acknowledged" — RR_ACK_TIMEOUT_SECS sweep fired
///   (libp2p rr silent-drop or peer died without TCP RST).
/// - "remote-generate timed out" — first-token wait exceeded.
/// - "OutboundFailure" — explicit libp2p delivery failure.
///
/// On retry the scheduler re-runs from scratch. A peer that actually *died*
/// leaves `connected_node_ids` and so is not selected again.
///
/// That guarantee is weaker for a holder reachable only through a relay
/// (NETWORKING_PLAN §4 Phase 1 tier): it was never in `connected_node_ids` to
/// begin with, so a stale-but-unexpired relay route can see the same holder
/// re-picked. Acceptable as it stands — a relayed holder carries a latency
/// penalty so any directly-connected holder outranks it, and when it is the
/// *only* holder of a shard, retrying it is better than failing outright.
///
/// A **missing-shard** error also qualifies, for a different reason. It is not
/// transient in itself — that holder really does not have the data — but the
/// pipeline path both retracts the stale claim AND blacklists the holder for
/// this request id before returning, so by the time we retry the routing input
/// has been corrected and the scheduler must pick someone else.
///
/// The blacklist is what makes the retry actually work. Retraction alone is
/// futile: the DHT still advertises the holder, so the retry's assembly —
/// especially one that waits for DHT results — re-learns the claim and picks
/// the same dead peer. Observed live 2026-07-26 doing exactly that, failing
/// twice with the identical error. If nothing else can serve the shard the
/// retry fails with "no node available", which is the accurate message.
fn is_transient_remote_failure(err: &SwarmError) -> bool {
    let msg = err.to_string();
    msg.contains("never acknowledged")
        || msg.contains("silent drop")
        || msg.contains("remote-generate timed out")
        || msg.contains("OutboundFailure")
        || crate::inference::pipeline::remote_error_means_missing_shard(&msg)
}

/// Did a peer take the work and then say nothing inside a deadline sized for
/// it? The TYPE, not the wording — [`SwarmError::PeerUnresponsive`] is raised
/// by the ACK sweep, the first-token wait and the per-segment result deadline
/// (`pipeline/local.rs::segment_timeout_error`), and only the first two
/// happened to use words [`is_transient_remote_failure`] matches. The third
/// reached the router as a 503 with no retry — on the speculative verify
/// rounds, which propagate it straight here with no failover of their own.
///
/// Safe to retry only because every producer of the variant now bars the
/// silent peer from this request first (`blacklist_holder_for_request`), so
/// the re-plan cannot pick it again and wait the same deadline twice — the
/// pairing `is_transient_remote_failure`'s doc calls "what makes the retry
/// actually work". Paired by the caller with evidence that a remote segment
/// was involved, like [`remote_peer_could_not_serve`], since the variant can
/// come back reclassified off the wire.
fn peer_went_silent(err: &SwarmError) -> bool {
    matches!(err, SwarmError::PeerUnresponsive(_))
}

/// Did a segment run out of machines to try?
///
/// [`SwarmError::SegmentFailoverExhausted`] is what a pipeline returns when a
/// remote segment failed and no standby covering its layer range was left. It
/// is retryable for the same reason a missing-shard error is: the failover path
/// blacklists every node it tried before returning, so the retry's assembly
/// cannot re-pick them and must produce a different plan or none at all.
///
/// **This is the error single-peer delegation actually produces**, which is why
/// its absence mattered. Both delegation shapes — a whole model handed to one
/// peer, and the boomerang's middle segment — are assembled with no standby by
/// design, on the stated reasoning that "the retry in `dispatch_single`
/// re-routes, and this node still holds every layer, so the request can always
/// come home". The retry existed; this error was not on its list. Observed live
/// on v0.3.153: two concurrent requests whose delegated peer disconnected
/// 96 seconds in, the local node sitting in the same candidate list with full
/// coverage, and no retry line in the log for either (gotcha #456).
///
/// Paired with evidence that a remote segment was involved, like
/// [`remote_peer_could_not_serve`]: a purely local pipeline that exhausted its
/// standbys has nothing new to route to.
fn segment_ran_out_of_machines(err: &SwarmError) -> bool {
    matches!(err, SwarmError::SegmentFailoverExhausted(_))
}

/// Did THIS node's own memory refuse to load the model?
///
/// Retryable with no remote segment involved, unlike every other local
/// failure — and the reason is the same one that makes retrying the others
/// pointless. A dead worker or a failed spawn re-plans to the identical route
/// and fails identically; retrying an exhausted resource is the amplification
/// pattern behind most metastable failures (retry storms account for over half
/// of them), so a blanket retry here would be a regression, not a fix.
///
/// What makes this one different is that the re-plan is given a fact it did not
/// have: `SharedState::note_local_memory_refusal` records the loader's verdict,
/// and `local_can_hold_every_layer` lets it outrank both estimates. The second
/// plan therefore CANNOT hand this node the whole model, so the retry never
/// re-attempts the load that just failed — it is a failover, and it puts no
/// further load on the memory that ran out.
///
/// This is Kubernetes' queueing-hint rule in miniature: an unschedulable pod is
/// requeued on an event that could change the answer, not on a timer. Ours is
/// the event.
pub(crate) fn local_memory_refused_the_load(err: &SwarmError) -> bool {
    matches!(err, SwarmError::LocalMemoryUnavailable(_))
}

/// Did the peer running the whole model refuse the conversation as longer than
/// the context IT serves, below the model's own (#111)?
///
/// Retryable for the same reason a peer's memory refusal is: the producer
/// (`remote_generate::longer_than_this_peer_serves`) bars that peer from this
/// request first, so the re-plan is handed a fact and cannot come back to it —
/// and a refusal at the MODEL's limit never takes this variant, so a request no
/// machine could serve is not re-planned for nothing.
fn peer_serves_shorter_context(err: &SwarmError) -> bool {
    matches!(err, SwarmError::LongerThanPeerServes(_))
}

/// Did a PEER turn this attempt down — say, with a reason, that it would not
/// serve it? [`remote_peer_could_not_serve`] with the evidence its doc asks for
/// (a remote segment took part), and never our own loader's refusal, which has
/// its own variant and its own report.
fn a_peer_declined(err: &SwarmError, used_remote_segment: bool) -> bool {
    used_remote_segment && !local_memory_refused_the_load(err) && remote_peer_could_not_serve(err)
}

/// Is this failure one the caller should hear if the re-plan after it finds
/// nothing better? The single answer for the dispatch loop's ONE slot: our own
/// memory shortfall, a peer's context limit (#111), a peer that said no
/// (#218), or a peer that took the request and went silent (#430 (c)). Pure,
/// so the rule is testable without building a router.
fn a_refusal_the_caller_should_hear(err: &SwarmError, used_remote_segment: bool) -> bool {
    local_memory_refused_the_load(err)
        || peer_serves_shorter_context(err)
        || a_peer_declined(err, used_remote_segment)
        || (used_remote_segment && peer_went_silent(err))
}

/// A holder's refusal in its own words: the text after the innermost
/// "Service unavailable: " — the marker [`message_means_peer_cannot_serve`]
/// reads. The wrappers a refusal collects on its way here ("Segment failover
/// exhausted: … (last failure: Worker: …)") tell the caller nothing, and the
/// closing bracket such a wrapper leaves unmatched is dropped with them.
fn refusal_in_the_holders_words(err: &SwarmError) -> String {
    const MARKER: &str = "Service unavailable: ";
    let msg = err.to_string();
    let words = msg
        .rfind(MARKER)
        .map_or(msg.as_str(), |at| &msg[at + MARKER.len()..])
        .trim();
    let unmatched = words.matches(')').count() > words.matches('(').count();
    words
        .strip_suffix(')')
        .filter(|_| unmatched)
        .unwrap_or(words)
        .trim()
        .to_string()
}

/// A holder's refusal as the CALLER hears it — the forward's half of #483 (b)
/// E. A refusal arriving at a forward carries the peer's own words, and where
/// it speaks of "this node" or "this computer" it describes the PEER to its
/// own owner: "this node's budget allows 22120 MB … Raise
/// `resources.max_ram_mb`", "need about 330 MB more than this node has left —
/// another holder will have to take that part", "free memory on this node".
/// A caller read the Australian computer's setting as theirs to raise
/// (2026-11-20). Those are told in OUR words with the figures they carry (the
/// layers it was sent, how many would load, the prompt it had no room for);
/// the peer's own go to the log. What a peer addresses to whoever asked — "this
/// machine is cooling down", "… and yours shares 0" — passes as it is: every
/// such refusal speaks of "this machine" (`dispatch::peer_work_refusal` and its
/// siblings, `SwarmUse::peer_refusal`). Prior art: Kubernetes' scheduler words
/// an unplaceable pod's failure itself, never a kubelet's advice to its
/// operator — E's rule for the up-front refusal (`PeerRefusal::in_our_words`).
/// The figures are read from our own writers' fixed phrasing, as
/// `error::reclassify_flattened_error` reads `SwarmError`'s prefixes.
fn holders_refusal_for_the_caller(words: &str) -> String {
    if !(words.contains("this node") || words.contains("this computer")) {
        return words.to_string();
    }
    // `process_pool::peer_load_refusal` / a load's refusal at the forward.
    if let Some((from, end, fit)) = layers_that_would_load(words) {
        let asked = end.saturating_sub(from);
        return if fit == 0 {
            format!(
                "it has no room to load the {asked} layers of the model it was sent, from layer \
                 {from}"
            )
        } else {
            format!(
                "it has room to load {fit} of the {asked} layers of the model it was sent, from \
                 layer {from}"
            )
        };
    }
    // `model_worker::prompt_refusal_message`: its conversation memory.
    if let Some(tokens) = number_after(words, "Not enough free memory on this node for a ")
        .filter(|_| words.contains("-token prompt"))
    {
        let mut told = format!("it has no room for this {tokens}-token conversation");
        if words.contains(" right now") {
            told.push_str(" while its memory is in use; try again in a moment");
        } else if let Some(fits) = number_after(words, "up to about ") {
            told.push_str(&format!(
                " — it takes conversations of up to about {fits} tokens"
            ));
        }
        return told;
    }
    // `ModelProcessPool::grow_worker`: a range it could not add.
    if let Some((from, end)) = layer_range_after(words, " layers ") {
        return format!(
            "it has no room left to load layers {from}..{end} of the model it was sent"
        );
    }
    // `process_pool::ram_refusal_words` alone: a load refused at the forward.
    if words.contains("this node's budget") {
        return "it has no room in its memory to load the part of the model it was sent".into();
    }
    "it could not take the part of the model it was sent; its reason is in this computer's log"
        .into()
}

/// The number at the start of `text` past `marker`.
fn number_after(text: &str, marker: &str) -> Option<u32> {
    let rest = &text[text.find(marker)? + marker.len()..];
    let digits = rest.chars().take_while(char::is_ascii_digit).count();
    rest[..digits].parse().ok()
}

/// `a..b` at the start of `text` past `marker`.
fn layer_range_after(text: &str, marker: &str) -> Option<(u32, u32)> {
    let rest = &text[text.find(marker)? + marker.len()..];
    let (from, rest) = rest.split_once("..")?;
    let from = from.parse().ok()?;
    let digits = rest.chars().take_while(char::is_ascii_digit).count();
    Some((from, rest[..digits].parse().ok()?))
}

/// "Of layers a..b of the model, n would load here." — the closing sentence of
/// a load's refusal (`process_pool::peer_load_refusal`).
fn layers_that_would_load(text: &str) -> Option<(u32, u32, u32)> {
    let (from, end) = layer_range_after(text, "Of layers ")?;
    let fit = number_after(text, " of the model, ")?;
    text.contains(" would load here")
        .then_some((from, end, fit))
}

/// The number that ends `text` before `marker`.
fn number_before(text: &str, marker: &str) -> Option<u32> {
    let before = &text[..text.find(marker)?];
    let digits = before
        .bytes()
        .rev()
        .take_while(|b| b.is_ascii_digit())
        .count();
    before[before.len() - digits..].parse().ok()
}

/// How many of the `asked` layers a peer that refused to LOAD them at their
/// forward has room for, from the figures its refusal carries — `None` where
/// the words are no such refusal, name no figure, or leave room for none.
///
/// A refusal asked for up front states the count; one met at the forward is an
/// error's text, and says what the load needs, what the budget allows and what
/// is in use (`process_pool::ram_refusal_words`, `vram::describe_cpu_refusal`).
/// Where the budget's note says what is free "right now", that is the figure it
/// allowed (`vram::RamBudget::limiting_figure`) and what is in use has left it
/// already; otherwise the figure is the cap on everything together. The shorter
/// words carry no note and are read as the cap, the smaller room of the two.
/// The layers take the room in proportion, rounded down and always fewer than
/// were refused. A load whose memory is the EXPERTS' of some layers on a card
/// (`vram::describe_experts_refusal`) is not in proportion to the layers.
pub(crate) fn layers_a_refused_load_has_room_for(words: &str, asked: (u32, u32)) -> Option<u32> {
    let width = asked.1.saturating_sub(asked.0);
    let fit = match layers_that_would_load(words) {
        Some((from, end, fit)) if (from, end) == asked => fit,
        Some(_) => return None,
        None => {
            if !words.contains(" MB of memory") || words.contains(" for the experts of ") {
                return None;
            }
            let needed = number_after(words, "needs about ").filter(|&mb| mb > 0)?;
            let allowed = number_after(words, "budget allows ")?;
            let in_use = number_before(words, " MB is already in use")?;
            let room = if words.contains("; right now ") {
                u64::from(allowed)
            } else {
                u64::from(allowed.saturating_sub(in_use))
            };
            u32::try_from(u64::from(width) * room / u64::from(needed)).unwrap_or(u32::MAX)
        }
    };
    Some(fit.min(width.saturating_sub(1))).filter(|&fit| fit > 0)
}

/// Did a peer refuse to ADD a range to the worker it already runs
/// (`ModelProcessPool::grow_worker`)? It names what the range needs, never how
/// much is left, so the one count it bears out is what that worker holds.
pub(crate) fn a_worker_had_no_room_to_grow(words: &str) -> bool {
    words.contains(" MB more than this node has left")
}

/// What the caller hears when a re-plan after a refusal failed too — `first`
/// is our own memory shortfall, a peer's context limit, or a peer that said no.
///
/// A re-plan's answer the caller can act on (a 4xx) wins over a PEER's refusal:
/// typically this node's worker refusing at ITS limit, whose advice to raise
/// `max_seq_len_override` here is then correct. Our own memory shortfall is
/// always reported: it names the footprint, the budget and what to raise.
///
/// A peer that said no (#218) is reported as what it was — the re-plan, with
/// that peer barred, can only describe a search the caller never asked for,
/// and its coverage walk said the peer "has gone". Where the refused plan had
/// gone past the memory the holders OFFER (`offered`), the swarm has no room
/// for this model and retrying will not find any: `SwarmShortOfMemory`, with
/// their figure — unless a holder short of room is running another model that
/// has not given its memory back yet (`HolderRoom::short_while_busy`, #479),
/// which is a moment, not a size. Otherwise the holders were there and declined, usually for
/// memory they will have again: `HoldersDeclined`, in the last one's words —
/// the re-plan's own `SwarmShortOfMemory` included, which weighs the refusing
/// holder at what fit that one prompt. A re-plan that failed some OTHER way
/// (a peer went silent) is a different failure and is reported as itself.
///
/// **A peer that went silent and was the only route is reported as silent**
/// (#430 (c), 2026-11-11). Every producer of `PeerUnresponsive` bars the
/// silent peer from the request, so a re-plan with no one else to ask found
/// "no reachable node holds layers 0-63" and the caller was told the model
/// had GONE — of a computer still connected, which had held the request for
/// ten minutes reading a 4,110-token prompt (2026-11-08). Its own error says
/// what happened: it took the request and no reply arrived in time.
///
/// **A re-plan held to refusals that counted the layers that LOAD is the
/// swarm's room** (`refusals_counted_loads`, from
/// `SharedState::peer_refusals_counted_loads`; #483 (b) E, 2026-11-20). Such a
/// refusal states the size of the room a load gets on that computer, not a
/// moment of this prompt's, so the re-plan's own "not enough memory in the
/// swarm" is the answer — the one the first plan gives once it prices that
/// computer as its load does (#483 (b) D1) — unless a holder was short while
/// another model's worker held its memory (#479). Llama 3.3 70B: the
/// Australian card could load 54 of the 60 layers asked, nobody else held
/// 25-28, and the caller was handed that computer's advice to raise ITS
/// `resources.max_ram_mb` under "turned it down … try again in a few
/// minutes", where the re-plan had found that no chain of the computers
/// holding the model fits (2026-11-20).
pub(crate) fn report_after_a_replan(
    first: SwarmError,
    later: SwarmError,
    model_id: &str,
    offered: Option<crate::daemon::state::OfferedMemory>,
    refusals_counted_loads: bool,
) -> SwarmError {
    let later_is_actionable = crate::error::classify_error(&later).0.is_client_error();
    if local_memory_refused_the_load(&first) {
        return first;
    }
    if peer_serves_shorter_context(&first) {
        return if later_is_actionable { later } else { first };
    }
    // A peer said no. Our own loader refusing the re-plan names a shortfall on
    // THIS machine, which its owner can act on — that, or a 4xx, is the answer.
    if later_is_actionable || local_memory_refused_the_load(&later) {
        return later;
    }
    let declined_again = message_means_peer_cannot_serve(&later.to_string());
    // The re-plan's own "short of memory" (`scheduler::short_of_memory`) is
    // no route too: it weighs the refusing holder at what fit THIS prompt as
    // it was asked — a peer that refused the prompt up front is held to its
    // `layers_that_fit`, 0 on a busy moment — never at what it could ever
    // hold. Read as itself, one peer's moment told the caller the swarm could
    // never run the model and that retrying would not help (2026-10-22: the
    // next request, 10 s later, ran).
    let no_route = matches!(
        later,
        SwarmError::ModelIncompleteInSwarm { .. }
            | SwarmError::ModelPartialInSwarm { .. }
            | SwarmError::InsufficientCapacity(_)
            | SwarmError::SwarmShortOfMemory { .. }
    );
    if peer_went_silent(&first) {
        return if no_route { first } else { later };
    }
    if !(declined_again || no_route) {
        return later;
    }
    // Busy (#479) or paused for heat or an update with layers that would close
    // the gap (#483 (b)): the room may be back in minutes.
    let a_holder_was_busy = offered
        .as_ref()
        .is_some_and(|o| crate::error::room_short_for_a_moment(o.layers, o.num_layers, &o.holders));
    if refusals_counted_loads
        && !a_holder_was_busy
        && matches!(later, SwarmError::SwarmShortOfMemory { .. })
    {
        return later;
    }
    // Offers that add up to the whole model say the room exists and no route
    // lined it up — not that the swarm lacks it — so that refusal is reported
    // as the holders declining, which a later attempt may get past. So is a
    // shortfall at a holder whose memory another model's worker holds and does
    // not give way yet (#479): a 70B was refused "room for about 73 of its 80
    // layers … trying again won't help" 19 s after that holder served another
    // model, and the next ask, 69 s later, planned 80 layers there and ran.
    // So is a holder of the model paused for heat or an update whose layers
    // would close the gap (#483 (b)): a 70B was told "trying again won't help"
    // while the laptop holding half of it cooled.
    let paused = offered
        .as_ref()
        .and_then(|o| crate::error::describe_paused_holders(o.num_layers, &o.holders));
    let short = offered.filter(|o| {
        o.layers.is_none_or(|layers| layers < o.num_layers)
            && !crate::error::room_short_for_a_moment(o.layers, o.num_layers, &o.holders)
    });
    match short {
        Some(o) => SwarmError::SwarmShortOfMemory {
            model_id: model_id.to_string(),
            room: crate::error::describe_room_by_holder(o.layers, o.num_layers, &o.holders),
            other_build: String::new(),
        },
        None => SwarmError::HoldersDeclined {
            model_id: model_id.to_string(),
            reason: paused.unwrap_or_else(|| {
                let theirs =
                    refusal_in_the_holders_words(if declined_again { &later } else { &first });
                let ours = holders_refusal_for_the_caller(&theirs);
                if ours != theirs {
                    tracing::info!(
                        model = model_id,
                        peer_said = %theirs,
                        told = %ours,
                        "DIAG: a holder's refusal, worded for its own owner — the caller is told \
                         it in ours"
                    );
                }
                ours
            }),
            other_build: String::new(),
        },
    }
}

/// May this failed attempt be run again through a freshly assembled pipeline?
///
/// The single answer, so the four terms can be tested rather than only read.
/// Each one is here because leaving it out produced a real fault:
///
/// - **The client is still there.** A cancelled request would send the same
///   prompt through a fresh pipeline for nobody (gotcha #445).
/// - **Nothing has reached the client yet.** A retry restarts generation from
///   the prompt, so on a streamed reply it appends a second attempt to a
///   partial first one and the reader watches the answer begin again. `ttft_ms`
///   is stamped by `TracedTokenSender` on the first event carrying actual text,
///   which is exactly "output has left this node" — a terminal empty event does
///   not set it and a non-streaming request never does.
/// - **The failure is one a different route could answer.**
/// - **A remote segment was actually involved**, for the two classes whose
///   wording or shape our own worker can also produce.
fn should_retry_after(
    err: &SwarmError,
    used_remote_segment: bool,
    cancelled: bool,
    already_streamed: bool,
) -> bool {
    if cancelled || already_streamed {
        return false;
    }
    is_transient_remote_failure(err)
        || local_memory_refused_the_load(err)
        || (used_remote_segment
            && (remote_peer_could_not_serve(err)
                || segment_ran_out_of_machines(err)
                || peer_went_silent(err)
                || peer_serves_shorter_context(err)))
}

/// How many times one request may be re-planned onto a different route.
///
/// The first re-plan has been unconditional for as long as the retry has
/// existed. The second is here for a shape measured on the live node
/// (2026-09-16, request `9e601e66`, Qwen2.5-14B — a model this node holds 1 of
/// 16 shards of, so every route for it is somebody else's):
///
/// - attempt 1 waited **135.6 s** on a peer that took the work and went silent;
/// - the re-plan hit the scheduler's last capacity rung, which deliberately
///   routes past what the peers advertised and says so — *"a peer may refuse and
///   the request will re-plan"* — and handed one peer all 48 layers;
/// - that peer refused it for memory in **1.6 s**;
/// - there was no attempt 3, so the promise in that log line was empty and the
///   user got a 137 s 503 quoting a memory shortfall, having never been told the
///   real problem was that nobody free was holding the weights.
///
/// Past the first, every re-plan is paid for by the attempt before it
/// ([`another_replan_is_due`]): a peer said what it could not take, in about a
/// round trip, and the next plan reads what it said. One fact can need more
/// than one plan to use. Gemma 4 31B on 2026-11-12 (#446), a 4,304-token
/// prompt: the computer handed the whole model refused it (0.2 s, held to 59
/// layers), the split that followed was refused up front by the same computer
/// (45 layers fit, 0.7 s) and the next by the one in Italy (19 from layer 1,
/// 0.6 s). The request then had no attempt left, 2.2 s in, with a route those
/// three answers allowed. Five lets a chain of such answers reach it; a slow
/// failure that taught nothing still earns no second re-plan, so no request
/// waits out a second deadline on silence.
///
/// Prior art: Petals' client (`client/config.py`) retries a failed route without
/// a limit by default (`max_retries = None`), backing off 1 s doubling to 60 s
/// and banning a failed server for 15 s. Its retries are blind and slow by
/// design; ours carry a fact each and are fast, so a bound a little past what a
/// measured request needed is enough, and backing off would only delay a plan
/// the facts already allow.
const MAX_REPLANS: u32 = 5;

/// How many times one reply may be continued after its machine failed
/// mid-stream (`continuation_after`). Each continuation re-reads the whole
/// conversation so far, so a reply whose every route fails is ended after two
/// rather than walked around the swarm.
const MAX_CONTINUATIONS: u32 = 2;

/// Should a reply that has already reached its reader, and then failed, be
/// CONTINUED on a fresh route (FUTURE_WORK #236)? The single answer, pure so
/// the rule is testable without a router; returns what the continuation
/// resumes from.
///
/// A re-plan restarts from the prompt, so `should_retry_after` refuses one once
/// text has been streamed — the reader would watch the answer begin again. A
/// continuation resumes from exactly what the reader received instead
/// (Petals replays a failed server's input history to its replacement; vLLM
/// recomputes a preempted sequence from its tokens). It takes the failures a
/// different route could answer — the classes `should_retry_after` re-plans —
/// and one more: a reply that lost tokens in transit, where continuing from
/// what the reader saw is exactly right. A peer's context limit is not one of
/// them: the continuation is longer still.
fn continuation_after(
    output: &Result<InferenceOutput, SwarmError>,
    streamed: crate::types::ReplyContinuation,
    used_remote_segment: bool,
    cancelled: bool,
    continuations: u32,
    max_tokens: u32,
) -> Option<crate::types::ReplyContinuation> {
    let Err(err) = output else {
        return None;
    };
    if cancelled || continuations >= MAX_CONTINUATIONS || streamed.text.is_empty() {
        return None;
    }
    if streamed.tokens >= max_tokens {
        // The reply reached its budget: there is nothing left to continue.
        return None;
    }
    let another_route_could_answer = is_transient_remote_failure(err)
        || local_memory_refused_the_load(err)
        || matches!(err, SwarmError::ReplyTruncated(_))
        || (used_remote_segment
            && (remote_peer_could_not_serve(err)
                || segment_ran_out_of_machines(err)
                || peer_went_silent(err)));
    another_route_could_answer.then_some(streamed)
}

/// A refusal that arrives this fast cost a round trip, not a deadline.
///
/// Peer round-trips on this swarm run 0.6–1.7 s and the measured refusal took
/// 1.6 s, while every way of waiting for a peer that says nothing is an order of
/// magnitude above it — the ACK fast-fail is 10–90 s and the first-token wait
/// starts at two minutes. So this separates "the peer answered promptly, with a
/// reason" from "the peer went quiet", which is what the extra attempt turns on.
const A_REFUSAL_THIS_FAST_COSTS_NOTHING_TO_RETRY: std::time::Duration =
    std::time::Duration::from_secs(5);

/// May a request that has already been re-planned once be re-planned again?
///
/// [`should_retry_after`] has already said the failure is retryable at all; this
/// asks the narrower question of whether ANOTHER attempt is worth the user's
/// time. Pure, so the rule is testable without building a router.
///
/// Three conditions, all load-bearing:
///
/// 1. **A remote segment was involved.** `remote_peer_could_not_serve` matches
///    `ServiceUnavailable`, and our OWN worker raises that wording too — the
///    predicate's own doc says it must be paired with this evidence or a local
///    failure retries pointlessly.
/// 2. **The peer said so, explicitly.** An outright refusal means we learned a
///    fact, and every site that produces one bars that peer from this request
///    first (`blacklist_holder_for_request` in `pipeline/remote_generate.rs`), so
///    the next plan cannot come straight back to it. Without that pairing this
///    would loop. `docs/FUTURE_WORK_ARCHIVE.md` § "Per-request holder blacklist on
///    retry" named exactly that blacklist as the precondition for going past one
///    retry; it exists now, which is what makes this safe.
/// 3. **It said so cheaply, or said something new.** The same entry's warning
///    about going past one retry is that "one wasted timeout" becomes "N wasted
///    timeouts". So a slow failure that taught nothing earns nothing. One that
///    left a new answer to "how much fits you" (`taught`, read off
///    `SharedState::peer_prompt_fits`) earns the plan that reads it, whatever
///    the attempt around it took: Qwen3.6 35B on 2026-12-26 handed its second
///    plan to a computer that led it for 60 s and gave it back, a peer then
///    said in 0.36 s that 10 of its 11 layers fit, and the request ended there
///    (#768). An answer only ever tightens, so the same one cannot be new twice.
///
/// Prior art: Kubernetes' scheduler puts an unschedulable pod back in its queue
/// when an event could change the verdict (QueueingHint, KEP-4247), however
/// long the last attempt took. A/B `SWARMLLM_SLOW_REFUSAL=ends`.
fn a_further_replan_is_earned(
    err: &SwarmError,
    used_remote_segment: bool,
    attempt_took: std::time::Duration,
    taught: bool,
) -> bool {
    used_remote_segment
        && (remote_peer_could_not_serve(err) || peer_serves_shorter_context(err))
        && (taught || attempt_took < A_REFUSAL_THIS_FAST_COSTS_NOTHING_TO_RETRY)
}

/// `SWARMLLM_SLOW_REFUSAL=ends`: a refusal earns a further re-plan by its speed
/// alone, for A/B inside one binary.
fn a_slow_refusal_ends_the_request() -> bool {
    static ENDS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENDS.get_or_init(|| std::env::var("SWARMLLM_SLOW_REFUSAL").as_deref() == Ok("ends"))
}

/// May a request that failed with `err` after `replans` re-plans be planned
/// again? The cap and the earning rule in one place, so the loop cannot read
/// one without the other: the first re-plan is unconditional, as it always
/// has been; every later one must be earned ([`a_further_replan_is_earned`]);
/// none past [`MAX_REPLANS`]. Whether the failure is retryable at all is
/// [`should_retry_after`]'s question, asked beside this one.
fn another_replan_is_due(
    replans: u32,
    err: &SwarmError,
    used_remote_segment: bool,
    attempt_took: std::time::Duration,
    taught: bool,
) -> bool {
    replans < MAX_REPLANS
        && (replans == 0
            || a_further_replan_is_earned(err, used_remote_segment, attempt_took, taught))
}

/// A refusal for want of room, with the name of another build of the same model
/// there is room for (`PipelineScheduler::another_build_with_a_route`, #791): "retrying will not
/// help" is no answer while the same model runs under another name. Any other
/// outcome is handed back as it came. On every path that ends a request, after
/// [`salvaged_reply_if_lost`].
pub(super) async fn naming_a_build_with_room(
    shared: &Arc<SharedState>,
    output: Result<InferenceOutput, SwarmError>,
    request: &InferenceRequest,
) -> Result<InferenceOutput, SwarmError> {
    let mut refused = match output {
        Ok(reply) => return Ok(reply),
        Err(refused) => refused,
    };
    let (SwarmError::SwarmShortOfMemory {
        model_id,
        room: said,
        other_build,
    }
    | SwarmError::HoldersDeclined {
        model_id,
        reason: said,
        other_build,
    }) = &mut refused
    else {
        return Err(refused);
    };
    let planner = crate::inference::scheduler::PipelineScheduler::new(shared.clone());
    let (model_id, request_id, keep) = (
        crate::types::ModelId(model_id.clone()),
        request.id,
        request.keep,
    );
    let found = tokio::task::spawn_blocking(move || {
        planner.another_build_with_a_route(&model_id, request_id, keep)
    })
    .await;
    if let Ok(Some(build)) = found {
        let stop = if said.ends_with('.') { "" } else { "." };
        *other_build = format!(
            "{stop} {build} is the same model, and the computers holding it offer room for it."
        );
    }
    Err(refused)
}

/// Hand back the work a definitively-failed request had already done.
///
/// Called at the one point per dispatch path where the attempt is over — after
/// the retry in [`InferenceRouter::dispatch_single`], and after the single
/// attempt on the batched path, which has no retry. Ordering matters both ways:
/// before this, a retry may still produce a complete answer and must be
/// preferred; after it, `release_request_state` clears the salvage along with
/// every other per-request map.
///
/// **Only a failure is ever replaced.** An `Ok` is returned untouched, and a
/// failure with nothing salvaged keeps its error — `note_salvaged_reply`
/// refuses an empty reply, so reaching a salvage means real tokens were
/// generated and delivered to nobody.
///
/// Report #028: a 4m43s reply on a 14B died when its tail peer's connection
/// dropped, and every token was discarded. The retry is still the first answer
/// to that — a complete reply beats a truncated one — but when it fails too,
/// what was generated is strictly better than nothing.
pub(super) fn salvaged_reply_if_lost(
    shared_state: &SharedState,
    request_id: uuid::Uuid,
    output: Result<InferenceOutput, SwarmError>,
) -> Result<InferenceOutput, SwarmError> {
    let Err(err) = output else {
        return output;
    };
    match shared_state.take_salvaged_reply(request_id) {
        Some(salvaged) => {
            tracing::warn!(
                request_id = %request_id,
                error = %err,
                completion_tokens = salvaged.completion_tokens,
                finish_reason = %salvaged.finish_reason,
                "DIAG: returning the partial reply of a request that could not be completed"
            );
            Ok(salvaged)
        }
        None => Err(err),
    }
}

/// Whether a request must be refused for want of credit.
///
/// `balance` is `None` when the wallet could not be read, which is a different
/// fact from a balance of zero and must never be reported as one. The whole
/// reason this is a function rather than three conditions inline is that the
/// unknown case is the one an author reaches for `unwrap_or(0)` on, and that
/// substitution is invisible at the call site: it picks the most damaging value
/// the wallet could hold and then states it back to the user as their balance.
///
/// The contract is the spec's, unchanged since the router was written —
/// *"Credit errors: degrade priority tier, never block"*. Degrading the tier on
/// an unread balance is sanctioned; refusing the request on one is not.
pub(crate) fn refuse_for_insufficient_credit(
    is_local: bool,
    balance: Option<i64>,
    floor: i64,
) -> bool {
    !is_local && floor != 0 && balance.is_some_and(|b| b < floor)
}

const KV_CACHE_CLEANUP_INTERVAL_SECS: u64 = 30;
/// Maximum depth of the inference request queue. Requests are rejected with 503 when full.
const MAX_QUEUE_DEPTH: usize = 512;
/// TTL for the cached network credit percentile used in priority tiering.
/// The raw scan is O(n) over peer_credit_balances; at high request rates on
/// a swarm with thousands of peers this becomes an expensive per-submit cost
/// on the single-threaded router task. Priority tier is quantized
/// (Bronze/Silver/Gold/Platinum) so sub-second staleness has no observable
/// effect on scheduling.
const PERCENTILE_CACHE_TTL_MS: u128 = 500;

/// The InferenceRouter is the brain of distributed inference.
///
/// It receives inference requests, places them in a priority queue,
/// assembles pipelines using the scheduler, and kicks off execution.
///
/// When `max_batch_size > 1`, compatible requests (same model) are
/// grouped into batches and executed together — sharing the model lock
/// for local inference to reduce contention.
pub struct InferenceRouter {
    shared_state: Arc<SharedState>,
    command_rx: mpsc::Receiver<RouterCommand>,
    network_tx: mpsc::Sender<NetworkCommand>,
    shutdown_rx: watch::Receiver<bool>,
    queue: BinaryHeap<QueuedRequest>,
    scheduler: crate::inference::scheduler::PipelineScheduler,
    kv_cache: KvCacheManager,
    max_concurrent: usize,
    active_count: Arc<AtomicUsize>,
    /// Notify used to wake the drain loop when a new request is queued,
    /// replacing the fixed 50ms polling interval.
    queue_notify: Arc<tokio::sync::Notify>,
    max_batch_size: usize,
    batch_timeout: std::time::Duration,
    /// Sender for spawned tasks to send commands back to the router (e.g., KV-cache updates).
    self_tx: mpsc::Sender<RouterCommand>,
    config_watch_rx: watch::Receiver<crate::config::OperationalParams>,
}

impl InferenceRouter {
    pub fn new(
        shared_state: Arc<SharedState>,
        command_rx: mpsc::Receiver<RouterCommand>,
        command_tx: mpsc::Sender<RouterCommand>,
        network_tx: mpsc::Sender<NetworkCommand>,
        shutdown_rx: watch::Receiver<bool>,
    ) -> Self {
        let kv_cache_ttl = std::time::Duration::from_secs(
            shared_state
                .config
                .inference
                .kv_cache_ttl_secs
                .unwrap_or(crate::inference::process_pool::DEFAULT_KV_CACHE_TTL_SECS),
        );
        let live = shared_state.cfg();
        let max_concurrent = live.inference.max_concurrent_requests as usize;
        let max_batch_size = (live.inference.max_batch_size as usize).max(1);
        let batch_timeout = std::time::Duration::from_millis(live.inference.batch_timeout_ms);
        let mut kv_cache = KvCacheManager::new(kv_cache_ttl);

        // Restore persisted multi-turn sessions from previous run
        match kv_cache.restore_from_db(&shared_state.db) {
            Ok(count) if count > 0 => {
                tracing::info!(count, "Restored KV-cache sessions from previous run");
            }
            Err(e) => {
                tracing::warn!(error = %e, "Failed to restore KV-cache sessions");
            }
            _ => {}
        }

        let config_watch_rx = shared_state.config_watch_rx();
        Self {
            shared_state: shared_state.clone(),
            command_rx,
            network_tx,
            shutdown_rx,
            queue: BinaryHeap::new(),
            scheduler: crate::inference::scheduler::PipelineScheduler::new(shared_state),
            kv_cache,
            max_concurrent,
            active_count: Arc::new(AtomicUsize::new(0)),
            queue_notify: Arc::new(tokio::sync::Notify::new()),
            max_batch_size,
            batch_timeout,
            self_tx: command_tx,
            config_watch_rx,
        }
    }

    /// Run the router event loop.
    pub async fn run(mut self) -> Result<(), SwarmError> {
        tracing::info!(
            max_batch_size = self.max_batch_size,
            batch_timeout_ms = self.batch_timeout.as_millis() as u64,
            "InferenceRouter running"
        );

        // KV-cache cleanup interval
        let mut cache_cleanup = tokio::time::interval(std::time::Duration::from_secs(
            KV_CACHE_CLEANUP_INTERVAL_SECS,
        ));
        cache_cleanup.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

        loop {
            tokio::select! {
                _ = self.shutdown_rx.changed() => {
                    if *self.shutdown_rx.borrow() {
                        tracing::info!("InferenceRouter shutting down");
                        // Persist multi-turn sessions for next startup
                        let privacy_mode = self.shared_state.cfg().inference.privacy_mode;
                        match self.kv_cache.save_to_db(&self.shared_state.db, privacy_mode) {
                            Ok(count) => {
                                tracing::info!(count, "Saved KV-cache sessions for next startup");
                            }
                            Err(e) => {
                                tracing::warn!(error = %e, "Failed to persist KV-cache sessions");
                            }
                        }
                        break;
                    }
                }
                cmd = self.command_rx.recv() => {
                    match cmd {
                        Some(RouterCommand::Submit { request, result_tx }) => {
                            self.handle_submit(request, result_tx, None, None);
                            self.drain_queue().await;
                        }
                        Some(RouterCommand::StreamSubmit { request, result_tx, token_tx }) => {
                            self.handle_submit(request, result_tx, Some(token_tx), None);
                            self.drain_queue().await;
                        }
                        Some(RouterCommand::Replan { request, result_tx, token_tx, trace }) => {
                            self.handle_submit(request, result_tx, token_tx, Some(trace));
                            self.drain_queue().await;
                        }
                        Some(RouterCommand::NetworkMessage(msg)) => {
                            self.handle_network_message(*msg).await;
                        }
                        Some(RouterCommand::UpdateCacheTokens { session_id, total_tokens, prompt }) => {
                            if let Some(internal_id) = self.kv_cache.get_internal_id(&session_id) {
                                self.kv_cache.update_cached_tokens(&internal_id, total_tokens);
                                self.kv_cache.update_cached_prompt(&internal_id, prompt);
                                tracing::debug!(
                                    session_id,
                                    total_tokens,
                                    "Updated multi-turn KV-cache token count"
                                );
                            }
                        }
                        None => {
                            tracing::info!("Command channel closed, shutting down");
                            break;
                        }
                    }
                }
                _ = self.queue_notify.notified() => {
                    self.drain_queue().await;
                }
                _ = self.config_watch_rx.changed() => {
                    let params = self.config_watch_rx.borrow().clone();
                    let new_max = params.max_concurrent_requests as usize;
                    let new_batch = (params.max_batch_size as usize).max(1);
                    // Idle-session lifetime. Every expiry check reads the value
                    // live, so a shortened timeout starts reclaiming existing
                    // sessions rather than only future ones.
                    let new_session_ttl =
                        std::time::Duration::from_secs(params.session_timeout_secs);
                    if self.kv_cache.ttl() != new_session_ttl {
                        tracing::info!(
                            old_session_timeout_secs = self.kv_cache.ttl().as_secs(),
                            new_session_timeout_secs = params.session_timeout_secs,
                            "Hot-reloaded KV-cache session timeout"
                        );
                        self.kv_cache.set_ttl(new_session_ttl);
                    }
                    // Batching waits this long for a second request before
                    // giving up and running alone, so it is the setting a user
                    // reaches for when replies feel laggy — it has to move.
                    let new_timeout = std::time::Duration::from_millis(params.batch_timeout_ms);
                    if new_timeout != self.batch_timeout {
                        tracing::info!(
                            old_batch_timeout_ms = self.batch_timeout.as_millis() as u64,
                            new_batch_timeout_ms = params.batch_timeout_ms,
                            "Hot-reloaded batch timeout"
                        );
                        self.batch_timeout = new_timeout;
                    }
                    if new_max != self.max_concurrent || new_batch != self.max_batch_size {
                        tracing::info!(
                            old_max_concurrent = self.max_concurrent,
                            new_max_concurrent = new_max,
                            old_max_batch = self.max_batch_size,
                            new_max_batch = new_batch,
                            "Hot-reloaded inference router config"
                        );
                        self.max_concurrent = new_max;
                        self.max_batch_size = new_batch;
                    }
                }
                _ = cache_cleanup.tick() => {
                    let expired = self.kv_cache.cleanup_expired();
                    if expired > 0 {
                        tracing::debug!(expired, "Cleaned up expired KV-cache sessions");
                    }
                    // Also clean up per-request tensor KV-caches
                    let tensor_expired = self.shared_state.kv_cache_store.cleanup_expired();
                    if tensor_expired > 0 {
                        tracing::debug!(tensor_expired, "Cleaned up expired per-request KV-caches");
                    }
                    // KV occupancy of the DISTRIBUTED path's store, in bytes.
                    //
                    // This store holds caches for tensor forwards this node
                    // serves on behalf of peers. Local inference runs in a
                    // worker subprocess with its OWN store, reported separately
                    // as `DIAG: worker KV-cache occupancy` — a single node
                    // answering its own requests leaves THIS one empty.
                    //
                    // Process RSS cannot substitute for either: the reservation
                    // is zeroed pages the OS backs lazily, so a 4x change in
                    // reserved bytes moved RSS ~5% when measured, and in both
                    // directions (see `docs/FUTURE_WORK.md`). Skipped entirely
                    // when nothing is cached, so an idle node logs nothing.
                    let occ = self.shared_state.kv_cache_store.occupancy();
                    if occ.entries > 0 {
                        tracing::debug!(
                            entries = occ.entries,
                            allocated_mb = occ.allocated_bytes / 1_000_000,
                            used_mb = occ.used_bytes / 1_000_000,
                            utilisation_pct = (occ.utilisation() * 100.0).round() as u64,
                            tokens = occ.tokens,
                            "DIAG: distributed-path KV-cache occupancy"
                        );
                    }
                }
            }
        }

        Ok(())
    }

    /// Handle a new inference submission.
    ///
    /// Checks credit balance / priority tier before queueing.
    fn handle_submit(
        &mut self,
        request: InferenceRequest,
        result_tx: InferenceResultTx,
        token_tx: Option<StreamingTokenTx>,
        // The trace of an attempt this node already made outside the router
        // (`RouterCommand::Replan`) — continued, never replaced.
        continues: Option<std::sync::Arc<crate::inference::trace::RequestTrace>>,
    ) {
        // Calculate priority tier from credit balance and network percentile.
        // Per spec: "Credit errors: degrade priority tier, never block"
        //
        // `None` means the balance could not be READ, which is not the same
        // fact as a balance of zero and must not be reported as one. tokio's
        // `RwLock` is writer-fair, so `try_read` fails whenever a writer is
        // merely queued — an inbound credit gossip transaction, a penalty, an
        // escrow expiry — and a wallet holding plenty is then indistinguishable
        // from an empty one for the length of that tick.
        let balance_read: Option<i64> = self
            .shared_state
            .credits
            .credit_balance
            .try_read()
            .ok()
            .map(|bal| bal.balance);
        // Degrading the tier on an unread balance is what the spec line above
        // sanctions, so ranking an unknown as the lowest is fair. Refusing the
        // request on one is the half it forbids — see the floor check below.
        let balance = balance_read.unwrap_or(0);

        // Compute network percentile from peer credit balances, cached at the
        // module-level PERCENTILE_CACHE_TTL_MS interval.
        //
        // R138: don't hold `credit_percentile_cache.lock()` across the
        // DashMap iter — `peer_credit_balances` can hold thousands of
        // entries and other router tasks racing to read the cached
        // percentile would all block behind this synchronous mutex while
        // the iter runs. Three-phase pattern instead: peek under lock
        // (hot fresh-cache path stays one acquire), drop lock + run
        // iter, re-acquire + write under lock. Two concurrent stale-
        // cache callers may both recompute (last-write-wins) but
        // neither blocks the other on the iter.
        let network_percentile = {
            let now = std::time::Instant::now();
            // Phase 1 — peek.
            {
                let cache = self.shared_state.credits.credit_percentile_cache.lock();
                if now.duration_since(cache.0).as_millis() < PERCENTILE_CACHE_TTL_MS {
                    let cached = cache.1;
                    drop(cache);
                    cached
                } else {
                    drop(cache);
                    // Phase 2 — iter outside the lock.
                    let mut count = 0u32;
                    let mut below = 0u32;
                    for entry in self.shared_state.credits.peer_credit_balances.iter() {
                        count += 1;
                        if *entry.value() < balance {
                            below += 1;
                        }
                    }
                    let pct = if count == 0 {
                        0.5
                    } else {
                        below as f32 / count as f32
                    };
                    // Phase 3 — re-lock and write. The post-iter timestamp
                    // is used so a fast follower that races us into the
                    // stale branch and finishes its own iter after ours
                    // ends up overwriting with its own (slightly fresher)
                    // value — fine for cache semantics.
                    let mut cache = self.shared_state.credits.credit_percentile_cache.lock();
                    *cache = (std::time::Instant::now(), pct);
                    pct
                }
            }
        };

        let priority = priority::calculate_tier(balance, network_percentile);

        // Enforce minimum balance for inference requests.
        // Nodes below the floor must contribute (host shards, serve inference) before consuming.
        // Local API requests use NodeId([0;32]) as sentinel — always allow those from localhost.
        let is_local = request.requester == crate::types::NodeId([0u8; 32]);
        if refuse_for_insufficient_credit(
            is_local,
            balance_read,
            crate::credit::ledger::MIN_BALANCE_FOR_INFERENCE,
        ) {
            tracing::warn!(
                balance,
                min = crate::credit::ledger::MIN_BALANCE_FOR_INFERENCE,
                requester = %request.requester,
                "Inference request rejected — balance below minimum"
            );
            let send_res = result_tx.send(Err(SwarmError::InsufficientCredits {
                balance,
                required: crate::credit::ledger::MIN_BALANCE_FOR_INFERENCE,
            }));
            if send_res.is_err() {
                tracing::debug!(
                    requester = %request.requester,
                    "Credit-rejection error not delivered (oneshot receiver dropped)"
                );
            }
            return;
        }

        let mut adjusted_request = request;
        adjusted_request.priority = priority;

        // Track per-model request count for popularity-based prune scoring.
        // Only track models in the registry to prevent unbounded map growth from
        // cloud-proxied model names, typos, or other arbitrary strings.
        if self
            .shared_state
            .model_registry
            .get_manifest(&adjusted_request.model_id)
            .is_some()
        {
            self.shared_state
                .models
                .model_request_counts
                .entry(adjusted_request.model_id.clone())
                .or_insert_with(|| std::sync::atomic::AtomicU64::new(0))
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }

        // Validate model exists (check registry, split_models, and loaded model)
        {
            let has_manifest = self
                .shared_state
                .model_registry
                .get_manifest(&adjusted_request.model_id)
                .is_some();
            let has_split = self
                .shared_state
                .has_split_model(&adjusted_request.model_id);
            let has_loaded = {
                let model_loaded = self
                    .shared_state
                    .model_loaded
                    .load(std::sync::atomic::Ordering::Relaxed);
                if model_loaded {
                    // Check if the loaded model matches the requested model
                    if let Ok(info) = self.shared_state.loaded_model_info.try_read() {
                        info.as_ref()
                            .map(|i| i.name == adjusted_request.model_id.0)
                            .unwrap_or(false)
                    } else {
                        true // Can't read, assume ok
                    }
                } else {
                    false
                }
            };
            if !has_manifest && !has_split && !has_loaded {
                let _ = result_tx.send(Err(self
                    .shared_state
                    .model_registry
                    .model_not_found_error(&adjusted_request.model_id)));
                return;
            }
        }

        // A model this build will not run to write replies — an embedding
        // model, or a family it has no loader for — is refused before it is
        // queued, when this node holds its header. Unrefused, an embedding
        // model streamed one word for 30 s and was then logged as an error
        // (field report 2026-10-15). Without a header here the loader refuses
        // it on whichever node is asked to load it.
        if let Some(refusal) = self.shared_state.refused_model(&adjusted_request.model_id) {
            let _ = result_tx.send(Err(refusal.into_error()));
            return;
        }

        // Reject when queue is full to prevent memory exhaustion from request flooding.
        // max_concurrent gates execution slots; this caps the waiting queue depth.
        if self.queue.len() >= MAX_QUEUE_DEPTH {
            tracing::warn!(
                queue_len = self.queue.len(),
                "Inference queue full — rejecting request"
            );
            let send_res = result_tx.send(Err(crate::error::SwarmError::ServiceUnavailable(
                "Inference queue is full. Please try again later.".to_string(),
            )));
            if send_res.is_err() {
                tracing::debug!(
                    request_id = %adjusted_request.id,
                    "Queue-full error not delivered (oneshot receiver dropped)"
                );
            }
            return;
        }

        tracing::info!(
            request_id = %adjusted_request.id,
            model = %adjusted_request.model_id,
            priority = ?adjusted_request.priority,
            "Queued inference request"
        );

        // Trace starts at admission, so `queue_ms` measures real user-visible
        // wait rather than time since dispatch. Attaching it to the token
        // channel is what stamps TTFT — every emit path funnels through there.
        //
        // A request handed over after an attempt here keeps that attempt's
        // trace: its route then names both, and it is published once.
        let trace = continues.unwrap_or_else(|| {
            std::sync::Arc::new(crate::inference::trace::RequestTrace::new(
                adjusted_request.id,
                adjusted_request.model_id.to_string(),
                "chat",
            ))
        });
        let token_tx = token_tx.map(|tx| tx.with_trace(trace.clone()));

        self.queue.push(QueuedRequest {
            request: adjusted_request,
            result_tx,
            token_tx,
            trace,
        });

        // Wake the drain loop immediately instead of waiting for 50ms poll.
        self.queue_notify.notify_one();
    }

    /// Log network messages routed to the inference router.
    /// Actual dispatch (LayerForward, pipeline execution) is handled in `daemon/dispatch/`.
    async fn handle_network_message(&mut self, msg: SwarmMessage) {
        match msg {
            SwarmMessage::LayerResult(result) => {
                tracing::debug!(
                    request_id = %result.request_id,
                    tokens = result.token_ids.len(),
                    "Received layer result from network"
                );
            }
            SwarmMessage::InferenceError(err) => {
                tracing::warn!(
                    request_id = %err.request_id,
                    error = %err.error,
                    recoverable = err.recoverable,
                    "Received inference error from network"
                );
            }
            SwarmMessage::InferenceRequest(req) => {
                tracing::debug!(
                    request_id = %req.id,
                    requester = %req.requester,
                    model = %req.model_id,
                    "Received remote inference request via router"
                );
            }
            other => {
                tracing::trace!(
                    kind = ?std::mem::discriminant(&other),
                    "Router ignoring unhandled network message"
                );
            }
        }
    }

    /// Collect a batch of compatible requests (same model + same priority tier)
    /// from the priority queue.
    ///
    /// Returns up to `max_batch_size` requests that all target the same
    /// `model_id` AND share the same `PriorityTier` as the first request.
    /// Incompatible requests (different model or lower tier) are pushed back
    /// into the queue.
    ///
    /// CORRECTNESS: the per-tier concurrency cap in `drain_queue` is checked
    /// against the head-of-queue's tier (via `peek()`). If we co-batched
    /// lower-tier requests with a higher-tier head, those lower-tier
    /// requests would bypass their stricter cap (e.g. a Platinum head would
    /// pull Bronze followers through under the 2× Platinum cap, defeating
    /// Bronze's 1/4× isolation). Same-tier batching keeps the cap invariant
    /// regardless of which request in the batch is examined.
    fn collect_batch(&mut self, max_size: usize) -> Vec<QueuedRequest> {
        let first = match self.queue.pop() {
            Some(q) => q,
            None => return vec![],
        };

        if max_size <= 1 {
            return vec![first];
        }

        let target_model = first.request.model_id.clone();
        let target_priority = first.request.priority;
        let mut batch = vec![first];
        let mut deferred = Vec::new();

        while batch.len() < max_size {
            match self.queue.pop() {
                Some(q) => {
                    if q.request.model_id == target_model && q.request.priority == target_priority {
                        batch.push(q);
                    } else {
                        deferred.push(q);
                    }
                }
                None => break,
            }
        }

        // Push back incompatible requests
        for q in deferred {
            self.queue.push(q);
        }

        batch
    }

    /// Drain the priority queue and execute requests, batching when possible.
    ///
    /// When `max_batch_size > 1`, multiple compatible requests (same model) are
    /// collected and dispatched together. For local inference, the batch shares
    /// a single model lock acquisition — requests are processed sequentially
    /// within the batch but without re-acquiring the lock between them.
    async fn drain_queue(&mut self) {
        while !self.queue.is_empty() {
            // Enforce per-tier concurrent limits: the next request's tier
            // determines how many slots it can use (Bronze=1/4, Silver=1/2,
            // Gold=base, Platinum=2x).
            let next_tier = self
                .queue
                .peek()
                .map(|q| q.request.priority)
                .unwrap_or(crate::types::PriorityTier::Bronze);
            let tier_max = priority::max_concurrent_for_tier(next_tier, self.max_concurrent);
            if self.active_count.load(Ordering::Relaxed) >= tier_max {
                break;
            }

            // If batching is enabled and we have a partial batch (>1 request),
            // wait briefly for more requests to arrive before dispatching.
            // Skip the wait for single requests to avoid unnecessary latency.
            if self.max_batch_size > 1
                && self.queue.len() > 1
                && self.queue.len() < self.max_batch_size
                && !self.batch_timeout.is_zero()
            {
                let notify = self.queue_notify.clone();
                let timeout = self.batch_timeout;
                // Wait for either more requests or timeout
                let _ = tokio::time::timeout(timeout, notify.notified()).await;
                // After waiting, drain any new commands that arrived
                self.drain_pending_commands().await;
            }

            // Re-read active_count after the await so a task that completed
            // during the batch_timeout window contributes its freed slot.
            // Cap the collection size against remaining tier headroom — the
            // multi-batch dispatch below does `fetch_add(batch_size)` in one
            // shot, so collecting more than `tier_max - active` items would
            // bypass the per-tier concurrency cap (Bronze=¼, Silver=½),
            // letting low-credit users co-batch up to `max_batch_size` and
            // erase the credit-tier isolation guarantee. R107 fix.
            let active = self.active_count.load(Ordering::Relaxed);
            if active >= tier_max {
                break;
            }
            let headroom = tier_max - active;
            let collect_cap = self.max_batch_size.min(headroom);
            let batch = self.collect_batch(collect_cap);
            if batch.is_empty() {
                break;
            }

            let batch_size = batch.len();

            // For single-request batches, use the original unbatched path
            if batch_size == 1 {
                let mut batch = batch;
                let queued = batch.pop().expect("batch_size==1 guarantees non-empty");
                self.dispatch_single(queued);
                continue;
            }

            // Multi-request batch: dispatch as a group
            tracing::info!(batch_size, "Dispatching inference batch");

            let active_count = self.active_count.clone();
            let queue_notify = self.queue_notify.clone();
            let shared_state = self.shared_state.clone();
            let network_tx = self.network_tx.clone();
            let scheduler = self.scheduler.clone();

            tokio::spawn(async move {
                execute_batch(
                    shared_state,
                    network_tx,
                    scheduler,
                    batch,
                    active_count,
                    queue_notify,
                )
                .await;
            });
        }
    }

    /// Drain any pending commands from the command channel without blocking.
    /// Used during batch assembly to pick up requests that arrived while waiting.
    async fn drain_pending_commands(&mut self) {
        loop {
            match self.command_rx.try_recv() {
                Ok(RouterCommand::Submit { request, result_tx }) => {
                    self.handle_submit(request, result_tx, None, None);
                }
                Ok(RouterCommand::StreamSubmit {
                    request,
                    result_tx,
                    token_tx,
                }) => {
                    self.handle_submit(request, result_tx, Some(token_tx), None);
                }
                Ok(RouterCommand::Replan {
                    request,
                    result_tx,
                    token_tx,
                    trace,
                }) => {
                    self.handle_submit(request, result_tx, token_tx, Some(trace));
                }
                Ok(RouterCommand::NetworkMessage(msg)) => {
                    self.handle_network_message(*msg).await;
                }
                Ok(RouterCommand::UpdateCacheTokens {
                    session_id,
                    total_tokens,
                    prompt,
                }) => {
                    if let Some(internal_id) = self.kv_cache.get_internal_id(&session_id) {
                        self.kv_cache
                            .update_cached_tokens(&internal_id, total_tokens);
                        self.kv_cache.update_cached_prompt(&internal_id, prompt);
                    }
                }
                Err(_) => break,
            }
        }
    }

    /// Dispatch a single request (non-batched path).
    ///
    /// If the request has a `session_id`, checks whether the KV-cache from
    /// a previous turn can be reused (multi-turn prefix matching). On a cache
    /// hit, the tensor-level KV-cache is preserved and `start_pos` is set
    /// to skip redundant prefill.
    fn dispatch_single(&mut self, queued: QueuedRequest) {
        // Closes out `queue_ms`. Everything from here is scheduling or work.
        queued.trace.mark_dequeued();

        // Check for multi-turn KV-cache reuse. Hoist the chatml_fallback
        // allocation outside the if-let so the same prompt String is reused
        // by both check_multi_turn_reuse (above) and register_multi_turn
        // (below) on the cache-miss branch — was being allocated twice on
        // every cold-start session-keyed request.
        let session_prompt =
            queued.request.session_id.as_ref().map(|_| {
                crate::inference::chat_template::chatml_fallback(&queued.request.messages)
            });

        let cache_start_pos = if let (Some(session_id), Some(prompt)) =
            (queued.request.session_id.as_ref(), session_prompt.as_ref())
        {
            // Collect active peer IDs into a HashSet for O(1) holder lookup
            // inside check_multi_turn_reuse. Use connected_node_ids (the
            // connectivity oracle, gotcha #86) — peer_registry is preserved
            // across mid-pipeline disconnects, so a peer that hung up is
            // still in peer_registry; using it here would let a stale
            // session reuse KV against a node that no longer holds it.
            let active_peers: std::collections::HashSet<crate::types::NodeId> = self
                .shared_state
                .connected_node_ids
                .iter()
                .map(|e| e.key().clone())
                .collect();

            match self
                .kv_cache
                .check_multi_turn_reuse(session_id, prompt, &active_peers)
            {
                crate::inference::kv_cache::CacheReuse::Hit { start_pos } => {
                    tracing::info!(
                        session_id,
                        start_pos,
                        request_id = %queued.request.id,
                        "Multi-turn KV-cache hit"
                    );
                    Some(start_pos)
                }
                crate::inference::kv_cache::CacheReuse::Miss => {
                    tracing::debug!(
                        session_id,
                        request_id = %queued.request.id,
                        "Multi-turn KV-cache miss"
                    );
                    None
                }
            }
        } else {
            None
        };

        // Register multi-turn KV-cache session so subsequent turns can
        // find this session via check_multi_turn_reuse. Use chatml_fallback
        // consistently (same template used for the prefix check above).
        // Skip if session already exists (cache_start_pos.is_some()) — don't overwrite
        // existing session's pipeline/cache_holders with empty data.
        if cache_start_pos.is_none() {
            if let (Some(session_id), Some(prompt)) =
                (queued.request.session_id.as_ref(), session_prompt)
            {
                self.kv_cache.register_multi_turn(
                    session_id,
                    queued.request.id,
                    crate::types::PipelineAssignment {
                        request_id: queued.request.id,
                        segments: vec![],
                        standbys: vec![],
                        tp_groups: vec![],
                        supports_speculative: false,
                    },
                    0,
                    prompt,
                );
            }
        }

        // Don't `fetch_add` until we're INSIDE the spawned task. If we incremented
        // here and `tokio::spawn` then panicked (rare — OOM during task alloc),
        // the closure would never run, its Drop guard would never fire, and the
        // tier-cap counter would leak permanently. Inside the closure, the
        // increment + `armed = true` happen synchronously with no `.await`
        // between them, so any panic still triggers Drop.
        let active_count = self.active_count.clone();
        let queue_notify = self.queue_notify.clone();
        let shared_state = self.shared_state.clone();
        let network_tx = self.network_tx.clone();
        let scheduler = self.scheduler.clone();
        let self_tx = self.self_tx.clone();
        let request = queued.request;
        let result_tx = queued.result_tx;
        let token_tx = queued.token_tx;
        let trace = queued.trace;

        tokio::spawn(async move {
            // RAII guard so a panic anywhere inside the spawned closure
            // doesn't leak the active_pipelines entry or the active_count
            // tier-cap counter — those would otherwise stay until process
            // exit and silently throttle the daemon to ServiceUnavailable
            // after enough panicking requests.
            struct ActivePipelineGuard {
                shared_state: Arc<crate::daemon::SharedState>,
                count: Arc<std::sync::atomic::AtomicUsize>,
                queue_notify: Arc<tokio::sync::Notify>,
                request_id: uuid::Uuid,
                armed: bool,
            }
            impl ActivePipelineGuard {
                fn disarm(&mut self) {
                    self.armed = false;
                }
            }
            impl Drop for ActivePipelineGuard {
                fn drop(&mut self) {
                    if self.armed {
                        self.shared_state.release_request_state(&self.request_id);
                        self.count
                            .fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                        // Wake drain_queue so the next queued request can dispatch.
                        self.queue_notify.notify_one();
                    }
                }
            }
            // Increment the tier-cap counter and arm the guard together —
            // pair the fetch_add with the matching fetch_sub in `Drop`. If
            // anything inside this task panics (incl. between here and the
            // first `.await`), the guard's `Drop` runs and decrements.
            active_count.fetch_add(1, Ordering::Relaxed);
            let mut active_guard = ActivePipelineGuard {
                shared_state: shared_state.clone(),
                count: active_count.clone(),
                queue_notify: queue_notify.clone(),
                request_id: request.id,
                armed: true,
            };

            let request_start = std::time::Instant::now();
            // Publish the caller's `swarm_route` instruction BEFORE the first
            // plan is assembled. The scheduler reads it by request id, like the
            // holder blacklist and the local-memory refusal beside it, because
            // `assemble_pipeline_for` is handed an id rather than the request.
            // Released with the rest of the per-request state.
            if let Some(ref o) = request.route_override {
                shared_state.note_route_plan_override(request.id, o.clone());
            }
            tracing::info!(
                request_id = %request.id,
                model = %request.model_id,
                priority = ?request.priority,
                "DIAG: dispatch_single starting inference"
            );

            // A large request's estimated cost is reserved in escrow, written
            // beside the request, which never waits for it (#701).
            let estimated_cost = crate::credit::ledger::RATE_INFERENCE_CONSUME
                * request.sampling_params.max_tokens as i64;
            let escrow = crate::credit::escrow::EscrowHold::begin(
                &shared_state,
                request.id,
                estimated_cost,
                &request.requester,
            );

            // Re-plan on transient remote failures (silent rr drops or
            // mid-flight peer disconnects). Each attempt runs the scheduler,
            // which filters out the dead/dropped peer via `connected_node_ids`
            // and picks a different holder.
            //
            // The first re-plan is unconditional, as it has always been. Each
            // later one, up to `MAX_REPLANS`, is earned only by
            // `a_further_replan_is_earned` — a peer that answered "I cannot
            // serve this" in about a round trip, or said how much it could —
            // so a request can never spend two deadlines waiting on silence
            // (`another_replan_is_due`).
            let mut attempt_took;
            // What peers have said fits of this request, as the attempt now
            // running found it.
            let mut fits_before = shared_state.peer_prompt_fits(request.id);
            // Plans assembled before the attempt now running: the trace's
            // segments are the LAST plan's, so an attempt that failed before
            // assembling one still reads the attempt before it. A further
            // re-plan is earned only by a remote segment of the attempt that
            // was refused (#446 review).
            let mut assemblies_before = trace.snapshot().assemblies;
            let mut output = {
                let started = std::time::Instant::now();
                let out = execute_request(
                    shared_state.clone(),
                    network_tx.clone(),
                    scheduler.clone(),
                    request.clone(),
                    token_tx.clone(),
                    trace.clone(),
                )
                .await;
                attempt_took = started.elapsed();
                out
            };
            // The FIRST refusal that told the caller something it can act on —
            // our own loader's memory shortfall (it names the footprint, the
            // budget and what to raise) or a peer's context limit (#111) — kept
            // so a re-plan that finds nothing better reports THAT rather than
            // its own "no route", a true statement about a search the user never
            // asked for. ONE slot, not one per kind: two slots each overwrote
            // the final answer in turn, so a request refused for memory, then
            // for length, then failing a third way reported the second refusal
            // whatever really stopped it (review of #111, 2026-09-25). A peer
            // that turned the request down is kept too (#218): the re-plan,
            // with that peer barred, answered "the peer that held that piece has
            // gone" about a peer that was still there.
            let mut first_refusal: Option<SwarmError> = None;
            let mut offered_when_refused: Option<crate::daemon::state::OfferedMemory> = None;
            let mut replans = 0;
            loop {
                // A peer reporting it cannot serve is retryable, but only when a
                // remote segment was actually part of this attempt — otherwise
                // the identical message from our own worker would retry
                // pointlessly.
                //
                // The snapshot ACCUMULATES across attempts, and both readings of
                // it want that. `ttft_ms` must mean "anything has reached the
                // client on this request, ever", or a retry would restart a
                // reply the reader has already seen begin. `remote_segments` is
                // deliberately the same: a later purely-local attempt can
                // therefore still read true, which at worst grants one more
                // re-plan to a local memory refusal — and that re-plan has been
                // handed `note_local_memory_refusal`, so it cannot hand this
                // node the whole model again. Reading either per-attempt would
                // be the change that needs justifying, not this.
                let snapshot = trace.snapshot();
                let used_remote_segment = snapshot.remote_segments() > 0;
                let this_attempt_used_a_peer =
                    used_remote_segment && snapshot.assemblies > assemblies_before;
                let fits_now = shared_state.peer_prompt_fits(request.id);
                let taught = fits_now != fits_before && !a_slow_refusal_ends_the_request();
                fits_before = fits_now;
                let (retry, local_memory) = match &output {
                    Err(err) => {
                        let retryable = should_retry_after(
                            err,
                            used_remote_segment,
                            request.is_cancelled(),
                            snapshot.ttft_ms.is_some(),
                        );
                        let earned = another_replan_is_due(
                            replans,
                            err,
                            this_attempt_used_a_peer,
                            attempt_took,
                            taught,
                        );
                        let local_memory = local_memory_refused_the_load(err);
                        // Not "transient": the re-plan is handed the refusal
                        // as a fact (`note_local_memory_refusal`), and a
                        // reader took the old wording for a blind retry
                        // (report #036).
                        if retryable && earned && local_memory {
                            tracing::warn!(
                                request_id = %request.id,
                                error = %err,
                                replan = replans + 1,
                                attempt_ms = attempt_took.as_millis() as u64,
                                taught,
                                "DIAG: this node's memory refused the plan — re-planning with \
                                 fewer layers here"
                            );
                        } else if retryable && earned {
                            tracing::warn!(
                                request_id = %request.id,
                                error = %err,
                                replan = replans + 1,
                                attempt_ms = attempt_took.as_millis() as u64,
                                taught,
                                "DIAG: inference transient failure — retrying with fresh pipeline"
                            );
                        }
                        (retryable && earned, local_memory)
                    }
                    Ok(_) => (false, false),
                };
                if !retry {
                    break;
                }
                // Bar this node from taking the whole model on the re-plan.
                // Without it the second plan is the first plan — admission
                // refused before allocating anything, so every live figure it
                // reads is unchanged — and the "retry" re-attempts the load
                // that just failed. Released with the rest of the per-request
                // state when the request ends.
                if local_memory {
                    shared_state.note_local_memory_refusal(request.id);
                }
                if first_refusal.is_none()
                    && output
                        .as_ref()
                        .is_err_and(|e| a_refusal_the_caller_should_hear(e, used_remote_segment))
                {
                    // Read NOW, while it describes the plan that was refused: the
                    // re-plan runs with the refusing holder barred.
                    offered_when_refused = shared_state.planned_past_offered_memory(request.id);
                    first_refusal = output.err();
                }
                // The refused attempt is over and none of it reached the reader
                // (a re-plan is granted only before the first token,
                // `should_retry_after`): what it holds on this node's workers
                // goes back NOW, not when the request ends (#562). Held, the
                // worker that refused stayed in use through the re-plan, so the
                // growth's ladder could neither shrink nor replace it for the
                // next plan, and a peer leading that plan was refused the same
                // layers "beside the copy a conversation is using here" —
                // Qwen3.8-27B's first ask after a restart, 2026-12-07. The next
                // attempt reads its prompt from 0 and its first piece clears the
                // request's own caches anyway (#448), so it loses nothing.
                // Prior art: vLLM's preemption by recompute frees a sequence's
                // KV blocks before the sequence is scheduled again from scratch.
                shared_state
                    .model_process_pool
                    .release_request_kv(request.id)
                    .await;
                replans += 1;
                assemblies_before = trace.snapshot().assemblies;
                let started = std::time::Instant::now();
                output = execute_request(
                    shared_state.clone(),
                    network_tx.clone(),
                    scheduler.clone(),
                    request.clone(),
                    token_tx.clone(),
                    trace.clone(),
                )
                .await;
                attempt_took = started.elapsed();
            }
            // A reply already under way whose machine failed is CONTINUED on a
            // fresh route from exactly what its reader received, on the same
            // token channel, rather than ended after part of it was shown
            // (FUTURE_WORK #236; `continuation_after` is the rule). Whoever
            // produced the error has already barred the machine that failed.
            let mut continuations = 0;
            while let Some(resume) = continuation_after(
                &output,
                trace.streamed_so_far(),
                trace.snapshot().remote_segments() > 0,
                request.is_cancelled(),
                continuations,
                request.sampling_params.max_tokens,
            ) {
                continuations += 1;
                if output.as_ref().is_err_and(local_memory_refused_the_load) {
                    shared_state.note_local_memory_refusal(request.id);
                }
                tracing::warn!(
                    request_id = %request.id,
                    error = %output.as_ref().err().map(ToString::to_string).unwrap_or_default(),
                    continuation = continuations,
                    tokens_sent = resume.tokens,
                    "DIAG: the reply's machine failed mid-stream — continuing it on a fresh route \
                     from what the reader has received"
                );
                // Kept as a refusal is above: where nobody else can go on with
                // the reply, its reader hears why it stopped. They were told
                // "the peer that held that piece has gone" of a computer still
                // there, too busy to answer within a minute (#722).
                if first_refusal.is_none()
                    && output.as_ref().is_err_and(|e| {
                        a_refusal_the_caller_should_hear(e, trace.snapshot().remote_segments() > 0)
                    })
                {
                    offered_when_refused = shared_state.planned_past_offered_memory(request.id);
                    first_refusal = output.err();
                }
                let mut continued = request.clone();
                continued.sampling_params.max_tokens = request
                    .sampling_params
                    .max_tokens
                    .saturating_sub(resume.tokens);
                continued.continuation = Some(resume.clone());
                output = execute_request(
                    shared_state.clone(),
                    network_tx.clone(),
                    scheduler.clone(),
                    continued,
                    token_tx.clone(),
                    trace.clone(),
                )
                .await;
                if let Ok(ref mut whole) = output {
                    // The reply is everything the reader received, finalised
                    // once, as a reply from one machine is.
                    let streamed = trace.streamed_so_far();
                    let mut text = streamed.text;
                    // Read as the FIRST attempt's prompt opened it (#392):
                    // the reply began there.
                    let opened = token_tx
                        .as_ref()
                        .map_or(crate::inference::PromptOpened::Nothing, |tx| {
                            tx.prompt_opened()
                        });
                    whole.reasoning = crate::inference::finalize_reply_text(
                        &mut text,
                        &[],
                        opened,
                        crate::inference::ReplyEnded::Otherwise,
                    )
                    .reasoning;
                    whole.content = text;
                    whole.completion_tokens = streamed.tokens.max(whole.completion_tokens);
                    whole.prompt_tokens = whole.prompt_tokens.saturating_sub(resume.tokens);
                }
            }
            // Nowhere else could serve it either — report the refusal that
            // actually stopped the request.
            if let Some(first) = first_refusal {
                output = match output {
                    Err(later) => {
                        let re_plan_error = later.to_string();
                        let reported = report_after_a_replan(
                            first,
                            later,
                            &request.model_id.0,
                            offered_when_refused,
                            shared_state.peer_refusals_counted_loads(request.id),
                        );
                        tracing::info!(
                            request_id = %request.id,
                            %re_plan_error,
                            reported = %reported,
                            "DIAG: re-plan after a refusal found no other route — reporting \
                             the refusal the caller can act on"
                        );
                        Err(reported)
                    }
                    ok => ok,
                };
            }

            // The attempt is over — the retry above has either not applied or
            // has run and failed too. Anything this request managed to generate
            // is better in the caller's hands than discarded.
            output = salvaged_reply_if_lost(&shared_state, request.id, output);
            output = naming_a_build_with_room(&shared_state, output, &request).await;

            let elapsed = request_start.elapsed();

            // Close the trace, then emit the one greppable completion line and
            // publish it. Every observability surface renders from this single
            // record — see `inference::trace`.
            trace.finish_from(&request, &output);
            shared_state.publish_request_trace(&trace);
            // The finished route reaches the API layer's response headers
            // through `deliver_result`, which every delivery path goes through
            // and which takes the trace as a required parameter.

            // Latency and the request total are recorded inside
            // `publish_request_trace` above, at the single choke point every
            // completion path crosses. Recording them here as well would
            // double-count this path.
            if let Err(ref e) = output {
                if crate::inference::cancel::reader_left(&request, Some(e)) {
                    tracing::info!(
                        request_id = %request.id,
                        model = %request.model_id,
                        elapsed_ms = elapsed.as_millis() as u64,
                        "DIAG: request stopped by the client"
                    );
                } else {
                    crate::log_failure!(
                        e,
                        request_id = %request.id,
                        model = %request.model_id,
                        elapsed_ms = elapsed.as_millis() as u64,
                        error = %e,
                        "DIAG: inference FAILED"
                    );
                }
                // Retain it for `GET /api/admin/diagnostics`. A user reporting
                // "inference doesn't work" can then paste one command instead
                // of being asked to enable -v, reproduce, and send logs — by
                // which point the original failure is usually gone.
                if let Some(failure) =
                    failure_worth_listing(&shared_state, &request, e, elapsed.as_millis() as u64)
                {
                    shared_state.record_request_failure(failure);
                }
            }

            let escrow_id = escrow.written().await;
            finalize_request(
                &shared_state,
                Some(&network_tx),
                &request,
                &output,
                escrow_id,
            )
            .await;

            // Release escrow on success. Refund on failure is handled by
            // finalize_request — calling refund_escrow again here races and
            // logs a spurious "Escrow not found" warning.
            if let (Some(eid), Ok(ref result)) = (escrow_id, &output) {
                // Settle against real usage, not the max_tokens estimate the
                // escrow reserved. Same formula the non-escrow charge below
                // uses, so the two paths bill identically.
                let actual_cost = crate::credit::ledger::RATE_INFERENCE_CONSUME
                    * (result.prompt_tokens + result.completion_tokens) as i64;
                if let Err(e) = shared_state
                    .credits
                    .escrow_manager
                    .release_escrow(
                        eid,
                        shared_state.identity.node_id(),
                        actual_cost,
                        &shared_state.credits.credit_balance,
                    )
                    .await
                {
                    tracing::warn!(escrow_id = %eid, error = %e, "Failed to release escrow");
                }
            }

            // Update multi-turn KV-cache with actual token count so subsequent
            // turns can skip prefill via start_pos
            if let (Some(ref session_id), Ok(ref result)) = (&request.session_id, &output) {
                let total_tokens = result.prompt_tokens + result.completion_tokens;
                let prompt = crate::inference::chat_template::chatml_fallback(&request.messages);
                let _ = self_tx
                    .send(RouterCommand::UpdateCacheTokens {
                        session_id: session_id.clone(),
                        total_tokens,
                        prompt,
                    })
                    .await;
                // SWARM-SPEC Layer 3: feed the conversation history
                // learner. record_response_completion stamps idle-time
                // anchor; observe_user_turn captures the first token
                // of the user's latest message so the histogram of
                // next-turn first-tokens converges over the session.
                // Uses the standalone tokenizer (R136 follow-on)
                // loaded from gguf_header.bin — same cache the
                // n-gram-only spec path uses.
                let now_ms = crate::types::unix_now_ms();
                shared_state
                    .metrics
                    .prefetch_orchestrator
                    .record_response_completion(session_id, now_ms);
                // Find the most-recent user-role message
                let latest_user = request
                    .messages
                    .iter()
                    .rev()
                    .find(|m| matches!(m.role, crate::types::Role::User))
                    .map(|m| m.content.clone())
                    .unwrap_or_default();
                if !latest_user.is_empty() {
                    if let Some(tok) = shared_state.standalone_tokenizer(&request.model_id) {
                        let ids = tok.encode(&latest_user);
                        if let Some(first) = ids.first() {
                            let first_u32 = *first as u32;
                            shared_state
                                .metrics
                                .prefetch_orchestrator
                                .observe_user_turn(session_id, first_u32);
                        }
                    }
                }
                // SWARM-SPEC Layer 3 dispatch: query the orchestrator
                // for top-K candidates. When prefetch_enabled is on AND
                // history is sufficient AND idle window has elapsed,
                // returns Vec<u32> of predicted first-tokens. We
                // record_dispatch immediately (counter for throttling)
                // and emit an ActivityEvent so the dashboard surfaces
                // the decision. Actual K-layer activation prefetch is
                // workload-dependent and deferred to a model-size /
                // hardware specific follow-up — for small models on
                // fast hardware the prefill saving is in the noise.
                let prefetch_cfg = crate::inference::prefetch::PrefetchConfig {
                    enabled: shared_state.config.inference.prefetch_enabled,
                    min_idle_ms: shared_state.config.inference.prefetch_min_idle_ms,
                    min_turns_for_prediction: shared_state
                        .config
                        .inference
                        .prefetch_min_turns_for_prediction,
                    max_candidates: shared_state.config.inference.prefetch_max_candidates as usize,
                    ..Default::default()
                };
                let candidates = shared_state.metrics.prefetch_orchestrator.should_prefetch(
                    session_id,
                    now_ms,
                    prefetch_cfg,
                );
                if !candidates.is_empty() {
                    shared_state.metrics.prefetch_orchestrator.record_dispatch();
                    tracing::info!(
                        session_id = %session_id,
                        model_id = %request.model_id,
                        candidate_count = candidates.len(),
                        first_candidates = ?&candidates[..candidates.len().min(3)],
                        "SWARM-SPEC L3: prefetch would fire — observability-only (K-layer compute deferred)"
                    );
                    shared_state.emit_activity(
                        crate::daemon::state::ActivityEvent::new(
                            "system",
                            "prefetch_decision",
                            format!(
                                "Predictive prefetch: {} candidate(s) for session {}",
                                candidates.len(),
                                &session_id[..session_id.len().min(8)]
                            ),
                        )
                        .with_model(request.model_id.0.clone()),
                    );
                }
            }

            // Disarm the guard — normal completion does the same work below.
            active_guard.disarm();
            // Remove from active pipelines
            shared_state.release_request_state(&request.id);

            // Decrement active count so new requests can be dispatched, then
            // wake drain_queue so the next queued request actually starts.
            // Without the notify, queued requests sat indefinitely until the
            // next Submit arrived (the only other drain trigger).
            active_count.fetch_sub(1, Ordering::Relaxed);
            queue_notify.notify_one();

            deliver_result(&request, result_tx, output, &trace, "dispatch_single");
        });
    }
}
