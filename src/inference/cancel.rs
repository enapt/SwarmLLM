//! One rule for every long wait in a request's life: watch the request's
//! cancel flag while waiting, and stop the moment it flips.
//!
//! `InferenceRequest::cancel` is the single cancellation signal. The
//! non-streaming API flips it when the client's connection drops (the drop
//! guard inside `api::submit_to_router`), both streaming surfaces flip it the instant their
//! SSE body's receiver is gone, and `/v1/responses/{id}/cancel` flips it by
//! hand. Until 2026-09-03 the pipeline read it in exactly one place — the top
//! of the per-token loop — so a cancel that landed during the PROMPT pass was
//! seen only when the prompt pass ended. On a card that is seconds. On a
//! processor-only node running an agent's 14,000-token prompt through a 14B it
//! is longer than any client waits, and a tester found a worker at 400% CPU for
//! 81 minutes, with a thermal warning, after three abandoned attempts — each of
//! which had queued its own full prompt pass behind the last (the second half
//! of gotcha #441; #445).
//!
//! Two of the waits that matter are the ones that can run for minutes with
//! nothing to send: the worker's answer to a local segment (`ModelProcessPool::
//! forward_for_request`) and a remote segment's result (`PipelineExecutor::
//! wait_for_result`). Both go through [`unless_cancelled`]. Dropping the wait is
//! what stops the work: the pool's `ResponseGuard` sends `CancelRequest` to the
//! worker on drop, and the worker skips a forward it has not started and stops
//! between layers if it has; the remote caller sends `CancelInference` to the
//! peer. The router then declines to retry a request whose flag is set.
//!
//! **The third is LOADING the model, and it was missed** — the paragraph above
//! named two and read as complete. A request whose segment is not resident waits
//! for a spawn and a multi-gigabyte load before there is any forward to cancel,
//! and on the node that produced the report that was minutes: the client pressed
//! Ctrl+C, nothing anywhere logged a cancellation, and the request went on to
//! claim a KV cache and run a prefill for a client that had gone (gotcha #459).
//! That wait is BRACKETED by [`bail_if_cancelled`] rather than wrapped, because
//! a load must not be dropped half-done — see that function for why.
//!
//! **The fourth and fifth are the peer paths, and they were missed the same
//! way** (gotcha #468). `remote_generate`'s token loop — how a whole-model peer
//! serves a request — DID read the flag, at the top of the loop, immediately
//! before a wait that for the first token is `first_token_timeout(prompt_tokens, load)`
//! and reaches ten minutes, more for a cold peer; and `vision::encode_remote` waits two minutes for a
//! peer's image embeddings with no check at all. Both now go through
//! [`unless_cancelled`].
//!
//! **Checking the flag before a long wait is not watching it.** That is the
//! same point the SSE surfaces above make — dropping `token_rx` is noticed at
//! the pipeline's next send, which is after the prompt pass — and it was sitting
//! in the loop that comment was written beside. Since this paragraph has now
//! been wrong about being complete twice, the rule is enforced rather than
//! documented: `every_long_pipeline_wait_watches_the_cancel_flag` in
//! `tests/repo_consistency.rs`.
//!
//! The flag is polled rather than awaited because it is an `AtomicBool` shared
//! with code that has no runtime handle; [`CANCEL_POLL`] bounds the latency of
//! noticing, and a quarter-second is nothing against the minutes it saves.

use std::future::Future;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use crate::error::SwarmError;

/// The message a wait ends with when the request was cancelled underneath it.
///
/// `ServiceUnavailable`, deliberately: it is exempt from the peer penalty
/// (`failure_is_penalty_worthy`) — nobody's hardware failed, the client left —
/// and the router refuses to retry a cancelled request, so the "peer could not
/// serve" retry that variant otherwise invites never fires. The status it maps
/// to reaches nobody: the client is the reason it exists.
pub(crate) const REQUEST_ABANDONED: &str =
    "Request abandoned by the client before the reply was ready";

/// How long a cancel can go unnoticed inside a watched wait.
pub(crate) const CANCEL_POLL: Duration = Duration::from_millis(250);

/// The error a watched wait returns once the request is cancelled.
pub(crate) fn request_abandoned() -> SwarmError {
    SwarmError::ServiceUnavailable(REQUEST_ABANDONED.into())
}

/// Did this error come from [`unless_cancelled`] noticing a cancelled request?
///
/// Matches the exact marker this module produces and nothing else — the same
/// pattern as `REMOTE_GENERATE_NOT_HOSTED`: a constant owned here, not prose
/// matched by substring.
pub(crate) fn is_request_abandoned(err: &SwarmError) -> bool {
    matches!(err, SwarmError::ServiceUnavailable(m) if m == REQUEST_ABANDONED)
}

/// Did this request end because its READER left — pressed Stop, closed the
/// tab — and not on its own?
///
/// Read from the request's flag, not from the result: every coordinator that
/// notices the flag between two tokens hands back what it had written as an
/// ordinary `Ok` (eight loops do), so a result alone cannot say it. Such a
/// reply is nobody's work to judge — it was recorded as finished, its length
/// priced the next split, and the volunteer who was writing it lost trust for
/// a "malformed" result (#724).
pub(crate) fn reader_left(
    request: &crate::types::InferenceRequest,
    err: Option<&SwarmError>,
) -> bool {
    request.is_cancelled() || err.is_some_and(is_request_abandoned)
}

/// Stop here if the request has already been abandoned.
///
/// The checkpoint form, for work that must NOT be dropped half-done. Loading a
/// model is the case it exists for: [`unless_cancelled`] stops a wait by
/// dropping the future, and dropping a load mid-way abandons a spawning
/// subprocess and a partly-registered worker — and the model may be exactly what
/// the next request wants, so throwing it away is not obviously right even when
/// this requester has gone.
///
/// So the load runs to completion and this brackets it instead: nothing is
/// started for a client that has already left, and nothing is sent to the worker
/// once it has. Minutes pass inside that bracket, which is the whole point.
pub(crate) fn bail_if_cancelled(cancel: Option<&Arc<AtomicBool>>) -> Result<(), SwarmError> {
    match cancel {
        Some(flag) if flag.load(Ordering::Acquire) => Err(request_abandoned()),
        _ => Ok(()),
    }
}

/// Await `fut`, which watches `stop` itself, and set `stop` once `cancel` reads
/// true: two reasons to end one call whose callee takes one flag. `fut` is
/// never dropped here — it may be loading a model ([`bail_if_cancelled`]).
pub(crate) async fn stopped_by_either<T, F>(
    fut: F,
    cancel: Option<&Arc<AtomicBool>>,
    stop: &AtomicBool,
) -> T
where
    F: Future<Output = T>,
{
    let pass_it_on = async {
        if let Some(cancel) = cancel {
            while !cancel.load(Ordering::Acquire) {
                tokio::time::sleep(CANCEL_POLL).await;
            }
            stop.store(true, Ordering::Release);
        }
        std::future::pending::<std::convert::Infallible>().await
    };
    tokio::select! {
        answer = fut => answer,
        never = pass_it_on => match never {},
    }
}

/// Await `fut`, but stop — dropping it — the moment `cancel` reads true.
///
/// With no flag this is `fut.await`, exactly as before. With one, the flag is
/// checked before the wait starts (a cancel that arrived earlier costs nothing)
/// and every [`CANCEL_POLL`] during it. Dropping `fut` is the mechanism, so the
/// future handed in must be one whose drop tells the other side to stop: the
/// pool's response wait (its guard sends `CancelRequest`), a oneshot waiter the
/// caller follows with `CancelInference`.
pub(crate) async fn unless_cancelled<T, F>(
    fut: F,
    cancel: Option<&Arc<AtomicBool>>,
) -> Result<T, SwarmError>
where
    F: Future<Output = Result<T, SwarmError>>,
{
    let Some(flag) = cancel else {
        return fut.await;
    };
    if flag.load(Ordering::Acquire) {
        return Err(request_abandoned());
    }
    tokio::pin!(fut);
    let mut poll = tokio::time::interval(CANCEL_POLL);
    poll.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        tokio::select! {
            r = &mut fut => return r,
            _ = poll.tick() => {
                if flag.load(Ordering::Acquire) {
                    return Err(request_abandoned());
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flag(set: bool) -> Arc<AtomicBool> {
        Arc::new(AtomicBool::new(set))
    }

    /// The case the module exists for: a wait with nothing to say for minutes
    /// ends within a poll or two of the client leaving.
    #[tokio::test]
    async fn a_pending_wait_ends_when_the_flag_flips() {
        let f = flag(false);
        let flipper = f.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(60)).await;
            flipper.store(true, Ordering::Release);
        });
        let started = std::time::Instant::now();
        let r: Result<(), SwarmError> =
            unless_cancelled(std::future::pending::<Result<(), SwarmError>>(), Some(&f)).await;
        assert!(is_request_abandoned(&r.unwrap_err()));
        assert!(
            started.elapsed() < Duration::from_secs(3),
            "must notice within a few polls, took {:?}",
            started.elapsed()
        );
    }

    /// #704: a call with two reasons to stop hears either through its one flag,
    /// and is always left to end itself — it may be loading a model.
    #[tokio::test]
    async fn a_call_with_two_reasons_to_stop_hears_either_and_ends_itself() {
        for client_left in [true, false] {
            let (cancel, stop) = (flag(false), flag(false));
            let raised = if client_left { &cancel } else { &stop }.clone();
            tokio::spawn(async move {
                tokio::time::sleep(Duration::from_millis(60)).await;
                raised.store(true, Ordering::Release);
            });
            let told = stop.clone();
            let call = async move {
                while !told.load(Ordering::Acquire) {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
                "ended itself"
            };
            let ended = tokio::time::timeout(
                Duration::from_secs(3),
                stopped_by_either(call, Some(&cancel), &stop),
            );
            assert_eq!(ended.await.expect("told to stop"), "ended itself");
        }
        // A call nobody stops answers, with a cancel to watch or none.
        let stop = flag(false);
        assert_eq!(stopped_by_either(async { 7 }, None, &stop).await, 7);
        assert_eq!(
            stopped_by_either(async { 7 }, Some(&flag(false)), &stop).await,
            7
        );
        assert!(!stop.load(Ordering::Acquire));
    }

    /// A cancel that landed BEFORE the wait costs nothing: the future is never
    /// polled.
    #[tokio::test]
    async fn an_already_cancelled_request_does_not_start_the_wait() {
        let f = flag(true);
        let r: Result<(), SwarmError> =
            unless_cancelled(std::future::pending::<Result<(), SwarmError>>(), Some(&f)).await;
        assert!(is_request_abandoned(&r.unwrap_err()));
    }

    /// A wait that completes returns its own result, whatever the flag — the
    /// flag ends waiting, it never rewrites an answer that arrived.
    #[tokio::test]
    async fn a_completed_wait_returns_its_result() {
        let f = flag(false);
        let ok: Result<u8, SwarmError> =
            unless_cancelled(std::future::ready(Ok(7u8)), Some(&f)).await;
        assert_eq!(ok.unwrap(), 7);
        let err: Result<u8, SwarmError> = unless_cancelled(
            std::future::ready(Err(SwarmError::Internal("own".into()))),
            Some(&f),
        )
        .await;
        assert!(matches!(err, Err(SwarmError::Internal(m)) if m == "own"));
    }

    /// No flag, no watching: the wait is exactly `fut.await`.
    #[tokio::test]
    async fn no_flag_means_the_plain_await() {
        let r: Result<u8, SwarmError> = unless_cancelled(std::future::ready(Ok(3u8)), None).await;
        assert_eq!(r.unwrap(), 3);
    }

    /// The checkpoint form: no future to drop, just a verdict.
    #[test]
    fn a_checkpoint_stops_an_abandoned_request_and_passes_a_live_one() {
        assert!(bail_if_cancelled(Some(&flag(false))).is_ok());
        assert!(bail_if_cancelled(None).is_ok(), "no flag, no opinion");
        let err = bail_if_cancelled(Some(&flag(true))).unwrap_err();
        assert!(
            is_request_abandoned(&err),
            "a checkpoint reports the same abandonment a watched wait does, so the router \
             declines to retry it and no peer is docked for it"
        );
    }

    /// Only this module's marker is recognised — not the variant, not the text
    /// under another variant.
    #[test]
    fn only_the_marker_is_recognised() {
        assert!(is_request_abandoned(&request_abandoned()));
        assert!(!is_request_abandoned(&SwarmError::ServiceUnavailable(
            "worker is dead".into()
        )));
        assert!(!is_request_abandoned(&SwarmError::PipelineError(
            REQUEST_ABANDONED.into()
        )));
    }
}
