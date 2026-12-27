//! Per-request routing and performance record.
//!
//! One `RequestTrace` is built per inference request and is the SOLE input to
//! every observability surface: the completion log line, the response headers,
//! the diagnostics ring, the Prometheus histograms and the dashboard. Four
//! response paths each assembling their own timing struct is precisely the
//! "one invariant, N paths" defect documented in `.claude/rules/architecture.md`
//! — and observability is the worst place for it, because the drift is
//! invisible (nothing fails, the numbers are just quietly wrong).
//!
//! **Cost.** Phase boundaries only. The one per-token operation is a relaxed
//! atomic load in [`RequestTrace::mark_first_token`], which is why TTFT can be
//! stamped from the token channel without touching the hot path that
//! `.claude/rules` protects (`pipeline.rs`, `split/executor.rs::forward`,
//! `forward_through_segments`).
//!
//! **Naming.** Durations follow OpenTelemetry's GenAI semantic conventions
//! (`time_to_first_token`, `time_per_output_token`, `request.duration`) so
//! collectors and Grafana need no translation layer. Swarm-specific dimensions
//! (route shape, segment, peer, region) have no OTel equivalent and keep
//! `swarm`-prefixed names.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use crate::types::NodeId;

/// How a request was served. Derived from the pipeline assignment, never
/// guessed from segment count — a one-segment remote pipeline and a one-segment
/// local one are different routes, and that distinction is exactly what a user
/// asking "why was that slow" needs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Route {
    /// Whole model on this node, single segment.
    #[default]
    Local,
    /// Multiple segments, all on this node (locally sharded model).
    Split,
    /// At least one segment on a remote peer.
    Distributed,
    /// At least one remote segment reached through an application-level relay.
    Relayed,
    /// Proxied to a cloud provider; no swarm segments involved.
    Cloud,
}

impl Route {
    pub fn as_str(self) -> &'static str {
        match self {
            Route::Local => "local",
            Route::Split => "split",
            Route::Distributed => "distributed",
            Route::Relayed => "relayed",
            Route::Cloud => "cloud",
        }
    }
}

/// How a segment's activations reached the node that computed them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Transport {
    /// Computed on this node — no wire involved.
    #[default]
    Local,
    /// Direct connection to the peer.
    Direct,
    /// Through an application-level relay (roughly one extra RTT each way).
    Relayed,
}

/// Terminal state of a request.
#[derive(Debug, Clone, PartialEq, Eq, Default, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Outcome {
    /// Still running. A trace left in this state was dropped without
    /// completing, which is itself worth seeing in the ring.
    #[default]
    Pending,
    Ok,
    /// `error.type` in OTel terms — the SwarmError variant name, not the
    /// message, so it stays a bounded label.
    Error(String),
    Cancelled,
}

impl Outcome {
    pub fn as_str(&self) -> &str {
        match self {
            Outcome::Pending => "pending",
            Outcome::Ok => "ok",
            Outcome::Error(_) => "error",
            Outcome::Cancelled => "cancelled",
        }
    }
}

/// One pipeline segment's contribution.
///
/// `elapsed_ms` is this segment's share of the request. In a pipeline the
/// segments are SERIALISED — every token traverses each in turn — so these sum
/// toward the total and identify the bottleneck hop. They are emphatically not
/// per-segment throughput: see `docs/FUTURE_WORK_ARCHIVE.md` § Observability on why
/// "tokens per second per node" is not directly measurable here.
#[derive(Debug, Clone, serde::Serialize)]
pub struct SegmentTrace {
    pub index: u16,
    pub node_id: String,
    pub is_local: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub region: Option<String>,
    pub layer_start: u32,
    pub layer_end: u32,
    pub shard_indices: Vec<u32>,
    pub transport: Transport,
    /// The LATEST forward's wall time through this segment, once known — what
    /// the live view shows while a reply runs. The request's own figures for
    /// the segment are in `forwards`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub elapsed_ms: Option<u32>,
    /// Bytes of activation handed to the next hop.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub activation_bytes: Option<u32>,
    /// Every forward this segment was timed for, the prompt pass apart from
    /// the steps after it.
    #[serde(flatten)]
    pub forwards: SegmentForwards,
}

impl SegmentTrace {
    /// Short display id, matching what the peer list and admin UI already show.
    pub fn short_node(&self) -> &str {
        &self.node_id[..self.node_id.len().min(8)]
    }

    /// The one figure for this segment where only one is shown (the
    /// `Server-Timing` header, the report's request list): a step's median,
    /// else the prompt pass, else the latest forward.
    pub fn typical_ms(&self) -> Option<u32> {
        self.forwards
            .step_ms()
            .or(self.forwards.prompt_ms)
            .or(self.elapsed_ms)
    }
}

/// One timed forward through a segment ([`RequestTrace::record_segment_timing`]).
#[derive(Debug, Clone, Copy)]
pub struct SegmentForward {
    /// Send to answer, as this node timed it.
    pub elapsed_ms: u32,
    /// Bytes of activation the answer carried.
    pub activation_bytes: u32,
    /// The request's prompt pass (sequence 0), not a step after it.
    pub prompt: bool,
    /// How long the peer said it held the forward (`LayerResult::served_us`).
    pub served_us: Option<u32>,
    /// How the peer said it served it (`LayerResult::how_served`).
    pub how_served: Option<crate::types::HowServed>,
}

/// Most step samples a segment keeps for its medians; a reply longer than
/// this is described by its first ones.
const MOST_STEP_SAMPLES: usize = 4096;

/// A segment's forwards over the request (`SegmentTrace::forwards`): the
/// prompt pass, the steps' times and the peer's own word on each. Until
/// 2026-11-13 a segment kept only the LAST forward's time, so `segN_ms` on
/// the request line was one decode step, or the prompt pass of a one-token
/// reply, with nothing saying which.
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct SegmentForwards {
    /// The prompt pass's time, where it crossed as one forward (a prompt read
    /// in pieces is timed by its pieces, `prompt_chunks`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_ms: Option<u32>,
    /// What the peer said it held the prompt pass for.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_served_ms: Option<u32>,
    /// Forwards after the prompt pass.
    #[serde(skip_serializing_if = "is_zero")]
    pub steps: u32,
    /// Where the peer's layers came from on its first report, and the time
    /// it said loading them took over every forward (a reload mid-reply adds).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub layers_from: Option<crate::types::LayersFrom>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub load_ms: Option<u32>,
    #[serde(skip)]
    step_samples: Vec<u32>,
    #[serde(skip)]
    step_served_samples: Vec<u32>,
}

fn is_zero(n: &u32) -> bool {
    *n == 0
}

impl SegmentForwards {
    fn note(&mut self, f: SegmentForward) {
        let served_ms = f.served_us.map(|us| us / 1000);
        if f.prompt {
            self.prompt_ms = Some(f.elapsed_ms);
            self.prompt_served_ms = served_ms;
        } else {
            self.steps = self.steps.saturating_add(1);
            if self.step_samples.len() < MOST_STEP_SAMPLES {
                self.step_samples.push(f.elapsed_ms);
                if let Some(ms) = served_ms {
                    self.step_served_samples.push(ms);
                }
            }
        }
        if let Some(how) = f.how_served {
            self.layers_from.get_or_insert(how.layers);
            let load = how.load_us / 1000;
            self.load_ms = Some(self.load_ms.unwrap_or(0).saturating_add(load));
        }
    }

    /// The median step, as this node timed it.
    pub fn step_ms(&self) -> Option<u32> {
        median(&self.step_samples)
    }

    /// The median of what the peer said it held each step for.
    pub fn step_served_ms(&self) -> Option<u32> {
        median(&self.step_served_samples)
    }
}

fn median(samples: &[u32]) -> Option<u32> {
    if samples.is_empty() {
        return None;
    }
    let mut v = samples.to_vec();
    v.sort_unstable();
    Some(v[v.len() / 2])
}

#[derive(Default)]
struct TraceInner {
    t_dequeued: Option<Instant>,
    /// What the request is held for while this computer fetches it: before a
    /// plan ([`RequestTrace::note_fetching_own_parts`]), or after one whose
    /// computers did not read the picture
    /// ([`RequestTrace::note_fetching_picture_reader`]).
    held_for: Option<LivePhase>,
    t_finished: Option<Instant>,
    /// Summed assembly time across attempts, ms.
    sched_ms_total: u64,
    /// How many times a pipeline was assembled. >1 means the request retried.
    assemblies: u32,
    /// What the scheduler's cost model predicted this route would cost, in ms,
    /// and the per-request forward-pass count that prediction assumed.
    predicted_ms: Option<u32>,
    assumed_forward_passes: Option<u32>,
    /// The tokens a round of a split this prediction divided those passes by
    /// (`split_rounds`, FUTURE_WORK #3 (d)); `None` = one round a token.
    assumed_tokens_per_round: Option<f32>,
    /// The kind of reply that figure was the splits of (`pipeline::reply_kind`,
    /// #469); `None` where the plan did not ask.
    assumed_reply_kind: Option<&'static str>,
    predicted_terms: Option<PredictedTerms>,
    /// What one more pass of the plan costs, where it is a chain its head
    /// leads (`parallax::led_pass_ms`, #492): the figure the delegated
    /// split's decode, timed here, is measured against. `None` otherwise.
    led_pass_ms: Option<f32>,
    route: Route,
    segments: Vec<SegmentTrace>,
    /// Every computer any attempt of this request was planned onto or handed
    /// over to — `(full node id, is it this one)`, first-seen order (#302).
    /// `segments` is the route the reply FINISHED on and is replaced by every
    /// plan; this only grows, so a request re-planned off a peer that failed
    /// still names that peer, which may have been handed its hidden states
    /// (or, for a hand-off, its prompt).
    every_node: Vec<(String, bool)>,
    prompt_tokens: u32,
    completion_tokens: u32,
    outcome: Outcome,
    /// Latest pre-first-token progress report, if the request is still in a
    /// phase that has one. Cleared once tokens start flowing — at that point
    /// TTFT is the honest answer and a stale "prefill 100%" would be noise.
    progress: Option<ProgressSnapshot>,
    /// When the current phase began, and how far along it already was. The rate
    /// is measured from THIS request's own updates rather than a global average,
    /// because prompt-token cost climbs with context and varies per model.
    progress_started: Option<Instant>,
    progress_base_done: u32,
    /// When the model's load should be over ([`RequestTrace::note_loading`]).
    load_ends: Option<Instant>,
}

impl TraceInner {
    /// What is left of the current phase, by its own rate or, of a load, by the
    /// clock. `None` in a load's last second and past its time: one that takes
    /// longer than its computer's others did takes nobody knows how long.
    fn eta_ms(&self) -> Option<u64> {
        let by_the_clock = || {
            let left = self.load_ends?.checked_duration_since(Instant::now())?;
            u64::try_from(left.as_millis())
                .ok()
                .filter(|ms| *ms >= 1000)
        };
        self.progress.as_ref()?.eta_ms.or_else(by_the_clock)
    }
}

/// The phase while a model is read into memory, here or on another computer.
pub const LOADING_PHASE: &str = "loading_model";

/// A point-in-time view of what a not-yet-streaming request is doing.
///
/// Prefill is linear in prompt length and ~99% of a long request, so on a modest
/// machine a large prompt runs for minutes with nothing reaching the client.
/// Without this the only honest thing a UI could say was "waiting", which is
/// indistinguishable from a hang (gotcha #191).
#[derive(Clone, Debug, serde::Serialize)]
pub struct ProgressSnapshot {
    /// `loading_model` | `prefill` — stable strings, keyed on by the admin API
    /// and the dashboard.
    pub phase: &'static str,
    pub done: u32,
    pub total: u32,
    /// Completion 0-100, or `None` when the phase has no meaningful total
    /// (model loading is per byte, not per token).
    pub percent: Option<u8>,
    /// Estimated milliseconds remaining in this phase, from the rate observed
    /// across this request's own updates. `None` until two updates have landed
    /// — a single sample cannot distinguish a slow machine from a long prompt.
    pub eta_ms: Option<u64>,
    /// Milliseconds since this phase began. Lets a caller show elapsed even
    /// when the rate is not yet established.
    pub elapsed_ms: u64,
}

/// Which of a request's stages it is in, before it starts answering.
///
/// Serialised as a stable lowercase string and translated by the dashboard —
/// the daemon never sends a sentence a client would have to show verbatim,
/// because it would then be English on every one of 21 locales.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LivePhase {
    /// Admitted, not yet started: this node is busy with other work.
    Queued,
    /// Working out which computers will run the model.
    Planning,
    /// Held until this computer's own first parts land: other computers run
    /// its requests only once it shares them (#517 (E)).
    FetchingOwnParts,
    /// Held until this computer has fetched the part of the model that reads
    /// the request's picture (#709).
    FetchingPictureReader,
    /// A plan exists and involves other computers, none of which has reported.
    ContactingNodes,
    /// A plan exists, all of it here, and the worker has not reported yet.
    Starting,
    /// Weights are being read into memory.
    LoadingModel,
    /// The request's picture is being read, here or on another computer: tens of
    /// seconds on a processor, before the prompt's own read (#725).
    ReadingPicture,
    /// The prompt is being read. Linear in prompt length and ~99% of a long
    /// request, so this is the phase most waiting actually happens in.
    ReadingPrompt,
    /// A phase the worker named that this build does not know. Forward
    /// compatibility: a newer worker must not make the line go blank.
    Working,
    /// Tokens are arriving.
    Writing,
}

impl LivePhase {
    /// Key the dashboard translates. Stable — it is a wire value.
    pub fn as_str(self) -> &'static str {
        match self {
            LivePhase::Queued => "queued",
            LivePhase::Planning => "planning",
            LivePhase::FetchingOwnParts => "fetching_own_parts",
            LivePhase::FetchingPictureReader => "fetching_picture_reader",
            LivePhase::ContactingNodes => "contacting_nodes",
            LivePhase::Starting => "starting",
            LivePhase::LoadingModel => LOADING_PHASE,
            LivePhase::ReadingPicture => "reading_picture",
            LivePhase::ReadingPrompt => "reading_prompt",
            LivePhase::Working => "working",
            LivePhase::Writing => "writing",
        }
    }
}

/// One computer's part of the plan, as the person who asked sees it.
#[derive(Debug, Clone, serde::Serialize)]
pub struct LiveNode {
    /// Short id, matching what the peer list and the network map already show.
    pub node: String,
    pub local: bool,
    pub layer_start: u32,
    pub layer_end: u32,
    pub transport: Transport,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub elapsed_ms: Option<u32>,
}

/// What a request is doing, for the client waiting on it.
///
/// Rides the response's own stream as an SSE comment, so it needs no second
/// connection, no polling, and no correlation by request id — it is already on
/// the only channel that is per-request by construction.
#[derive(Debug, Clone, serde::Serialize)]
pub struct LiveStatus {
    pub phase: LivePhase,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub percent: Option<u8>,
    pub done: u32,
    pub total: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eta_ms: Option<u64>,
    /// Since admission — the whole wait, not just the current phase. This is
    /// the number the person is actually experiencing.
    pub elapsed_ms: u64,
    pub route: Route,
    /// How many times a pipeline has been assembled. >1 means the request hit
    /// something and re-planned, which is worth showing rather than hiding
    /// behind an unchanged status line.
    pub attempt: u32,
    pub nodes: Vec<LiveNode>,
}

/// The per-request record. Cheap to clone behind an `Arc`.
pub struct RequestTrace {
    pub request_id: uuid::Uuid,
    pub model: String,
    /// OTel `gen_ai.operation.name`: chat | text_completion | embeddings | responses.
    pub operation: &'static str,
    /// Origin for every duration in the trace.
    t_admitted: Instant,
    /// Microseconds from admission to the first emitted token; 0 = not yet.
    /// An atomic rather than part of `inner` so the token channel can stamp it
    /// with a relaxed load per token instead of taking a lock.
    ttft_us: AtomicU64,
    /// Rounds this request's decode sent through the first segment of a
    /// split it drove — a plain step, a guess check — and the round trips a
    /// flow or a stream waited, counted when it ends — every attempt
    /// (`note_decode_round`, `note_decode_rounds`). An atomic for the reason
    /// `ttft_us` is one: it is stamped once a round.
    decode_rounds: AtomicU32,
    inner: Mutex<TraceInner>,
    /// The reply text the reader has been sent, and how many events carried
    /// it — what a continuation resumes from when the machine generating the
    /// reply fails mid-stream (FUTURE_WORK #236). Written only by the token
    /// channel after a successful send (`router::StreamingTokenTx`). Kept apart
    /// from `inner` so no snapshot can ever carry reply text into diagnostics,
    /// and dropped when the request finishes.
    streamed: Mutex<crate::types::ReplyContinuation>,
    /// Whether this request has been published (`SharedState::publish_request_trace`).
    /// A request is counted ONCE whoever finishes it: a fast-path request
    /// refused for memory is handed to the router with its trace, and both the
    /// router and the stream that began it finish and publish that one record.
    published: AtomicBool,
}

impl RequestTrace {
    pub fn new(request_id: uuid::Uuid, model: impl Into<String>, operation: &'static str) -> Self {
        Self {
            request_id,
            model: model.into(),
            operation,
            t_admitted: Instant::now(),
            ttft_us: AtomicU64::new(0),
            decode_rounds: AtomicU32::new(0),
            inner: Mutex::new(TraceInner::default()),
            streamed: Mutex::new(crate::types::ReplyContinuation::default()),
            published: AtomicBool::new(false),
        }
    }

    /// True the FIRST time it is asked, false ever after — the one test of
    /// whether this request has been published yet.
    pub(crate) fn first_publication(&self) -> bool {
        !self.published.swap(true, Ordering::AcqRel)
    }

    /// Text the reader has been sent. Called by the token channel once a send
    /// has succeeded — never for text that did not reach the reader.
    pub fn note_streamed(&self, text: &str) {
        if text.is_empty() {
            return;
        }
        let mut s = self.streamed.lock().unwrap_or_else(|e| e.into_inner());
        s.text.push_str(text);
        s.tokens = s.tokens.saturating_add(1);
    }

    /// Everything the reader has been sent so far.
    pub fn streamed_so_far(&self) -> crate::types::ReplyContinuation {
        self.streamed
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Poisoning can only happen if a thread panicked mid-update. The trace is
    /// diagnostic; losing a field is strictly better than turning an unrelated
    /// panic into a second one on a request that would otherwise succeed.
    fn lock(&self) -> std::sync::MutexGuard<'_, TraceInner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Request left the queue and began dispatch.
    pub fn mark_dequeued(&self) {
        self.lock().t_dequeued = Some(Instant::now());
    }

    /// Record pre-first-token progress, deriving percent and an ETA.
    ///
    /// The rate comes from this request's own updates since the phase began, so
    /// the first update establishes only a baseline and yields no ETA — one
    /// sample cannot separate "slow machine" from "long prompt", and a
    /// confidently wrong first estimate is worse than none.
    ///
    /// Ignored once the first token is stamped, read under the lock
    /// [`Self::mark_first_token`]'s clear takes: a hand-off's last read report
    /// travels apart from its tokens and can land after them, and a
    /// continuation's "Loading the model…" can start mid-reply (#549 (a)/(b),
    /// pre-release review 2026-12-05). Set then, it outlived the clear and showed
    /// "reading prompt" in the active-requests list and the stream's keep-alive
    /// comments for the rest of the reply. This is the one writer, so every
    /// source is covered.
    pub fn set_progress(&self, phase: &'static str, done: u32, total: u32) {
        self.note_progress(phase, done, total, None);
    }

    /// The model is being read into memory, which takes about `takes` more:
    /// what the computer that reads it was timed at, `None` where it never was
    /// (a guess would be shown as a promise).
    pub fn note_loading(&self, takes: Option<std::time::Duration>) {
        self.note_progress(LOADING_PHASE, 0, 0, takes);
    }

    fn note_progress(
        &self,
        phase: &'static str,
        done: u32,
        total: u32,
        takes: Option<std::time::Duration>,
    ) {
        let now = Instant::now();
        let mut inner = self.lock();
        if self.ttft_us.load(Ordering::Relaxed) != 0 {
            return;
        }

        // A phase change restarts the measurement: ms-per-token during prefill
        // says nothing about how long loading weights will take.
        let phase_changed = inner.progress.as_ref().map(|p| p.phase) != Some(phase);
        if phase_changed || inner.progress_started.is_none() {
            inner.progress_started = Some(now);
            inner.progress_base_done = done;
        }

        inner.load_ends = takes.and_then(|t| now.checked_add(t));

        let started = inner.progress_started.unwrap_or(now);
        let elapsed = now.saturating_duration_since(started);
        let advanced = done.saturating_sub(inner.progress_base_done);
        let remaining = total.saturating_sub(done);

        let eta_ms = if advanced > 0 && remaining > 0 && elapsed.as_millis() > 0 {
            let per_unit_ms = elapsed.as_secs_f64() * 1000.0 / advanced as f64;
            let eta = per_unit_ms * remaining as f64;
            eta.is_finite().then(|| eta.round() as u64)
        } else {
            None
        };

        inner.progress = Some(ProgressSnapshot {
            phase,
            done,
            total,
            percent: (total > 0).then(|| ((done as u64 * 100) / total as u64).min(100) as u8),
            eta_ms,
            elapsed_ms: elapsed.as_millis() as u64,
        });
    }

    /// Latest progress snapshot, if the request is still pre-first-token.
    pub fn progress(&self) -> Option<ProgressSnapshot> {
        let inner = self.lock();
        let mut snap = inner.progress.clone()?;
        // `elapsed_ms` is answered at READ time, not frozen at the last worker
        // update. Updates arrive one per prefill chunk, which on a slow machine
        // is tens of seconds apart — a reader polling in between would otherwise
        // see the same stale number every time and could not tell a working
        // request from a stuck one. Observed on the Proxmox CPU node
        // (2026-07-28): six consecutive polls all reporting elapsed 0.0s.
        if let Some(started) = inner.progress_started {
            snap.elapsed_ms = started.elapsed().as_millis() as u64;
        }
        snap.eta_ms = inner.eta_ms();
        Some(snap)
    }

    /// What this request is doing RIGHT NOW, for a client that has asked a
    /// question and is looking at an empty box.
    ///
    /// **Every field is read off state the trace already records.** Nothing here
    /// is invented to fill the silence: the phase is derived from which marks
    /// have been made (`mark_dequeued`, `mark_assembled`, `set_progress`,
    /// `mark_first_token`), and the node list is the assembled pipeline. A
    /// status line that cycles through plausible-sounding stages regardless of
    /// what the node is doing is worse than "Thinking…", because it looks like
    /// information.
    ///
    /// The gap this closes is the one nobody could see: the worker reports
    /// `loading_model` and `prefill`, and those are the long phases, but they
    /// only begin once a plan exists and a worker has the request. Before that
    /// — queued, and the pipeline being assembled, which on a cold swarm means
    /// waiting on DHT lookups — the trace knew exactly what was happening and
    /// nothing asked it.
    pub fn live_status(&self) -> LiveStatus {
        let ttft = self.ttft_us.load(Ordering::Relaxed) != 0;
        let inner = self.lock();

        let progress = inner.progress.clone();
        let phase = if ttft {
            // Tokens are flowing; the client has better evidence than this.
            LivePhase::Writing
        } else if let Some(p) = progress.as_ref() {
            match p.phase {
                LOADING_PHASE => LivePhase::LoadingModel,
                "prefill" => LivePhase::ReadingPrompt,
                crate::daemon::state::pictures::PICTURE_PHASE => LivePhase::ReadingPicture,
                _ => LivePhase::Working,
            }
        } else if let (Some(held), Some(_)) = (inner.held_for, inner.t_dequeued) {
            held
        } else if inner.segments.is_empty() {
            // No plan yet. Which side of the queue it is on is the difference
            // between "this node is busy" and "this node is looking for
            // somewhere to run it", and those are not the same wait.
            match inner.t_dequeued {
                None => LivePhase::Queued,
                Some(_) => LivePhase::Planning,
            }
        } else if inner.segments.iter().any(|seg| !seg.is_local) {
            // A plan naming another computer, but no worker has reported yet.
            LivePhase::ContactingNodes
        } else {
            LivePhase::Starting
        };

        LiveStatus {
            phase,
            percent: progress.as_ref().and_then(|p| p.percent),
            done: progress.as_ref().map(|p| p.done).unwrap_or(0),
            total: progress.as_ref().map(|p| p.total).unwrap_or(0),
            eta_ms: inner.eta_ms(),
            elapsed_ms: self.t_admitted.elapsed().as_millis() as u64,
            route: inner.route,
            attempt: inner.assemblies,
            nodes: inner
                .segments
                .iter()
                .map(|seg| LiveNode {
                    node: seg.short_node().to_string(),
                    local: seg.is_local,
                    layer_start: seg.layer_start,
                    layer_end: seg.layer_end,
                    transport: seg.transport,
                    elapsed_ms: seg.elapsed_ms,
                })
                .collect(),
        }
    }

    /// Drop progress once the request is actually producing output. Called from
    /// the same place TTFT is stamped, so the two can never disagree about
    /// whether the request has started answering.
    pub fn clear_progress(&self) {
        let mut inner = self.lock();
        inner.progress = None;
        inner.progress_started = None;
        inner.progress_base_done = 0;
        inner.load_ends = None;
    }

    /// Drop progress only while it still shows `phase` — for a phase one
    /// party put up that another may already have replaced (a hand-off's
    /// "Loading the model…", #549 (b): the peer's read report that took its
    /// place is kept). One lock, so a report landing between a look and a
    /// clear is never the one cleared.
    pub fn clear_progress_in(&self, phase: &'static str) {
        let mut inner = self.lock();
        if inner.progress.as_ref().is_some_and(|p| p.phase == phase) {
            inner.progress = None;
            inner.progress_started = None;
            inner.progress_base_done = 0;
            inner.load_ends = None;
        }
    }

    /// Pipeline assembled. Records the route and the segment layout in one
    /// call so the two can never disagree.
    ///
    /// `sched_ms` is the caller's own measurement of how long assembly took, and
    /// is ACCUMULATED across calls. It is not derived from the dequeue timestamp:
    /// a request that fails and retries assembles twice, and deriving from
    /// dequeue would charge the first attempt's whole execution to "scheduling".
    /// Observed live 2026-07-26 reporting `sched_ms=13033` for two assemblies
    /// that each took ~0ms — actively misleading, since the symptom table in
    /// `docs/DIAGNOSTICS.md` reads a large value as "the scheduler is struggling
    /// to find holders".
    ///
    /// Route and segments are OVERWRITTEN, not accumulated: the last assembly is
    /// the one that actually served.
    /// Record what the cost model expected this route to cost.
    ///
    /// Separate from [`Self::mark_assembled`] rather than a parameter on it:
    /// not every route has a priced figure — a local-only run has no route
    /// choice to explain — and threading an `Option` through the greedy path
    /// and a dozen test call sites would say nothing at any of them.
    ///
    /// Written by `scheduler::note_route_prediction`, which every returned
    /// plan goes through: the priced chain AND the four hand-off returns ahead
    /// of it. Wiring it to the chain alone left the shape the calibration
    /// question is actually about — the boomerang of #447(iii) — recording
    /// nothing at all.
    /// The price of one more pass of the plan just made, where it is a chain
    /// its head leads, else `None` (`led_pass_ms`, #492) — written beside
    /// every prediction, so a retry's plan replaces the one before it.
    pub fn note_led_pass_price(&self, ms: Option<f32>) {
        self.lock().led_pass_ms = ms;
    }

    /// [`Self::note_led_pass_price`]'s figure for the plan the request is on.
    pub fn led_pass_price(&self) -> Option<f32> {
        self.lock().led_pass_ms
    }

    pub fn note_predicted_cost(
        &self,
        ms: u32,
        assumed_forward_passes: u32,
        assumed_tokens_per_round: Option<f32>,
        terms: PredictedTerms,
    ) {
        let mut g = self.lock();
        g.predicted_ms = Some(ms);
        g.assumed_forward_passes = Some(assumed_forward_passes);
        g.assumed_tokens_per_round = assumed_tokens_per_round;
        g.predicted_terms = Some(terms);
    }

    /// Drop the prediction of a plan the request will not run.
    pub fn forget_predicted_cost(&self) {
        let mut g = self.lock();
        g.predicted_ms = None;
        g.assumed_forward_passes = None;
        g.assumed_tokens_per_round = None;
        g.predicted_terms = None;
    }

    /// The kind of reply this request's split is priced for (#469), as its
    /// figures are kept (`split_rounds::ReplyKind`); written where the router
    /// plans it, beside the price's own guess-ahead inputs.
    pub fn note_reply_kind(&self, kind: crate::daemon::state::split_rounds::ReplyKind) {
        self.lock().assumed_reply_kind = Some(kind.as_str());
    }

    /// One round of a split's decode left for the first segment — a plain
    /// step or a guess check. Called where each leaves
    /// (`forward_through_segments` past the prompt pass,
    /// `forward_verify_through_segments`), never by a path's own loop, so a
    /// new path that sends through them is counted.
    pub fn note_decode_round(&self) {
        self.note_decode_rounds(1);
    }

    /// `rounds` at once: what a path whose forwards overlap (the flow, the
    /// continuous stream) waited, counted when it ends
    /// (`split_rounds::round_trips_waited`) — one a forward would read its
    /// yield at a fraction of what it is.
    pub fn note_decode_rounds(&self, rounds: u32) {
        self.decode_rounds.fetch_add(rounds, Ordering::Relaxed);
    }

    /// Rounds counted so far, every attempt — `PipelineExecutor::execute`
    /// reads it before and after an attempt.
    pub fn decode_rounds(&self) -> u32 {
        self.decode_rounds.load(Ordering::Relaxed)
    }

    /// A plan for this request was made: it is now the route the reply is on,
    /// and every computer it names joins [`TraceInner::every_node`].
    pub fn mark_assembled(&self, route: Route, segments: Vec<SegmentTrace>, sched_ms: u64) {
        let mut g = self.lock();
        g.sched_ms_total += sched_ms;
        g.assemblies += 1;
        g.route = route;
        g.note_nodes(&segments);
        g.segments = segments;
    }

    /// The running plan changed shape without a new plan — a stand-in took a
    /// failed segment over (`PipelineExecutor::install_takeover`). The reply
    /// now finishes on `segments`; not an attempt, so `assemblies` stays.
    pub fn retake(&self, segments: Vec<SegmentTrace>) {
        let mut g = self.lock();
        g.route = classify_route(&segments);
        g.note_nodes(&segments);
        g.segments = segments;
    }

    /// Whether the request is held for this computer's own parts
    /// (`router::distributed_exec::hold_for_own_parts`): what its asker is
    /// shown while it waits, never "working out where to run this".
    pub fn note_fetching_own_parts(&self, held: bool) {
        self.lock().held_for = held.then_some(LivePhase::FetchingOwnParts);
    }

    /// Whether the request is held while this computer fetches the part that
    /// reads its picture (`router::picture_reader`).
    pub fn note_fetching_picture_reader(&self, held: bool) {
        self.lock().held_for = held.then_some(LivePhase::FetchingPictureReader);
    }

    /// A computer this request was sent to outside any plan's route — a
    /// stand-in a failover sent the segment to, whether or not it then
    /// answered.
    pub fn note_reached(&self, node_id: &NodeId, is_local: bool) {
        self.lock().note_node(node_id.to_string(), is_local);
    }

    /// First token reached the client. Idempotent and lock-free; safe to call
    /// on every token, which is what makes it correct from the channel wrapper
    /// rather than from each of the seven emit sites.
    pub fn mark_first_token(&self) {
        if self.ttft_us.load(Ordering::Relaxed) != 0 {
            return;
        }
        // Clamp to >=1us so 0 keeps meaning "unset" for a token that arrives
        // within the timer's resolution.
        let us = (self.t_admitted.elapsed().as_micros() as u64).max(1);
        let won = self
            .ttft_us
            .compare_exchange(0, us, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok();
        // Only the thread that actually stamped TTFT clears progress, so the
        // mutex is taken once per request rather than once per token — this
        // function is called on every token precisely because that is cheap.
        // Tying the two together here is what stops a finished request still
        // advertising "prefill 100%, eta 0".
        if won {
            self.clear_progress();
        }
    }

    /// Attach one forward's timing to a segment already recorded by
    /// `mark_assembled`.
    pub fn record_segment_timing(&self, index: u16, forward: SegmentForward) {
        let mut g = self.lock();
        if let Some(seg) = g.segments.iter_mut().find(|s| s.index == index) {
            seg.elapsed_ms = Some(forward.elapsed_ms);
            seg.activation_bytes = Some(forward.activation_bytes);
            seg.forwards.note(forward);
        }
    }

    /// Request finished. `outcome` is terminal; later calls are ignored so a
    /// cancellation racing a completion cannot rewrite history.
    pub fn mark_finished(&self, outcome: Outcome, prompt_tokens: u32, completion_tokens: u32) {
        let mut g = self.lock();
        if g.t_finished.is_some() {
            return;
        }
        g.t_finished = Some(Instant::now());
        g.outcome = outcome;
        g.prompt_tokens = prompt_tokens;
        g.completion_tokens = completion_tokens;
        drop(g);
        // A finished request is continued no more; the reply text goes.
        *self.streamed.lock().unwrap_or_else(|e| e.into_inner()) =
            crate::types::ReplyContinuation::default();
    }

    /// Close the trace from a request's result — the one reading of a result
    /// as an outcome, for every router completion path.
    ///
    /// A failed request still counts the tokens its reader was shown
    /// (`streamed_so_far`, read before `mark_finished` clears it), and a
    /// request whose reader left (`cancel::is_request_abandoned`) is
    /// `Cancelled`, not an error: a tester who pressed Stop after 30 s of
    /// output saw `outcome=error tokens=0` logged for it (field report
    /// 2026-10-15). Nor is it `Ok` where the coordinator handed back what it
    /// had written (`cancel::reader_left`, #724): a finished reply's length
    /// prices the next one (`ReplyLengths`) and its time enters the latency
    /// figures.
    pub fn finish_from(
        &self,
        request: &crate::types::InferenceRequest,
        output: &Result<crate::inference::router::InferenceOutput, crate::error::SwarmError>,
    ) {
        let left = crate::inference::cancel::reader_left(request, output.as_ref().err());
        let shown = self.streamed_so_far().tokens;
        match output {
            Ok(r) if left => self.mark_finished(
                Outcome::Cancelled,
                r.prompt_tokens,
                r.completion_tokens.max(shown),
            ),
            Ok(r) => self.mark_finished(Outcome::Ok, r.prompt_tokens, r.completion_tokens),
            Err(_) if left => self.mark_finished(Outcome::Cancelled, 0, shown),
            Err(e) => self.mark_finished(Outcome::Error(error_kind(e).to_string()), 0, shown),
        }
    }

    /// Immutable view for rendering. Taken once per surface.
    pub fn snapshot(&self) -> TraceSnapshot {
        let g = self.lock();
        let ttft_us = self.ttft_us.load(Ordering::Relaxed);
        let total_ms = g
            .t_finished
            .unwrap_or_else(Instant::now)
            .duration_since(self.t_admitted)
            .as_millis() as u64;
        let ttft_ms = (ttft_us > 0).then(|| (ttft_us as f64 / 1000.0).round() as u64);

        // Decode is everything after the first token. Without a first-token
        // stamp (non-streaming paths that never emit incrementally) there is no
        // honest split, so report None rather than pretending total == decode.
        let decode_ms = ttft_ms.map(|t| total_ms.saturating_sub(t));
        // OTel `time_per_output_token` explicitly excludes the first token.
        let tpot_ms = match (decode_ms, g.completion_tokens) {
            (Some(d), n) if n > 1 => Some(d as f64 / (n - 1) as f64),
            _ => None,
        };
        let tok_per_sec = if total_ms > 0 && g.completion_tokens > 0 {
            Some(g.completion_tokens as f64 * 1000.0 / total_ms as f64)
        } else {
            None
        };

        TraceSnapshot {
            request_id: self.request_id,
            model: self.model.clone(),
            operation: self.operation,
            route: g.route,
            queue_ms: g
                .t_dequeued
                .map(|t| t.duration_since(self.t_admitted).as_millis() as u64),
            sched_ms: (g.assemblies > 0).then_some(g.sched_ms_total),
            assemblies: g.assemblies,
            predicted_ms: g.predicted_ms,
            assumed_forward_passes: g.assumed_forward_passes,
            assumed_tokens_per_round: g.assumed_tokens_per_round,
            assumed_reply_kind: g.assumed_reply_kind,
            decode_rounds: self.decode_rounds.load(Ordering::Relaxed),
            predicted_terms: g.predicted_terms,
            ttft_ms,
            decode_ms,
            tpot_ms,
            total_ms,
            tok_per_sec,
            prompt_tokens: g.prompt_tokens,
            completion_tokens: g.completion_tokens,
            outcome: g.outcome.clone(),
            segments: g.segments.clone(),
            all_nodes: g
                .every_node
                .iter()
                .map(|(id, _)| id[..id.len().min(8)].to_string())
                .collect(),
            all_peers: g.every_node.iter().filter(|(_, local)| !local).count(),
            finished_at_ms: chrono::Utc::now().timestamp_millis()
                - g.t_finished
                    .map_or(0, |t| i64::try_from(t.elapsed().as_millis()).unwrap_or(0)),
        }
    }
}

impl TraceInner {
    fn note_nodes(&mut self, segments: &[SegmentTrace]) {
        for s in segments {
            self.note_node(s.node_id.clone(), s.is_local);
        }
    }

    fn note_node(&mut self, node_id: String, is_local: bool) {
        if !self.every_node.iter().any(|(id, _)| *id == node_id) {
            self.every_node.push((node_id, is_local));
        }
    }
}

/// The cost model's terms for a priced route, summed over its segments, in ms
/// — `scheduler::parallax::VertexCost`'s, whole numbers. `queue_ms` is its
/// `load_ms` (the candidates' other requests), named for what it is beside
/// `cold_load_ms` (reading the weights in).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct PredictedTerms {
    pub network_ms: u32,
    pub compute_ms: u32,
    pub prefill_ms: u32,
    pub queue_ms: u32,
    pub transfer_ms: u32,
    pub cold_load_ms: u32,
}

/// A rendered, immutable view of a [`RequestTrace`].
#[derive(Debug, Clone, serde::Serialize)]
pub struct TraceSnapshot {
    pub request_id: uuid::Uuid,
    pub model: String,
    pub operation: &'static str,
    pub route: Route,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub queue_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sched_ms: Option<u64>,
    /// What the scheduler's cost model predicted, beside what it actually cost.
    ///
    /// The routing model is a stack of estimates that has never been checked
    /// against an outcome on a live request. `ASSUMED_FORWARD_PASSES` is the
    /// sharpest example: since v0.3.164 it decides every delegation, and the
    /// field A/B for that change measured a topology the model said should be
    /// ~5x apart running at a dead heat — with no way to tell whether the error
    /// is the forward-pass count or the per-token network term.
    ///
    /// This does not answer that. It makes it answerable from ordinary logs:
    /// `predicted_ms` against `total_ms` on the same line, over real traffic,
    /// with `tokens` right there to check the count against
    /// `assumed_forward_passes`. See `docs/FUTURE_WORK.md` — and do NOT tune the
    /// constant from a single request.
    pub predicted_ms: Option<u32>,
    /// The forward-pass count that prediction assumed, carried so the line is
    /// self-describing: reading a log a month from now, the constant may have
    /// moved.
    pub assumed_forward_passes: Option<u32>,
    /// The tokens a round of a split those passes were divided by — `None`
    /// where the price assumed one round a token (FUTURE_WORK #3 (d)).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub assumed_tokens_per_round: Option<f32>,
    /// The kind of reply whose splits that figure came from (#469).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub assumed_reply_kind: Option<&'static str>,
    /// Rounds the decode of a split this node drove sent through its first
    /// segment, every attempt; 0 where none ran here. Beside `tokens`, the
    /// tokens a round actually yielded — what the line above assumed.
    pub decode_rounds: u32,
    /// What `predicted_ms` is made of, term by term (`PredictedTerms`), so a
    /// fit over ordinary logs can tell which term is off — the total alone
    /// could not say (FUTURE_WORK #3, 2026-10-10: the error grows with the
    /// plan's hops, not with the reply's length).
    pub predicted_terms: Option<PredictedTerms>,
    /// Pipeline assemblies performed. >1 means the request was retried, which is
    /// worth seeing next to the timings — a slow request that retried is a
    /// different problem from one that was simply slow.
    pub assemblies: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ttft_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decode_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tpot_ms: Option<f64>,
    pub total_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tok_per_sec: Option<f64>,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub outcome: Outcome,
    /// The route the request FINISHED on.
    pub segments: Vec<SegmentTrace>,
    /// Short ids of every computer any attempt was planned onto or handed over
    /// to, this one included, first-seen order (#302) — a superset of
    /// `segments`' nodes, different only where a re-plan or a takeover moved
    /// the request.
    pub all_nodes: Vec<String>,
    /// How many of `all_nodes` are OTHER computers.
    pub all_peers: usize,
    /// When it was over, as a clock shows it: which answer this was, for the
    /// person reading the list (#748). Unix milliseconds.
    pub finished_at_ms: i64,
}

impl TraceSnapshot {
    /// Comma-joined short node ids in segment order, e.g. `0718d8b9,96842635`.
    pub fn nodes_csv(&self) -> String {
        self.segments
            .iter()
            .map(|s| s.short_node())
            .collect::<Vec<_>>()
            .join(",")
    }

    /// Comma-joined regions, `??` where a peer declared none (region is a
    /// voluntary field). Empty string when no segment declared one at all, so
    /// the header can be omitted entirely rather than sent as noise.
    pub fn regions_csv(&self) -> String {
        self.regions().join(",")
    }

    /// Each segment's region, `??` where its computer declared none; empty
    /// when no segment declared one at all.
    pub fn regions(&self) -> Vec<String> {
        if !self.segments.iter().any(|s| s.region.is_some()) {
            return Vec::new();
        }
        self.segments
            .iter()
            .map(|s| s.region.clone().unwrap_or_else(|| "??".to_string()))
            .collect()
    }

    /// Number of remote hops. 0 for a purely local request.
    pub fn remote_segments(&self) -> usize {
        self.segments.iter().filter(|s| !s.is_local).count()
    }

    /// The single greppable completion line. This is what makes a log file
    /// analysable without reconstructing a route from a dozen interleaved DIAG
    /// lines across two machines.
    pub fn log_line(&self) -> String {
        use std::fmt::Write as _;
        let mut s = String::with_capacity(256);
        let _ = write!(
            s,
            "request_id={} route={} segments={} model={}",
            self.request_id,
            self.route.as_str(),
            self.segments.len(),
            self.model
        );
        if !self.segments.is_empty() {
            let _ = write!(s, " nodes={}", self.nodes_csv());
        }
        let regions = self.regions_csv();
        if !regions.is_empty() {
            let _ = write!(s, " regions={regions}");
        }
        for (k, v) in [
            ("queue_ms", self.queue_ms),
            ("sched_ms", self.sched_ms),
            ("ttft_ms", self.ttft_ms),
            ("decode_ms", self.decode_ms),
        ] {
            if let Some(v) = v {
                let _ = write!(s, " {k}={v}");
            }
        }
        // >1 assembly means the request retried. A slow request that retried is
        // a different problem from one that was simply slow, so surface it rather
        // than leaving the reader to infer it from an inflated duration.
        if self.assemblies > 1 {
            let _ = write!(s, " assemblies={}", self.assemblies);
        }
        // Only where an attempt reached a computer the final route does not
        // name (#302) — otherwise it repeats `nodes`.
        if self
            .all_nodes
            .iter()
            .any(|n| !self.segments.iter().any(|seg| seg.short_node() == n))
        {
            let _ = write!(s, " all_nodes={}", self.all_nodes.join(","));
        }
        let _ = write!(
            s,
            " total_ms={} prompt_tokens={} tokens={}",
            self.total_ms, self.prompt_tokens, self.completion_tokens
        );
        // What the cost model expected, beside what it cost, and the token
        // assumption beside the tokens actually produced. Both only where a
        // route was priced — on a local single-segment request there is no
        // prediction and the comparison would be noise.
        if let Some(p) = self.predicted_ms {
            let _ = write!(s, " predicted_ms={p}");
            if let Some(a) = self.assumed_forward_passes {
                let _ = write!(s, " assumed_forward_passes={a}");
            }
            if let Some(t) = self.assumed_tokens_per_round {
                let _ = write!(s, " assumed_tokens_per_round={t:.2}");
                if let Some(kind) = self.assumed_reply_kind {
                    let _ = write!(s, " reply_kind={kind}");
                }
            }
            if let Some(t) = self.predicted_terms {
                let _ = write!(
                    s,
                    " predicted_terms=net:{}/compute:{}/prompt:{}/queue:{}/transfer:{}/cold:{}",
                    t.network_ms,
                    t.compute_ms,
                    t.prefill_ms,
                    t.queue_ms,
                    t.transfer_ms,
                    t.cold_load_ms
                );
            }
        }
        // The rounds the prompt pass did not take — beside `tokens`, what a
        // round of this split yielded (FUTURE_WORK #3 (d)).
        if self.decode_rounds > 0 {
            let _ = write!(s, " decode_rounds={}", self.decode_rounds);
        }
        if let Some(t) = self.tok_per_sec {
            let _ = write!(s, " tok_per_sec={t:.1}");
        }
        if let Some(t) = self.tpot_ms {
            let _ = write!(s, " tpot_ms={t:.1}");
        }
        for seg in &self.segments {
            let i = seg.index;
            let f = &seg.forwards;
            if let Some(ms) = f.prompt_ms {
                let _ = write!(s, " seg{i}_prompt_ms={ms}");
            }
            if let Some(ms) = f.prompt_served_ms {
                let _ = write!(s, " seg{i}_prompt_served_ms={ms}");
            }
            if let Some(ms) = f.step_ms() {
                let _ = write!(s, " seg{i}_step_ms={ms} seg{i}_steps={}", f.steps);
            }
            if let Some(ms) = f.step_served_ms() {
                let _ = write!(s, " seg{i}_step_served_ms={ms}");
            }
            if let Some(from) = f.layers_from {
                let _ = write!(s, " seg{i}_from={}", from.as_str());
            }
            if let Some(ms) = f.load_ms {
                let _ = write!(s, " seg{i}_load_ms={ms}");
            }
        }
        let bytes: u32 = self
            .segments
            .iter()
            .filter_map(|s| s.activation_bytes)
            .sum();
        if bytes > 0 {
            let _ = write!(s, " activation_bytes={bytes}");
        }
        let _ = write!(s, " outcome={}", self.outcome.as_str());
        if let Outcome::Error(ref kind) = self.outcome {
            let _ = write!(s, " error_type={kind}");
        }
        s
    }

    /// `Server-Timing` header value (W3C). Browsers render this natively in
    /// devtools and `PerformanceServerTiming` exposes it to JS, which is why
    /// durations go here rather than in bespoke `x-swarm-*-ms` headers.
    ///
    /// Only durations known before the body flushes are usable on a streaming
    /// response; callers pass `streaming` to omit the rest. `desc` values are
    /// restricted to `[A-Za-z0-9 _-]` so they never need quoting or escaping.
    pub fn server_timing(&self, streaming: bool) -> String {
        let mut parts: Vec<String> = Vec::with_capacity(self.segments.len() + 4);
        if let Some(v) = self.queue_ms {
            parts.push(format!("queue;dur={v}"));
        }
        if let Some(v) = self.sched_ms {
            parts.push(format!("sched;dur={v}"));
        }
        if !streaming {
            if let Some(v) = self.ttft_ms {
                parts.push(format!("ttft;dur={v}"));
            }
            if let Some(v) = self.decode_ms {
                parts.push(format!("decode;dur={v}"));
            }
            parts.push(format!("total;dur={}", self.total_ms));
            for seg in &self.segments {
                if let Some(ms) = seg.typical_ms() {
                    parts.push(format!(
                        "seg{};dur={};desc=\"{} L{}-{}\"",
                        seg.index,
                        ms,
                        seg.short_node(),
                        seg.layer_start,
                        seg.layer_end
                    ));
                }
            }
        }
        parts.join(", ")
    }
}

/// Build the segment list from a pipeline assignment.
///
/// Lives here rather than in the router so the mapping from "what the scheduler
/// decided" to "what we report" exists once. `local_node_id` decides `is_local`;
/// `region_of` resolves a peer's declared region (voluntary, so `None` is normal).
///
/// The `relayed` flag returned by `to_parts` must mean **this hop actually goes
/// through a relay**, not "this peer supports relaying". Passing an eligibility
/// check labelled directly-connected LAN peers as relayed — see the call site in
/// `router/distributed_exec.rs`.
pub fn segments_from_assignment<'a, S, F>(
    segments: impl Iterator<Item = &'a S>,
    local_node_id: &NodeId,
    to_parts: impl Fn(&'a S) -> (NodeId, u32, u32, Vec<u32>, bool),
    region_of: F,
) -> Vec<SegmentTrace>
where
    S: 'a,
    F: Fn(&NodeId) -> Option<String>,
{
    segments
        .enumerate()
        .map(|(i, s)| {
            let (node_id, layer_start, layer_end, shard_indices, relayed) = to_parts(s);
            let is_local = &node_id == local_node_id;
            SegmentTrace {
                index: i as u16,
                region: if is_local { None } else { region_of(&node_id) },
                node_id: node_id.to_string(),
                is_local,
                layer_start,
                layer_end,
                shard_indices,
                transport: match (is_local, relayed) {
                    (true, _) => Transport::Local,
                    (false, true) => Transport::Relayed,
                    (false, false) => Transport::Direct,
                },
                elapsed_ms: None,
                activation_bytes: None,
                forwards: SegmentForwards::default(),
            }
        })
        .collect()
}

/// Which computers served a request — the facts a reply reports about its own
/// route, in every form it reports them (#251 (3)).
///
/// The ONE reading of a trace for that purpose: the `x-swarm-*` headers of a
/// reply that is not streamed ([`response_headers`]) and the `swarmllm.route`
/// object in a reply's body — the finish chunk of a streamed chat completion,
/// an Anthropic `message_delta`, the Responses API's response object, an MCP
/// result's `_meta` — are all built from it, so no surface can describe the
/// same request differently from another.
///
/// `route` … `regions` describe the route the reply FINISHED on; `attempts`,
/// `all_nodes` and `all_peers` every computer any attempt reached (#302). A
/// request that failed on a peer and was re-planned onto this computer used
/// to say only `local` — while that peer had been handed its hidden states,
/// or had written the first part of a continued reply. The answer #251 (3)
/// promised is "which computers served this", so both are reported, here and
/// in the headers alike. (OpenRouter's reply names only the model a fallback
/// ended on; a swarm's privacy question needs the machines tried too.)
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RouteSummary {
    /// `local`, `distributed`, … — [`Route::as_str`].
    pub route: String,
    /// Pipeline segments, this computer's included.
    pub segments: usize,
    /// Segments run by OTHER computers. Distinct from `segments`: a
    /// two-segment pipeline with one local segment used one peer, and "2
    /// peers" would be wrong. Given rather than left for a reader to derive,
    /// since the local/remote split is not recoverable from the node list.
    pub peers: usize,
    /// Short node ids in segment order, e.g. `["0718d8b9", "96842635"]`.
    pub nodes: Vec<String>,
    /// Each segment's declared region, `??` where its computer declared none;
    /// empty, and left out, when no segment declared one (region is voluntary).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub regions: Vec<String>,
    /// How many times the request was planned: 1 unless a failure re-planned
    /// it or a reply was continued elsewhere. A stand-in taking one segment
    /// over is not a new plan.
    #[serde(default)]
    pub attempts: u32,
    /// Short ids of EVERY computer any attempt was planned onto or handed over
    /// to, this one included, first-seen order — `nodes` and anything a
    /// failure moved the request off.
    #[serde(default)]
    pub all_nodes: Vec<String>,
    /// How many of `all_nodes` are OTHER computers: `peers` plus any an
    /// earlier attempt reached.
    #[serde(default)]
    pub all_peers: usize,
}

impl TraceSnapshot {
    /// This request's route, as every reply reports it — see [`RouteSummary`].
    pub fn route_summary(&self) -> RouteSummary {
        RouteSummary {
            route: self.route.as_str().to_string(),
            segments: self.segments.len(),
            peers: self.remote_segments(),
            nodes: self
                .segments
                .iter()
                .map(|s| s.short_node().to_string())
                .collect(),
            regions: self.regions(),
            attempts: self.assemblies,
            all_nodes: self.all_nodes.clone(),
            all_peers: self.all_peers,
        }
    }
}

/// Response headers describing how a request was served.
///
/// Returned as name/value pairs rather than written into a specific response
/// type so the OpenAI, Anthropic and Responses paths attach the same set
/// through one function — the alternative is hand-built header blocks that
/// drift, which is the defect `.claude/rules/architecture.md` documents. The
/// routing identity comes from [`TraceSnapshot::route_summary`], the reading a
/// streamed reply puts in its body, so a header and a body cannot disagree.
///
/// Routing identity goes in `x-swarm-*`; durations go in the W3C
/// `Server-Timing` header, which browser devtools renders natively and
/// `PerformanceServerTiming` exposes to JS.
///
/// `streaming` leaves out what is unknown until the body ends —
/// time-to-first-token and decode time — rather than sending zeros. No SSE
/// response is given these headers (they would flush before a route exists);
/// a streamed reply names its route in its body instead.
pub fn response_headers(snap: &TraceSnapshot, streaming: bool) -> Vec<(&'static str, String)> {
    let summary = snap.route_summary();
    let mut out = Vec::with_capacity(5);
    out.push(("x-swarm-route", summary.route));
    out.push(("x-swarm-segments", summary.segments.to_string()));
    out.push(("x-swarm-peers", summary.peers.to_string()));
    if !summary.nodes.is_empty() {
        out.push(("x-swarm-nodes", summary.nodes.join(",")));
    }
    if !summary.regions.is_empty() {
        out.push(("x-swarm-regions", summary.regions.join(",")));
    }
    out.push(("x-swarm-attempts", summary.attempts.to_string()));
    out.push(("x-swarm-all-peers", summary.all_peers.to_string()));
    if !summary.all_nodes.is_empty() {
        out.push(("x-swarm-all-nodes", summary.all_nodes.join(",")));
    }
    let timing = snap.server_timing(streaming);
    if !timing.is_empty() {
        out.push(("server-timing", timing));
    }
    out
}

/// OTel `error.type` for a failure — the variant name, never the message.
///
/// Messages carry request ids, peer ids, offsets and file paths, so using one
/// as a metric label produces unbounded cardinality and will eventually take
/// down a scrape. Variant names are a closed set.
pub fn error_kind(err: &crate::error::SwarmError) -> &'static str {
    use crate::error::SwarmError as E;
    match err {
        E::Config(_) => "Config",
        E::CreditError(_) => "CreditError",
        E::ContextWindowReached { .. } => "ContextWindowReached",
        E::Database(_) => "Database",
        E::DecryptionFailed => "DecryptionFailed",
        E::Encryption(_) => "Encryption",
        E::Inference(_) => "Inference",
        E::InferenceTimeout(_) => "InferenceTimeout",
        E::InsufficientCapacity(_) => "InsufficientCapacity",
        E::LocalMemoryUnavailable(_) => "LocalMemoryUnavailable",
        E::LongerThanPeerServes(_) => "LongerThanPeerServes",
        E::MixedModelCopy(_) => "MixedModelCopy",
        E::InsufficientCredits { .. } => "InsufficientCredits",
        E::InsufficientDisk { .. } => "InsufficientDisk",
        E::Internal(_) => "Internal",
        E::InvalidNickname(_) => "InvalidNickname",
        E::InvalidSignature => "InvalidSignature",
        E::Io(_) => "Io",
        E::Keystore(_) => "Keystore",
        E::ModelNotAvailable(_) => "ModelNotAvailable",
        E::Network(_) => "Network",
        E::NoModelLoaded => "NoModelLoaded",
        E::NoSession(_) => "NoSession",
        E::NonceOverflow => "NonceOverflow",
        E::NotFound(_) => "NotFound",
        E::NotImplemented(_) => "NotImplemented",
        E::PeerNotFound(_) => "PeerNotFound",
        E::PeerUnresponsive(_) => "PeerUnresponsive",
        E::PipelineError(_) => "PipelineError",
        E::PromptCacheMiss(_) => "PromptCacheMiss",
        E::SegmentFailoverExhausted(_) => "SegmentFailoverExhausted",
        E::ReplyTruncated(_) => "ReplyTruncated",
        E::PrivateModeUnavailable { .. } => "PrivateModeUnavailable",
        E::LocalNetworkOnlyUnavailable { .. } => "LocalNetworkOnlyUnavailable",
        E::NeedsTheInternet { .. } => "NeedsTheInternet",
        E::TooFewPartsToUseTheSwarm { .. } => "TooFewPartsToUseTheSwarm",
        E::TooFarBehindToUseTheSwarm { .. } => "TooFarBehindToUseTheSwarm",
        E::KeptOnThisComputer { .. } => "KeptOnThisComputer",
        E::RequestKeptOnThisComputer { .. } => "RequestKeptOnThisComputer",
        E::PromptPrivacyUnavailable { .. } => "PromptPrivacyUnavailable",
        E::PromptPrivacyNeedsFinalShard { .. } => "PromptPrivacyNeedsFinalShard",
        E::EmbeddingPrivacyUnavailable { .. } => "EmbeddingPrivacyUnavailable",
        E::ModelIncompleteInSwarm { .. } => "ModelIncompleteInSwarm",
        E::ModelPartialInSwarm { .. } => "ModelPartialInSwarm",
        E::SwarmShortOfMemory { .. } => "SwarmShortOfMemory",
        E::HoldersDeclined { .. } => "HoldersDeclined",
        E::ProviderError { .. } => "ProviderError",
        E::Serialization(_) => "Serialization",
        E::ServiceUnavailable(_) => "ServiceUnavailable",
        E::ShardIntegrity { .. } => "ShardIntegrity",
        E::ShardIncomplete { .. } => "ShardIncomplete",
        E::ShardNotFound(_) => "ShardNotFound",
        E::Unauthorized(_) => "Unauthorized",
        E::LocalOnly(_) => "LocalOnly",
        E::Validation(_) => "Validation",
        E::VisionEncoderUnavailable(_) => "VisionEncoderUnavailable",
        E::PicturesNotRead { .. } => "PicturesNotRead",
        E::ToolChoiceNotFollowed(_) => "ToolChoiceNotFollowed",
    }
}

/// The one-segment, all-local layout, for paths that never build a pipeline
/// assignment (the local-complete fast path). Keeps those traces the same shape
/// as routed ones so every surface renders them identically.
pub fn local_segment(node_id: &NodeId, layer_range: (u32, u32)) -> Vec<SegmentTrace> {
    vec![SegmentTrace {
        index: 0,
        node_id: node_id.to_string(),
        is_local: true,
        region: None,
        layer_start: layer_range.0,
        layer_end: layer_range.1,
        shard_indices: Vec::new(),
        transport: Transport::Local,
        elapsed_ms: None,
        activation_bytes: None,
        forwards: SegmentForwards::default(),
    }]
}

/// Classify a route from its segments. Single definition so the log line, the
/// header and the UI can never disagree about what "distributed" means.
pub fn classify_route(segments: &[SegmentTrace]) -> Route {
    if segments.iter().any(|s| s.transport == Transport::Relayed) {
        return Route::Relayed;
    }
    if segments.iter().any(|s| !s.is_local) {
        return Route::Distributed;
    }
    if segments.len() > 1 {
        return Route::Split;
    }
    Route::Local
}

#[cfg(test)]
mod tests {
    #[test]
    fn progress_elapsed_advances_between_worker_updates() {
        // A reader polling between updates must see time moving. Frozen
        // elapsed made a working request indistinguishable from a stuck one.
        let t = RequestTrace::new(uuid::Uuid::new_v4(), "m", "chat");
        t.set_progress("prefill", 128, 4096);
        let first = t.progress().unwrap().elapsed_ms;
        std::thread::sleep(std::time::Duration::from_millis(25));
        let second = t.progress().unwrap().elapsed_ms;
        assert!(
            second > first,
            "elapsed must advance without a new update ({first} -> {second})"
        );
    }

    /// The whole point of `live_status`: the phases BEFORE a worker reports
    /// anything are the ones a static label used to cover, and each is a
    /// different answer to "why am I waiting?".
    ///
    /// Queued means this node is busy with other work. Planning means it is
    /// deciding where to run the model — on a cold swarm that is DHT lookups.
    /// Telling them apart is the difference between "be patient" and "something
    /// is looking for a peer that may not exist".
    #[test]
    fn the_phases_before_a_worker_reports_are_told_apart() {
        let t = RequestTrace::new(uuid::Uuid::new_v4(), "m", "chat");
        assert_eq!(
            t.live_status().phase,
            LivePhase::Queued,
            "not yet dequeued means this node is busy, not that it is planning"
        );

        t.mark_dequeued();
        assert_eq!(t.live_status().phase, LivePhase::Planning);
        t.note_fetching_own_parts(true);
        assert_eq!(
            t.live_status().phase,
            LivePhase::FetchingOwnParts,
            "held for this computer's own parts is not 'working out where to run this'"
        );
        t.note_fetching_own_parts(false);
        assert_eq!(t.live_status().phase, LivePhase::Planning);
        t.note_fetching_picture_reader(true);
        assert_eq!(t.live_status().phase, LivePhase::FetchingPictureReader);
        t.note_fetching_picture_reader(false);
        assert_eq!(t.live_status().phase, LivePhase::Planning);

        t.mark_assembled(Route::Local, local_segment(&NodeId([7u8; 32]), (0, 32)), 3);
        assert_eq!(
            t.live_status().phase,
            LivePhase::Starting,
            "a plan that is entirely local is not 'contacting other computers'"
        );
        // After the plan too: its computers did not read the picture (#725).
        t.note_fetching_picture_reader(true);
        assert_eq!(t.live_status().phase, LivePhase::FetchingPictureReader);
        t.note_fetching_picture_reader(false);
        t.set_progress(crate::daemon::state::pictures::PICTURE_PHASE, 9, 27);
        let live = t.live_status();
        assert_eq!(
            (live.phase, live.percent),
            (LivePhase::ReadingPicture, Some(33))
        );
    }

    /// A plan naming another computer says so, because that is a wait the user
    /// can act on — it is the one that depends on somebody else's machine.
    #[test]
    fn a_plan_that_needs_another_computer_says_so() {
        let t = RequestTrace::new(uuid::Uuid::new_v4(), "m", "chat");
        t.mark_dequeued();
        t.mark_assembled(
            Route::Distributed,
            vec![
                SegmentTrace {
                    index: 0,
                    node_id: "aaaaaaaabbbb".to_string(),
                    is_local: true,
                    region: None,
                    layer_start: 0,
                    layer_end: 15,
                    shard_indices: vec![0],
                    transport: Transport::Local,
                    elapsed_ms: None,
                    activation_bytes: None,
                    forwards: SegmentForwards::default(),
                },
                SegmentTrace {
                    index: 1,
                    node_id: "ccccccccdddd".to_string(),
                    is_local: false,
                    region: None,
                    layer_start: 16,
                    layer_end: 31,
                    shard_indices: vec![1],
                    transport: Transport::Direct,
                    elapsed_ms: None,
                    activation_bytes: None,
                    forwards: SegmentForwards::default(),
                },
            ],
            4,
        );

        let live = t.live_status();
        assert_eq!(live.phase, LivePhase::ContactingNodes);
        assert_eq!(live.route, Route::Distributed);
        assert_eq!(live.nodes.len(), 2);
        assert_eq!(
            live.nodes[1].node, "cccccccc",
            "nodes are named the short way the peer list and map already name them"
        );
        assert!(!live.nodes[1].local);
    }

    /// Worker phases outrank the derived ones — once the model is actually
    /// loading, "contacting other computers" is stale even though the plan
    /// still names a peer.
    #[test]
    fn a_worker_report_outranks_the_derived_phase() {
        let t = RequestTrace::new(uuid::Uuid::new_v4(), "m", "chat");
        t.mark_dequeued();
        t.mark_assembled(Route::Local, local_segment(&NodeId([1u8; 32]), (0, 8)), 1);
        t.set_progress("loading_model", 0, 0);
        assert_eq!(t.live_status().phase, LivePhase::LoadingModel);

        t.set_progress("prefill", 128, 1024);
        let live = t.live_status();
        assert_eq!(live.phase, LivePhase::ReadingPrompt);
        assert_eq!(live.percent, Some(12));
        assert_eq!(live.total, 1024);
    }

    /// A load says how long is left where the computer that loads was timed
    /// (#792), by the clock and not by reports, which a load has none of; once
    /// the time is up it says nothing more than that it loads. The prompt's read
    /// after it goes by its own rate.
    #[test]
    fn a_load_counts_down_and_says_nothing_once_its_time_is_up() {
        use std::time::Duration;
        let t = RequestTrace::new(uuid::Uuid::new_v4(), "m", "chat");
        t.mark_dequeued();
        t.note_loading(Some(Duration::from_secs(90)));
        let live = t.live_status();
        assert_eq!(live.phase, LivePhase::LoadingModel);
        let left = live.eta_ms.expect("a timed load says how long");
        assert!((60_000..=90_000).contains(&left), "{left}");
        std::thread::sleep(Duration::from_millis(20));
        assert!(t.live_status().eta_ms.unwrap() < left, "it counts down");
        assert!(t.progress().unwrap().eta_ms.unwrap() < left);

        t.set_progress("prefill", 0, 1024);
        assert_eq!(t.live_status().eta_ms, None, "the read has its own rate");

        for takes in [None, Some(Duration::ZERO), Some(Duration::MAX)] {
            t.note_loading(takes);
            let live = t.live_status();
            assert_eq!(
                (live.phase, live.eta_ms),
                (LivePhase::LoadingModel, None),
                "{takes:?}"
            );
        }
        t.note_loading(Some(Duration::from_secs(90)));
        t.clear_progress_in(LOADING_PHASE);
        assert_eq!(t.progress().map(|p| p.eta_ms), None);
        t.set_progress(LOADING_PHASE, 0, 0);
        assert_eq!(t.live_status().eta_ms, None, "the next one is not it");
    }

    /// A phase name this build does not know must not blank the line. A newer
    /// worker naming a new phase is an ordinary mixed-version swarm, and the
    /// honest fallback is "working", not silence.
    #[test]
    fn an_unknown_worker_phase_still_reports_something() {
        let t = RequestTrace::new(uuid::Uuid::new_v4(), "m", "chat");
        t.mark_dequeued();
        t.set_progress("quantising_the_flux_capacitor", 1, 2);
        assert_eq!(t.live_status().phase, LivePhase::Working);
    }

    /// Once tokens are arriving the client can see them, and the status must
    /// stand down rather than keep describing a phase that has ended.
    #[test]
    fn the_status_stands_down_when_tokens_arrive() {
        let t = RequestTrace::new(uuid::Uuid::new_v4(), "m", "chat");
        t.mark_dequeued();
        t.set_progress("prefill", 512, 512);
        t.mark_first_token();
        assert_eq!(t.live_status().phase, LivePhase::Writing);
    }

    /// A re-plan is visible. A request that hit something and routed again
    /// looks identical from outside to one that is merely slow, and the
    /// difference is worth showing to whoever is watching it.
    #[test]
    fn a_re_planned_request_reports_which_attempt_it_is_on() {
        let t = RequestTrace::new(uuid::Uuid::new_v4(), "m", "chat");
        t.mark_dequeued();
        let seg = || local_segment(&NodeId([2u8; 32]), (0, 8));
        t.mark_assembled(Route::Local, seg(), 2);
        assert_eq!(t.live_status().attempt, 1);
        t.mark_assembled(Route::Local, seg(), 2);
        assert_eq!(t.live_status().attempt, 2);
    }

    #[test]
    fn progress_eta_needs_two_samples_then_appears() {
        let t = RequestTrace::new(uuid::Uuid::new_v4(), "m", "chat");
        t.set_progress("prefill", 128, 1024);
        assert!(
            t.progress().unwrap().eta_ms.is_none(),
            "one sample cannot separate a slow machine from a long prompt"
        );
        std::thread::sleep(std::time::Duration::from_millis(20));
        t.set_progress("prefill", 256, 1024);
        let p = t.progress().unwrap();
        assert!(p.eta_ms.is_some(), "a second sample establishes a rate");
        assert_eq!(p.percent, Some(25));
    }

    /// #549 review: a read report or a load notice that lands after the first
    /// token (a hand-off's report travels apart from its tokens; a
    /// continuation's load starts mid-reply) sets nothing — nothing else
    /// would clear it, and the active-requests list read it for the rest of
    /// the reply.
    #[test]
    fn progress_that_lands_after_the_first_token_is_not_kept() {
        let t = RequestTrace::new(uuid::Uuid::new_v4(), "m", "chat");
        t.set_progress("prefill", 100, 512);
        t.mark_first_token();
        t.set_progress("prefill", 512, 512);
        assert!(t.progress().is_none(), "a late read report");
        t.set_progress("loading_model", 0, 0);
        assert!(t.progress().is_none(), "a continuation's load notice");
    }

    #[test]
    fn first_token_clears_progress() {
        let t = RequestTrace::new(uuid::Uuid::new_v4(), "m", "chat");
        t.set_progress("prefill", 512, 512);
        assert!(t.progress().is_some());
        t.mark_first_token();
        assert!(
            t.progress().is_none(),
            "a streaming request has TTFT; stale prefill progress would be noise"
        );
    }

    use super::*;

    fn seg(index: u16, node: &str, local: bool, transport: Transport) -> SegmentTrace {
        SegmentTrace {
            index,
            node_id: node.to_string(),
            is_local: local,
            region: None,
            layer_start: 0,
            layer_end: 8,
            shard_indices: vec![0],
            transport,
            elapsed_ms: None,
            activation_bytes: None,
            forwards: SegmentForwards::default(),
        }
    }

    #[test]
    fn route_classification_distinguishes_local_from_one_remote_segment() {
        // The whole point of Route: both have exactly one segment.
        assert_eq!(
            classify_route(&[seg(0, "aaaa", true, Transport::Local)]),
            Route::Local
        );
        assert_eq!(
            classify_route(&[seg(0, "bbbb", false, Transport::Direct)]),
            Route::Distributed
        );
    }

    #[test]
    fn multiple_local_segments_are_split_not_distributed() {
        assert_eq!(
            classify_route(&[
                seg(0, "aaaa", true, Transport::Local),
                seg(1, "aaaa", true, Transport::Local),
            ]),
            Route::Split
        );
    }

    #[test]
    fn relay_outranks_plain_distributed() {
        assert_eq!(
            classify_route(&[
                seg(0, "aaaa", true, Transport::Local),
                seg(1, "bbbb", false, Transport::Relayed),
            ]),
            Route::Relayed
        );
    }

    #[test]
    fn first_token_stamp_is_idempotent() {
        let t = RequestTrace::new(uuid::Uuid::nil(), "m", "chat");
        t.mark_first_token();
        let first = t.snapshot().ttft_ms;
        std::thread::sleep(std::time::Duration::from_millis(12));
        t.mark_first_token();
        assert_eq!(
            t.snapshot().ttft_ms,
            first,
            "second stamp must not move TTFT"
        );
    }

    #[test]
    fn tpot_excludes_the_first_token() {
        // OTel time_per_output_token is defined over tokens AFTER the first.
        let t = RequestTrace::new(uuid::Uuid::nil(), "m", "chat");
        t.mark_first_token();
        t.mark_finished(Outcome::Ok, 10, 5);
        let s = t.snapshot();
        let decode = s.decode_ms.expect("decode known once TTFT is stamped");
        let tpot = s.tpot_ms.expect("tpot needs >1 completion token");
        assert!(
            (tpot - decode as f64 / 4.0).abs() < 1e-9,
            "divide by n-1, not n"
        );
    }

    #[test]
    fn no_first_token_stamp_means_no_invented_decode_split() {
        let t = RequestTrace::new(uuid::Uuid::nil(), "m", "chat");
        t.mark_finished(Outcome::Ok, 10, 5);
        let s = t.snapshot();
        assert!(s.ttft_ms.is_none());
        assert!(s.decode_ms.is_none(), "must not claim total == decode");
        assert!(s.tpot_ms.is_none());
    }

    #[test]
    fn finish_is_terminal() {
        let t = RequestTrace::new(uuid::Uuid::nil(), "m", "chat");
        t.mark_finished(Outcome::Ok, 1, 2);
        t.mark_finished(Outcome::Cancelled, 99, 99);
        let s = t.snapshot();
        assert_eq!(s.outcome, Outcome::Ok);
        assert_eq!(s.completion_tokens, 2);
    }

    #[test]
    fn streaming_server_timing_omits_post_body_durations() {
        let t = RequestTrace::new(uuid::Uuid::nil(), "m", "chat");
        t.mark_dequeued();
        t.mark_assembled(
            Route::Local,
            vec![seg(0, "aaaa", true, Transport::Local)],
            0,
        );
        t.mark_first_token();
        t.mark_finished(Outcome::Ok, 4, 9);
        let s = t.snapshot();

        let streaming = s.server_timing(true);
        assert!(streaming.contains("queue;dur="), "queue is known pre-body");
        assert!(
            !streaming.contains("ttft"),
            "headers flush before the body — TTFT cannot be there: {streaming}"
        );
        assert!(!streaming.contains("total"), "got: {streaming}");

        let complete = s.server_timing(false);
        assert!(complete.contains("ttft;dur="));
        assert!(complete.contains("total;dur="));
    }

    #[test]
    fn headers_omit_post_body_timings_on_a_streaming_response() {
        let t = RequestTrace::new(uuid::Uuid::nil(), "m", "chat");
        t.mark_dequeued();
        t.mark_assembled(
            Route::Distributed,
            vec![
                seg(0, "0718d8b987a4975a", true, Transport::Local),
                seg(1, "9684263580c6660f", false, Transport::Direct),
            ],
            0,
        );
        t.mark_first_token();
        t.mark_finished(Outcome::Ok, 4, 9);
        let s = t.snapshot();

        let h: std::collections::HashMap<_, _> = response_headers(&s, true).into_iter().collect();
        assert_eq!(h["x-swarm-route"], "distributed");
        assert_eq!(h["x-swarm-segments"], "2");
        assert_eq!(h["x-swarm-nodes"], "0718d8b9,96842635");
        // Headers flush before the body — TTFT is not known yet.
        assert!(
            !h["server-timing"].contains("ttft"),
            "{:?}",
            h["server-timing"]
        );

        let h2: std::collections::HashMap<_, _> = response_headers(&s, false).into_iter().collect();
        assert!(h2["server-timing"].contains("ttft;dur="));
    }

    /// A reply's body and its headers describe the same route (#251 (3)): the
    /// body is what a streamed reply has instead of headers, and a reader must
    /// not get a different answer from the form it happened to ask in.
    #[test]
    fn a_replys_route_summary_and_its_headers_say_the_same_thing() {
        let t = RequestTrace::new(uuid::Uuid::nil(), "m", "chat");
        let mut far = seg(1, "9684263580c6660f", false, Transport::Direct);
        far.region = Some("IT".into());
        t.mark_assembled(
            Route::Distributed,
            vec![seg(0, "0718d8b987a4975a", true, Transport::Local), far],
            0,
        );
        let s = t.snapshot();
        let summary = s.route_summary();
        assert_eq!(
            summary,
            RouteSummary {
                route: "distributed".into(),
                segments: 2,
                peers: 1,
                nodes: vec!["0718d8b9".into(), "96842635".into()],
                regions: vec!["??".into(), "IT".into()],
                attempts: 1,
                all_nodes: vec!["0718d8b9".into(), "96842635".into()],
                all_peers: 1,
            }
        );
        let h: std::collections::HashMap<_, _> = response_headers(&s, false).into_iter().collect();
        assert_eq!(h["x-swarm-route"], summary.route);
        assert_eq!(h["x-swarm-segments"], summary.segments.to_string());
        assert_eq!(h["x-swarm-peers"], summary.peers.to_string());
        assert_eq!(h["x-swarm-nodes"], summary.nodes.join(","));
        assert_eq!(h["x-swarm-regions"], summary.regions.join(","));
        assert_eq!(h["x-swarm-attempts"], summary.attempts.to_string());
        assert_eq!(h["x-swarm-all-peers"], summary.all_peers.to_string());
        assert_eq!(h["x-swarm-all-nodes"], summary.all_nodes.join(","));

        // No region declared anywhere: no regions in either form.
        let quiet = RequestTrace::new(uuid::Uuid::nil(), "m", "chat");
        quiet.mark_assembled(
            Route::Local,
            vec![seg(0, "0718d8b987a4975a", true, Transport::Local)],
            0,
        );
        let qs = quiet.snapshot();
        assert!(qs.route_summary().regions.is_empty());
        assert!(!serde_json::to_string(&qs.route_summary())
            .unwrap()
            .contains("regions"));
        assert!(!response_headers(&qs, false)
            .iter()
            .any(|(n, _)| *n == "x-swarm-regions"));
    }

    /// **A request re-planned off a peer names that peer** (#302): the route
    /// it finished on is this computer alone, but the peer the first plan sent
    /// it to is still among every computer it reached — in the body, the
    /// headers and the log line.
    #[test]
    fn a_request_re_planned_off_a_peer_still_names_the_peer() {
        let t = RequestTrace::new(uuid::Uuid::nil(), "m", "chat");
        let me = "0718d8b987a4975a";
        let peer = "9684263580c6660f";
        t.mark_assembled(
            Route::Distributed,
            vec![
                seg(0, me, true, Transport::Local),
                seg(1, peer, false, Transport::Direct),
            ],
            0,
        );
        // The peer failed; the re-plan put every layer here.
        t.mark_assembled(Route::Local, vec![seg(0, me, true, Transport::Local)], 0);
        let s = t.snapshot();
        let r = s.route_summary();
        assert_eq!((r.route.as_str(), r.peers), ("local", 0), "{r:?}");
        assert_eq!(r.attempts, 2);
        assert_eq!(r.all_nodes, vec!["0718d8b9", "96842635"]);
        assert_eq!(r.all_peers, 1);
        let h: std::collections::HashMap<_, _> = response_headers(&s, false).into_iter().collect();
        assert_eq!(h["x-swarm-peers"], "0");
        assert_eq!(h["x-swarm-all-peers"], "1");
        assert!(
            s.log_line().contains("all_nodes=0718d8b9,96842635"),
            "{}",
            s.log_line()
        );

        // Planned once, nothing moved: the log line does not repeat `nodes`.
        let once = RequestTrace::new(uuid::Uuid::nil(), "m", "chat");
        once.mark_assembled(Route::Local, vec![seg(0, me, true, Transport::Local)], 0);
        assert!(!once.snapshot().log_line().contains("all_nodes="));
    }

    /// **A stand-in that took a segment over is the route the reply finished
    /// on, and the failed holder is still named** (#302) — a takeover is not a
    /// new attempt. A stand-in sent the segment that failed too is named.
    #[test]
    fn a_takeover_moves_the_route_and_keeps_the_holder_it_replaced() {
        let t = RequestTrace::new(uuid::Uuid::nil(), "m", "chat");
        let me = "0718d8b987a4975a";
        t.mark_assembled(
            Route::Distributed,
            vec![
                seg(0, me, true, Transport::Local),
                seg(1, "9684263580c6660f", false, Transport::Direct),
            ],
            0,
        );
        // A first stand-in was sent the segment and failed too.
        t.note_reached(&NodeId([0xaa; 32]), false);
        t.retake(vec![
            seg(0, me, true, Transport::Local),
            seg(1, "bbbbbbbbbbbbbbbb", false, Transport::Direct),
        ]);
        let r = t.snapshot().route_summary();
        assert_eq!(r.nodes, vec!["0718d8b9", "bbbbbbbb"]);
        assert_eq!(r.attempts, 1);
        assert_eq!(
            r.all_nodes,
            vec!["0718d8b9", "96842635", "aaaaaaaa", "bbbbbbbb"]
        );
        assert_eq!(r.all_peers, 3);
        assert_eq!(r.route, "distributed");
    }

    #[test]
    fn header_values_are_valid_http_header_values() {
        // Guards the Server-Timing desc quoting: an invalid value would be
        // silently dropped at the axum boundary and the header would vanish.
        let t = RequestTrace::new(uuid::Uuid::nil(), "m", "chat");
        t.mark_assembled(
            Route::Distributed,
            vec![seg(0, "9684263580c6660f", false, Transport::Direct)],
            0,
        );
        t.record_segment_timing(0, fwd(900, 1234, true));
        t.mark_finished(Outcome::Ok, 4, 9);
        for (name, value) in response_headers(&t.snapshot(), false) {
            assert!(
                axum::http::HeaderValue::from_str(&value).is_ok(),
                "{name}: {value:?} is not a valid header value"
            );
        }
    }

    /// `sched_ms` must be assembly time, not time-since-dequeue. Deriving it
    /// from the dequeue timestamp charged a failed attempt's whole execution to
    /// "scheduling" — observed live reporting 13s for two ~0ms assemblies.
    #[test]
    fn sched_ms_sums_assembly_time_and_ignores_the_gap_between_attempts() {
        let t = RequestTrace::new(uuid::Uuid::nil(), "m", "chat");
        t.mark_dequeued();
        // First assembly: 4ms. Then a long failed attempt elapses.
        t.mark_assembled(
            Route::Distributed,
            vec![seg(0, "bbbb", false, Transport::Direct)],
            4,
        );
        std::thread::sleep(std::time::Duration::from_millis(40));
        // Retry assembles again: 6ms.
        t.mark_assembled(
            Route::Distributed,
            vec![seg(0, "cccc", false, Transport::Direct)],
            6,
        );
        t.mark_finished(Outcome::Ok, 1, 2);

        let s = t.snapshot();
        assert_eq!(s.sched_ms, Some(10), "must sum 4+6, not span the 40ms gap");
        assert_eq!(s.assemblies, 2);
        // Route reflects the assembly that actually served.
        assert_eq!(s.nodes_csv(), "cccc");
        let line = s.log_line();
        assert!(
            line.contains("assemblies=2"),
            "retries must be visible: {line}"
        );
    }

    #[test]
    fn a_single_assembly_reports_no_retry_count() {
        let t = RequestTrace::new(uuid::Uuid::nil(), "m", "chat");
        t.mark_assembled(
            Route::Local,
            vec![seg(0, "aaaa", true, Transport::Local)],
            3,
        );
        t.mark_finished(Outcome::Ok, 1, 2);
        let s = t.snapshot();
        assert_eq!(s.sched_ms, Some(3));
        assert!(
            !s.log_line().contains("assemblies="),
            "no noise on the happy path"
        );
    }

    #[test]
    fn log_line_carries_route_nodes_and_outcome() {
        let t = RequestTrace::new(uuid::Uuid::nil(), "llama-3.2-1b", "chat");
        t.mark_dequeued();
        t.mark_assembled(
            Route::Distributed,
            vec![
                seg(0, "0718d8b987a4975a", true, Transport::Local),
                seg(1, "9684263580c6660f", false, Transport::Direct),
            ],
            0,
        );
        t.record_segment_timing(1, fwd(900, 39188, true));
        t.mark_finished(Outcome::Ok, 22, 3);
        let line = t.snapshot().log_line();
        assert!(line.contains("route=distributed"), "{line}");
        assert!(line.contains("segments=2"), "{line}");
        assert!(line.contains("nodes=0718d8b9,96842635"), "{line}");
        assert!(line.contains("seg1_prompt_ms=900"), "{line}");
        assert!(line.contains("activation_bytes=39188"), "{line}");
        assert!(line.contains("outcome=ok"), "{line}");
    }

    fn fwd(elapsed_ms: u32, activation_bytes: u32, prompt: bool) -> SegmentForward {
        SegmentForward {
            elapsed_ms,
            activation_bytes,
            prompt,
            served_us: None,
            how_served: None,
        }
    }

    /// A segment's figures on the request line describe the whole request:
    /// the prompt pass apart, the steps' MEDIAN (never the last one), what the
    /// peer said it held each for, and where its layers came from. Until
    /// 2026-11-13 the line carried only the last forward's time.
    #[test]
    fn a_segments_prompt_and_steps_are_reported_apart() {
        let t = RequestTrace::new(uuid::Uuid::nil(), "m", "chat");
        t.mark_assembled(
            Route::Distributed,
            vec![seg(0, "9684263580c6660f", false, Transport::Direct)],
            0,
        );
        let how = |layers, load_us| crate::types::HowServed {
            layers,
            load_us,
            worker_us: 0,
        };
        t.record_segment_timing(
            0,
            SegmentForward {
                served_us: Some(1_800_000),
                how_served: Some(how(crate::types::LayersFrom::Copy, 3_000)),
                ..fwd(2_000, 10, true)
            },
        );
        for (ms, served) in [(40, 30), (44, 31), (400, 32)] {
            t.record_segment_timing(
                0,
                SegmentForward {
                    served_us: Some(served * 1000),
                    how_served: Some(how(crate::types::LayersFrom::Loaded, 0)),
                    ..fwd(ms, 10, false)
                },
            );
        }
        t.mark_finished(Outcome::Ok, 4, 4);
        let snap = t.snapshot();
        let line = snap.log_line();
        for want in [
            "seg0_prompt_ms=2000",
            "seg0_prompt_served_ms=1800",
            "seg0_step_ms=44 seg0_steps=3",
            "seg0_step_served_ms=31",
            "seg0_from=copy",
            "seg0_load_ms=3",
        ] {
            assert!(line.contains(want), "{want} missing: {line}");
        }
        assert_eq!(
            snap.segments[0].elapsed_ms,
            Some(400),
            "the live view keeps the latest"
        );
        assert_eq!(snap.segments[0].typical_ms(), Some(44));
    }

    #[test]
    fn regions_are_omitted_entirely_when_undeclared() {
        // region is voluntary; an all-None swarm should not emit ",,,".
        let t = RequestTrace::new(uuid::Uuid::nil(), "m", "chat");
        t.mark_assembled(
            Route::Distributed,
            vec![seg(0, "bbbb", false, Transport::Direct)],
            0,
        );
        assert_eq!(t.snapshot().regions_csv(), "");
        assert!(!t.snapshot().log_line().contains("regions="));
    }

    #[test]
    fn error_outcome_records_a_bounded_label() {
        let t = RequestTrace::new(uuid::Uuid::nil(), "m", "chat");
        t.mark_finished(Outcome::Error("PipelineError".into()), 5, 0);
        let line = t.snapshot().log_line();
        assert!(line.contains("outcome=error"), "{line}");
        assert!(line.contains("error_type=PipelineError"), "{line}");
    }
}

#[cfg(test)]
mod predicted_cost_tests {
    use super::*;

    /// **The routing model has never been checked against an outcome.** It is a
    /// stack of estimates, and the field A/B for #447(iii) measured a topology
    /// it said should be ~5x apart running at a dead heat — with no way to tell
    /// whether the error was the forward-pass count or the per-token network
    /// term. One number per request, on the line that already carries what the
    /// request actually cost, is what makes that answerable from ordinary logs.
    #[test]
    fn a_priced_route_reports_what_it_expected_beside_what_it_cost() {
        let t = RequestTrace::new(uuid::Uuid::nil(), "llama-3.2-3b", "chat");
        t.mark_dequeued();
        t.note_predicted_cost(
            4200,
            64,
            Some(2.5),
            PredictedTerms {
                network_ms: 1000,
                compute_ms: 3000,
                prefill_ms: 200,
                ..PredictedTerms::default()
            },
        );
        let line = t.snapshot().log_line();
        assert!(line.contains("predicted_ms=4200"), "{line}");
        assert!(line.contains("assumed_forward_passes=64"), "{line}");
        assert!(line.contains("assumed_tokens_per_round=2.50"), "{line}");
        assert!(
            line.contains(
                "predicted_terms=net:1000/compute:3000/prompt:200/queue:0/transfer:0/cold:0"
            ),
            "the terms ride beside the total: {line}"
        );
        assert!(
            line.contains("total_ms="),
            "the comparison is only useful beside the actual: {line}"
        );
    }

    /// A request nothing priced says nothing, rather than reporting a zero that
    /// a reader would take for a prediction. Local single-segment work has no
    /// chain to price, and the dashboard's route preview must not leave a
    /// prediction behind for a request that will never run.
    #[test]
    fn an_unpriced_route_reports_no_prediction() {
        let t = RequestTrace::new(uuid::Uuid::nil(), "llama-3.2-3b", "chat");
        t.mark_dequeued();
        let snap = t.snapshot();
        assert_eq!(snap.predicted_ms, None);
        assert!(!snap.log_line().contains("predicted_ms"));
    }

    /// The assumption is carried rather than looked up, so a line read months
    /// later still says what the constant was when the request ran.
    #[test]
    fn the_assumption_is_recorded_not_re_derived_at_read_time() {
        let t = RequestTrace::new(uuid::Uuid::nil(), "m", "chat");
        t.mark_dequeued();
        t.note_predicted_cost(100, 7, None, PredictedTerms::default());
        let line = t.snapshot().log_line();
        assert!(line.contains("assumed_forward_passes=7"), "{line}");
        assert!(!line.contains("assumed_tokens_per_round"), "{line}");
        assert!(!line.contains("decode_rounds"), "no round ran: {line}");
        t.note_decode_round();
        t.note_decode_round();
        assert!(t.snapshot().log_line().contains("decode_rounds=2"));
    }
}
