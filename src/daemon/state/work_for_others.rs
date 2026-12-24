//! What this computer is doing for other people right now, and what it did
//! lately: one entry a request, with the model, the part of it that ran here,
//! who asked, how far it is and how fast (FUTURE_WORK #748).
//!
//! Before it, an owner whose memory was busy saw a counter rise and nothing
//! else (field report 2026-12-23). Written by the two calls every serving path
//! already makes: [`super::SharedState::peer_work_begins`] while a piece of work runs,
//! and [`super::SharedState::record_peer_serve`] when it is done — so a job that was
//! counted is a job that shows, whether or not its path announced it.
//!
//! Prior art (read 2026-12-24): BOINC Manager and Folding@home name a state and
//! its reason ("Waiting to run", "Paused"), never a bare number; Petals ends a
//! session on the client's word, with a time-out behind it; vLLM divides tokens
//! by a whole log interval, idle time included, which reads as a slow machine.
//! Taken: named states, the asker's own end message, a quiet job shown as
//! waiting and not as done, a speed read only while the reply is written.
//!
//! **Never a prompt, a reply or an address.** A computer is named by the first
//! 8 characters of its node id and its country, as the peer list names it.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::types::{ModelId, NodeId};

const TREE: &str = "work_for_others";
const KEY: &str = "recent";

/// Finished jobs kept, here and on disk.
const RECENT_KEPT: usize = 50;
/// Jobs followed at once. The asker chooses the request id, so the list is
/// bounded: past it the one quiet for longest is closed.
const MOST_LIVE: usize = 128;
/// A job with nothing running for this long is shown as waiting: the pauses of
/// a reply crossing an ocean are a tenth of it.
const WAITING_AFTER: Duration = Duration::from_secs(2);
/// …and for this long as over, though its asker never said so. It shows as
/// running again if the asker comes back before [`FORGOTTEN_AFTER`].
const OVER_AFTER: Duration = Duration::from_secs(60);
const FORGOTTEN_AFTER: Duration = Duration::from_secs(600);
/// The speed of a job under way is read over its last seconds.
const PACE_WINDOW: Duration = Duration::from_secs(10);
const PACE_EVERY: Duration = Duration::from_millis(250);

/// How much of the request ran here.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PartServed {
    /// A run of the model's layers, in a chain another computer leads.
    Layers,
    /// The whole model, for the whole reply.
    Whole,
    /// A reply this computer leads for the asker, over computers of its choice.
    Leads,
    /// The picture sent with a question, turned into what the model reads.
    Picture,
}

/// The work a computer asked for.
#[derive(Clone, Debug)]
pub struct WorkAsked {
    pub request_id: Uuid,
    pub model_id: ModelId,
    /// First layer, and one past the last.
    pub layers: (u32, u32),
    pub of_layers: u32,
    pub part: PartServed,
    /// The computer the request is for: a split's coordinator, never the hop
    /// before this one. Shown, never trusted: a chain names it itself.
    pub asked_by: Option<NodeId>,
}

/// How far a piece of work took its job.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Moved {
    /// A piece of the prompt, read up to this position.
    Prompt { until: u32 },
    /// A step of the reply that began at this position. The words before it are
    /// settled, or guesses sent ahead: a refused one is asked again from its
    /// place, so a later step may stand lower.
    Reply { at: u32 },
    /// The whole reply is over.
    Over {
        prompt_tokens: u32,
        reply_tokens: u32,
        outcome: Outcome,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    Done,
    /// The asker ended a reply this computer was still writing.
    Stopped,
    Failed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum JobState {
    /// The model is being read from disk for it.
    Loading,
    /// It is reading the question.
    Reading,
    /// It is writing the reply.
    Writing,
    /// Nothing to do for it here at the moment: the work is elsewhere.
    Waiting,
}

struct Job {
    asked: WorkAsked,
    region: Option<String>,
    started_at: chrono::DateTime<chrono::Utc>,
    started: Instant,
    running: u32,
    last_at: Instant,
    /// Something of it has been done here: its model is loaded.
    moved: bool,
    prompt_tokens: u32,
    reply_tokens: u32,
    work: Duration,
    /// The position the reply's first step began at. It is also the prompt's
    /// length, exactly: a first segment's own count of a prompt it reads as
    /// text is an estimate (`tensor_util::positions_carried`).
    reply_from: Option<u32>,
    /// The reply's first reading, how long it was then, and its last reading.
    wrote: Option<(Instant, u32, Instant)>,
    /// Its length at readings [`PACE_EVERY`] apart, over [`PACE_WINDOW`].
    pace: VecDeque<(Instant, u32)>,
    last_step_failed: bool,
    outcome: Option<Outcome>,
}

impl Job {
    fn new(asked: WorkAsked, region: Option<String>, now: Instant) -> Self {
        Self {
            asked,
            region,
            started_at: chrono::Utc::now(),
            started: now,
            running: 0,
            last_at: now,
            moved: false,
            prompt_tokens: 0,
            reply_tokens: 0,
            work: Duration::ZERO,
            reply_from: None,
            wrote: None,
            pace: VecDeque::new(),
            last_step_failed: false,
            outcome: None,
        }
    }

    /// The reply stands at `tokens` words.
    fn wrote(&mut self, tokens: u32, now: Instant) {
        self.moved = true;
        self.last_at = now;
        // The latest word, not the most ever: guesses sent ahead were refused.
        self.reply_tokens = tokens;
        let (first, then, _) = self.wrote.unwrap_or((now, self.reply_tokens, now));
        self.wrote = Some((first, then, now));
        if self
            .pace
            .back()
            .is_none_or(|(at, _)| now.duration_since(*at) >= PACE_EVERY)
        {
            self.pace.push_back((now, self.reply_tokens));
        }
        while self
            .pace
            .front()
            .is_some_and(|(at, _)| now.duration_since(*at) > PACE_WINDOW)
        {
            self.pace.pop_front();
        }
    }

    /// `loaded`: has the model's worker finished reading it from disk? A prompt
    /// can take far longer to read than its model to load, so "nothing done yet"
    /// says neither.
    fn state(&self, now: Instant, loaded: bool) -> JobState {
        if self.running == 0 && now.duration_since(self.last_at) >= WAITING_AFTER {
            JobState::Waiting
        } else if self.asked.part != PartServed::Picture && !self.moved && !loaded {
            JobState::Loading
        } else if self.reply_tokens == 0 {
            JobState::Reading
        } else {
            JobState::Writing
        }
    }

    /// Was anything done for it here, or tried and failed?
    fn has_something_to_show(&self) -> bool {
        self.moved || self.last_step_failed || self.outcome == Some(Outcome::Failed)
    }

    fn quiet_for(&self, now: Instant) -> Duration {
        if self.running > 0 {
            Duration::ZERO
        } else {
            now.duration_since(self.last_at)
        }
    }

    /// Words a second over the last seconds, once two readings say so.
    fn pace_now(&self) -> Option<f64> {
        let ((from, a), (to, b)) = (self.pace.front()?, self.pace.back()?);
        per_second(b.saturating_sub(*a), to.duration_since(*from))
    }

    fn past(&self) -> PastJob {
        let last = self
            .wrote
            .map_or(self.last_at, |(_, _, last)| last.max(self.last_at));
        PastJob {
            request: short(&self.asked.request_id.simple().to_string()),
            model: self.asked.model_id.0.clone(),
            part: self.asked.part,
            layer_start: self.asked.layers.0,
            layer_end: self.asked.layers.1,
            of_layers: self.asked.of_layers,
            computer: self.asked.asked_by.as_ref().map(|n| short(&n.to_string())),
            region: self.region.clone(),
            started_at_ms: self.started_at.timestamp_millis(),
            elapsed_ms: millis(last.duration_since(self.started)),
            prompt_tokens: self.prompt_tokens,
            reply_tokens: self.reply_tokens,
            // What came after the first reading, over the time it took.
            tokens_per_sec: self.wrote.and_then(|(first, then, last)| {
                per_second(
                    self.reply_tokens.saturating_sub(then),
                    last.duration_since(first),
                )
            }),
            work_ms: millis(self.work),
            outcome: Some(self.outcome.unwrap_or(if self.last_step_failed {
                Outcome::Failed
            } else {
                Outcome::Done
            })),
        }
    }
}

fn millis(d: Duration) -> u64 {
    u64::try_from(d.as_millis()).unwrap_or(u64::MAX)
}

fn short(id: &str) -> String {
    id.chars().take(8).collect()
}

/// None for a time too short to divide by: two words in one reading are no speed.
fn per_second(tokens: u32, over: Duration) -> Option<f64> {
    (tokens > 0 && over >= PACE_EVERY).then(|| f64::from(tokens) / over.as_secs_f64())
}

/// One finished job, as it is shown and as it is kept on disk.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PastJob {
    /// The request id's first 8 characters: enough to tell two jobs apart.
    pub request: String,
    pub model: String,
    pub part: PartServed,
    pub layer_start: u32,
    pub layer_end: u32,
    pub of_layers: u32,
    pub computer: Option<String>,
    pub region: Option<String>,
    pub started_at_ms: i64,
    pub elapsed_ms: u64,
    pub prompt_tokens: u32,
    pub reply_tokens: u32,
    pub tokens_per_sec: Option<f64>,
    /// How long this computer worked on it, waits left out.
    pub work_ms: u64,
    /// How it ended; `None` while it is under way.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outcome: Option<Outcome>,
}

/// One job under way.
#[derive(Clone, Debug, Serialize)]
pub struct JobNow {
    #[serde(flatten)]
    pub job: PastJob,
    pub state: JobState,
    /// What the model holds here, card and system memory together: shared by
    /// every job that uses it.
    pub memory_mb: u64,
}

#[derive(Default)]
struct Jobs {
    live: Vec<Job>,
    /// Newest first.
    recent: VecDeque<PastJob>,
    unsaved: bool,
}

impl Jobs {
    fn find(&mut self, request: &Uuid) -> Option<&mut Job> {
        self.live
            .iter_mut()
            .find(|j| j.asked.request_id == *request)
    }

    fn of(
        &mut self,
        asked: &WorkAsked,
        region: impl FnOnce() -> Option<String>,
        now: Instant,
    ) -> &mut Job {
        if let Some(i) = self
            .live
            .iter()
            .position(|j| j.asked.request_id == asked.request_id)
        {
            let job = &mut self.live[i];
            // A run asked for in slices (tensor-parallel, a plan that grew) is
            // one part, from its first layer to its last; a new plan's run
            // elsewhere in the model is the part this computer has now.
            let (had, asks) = (job.asked.layers, asked.layers);
            job.asked.layers = if asks.0 <= had.1 && had.0 <= asks.1 {
                (had.0.min(asks.0), had.1.max(asks.1))
            } else {
                asks
            };
            return job;
        }
        if self.live.len() >= MOST_LIVE {
            if let Some(quietest) =
                (0..self.live.len()).max_by_key(|&i| self.live[i].quiet_for(now))
            {
                self.close(quietest);
            }
        }
        self.live.push(Job::new(asked.clone(), region(), now));
        self.live.last_mut().expect("just pushed")
    }

    /// Off the live list, into the history if anything was done for it here.
    fn close(&mut self, i: usize) {
        let job = self.live.remove(i);
        if !job.has_something_to_show() {
            return;
        }
        self.recent.push_front(job.past());
        self.recent.truncate(RECENT_KEPT);
        self.unsaved = true;
    }

    /// Close it once nothing of it runs and it is over, or was never begun: a
    /// guess that arrives after its request ended here is turned away.
    fn close_if_over(&mut self, request: &Uuid) {
        if let Some(i) = self.live.iter().position(|j| {
            j.asked.request_id == *request
                && j.running == 0
                && (j.outcome.is_some() || !j.has_something_to_show())
        }) {
            self.close(i);
        }
    }
}

/// The record: `metrics.work_for_others`.
#[derive(Default)]
pub struct WorkForOthers(parking_lot::Mutex<Jobs>);

impl WorkForOthers {
    /// The history a previous run left. One that cannot be read is an empty one.
    pub fn load(db: &crate::storage::db::Database) -> Self {
        let recent = db
            .get_json::<VecDeque<PastJob>>(TREE, KEY)
            .unwrap_or_else(|e| {
                tracing::warn!(error = %e, "Could not read what this computer did for others lately — starting that list afresh");
                None
            })
            .unwrap_or_default();
        Self(parking_lot::Mutex::new(Jobs {
            recent,
            ..Default::default()
        }))
    }

    fn begins(&self, asked: &WorkAsked, region: impl FnOnce() -> Option<String>, now: Instant) {
        let mut jobs = self.0.lock();
        let job = jobs.of(asked, region, now);
        job.running = job.running.saturating_add(1);
        job.last_at = now;
    }

    fn pauses(&self, request: &Uuid, now: Instant) {
        let mut jobs = self.0.lock();
        if let Some(job) = jobs.find(request) {
            job.running = job.running.saturating_sub(1);
            job.last_at = now;
        }
        jobs.close_if_over(request);
    }

    pub(super) fn moves(
        &self,
        asked: &WorkAsked,
        moved: Moved,
        worked: Duration,
        region: impl FnOnce() -> Option<String>,
        now: Instant,
    ) {
        let mut jobs = self.0.lock();
        let job = jobs.of(asked, region, now);
        job.moved = true;
        job.last_at = now;
        job.last_step_failed = false;
        job.work = job.work.saturating_add(worked);
        match moved {
            Moved::Prompt { until } => {
                if job.reply_from.is_none() {
                    job.prompt_tokens = job.prompt_tokens.max(until);
                }
            }
            Moved::Reply { at } => {
                let from = *job.reply_from.get_or_insert(at);
                job.prompt_tokens = from;
                // The word at `at` was drawn by the pass before; this step draws
                // at least the next one.
                job.wrote(at.saturating_sub(from).saturating_add(2), now);
            }
            Moved::Over {
                prompt_tokens,
                reply_tokens,
                outcome,
            } => {
                job.prompt_tokens = job.prompt_tokens.max(prompt_tokens);
                job.reply_tokens = job.reply_tokens.max(reply_tokens);
                job.outcome = Some(outcome);
            }
        }
        jobs.close_if_over(&asked.request_id);
    }

    /// A reply written here for a peer reached its `tokens`-th piece.
    pub fn wrote(&self, request: &Uuid, tokens: u32) {
        if let Some(job) = self.0.lock().find(request) {
            job.wrote(tokens, Instant::now());
        }
    }

    /// A step of it failed here. The job is failed if nothing follows.
    pub fn step_failed(&self, request: &Uuid) {
        if let Some(job) = self.0.lock().find(request) {
            job.last_step_failed = true;
        }
    }

    /// Its asker said it is over (`dispatch::end_request_here`, which has
    /// checked that the asker may).
    pub fn ended_by_its_asker(&self, request: &Uuid) {
        let mut jobs = self.0.lock();
        if let Some(job) = jobs.find(request) {
            // A chain's end says the same whether the reply was finished or cut
            // short, and a guess sent ahead may still be running here then: a
            // part is never called stopped.
            let outcome = if matches!(job.asked.part, PartServed::Whole | PartServed::Leads) {
                Outcome::Stopped
            } else if job.last_step_failed {
                Outcome::Failed
            } else {
                Outcome::Done
            };
            job.outcome.get_or_insert(outcome);
        }
        jobs.close_if_over(request);
    }

    /// What runs now, longest-running first, and what is over, newest first.
    /// `model_here`: is this model loaded, and what does it hold?
    fn rows(
        &self,
        model_here: impl Fn(&ModelId) -> (bool, u64),
        now: Instant,
    ) -> (Vec<JobNow>, Vec<PastJob>) {
        let jobs = self.0.lock();
        let mut live = Vec::new();
        let mut over: Vec<PastJob> = Vec::new();
        for job in &jobs.live {
            if job.quiet_for(now) >= OVER_AFTER {
                over.push(job.past());
                continue;
            }
            let mut row = job.past();
            row.elapsed_ms = millis(now.duration_since(job.started));
            row.tokens_per_sec = job.pace_now();
            row.outcome = None;
            let (loaded, memory_mb) = model_here(&job.asked.model_id);
            live.push(JobNow {
                job: row,
                state: job.state(now, loaded),
                memory_mb,
            });
        }
        live.sort_by_key(|j| j.job.started_at_ms);
        over.extend(jobs.recent.iter().cloned());
        over.sort_by_key(|j| std::cmp::Reverse(j.started_at_ms));
        over.truncate(RECENT_KEPT);
        (live, over)
    }

    /// Close what has been quiet for long — at `the_end` of this run, every job
    /// there is — and hand back the history if it changed since it was last
    /// written.
    fn to_save(&self, the_end: bool, now: Instant) -> Option<VecDeque<PastJob>> {
        let mut jobs = self.0.lock();
        while let Some(i) = jobs
            .live
            .iter()
            .position(|j| the_end || j.quiet_for(now) >= FORGOTTEN_AFTER)
        {
            jobs.close(i);
        }
        std::mem::take(&mut jobs.unsaved).then(|| jobs.recent.clone())
    }
}

/// A piece of work under way for a peer; its end is this value's drop, however
/// the path ends.
pub struct PeerWork {
    state: std::sync::Arc<super::SharedState>,
    request: Uuid,
}

impl PeerWork {
    /// A picture's reading is over: the one work no serving counter counts.
    pub fn is_over(self, read: bool) {
        let mut jobs = self.state.metrics.work_for_others.0.lock();
        if let Some(job) = jobs.find(&self.request) {
            job.work = job.started.elapsed();
            job.outcome = Some(if read { Outcome::Done } else { Outcome::Failed });
            job.moved = true;
        }
    }
}

impl Drop for PeerWork {
    fn drop(&mut self) {
        self.state
            .metrics
            .work_for_others
            .pauses(&self.request, Instant::now());
    }
}

impl super::SharedState {
    fn region_of_peer(&self, node: Option<&NodeId>) -> Option<String> {
        let peer = self.peer_registry.get(node?)?;
        peer.capability.as_ref().and_then(|c| c.region.clone())
    }

    /// This computer starts a piece of work for a peer, once the request has
    /// been checked. Keep the value for as long as the work runs.
    pub fn peer_work_begins(self: &std::sync::Arc<Self>, asked: &WorkAsked) -> PeerWork {
        self.metrics.work_for_others.begins(
            asked,
            || self.region_of_peer(asked.asked_by.as_ref()),
            Instant::now(),
        );
        PeerWork {
            state: self.clone(),
            request: asked.request_id,
        }
    }

    /// This computer reads a picture for `asked_by`, whose model's image reader
    /// it holds. End it with [`PeerWork::is_over`].
    pub fn a_picture_is_read_for_a_peer(
        self: &std::sync::Arc<Self>,
        request_id: Uuid,
        model_id: &ModelId,
        asked_by: NodeId,
    ) -> PeerWork {
        self.peer_work_begins(&WorkAsked {
            request_id,
            model_id: model_id.clone(),
            layers: (0, 0),
            of_layers: 0,
            part: PartServed::Picture,
            asked_by: Some(asked_by),
        })
    }

    /// [`WorkForOthers::moves`] for `record_peer_serve`, its one caller.
    pub(super) fn peer_work_moves(&self, asked: &WorkAsked, moved: Moved, worked: Duration) {
        self.metrics.work_for_others.moves(
            asked,
            moved,
            worked,
            || self.region_of_peer(asked.asked_by.as_ref()),
            Instant::now(),
        );
    }

    /// What this computer does for others now, and what it did lately.
    pub fn work_for_others(&self) -> (Vec<JobNow>, Vec<PastJob>) {
        self.metrics.work_for_others.rows(
            |model| {
                let pool = &self.model_process_pool;
                (
                    pool.live_worker_has_loaded(model),
                    pool.memory_committed_by(model),
                )
            },
            Instant::now(),
        )
    }

    /// Write the history if it changed: on the health monitor's tick and once
    /// at shutdown (`the_end`), as the lifetime totals are.
    pub fn persist_work_for_others(&self, the_end: bool) {
        let record = &self.metrics.work_for_others;
        if let Some(recent) = record.to_save(the_end, Instant::now()) {
            if let Err(e) = self.db.put_json(TREE, KEY, &recent) {
                tracing::debug!(error = %e, "Could not write what this computer did for others lately — next tick retries");
                record.0.lock().unsaved = true;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn asked(n: u128, part: PartServed) -> WorkAsked {
        WorkAsked {
            request_id: Uuid::from_u128(n),
            model_id: ModelId("qwen3.5-9b-q4-k-m".into()),
            layers: (24, 32),
            of_layers: 48,
            part,
            asked_by: Some(NodeId([0x95; 32])),
        }
    }

    /// The model is loaded.
    fn here(_: &ModelId) -> (bool, u64) {
        (true, 3400)
    }

    const NONE: fn() -> Option<String> = || None;

    fn after(t: Instant, ms: u64) -> Instant {
        t + Duration::from_millis(ms)
    }

    /// One step of a split served here: it runs for 20 ms and moves the job.
    fn step(w: &WorkForOthers, a: &WorkAsked, moved: Moved, at: Instant) {
        w.begins(a, NONE, at);
        w.moves(a, moved, Duration::from_millis(20), NONE, after(at, 20));
        w.pauses(&a.request_id, after(at, 20));
    }

    /// **The report's own question**: which model, which part, for whom, how
    /// far, how fast — while a split's steps come and go, and after its end.
    #[test]
    fn a_split_served_here_says_what_it_is_from_its_first_step_to_its_end() {
        let w = WorkForOthers::default();
        let a = asked(1, PartServed::Layers);
        let t = Instant::now();

        w.begins(&a, || Some("AU".into()), t);
        let state = |loaded| w.rows(|_| (loaded, 0), after(t, 900)).0[0].state;
        assert_eq!(state(false), JobState::Loading, "its model is being read");
        assert_eq!(
            state(true),
            JobState::Reading,
            "loaded, its prompt is not read yet"
        );
        // A first segment's count of a prompt's text is an estimate.
        w.moves(
            &a,
            Moved::Prompt { until: 37 },
            Duration::from_millis(900),
            NONE,
            after(t, 900),
        );
        w.pauses(&a.request_id, after(t, 900));
        assert_eq!(w.rows(here, after(t, 950)).0[0].state, JobState::Reading);

        // 41 steps, 50 ms apart, from position 40 on: 42 words.
        for i in 0..41u32 {
            let at = after(t, 1000 + u64::from(i) * 50);
            step(&w, &a, Moved::Reply { at: 40 + i }, at);
        }
        let end = after(t, 1000 + 40 * 50 + 20);
        let (now, over) = w.rows(here, end);
        assert!(over.is_empty());
        let j = &now[0];
        assert_eq!((j.state, j.memory_mb), (JobState::Writing, 3400));
        assert_eq!((j.job.prompt_tokens, j.job.reply_tokens), (40, 42));
        assert_eq!(j.job.outcome, None, "it is not over");
        assert_eq!(
            (j.job.layer_start, j.job.layer_end, j.job.of_layers),
            (24, 32, 48)
        );
        assert_eq!(j.job.computer.as_deref(), Some("95959595"));
        assert_eq!(j.job.region.as_deref(), Some("AU"));
        let speed = j.job.tokens_per_sec.unwrap();
        assert!((speed - 20.0).abs() < 1.0, "{speed}");

        w.ended_by_its_asker(&a.request_id);
        let (now, over) = w.rows(here, after(end, 60_000));
        assert!(now.is_empty());
        assert_eq!(
            (over[0].reply_tokens, over[0].outcome),
            (42, Some(Outcome::Done))
        );
        assert_eq!(over[0].elapsed_ms, 3020, "until its last step, not since");
        assert_eq!(over[0].work_ms, 900 + 41 * 20, "waits are not work");
        assert!((over[0].tokens_per_sec.unwrap() - 20.0).abs() < 1.0);
    }

    /// A round of guesses begins where the settled words end, and guesses sent
    /// ahead of their check are asked again from the refused one: neither is a
    /// word served, in the count or in the speed.
    #[test]
    fn a_refused_guess_is_not_a_word_served() {
        let w = WorkForOthers::default();
        let a = asked(1, PartServed::Layers);
        let t = Instant::now();
        for (i, at) in [40u32, 44, 45, 60, 75, 49].into_iter().enumerate() {
            step(&w, &a, Moved::Reply { at }, after(t, i as u64 * 300));
        }
        let job = &w.rows(here, after(t, 1520)).0[0].job;
        assert_eq!(job.reply_tokens, 11);
        assert_eq!(job.tokens_per_sec, Some(9.0 / 1.5));
    }

    /// A plan made again may give this computer another part of the model: the
    /// row says what runs here, never the layers between the two.
    #[test]
    fn a_new_part_elsewhere_in_the_model_replaces_the_old_one() {
        let w = WorkForOthers::default();
        let t = Instant::now();
        let mut a = asked(1, PartServed::Layers);
        for (layers, shown) in [
            ((8, 16), (8, 16)),
            ((16, 20), (8, 20)),
            ((30, 40), (30, 40)),
        ] {
            a.layers = layers;
            step(&w, &a, Moved::Prompt { until: 5 }, t);
            let job = &w.rows(here, t).0[0].job;
            assert_eq!((job.layer_start, job.layer_end), shown);
        }
    }

    /// A guess that arrives after its request ended here is turned away: it
    /// brings no row back.
    #[test]
    fn a_step_turned_away_after_the_end_leaves_no_row() {
        let w = WorkForOthers::default();
        let a = asked(1, PartServed::Layers);
        let t = Instant::now();
        step(&w, &a, Moved::Reply { at: 9 }, t);
        w.ended_by_its_asker(&a.request_id);
        w.begins(&a, NONE, t);
        w.pauses(&a.request_id, t);
        let (now, over) = w.rows(here, t);
        assert_eq!((now.len(), over.len()), (0, 1));
    }

    /// A quiet job waits; it is over for the owner after a minute, and running
    /// again under the same entry when its asker comes back.
    #[test]
    fn a_quiet_job_waits_then_is_over_and_comes_back_as_itself() {
        let w = WorkForOthers::default();
        let a = asked(1, PartServed::Layers);
        let t = Instant::now();
        step(&w, &a, Moved::Reply { at: 9 }, t);
        assert_eq!(w.rows(here, after(t, 1_000)).0[0].state, JobState::Writing);
        assert_eq!(w.rows(here, after(t, 5_000)).0[0].state, JobState::Waiting);
        let (now, over) = w.rows(here, after(t, 61_000));
        assert_eq!((now.len(), over.len()), (0, 1));

        step(&w, &a, Moved::Reply { at: 10 }, after(t, 70_000));
        let (now, over) = w.rows(here, after(t, 70_100));
        assert_eq!((now.len(), over.len()), (1, 0), "one job, not two");

        assert!(
            w.to_save(false, after(t, 71_000)).is_none(),
            "nothing is over"
        );
        let saved = w
            .to_save(false, after(t, 700_000))
            .expect("closed for good");
        assert_eq!(saved.len(), 1);
        assert!(
            w.to_save(false, after(t, 700_001)).is_none(),
            "written once"
        );
    }

    /// A whole reply closes on its own end, once, whatever its asker says later.
    #[test]
    fn a_whole_reply_is_one_entry_with_its_own_outcome() {
        let w = WorkForOthers::default();
        let t = Instant::now();
        for (n, outcome) in [
            (1, Outcome::Done),
            (2, Outcome::Stopped),
            (3, Outcome::Failed),
        ] {
            let a = asked(n, PartServed::Whole);
            w.begins(&a, NONE, t);
            if outcome == Outcome::Stopped {
                w.ended_by_its_asker(&a.request_id);
            }
            let over = Moved::Over {
                prompt_tokens: 12,
                reply_tokens: 30,
                outcome,
            };
            w.moves(&a, over, Duration::from_secs(2), NONE, after(t, 2_000));
            assert_eq!(w.rows(here, after(t, 2_000)).0.len(), 1, "still sending");
            w.pauses(&a.request_id, after(t, 2_100));
            w.ended_by_its_asker(&a.request_id);
            let (now, past) = w.rows(here, after(t, 2_200));
            assert!(now.is_empty());
            assert_eq!(past.len(), n as usize);
            assert!(past.iter().any(|j| j.outcome == Some(outcome)));
        }
    }

    /// A step that failed and nothing after it is a failed job; a request that
    /// was only announced leaves no entry.
    #[test]
    fn a_failed_step_shows_and_an_empty_job_does_not() {
        let w = WorkForOthers::default();
        let t = Instant::now();
        let (a, b) = (asked(1, PartServed::Layers), asked(2, PartServed::Layers));
        for job in [&a, &b] {
            w.begins(job, NONE, t);
        }
        w.step_failed(&a.request_id);
        for job in [&a, &b] {
            w.pauses(&job.request_id, t);
        }
        // Nobody said it was over: the failure shows all the same.
        let (_, quiet) = w.rows(here, after(t, 61_000));
        w.ended_by_its_asker(&a.request_id);
        for over in [quiet, w.rows(here, t).1] {
            assert_eq!(over.len(), 1);
            assert_eq!(over[0].outcome, Some(Outcome::Failed));
        }
    }

    /// The asker chooses the ids: the list stays bounded, and a job at work is
    /// never the one that goes.
    #[test]
    fn request_ids_a_peer_makes_up_do_not_grow_the_list() {
        let w = WorkForOthers::default();
        let t = Instant::now();
        let busy = asked(0, PartServed::Layers);
        w.begins(&busy, NONE, t);
        for n in 1..1_000u128 {
            step(
                &w,
                &asked(n, PartServed::Layers),
                Moved::Prompt { until: 1 },
                after(t, n as u64),
            );
        }
        let jobs = w.0.lock();
        assert_eq!(
            (jobs.live.len(), jobs.recent.len()),
            (MOST_LIVE, RECENT_KEPT)
        );
        assert!(jobs.live.iter().any(|j| j.asked.request_id.is_nil()));
    }

    /// A node updates itself about daily: the owner who was away still finds
    /// what it did. Counted by the same call that shows it.
    #[test]
    fn what_was_served_is_shown_and_kept_across_a_restart() {
        let dir = tempfile::tempdir().unwrap();
        let db = crate::storage::db::Database::open(dir.path()).unwrap();
        let w = WorkForOthers::load(&db);
        let a = asked(7, PartServed::Layers);
        let t = Instant::now();
        step(&w, &a, Moved::Reply { at: 5 }, t);
        // Its asker never said it was over, and this computer stops now.
        db.put_json(TREE, KEY, &w.to_save(true, t).expect("a job is over"))
            .unwrap();
        let next = WorkForOthers::load(&db);
        assert_eq!(next.rows(here, t).1, w.rows(here, t).1);
        assert_eq!(next.rows(here, t).1.len(), 1);
    }
}
