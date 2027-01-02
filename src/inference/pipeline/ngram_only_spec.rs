//! SWARM-SPEC Layer 1 (draft-free): n-gram-only distributed
//! speculative decoding.
//!
//! Unlocks the n-gram lookup cascade for users who DON'T have a draft
//! model configured — i.e. the vast majority of SwarmLLM deployments.
//! The existing `try_speculative_distributed` requires
//! `inference.draft_model_path` to be set. This path works without
//! one by tokenising locally via the standalone tokenizer cache
//! (loaded lazily from `gguf_header.bin`).
//!
//! # Flow
//!
//! 1. Build standalone tokenizer for the model. Bail if unavailable.
//! 2. Tokenise the prompt locally (target-vocab compatible).
//! 3. Do one normal prefill forward to prime remote KV + get first_token.
//! 4. For each round: try cascade_find_candidate over
//!    (prompt_tokens + generated); on HIT send the draft batch via
//!    send_verify_batch + accept-reject; on MISS send a single-token
//!    verify as the fallback path.
//! 5. Stop on EOS / max_tokens / cancel.
//!
//! # Correctness
//!
//! This path preserves the SAMPLED DISTRIBUTION, at any temperature. A
//! draft position is sampled through the real sampler
//! (`sampling::sampled_accept_reject`) and the draft is kept only
//! when the sampler independently produced the same token — which IS
//! the speculative-sampling rejection rule for a draft with no
//! distribution behind it, since accepting with probability `p(x)` and
//! otherwise drawing from the renormalised remainder is exactly what
//! "draw `t ~ p`, keep the draft iff `t == x`" does. N-gram lookup
//! shifts only the DRAFT SOURCE, not the verification.
//!
//! **It is NOT bit-identical to non-speculative decoding** (gotcha
//! #370), and this comment used to say it was — twice over: it also
//! described an argmax comparison the code stopped doing when the
//! greedy-only gate was removed. A verify forward reassociates, so the
//! logits differ in the last bits even at temperature 0. Describing
//! this as bit-identical invites someone to hunt a bug in a difference
//! that is expected.
//!
//! # Cost
//!
//! A tail that advertises `features::SPEC_WALK_AT_TAIL` walks the drafts
//! where the logits are and answers with token ids, so a round — hit or
//! miss — costs a few bytes back. An older tail still returns a
//! full-vocabulary f32 vector per position (~513 KB on a 128k-vocab model),
//! including on a MISS round; `payoff_justifies_the_wire` is what stops a
//! workload that never hits from paying that to such a peer indefinitely —
//! and only to such a peer (`tail_ships_logits`, #654).

use crate::error::SwarmError;
use crate::inference::router::{InferenceOutput, StreamingTokenTx};

use super::PipelineExecutor;
use crate::daemon::state::requester_guesses::GuessSlot;

/// Observed payoff of this loop, as accepted tokens per round x 100.
/// `0` means unknown — nothing has run yet and the next request finds out.
static DIST_SPEC_PAYOFF_X100: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// The payoff at which speculating over the network is worth what it costs,
/// when we cannot price the link.
///
/// **A round on this path is not free the way a local one is.** Every round —
/// including one where the n-gram found nothing to draft — goes back through
/// the coordinator asking for `spec_logits`, which is a full-vocabulary f32
/// vector per position: ~513 KB for a 128k-vocab model, where an ordinary
/// decode step through `forward_through_segments` returns a sampled token id in
/// four bytes and can be chained straight down the pipeline.
///
/// So a round has to return meaningfully more than the one token a plain step
/// would have returned before it pays for the vocabulary it drags back. 1.3
/// tokens per round is a deliberately modest bar: it clears a workload that is
/// copying its input, which is what this path was built for, and fails one that
/// is writing prose, which is where it was measured doing nothing at all.
///
/// Measured on the live node before this gate existed: three requests at
/// `ngram_hit_rate="0.0%"` — every round a miss, every miss a full vocabulary
/// for one token — and one at 30.5%, whose 41 miss rounds moved roughly 21 MB
/// to produce a 60-token reply.
const PAYOFF_WORTH_THE_WIRE_X100: u32 = 130;

/// What a round has to return before speculating beats not speculating, given
/// what the link actually costs.
///
/// **The flat constant above ignores the round trip it saves, and that is the
/// wrong calculus on exactly the path where speculation matters most.** A plain
/// decode step on a multi-segment pipeline also pays a full round trip, so
/// speculating trades `(k - 1)` round trips for one payload of logits:
///
/// ```text
///   speculating wins  <=>  ship(logits) < (k - 1) * rtt
///   i.e.  k > 1 + ship(logits) / rtt
/// ```
///
/// Worked at 513 KB (a 128k-vocab miss round) and 200 ms RTT: on a 10 Mbps
/// uplink the payload costs ~410 ms, so a round must return more than 3.05
/// tokens; on 100 Mbps it costs ~41 ms and 1.21 is enough. A single flat bar
/// cannot express that, and it lands conservative on the slow link and
/// permissive on the fast one — the opposite of useful.
///
/// It matters most for **boomerang** (`inference.encrypted_pipeline`), which is
/// multi-segment by construction and therefore takes this path. Boomerang
/// decode is latency-bound at about one round trip per token — a ceiling near
/// 5 tok/s at 200 ms and 1.25 at 800 ms whatever the hardware does — and
/// amortising that trip over several tokens is the only lever that raises it.
///
/// Returns `None` when the link cannot be priced (no bandwidth advertised, no
/// latency sample), and the caller falls back to the flat constant — unknown
/// must not become a number.
fn required_tokens_per_round_x100(
    logits_bytes: u64,
    bandwidth_mbps: Option<f32>,
    rtt_ms: Option<u32>,
) -> Option<u32> {
    let bw = bandwidth_mbps.filter(|b| *b > 0.0 && b.is_finite())?;
    let rtt = rtt_ms.filter(|r| *r > 0)? as f32;
    // bytes -> bits -> ms at Mbit/s: (bytes * 8) / (mbps * 1000)
    let ship_ms = (logits_bytes as f32 * 8.0) / (bw * 1000.0);
    if !ship_ms.is_finite() {
        return None;
    }
    let required = 1.0 + ship_ms / rtt;
    // A round can only ever return so many tokens; past the draft width the bar
    // is unreachable and the honest answer is "never worth it", which the
    // caller gets by comparing against it.
    Some((required * 100.0).min(u32::MAX as f32) as u32)
}

/// Whether the loop has earned its bandwidth. Pure, so the policy is testable
/// without a pipeline.
///
/// `required_x100` is the link-priced bar where the link could be priced; the
/// flat constant otherwise.
fn payoff_justifies_the_wire(seen_x100: u32, required_x100: Option<u32>) -> bool {
    seen_x100 == 0 || seen_x100 >= required_x100.unwrap_or(PAYOFF_WORTH_THE_WIRE_X100)
}

/// Whether the loop may run a request on a plan whose tail does or does not
/// ship logits, given the payoff seen and the bar: the figure gates only a
/// plan it describes ([`tail_ships_logits`], #654).
fn payoff_admits(seen_x100: u32, required_x100: Option<u32>, ships_logits: bool) -> bool {
    !ships_logits || payoff_justifies_the_wire(seen_x100, required_x100)
}

/// Whether this plan's checks bring a vocabulary a position back: its tail is
/// a peer that does not walk them (`pipeline::peer_walks_at_tail`) — our own
/// worker always walks. The one question the payoff gate is for (#654).
///
/// A tail that walks answers a round in a few bytes, so a round that guessed
/// nothing costs what a plain step does, and every guesser in the loop prices
/// its own guesses — γ = 0 is an answer, copies too (#646). Gating such a plan
/// on the figure was a latch (gotcha #644 saw it and read it as a probe's
/// trap): only a request that runs the loop moves it, so two prose replies
/// under the bar turned the loop off for every later split of every model
/// until a restart — its guess head, block drafter and far-run stand-in with
/// it. Seen 2026-12-20 on the split rig (Llama-3.2-1B, A → B → A): payoff
/// 150 → 135 → 125, and the fourth ask, a list copying its own lines, ran a
/// plain step a token. Prior art: gotcha #1104 lifted the same latch off one
/// computer's guessing loop; an arm a bandit stops pulling is never measured
/// again, so adaptive speculators re-decide per step (SmartSpec, arXiv
/// 2406.14066) and none latches. `SWARMLLM_SPEC_PAYOFF_GATE=all` gates every
/// plan as before 2026-12-20, for A/B inside one binary.
fn tail_ships_logits(exec: &PipelineExecutor) -> bool {
    static EVERY_TAIL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *EVERY_TAIL
        .get_or_init(|| std::env::var("SWARMLLM_SPEC_PAYOFF_GATE").as_deref() == Ok("all"))
    {
        return true;
    }
    let local = exec.shared_state.identity.node_id();
    exec.assignment.segments.last().is_some_and(|tail| {
        &tail.node_id != local && !super::peer_walks_at_tail(&exec.shared_state, &tail.node_id)
    })
}

/// Fold one request's result into the running figure.
///
/// Blended rather than replaced, for the same reason every other EMA here is:
/// one short reply that happened to copy its prompt should not switch the path
/// back on for every request after it, and one that happened not to should not
/// switch it off forever. `accepted` counts tokens produced by the loop, so a
/// round that drafted nothing contributes its single fallback token — which is
/// exactly the comparison being made.
fn record_payoff(accepted_tokens: u32, rounds: u32) {
    if rounds == 0 {
        return;
    }
    let observed = (accepted_tokens as u64 * 100 / rounds as u64) as u32;
    let prev = DIST_SPEC_PAYOFF_X100.load(std::sync::atomic::Ordering::Relaxed);
    let blended = if prev == 0 {
        observed.max(1)
    } else {
        ((prev as u64 * 7 + observed as u64 * 3) / 10) as u32
    };
    DIST_SPEC_PAYOFF_X100.store(blended.max(1), std::sync::atomic::Ordering::Relaxed);
}

/// `SWARMLLM_SPLIT_COUPLING=0`: a sampled reply's guess head beside a split's
/// first segment, or its far run's stand-in, guesses its likeliest words and each check draws on its own
/// noise, as before #686 — for A/B inside one binary. Read once.
fn split_coupling_wanted() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_SPLIT_COUPLING").as_deref() != Ok("0"))
}

/// The requester's guesses for this reply (#318): a split a peer handed over
/// asking to guess for it (`daemon::state::requester_guesses`), led here from
/// its first token. A continued reply takes none — its positions are not the
/// ones the requester follows. (A node whose owner turned speculation off opens
/// no slot: `dispatch::remote_generate::handle_delegated_split`.)
fn requester_guess_slot(exec: &PipelineExecutor) -> Option<std::sync::Arc<GuessSlot>> {
    if exec.request.continuation.is_some() {
        return None;
    }
    exec.shared_state
        .requester_guesses
        .for_led(&exec.request.id)
}

/// How many of the requester's guesses the next check takes: the measured
/// choice (`dsd_controller::best_gamma_for_check`) over this reply's checks,
/// with no drafting cost — the requester drafted them — and
/// `guesses_per_check` as the ceiling.
fn choose_guess_gamma(
    acceptance: &crate::inference::dsd_controller::AcceptanceEstimate,
    check: &crate::inference::dsd_controller::CheckCost,
    current: u32,
    cfg: &crate::config::InferenceConfig,
) -> u32 {
    next_guess_gamma(
        acceptance,
        check,
        current,
        cfg.guesses_per_check(),
        fixed_guess_gamma(),
    )
}

fn next_guess_gamma(
    acceptance: &crate::inference::dsd_controller::AcceptanceEstimate,
    check: &crate::inference::dsd_controller::CheckCost,
    current: u32,
    max: u32,
    fixed: bool,
) -> u32 {
    if fixed {
        return max;
    }
    crate::inference::dsd_controller::best_gamma_for_check(
        acceptance.alpha(),
        check,
        0.0,
        current,
        max,
    )
}

/// `SWARMLLM_HEAD_GUESS_GAMMA=fixed` checks as many of the requester's guesses
/// as `guesses_per_check` allows every time — the rule before the head chose
/// (#318) — for A/B inside one binary.
fn fixed_guess_gamma() -> bool {
    static FIXED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FIXED.get_or_init(|| std::env::var("SWARMLLM_HEAD_GUESS_GAMMA").as_deref() == Ok("fixed"))
}

/// The guesses this node makes at the head of a chain it starts AND ends
/// ("Start and finish on this computer", or any plan that shape; #366 (4),
/// `docs/plans/split_speculation.md` § "Guess at the head through a stand-in
/// for the far layers"). Its worker holds both ends, learns from every check
/// what the far layers did to the hidden state between them
/// (`ModelProcessPool::learn_far_run`) and guesses through that stand-in on
/// its own (`ModelProcessPool::head_guess`) — no network in a guess. Asked
/// only where neither the requester nor prompt lookup has anything to check,
/// for as many guesses as `dsd_controller::best_gamma_for_check` finds pay at
/// their measured time; zero is an answer.
struct FarRunGuesses {
    first: (u32, u32),
    last: (u32, u32),
    gamma: u32,
    acceptance: crate::inference::dsd_controller::AcceptanceEstimate,
    /// One guess's time, from the coordinator's side of the call.
    ms_each: crate::inference::dsd_controller::RecentMedian,
    rounds: u32,
    guessed: u32,
    kept: u32,
    /// Calls the stand-in answered with nothing: it had not learned enough.
    empty: u32,
}

/// Whether a far-run stand-in may learn from `exec`'s crossing rows
/// ([`FarRunGuesses::for_plan`], asked of the plan before any reply chooses
/// its guesser) — what keeps its checks' rows at Q8_0 (#652,
/// `PipelineExecutor::execute`).
pub(super) fn far_run_may_learn(exec: &PipelineExecutor) -> bool {
    FarRunGuesses::for_plan(exec).is_some()
}

impl FarRunGuesses {
    /// Guesses asked before any is timed or checked: enough to fit the
    /// check's line from, few enough to cost little where they miss.
    const FIRST_GUESSES: u32 = 3;

    /// The plan's two ends, where this node runs both — the first segment
    /// from layer 0 and the last — and another computer the layers between:
    /// one worker holds both, so it can stand in for the far run. Not for a
    /// tensor-parallel plan, nor a model whose checks cannot be taken back
    /// a guess at a time (recurrent state, `speculation_can_roll_back`).
    fn for_plan(exec: &PipelineExecutor) -> Option<Self> {
        if !far_run_guesses_on() || !exec.assignment.tp_groups.is_empty() {
            return None;
        }
        let segments = &exec.assignment.segments;
        let local = exec.shared_state.identity.node_id();
        let (first, last) = (segments.first()?, segments.last()?);
        let between = segments.get(1..segments.len().saturating_sub(1))?;
        if first.node_id != *local
            || last.node_id != *local
            || between.iter().all(|s| s.node_id == *local)
            || first.layer_range.0 != 0
            || first.layer_range.1 >= last.layer_range.0
        {
            return None;
        }
        let architecture = exec
            .shared_state
            .gguf_meta_for(&exec.request.model_id)
            .map(|m| m.architecture.clone());
        if !super::distributed::speculation_can_roll_back(architecture.as_deref()) {
            return None;
        }
        Some(Self {
            first: first.layer_range,
            last: last.layer_range,
            gamma: Self::FIRST_GUESSES,
            acceptance: crate::inference::dsd_controller::AcceptanceEstimate::recent(),
            ms_each: Default::default(),
            rounds: 0,
            guessed: 0,
            kept: 0,
            empty: 0,
        })
    }

    /// The far run between the two ends.
    fn far_run(&self) -> (u32, u32) {
        (self.first.1, self.last.0)
    }

    /// Up to `take` guesses at what follows `token` at `index_pos`.
    async fn guess(
        &mut self,
        exec: &PipelineExecutor,
        index_pos: usize,
        token: u32,
        take: u32,
        noise: Option<&crate::inference::coupled_noise::CoupledNoise>,
    ) -> Result<Vec<u32>, SwarmError> {
        let started = std::time::Instant::now();
        let guesses = exec
            .shared_state
            .model_process_pool
            .head_guess(
                crate::inference::worker_ipc::IpcHeadGuess {
                    request_id: exec.request.id,
                    model_id: exec.request.model_id.clone(),
                    first_range: self.first,
                    last_range: self.last,
                    index_pos: index_pos as u32,
                    token,
                    gamma: take,
                    drawn_with: noise.map(|n| {
                        crate::inference::worker_ipc::SharedDraw::of(
                            n,
                            &exec.request.sampling_params,
                        )
                    }),
                },
                crate::inference::pipeline::worker_requester(&exec.request),
                None,
            )
            .await?;
        if guesses.is_empty() {
            self.empty += 1;
        } else {
            self.ms_each
                .record(started.elapsed().as_secs_f64() * 1000.0 / f64::from(take.max(1)));
        }
        Ok(guesses)
    }

    /// The next round's count, from this reply's checks and guesses.
    fn choose_gamma(
        &mut self,
        check: &crate::inference::dsd_controller::CheckCost,
        cfg: &crate::config::InferenceConfig,
    ) {
        self.gamma = crate::inference::dsd_controller::best_gamma_for_check(
            self.acceptance.alpha(),
            check,
            self.ms_each.median().unwrap_or(0.0),
            self.gamma,
            cfg.guesses_per_check(),
        );
    }
}

/// `SWARMLLM_FAR_RUN_GUESSES=0`: a chain this node starts and ends is not guessed
/// at its head ([`FarRunGuesses`]), for A/B inside one binary.
fn far_run_guesses_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_FAR_RUN_GUESSES").as_deref() != Ok("0"))
}

/// `SWARMLLM_HEAD_GUESS_WAIT=0`: never wait for the requester's next window —
/// the rule before #318 (a), for A/B inside one binary.
fn guess_wait_switched_off() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| std::env::var("SWARMLLM_HEAD_GUESS_WAIT").as_deref() == Ok("0"))
}

/// How long the head may wait for the requester's next window before a pass
/// with nothing to check (#318 (a)), or `None` where waiting does not pay.
///
/// The choice is between two ways to spend the next moments, from a pass that
/// would check one position:
///
/// - **Wait** `W` (`due_in_ms`) for the window, then check `γ` of its guesses:
///   `E = expected_tokens_per_round(α, γ)` tokens in `W + P_g`.
/// - **Go now** with a one-token pass, `P_1`. The window lands during it — `W`
///   is under `P_1` wherever waiting can pay, see below — and with
///   probability `α` its first guess is the token that pass chose, so the next
///   pass checks the rest: `1 + E` tokens in `P_1 + P_g`. Otherwise the window
///   is dead and the head is back where it started, one token on, in `P_1`.
///
/// Both end on the same state (a pass that checked a window), so they compare
/// as rates: waiting wins while `E / (W + P_g) > (1 + α·E) / (P_1 + α·P_g)`,
/// i.e. while `W < E·(P_1 + α·P_g) / (1 + α·E) − P_g`. That bound is under
/// `P_1` for every `α < 1`, which is what lets "go now" assume the window
/// lands during its pass.
///
/// **The plan's first rule, `W < P·(E − 1)`, was too eager** — it counted the
/// one-token pass as if it threw the window away, where the window usually
/// arrives during it and still counts at probability `α`. On the TH↔AU run
/// (`P ≈ 550` ms, `α ≈ 0.6`, `γ = 2`) it allowed ~530 ms where this allows
/// ~220. No published system waits for a drafter a round trip away: AMUSD,
/// PEARL and SwiftSpec keep the drafter on the same machine or NVLink, where
/// the checker never waits (searched 2026-10-21).
///
/// Returns the most the head should wait — a window arriving any time before
/// it still pays — and `None` where the window is due later than that, where
/// `γ` is zero (the head chose to check no guesses), or where a cost is
/// unknown: unknown must not become a wait.
fn worth_waiting_ms(
    due_in_ms: f64,
    one_token_ms: Option<f64>,
    guessed_ms: Option<f64>,
    alpha: f64,
    gamma: u32,
) -> Option<f64> {
    wait_bound_ms(one_token_ms, guessed_ms, alpha, gamma)
        .filter(|&bound| due_in_ms.is_finite() && due_in_ms < bound)
}

/// The bound of [`worth_waiting_ms`] — the latest a window may land and still
/// pay — whatever the window's due time; `None` where no wait can pay.
fn wait_bound_ms(
    one_token_ms: Option<f64>,
    guessed_ms: Option<f64>,
    alpha: f64,
    gamma: u32,
) -> Option<f64> {
    if gamma == 0 {
        return None;
    }
    let (p1, pg) = (one_token_ms?, guessed_ms?);
    if !(p1.is_finite() && pg.is_finite() && p1 > 0.0 && pg > 0.0) {
        return None;
    }
    let alpha = alpha.clamp(0.0, 0.999_999);
    let e = crate::inference::dsd_controller::expected_tokens_per_round(alpha, gamma);
    let bound = e * (p1 + alpha * pg) / (1.0 + alpha * e) - pg;
    (bound > 0.0).then_some(bound)
}

/// What this reply's waits for a window came to, for the reply's last line
/// and for stopping: a requester whose windows keep missing the deadline is
/// not waited for again this reply.
///
/// It also says why the head did NOT wait — how often there was nothing to
/// check, how often no window could be timed, and the recent due times against
/// the recent bounds — so a run that never waits shows whether the windows
/// came too late or the rule never had a figure (gotcha #146: a mechanism with
/// no trigger reads exactly like no mechanism).
#[derive(Default)]
struct GuessWaits {
    waits: u32,
    paid: u32,
    waited_ms: f64,
    /// Passes with nothing to check while a requester was sending windows.
    asked: u32,
    /// Of those, the ones with no window to time (`GuessSlot::window_due_in`).
    untimed: u32,
    due_ms: crate::inference::dsd_controller::RecentMedian,
    bound_ms: crate::inference::dsd_controller::RecentMedian,
}

impl GuessWaits {
    /// Waits that ran out with nothing to check outnumber the ones that paid
    /// by more than two: the requester's windows are not coming in time.
    fn given_up(&self) -> bool {
        self.waits - self.paid > self.paid + 2
    }

    /// One pass with nothing to check: when the window was due, and the bound.
    fn note(&mut self, due_ms: Option<f64>, bound_ms: Option<f64>) {
        self.asked += 1;
        match due_ms {
            Some(due) => self.due_ms.record(due),
            None => self.untimed += 1,
        }
        if let Some(bound) = bound_ms {
            self.bound_ms.record(bound);
        }
    }
}

/// Wait up to `wait_ms` for a window that goes on from `generated`, and return
/// its guesses (empty if none came in time).
async fn guesses_after_waiting(
    slot: &GuessSlot,
    generated: &[u32],
    take: usize,
    vocab: usize,
    wait_ms: f64,
    waits: &mut GuessWaits,
) -> Vec<u32> {
    let started = tokio::time::Instant::now();
    let deadline = started + std::time::Duration::from_secs_f64(wait_ms / 1000.0);
    let mut guesses = Vec::new();
    while guesses.is_empty() && slot.wait_for_window(deadline).await {
        guesses = requester_drafts(slot, generated, take, vocab);
    }
    if guesses.is_empty() {
        // The deadline passed; a window may have landed with it.
        guesses = requester_drafts(slot, generated, take, vocab);
    }
    waits.waits += 1;
    waits.paid += u32::from(!guesses.is_empty());
    waits.waited_ms += started.elapsed().as_secs_f64() * 1000.0;
    guesses
}

/// Up to `max` of the requester's guesses that go on from `generated`, cut at
/// the first id outside the model's vocabulary: a window comes off the wire,
/// and an id this node cannot embed would fail the reply.
fn requester_drafts(slot: &GuessSlot, generated: &[u32], max: usize, vocab: usize) -> Vec<u32> {
    let mut guesses = slot.guesses(generated, max);
    if let Some(bad) = guesses.iter().position(|&t| t as usize >= vocab) {
        guesses.truncate(bad);
    }
    guesses
}

/// Fast-path preconditions for the draft-free n-gram-only spec loop.
///
/// `guessed`: the requester guesses for this reply ([`requester_guess_slot`]).
/// Its guesses are checked whether or not prompt lookup is switched on, and
/// whatever prompt lookup has been earning: the payoff below measures prompt
/// lookup's guesses, not a model's.
pub(super) fn eligible(exec: &PipelineExecutor, guessed: bool) -> bool {
    // The LIVE config, not the boot snapshot. Every read here used to come from
    // `shared_state.config`, so turning n-gram lookup off in Settings changed
    // nothing until the daemon was restarted (gotcha #281).
    let live = exec.shared_state.cfg();
    let cfg = &live.inference;
    if !cfg.ngram_lookup_enabled && !guessed {
        return false;
    }
    // Only when no draft model is configured — when one IS configured,
    // try_speculative_distributed handles the cascade with n-gram fast-path.
    if cfg.draft_model_path.is_some() {
        return false;
    }
    // Temperature is deliberately NOT a condition. It was one, because this path
    // took the target's raw argmax and a draft compared against an argmax
    // verifies nothing once sampling is on. It now samples every position through
    // the real sampler and keeps a draft only on a match, which IS the
    // speculative-sampling rejection rule for a draft with no distribution
    // behind it — see `sampling::sampled_accept_reject`.
    //
    // The gate mattered: no client asks for greedy by default (0.7 on the
    // OpenAI surface, 1.0 on the Anthropic one), so peer-served requests never
    // reached this path at all.
    if exec.assignment.segments.is_empty() {
        return false;
    }
    // Don't take over pure-local pipelines — execute_local handles those.
    let local_node_id = exec.shared_state.identity.node_id();
    if exec
        .assignment
        .segments
        .iter()
        .all(|s| s.node_id == *local_node_id)
    {
        return false;
    }
    // Nor a plan the whole-model hand-off will run. `remote_generate` gives the
    // one peer holding the model the whole generation: it decodes on its own
    // card — speculating there with its OWN n-gram lookup
    // (`model_worker::ngram_spec_eligible`), where a miss costs nothing on the
    // wire — and streams the reply back. This loop pays a round trip per round,
    // so over a single remote segment it can only lose. Measured on the live
    // node against one peer 443 ms away (2026-09-27): this loop 0.78 tok/s,
    // the hand-off 10.7-11.1. Asked through the hand-off's own predicate, so
    // the two cannot disagree about which plans it takes.
    if super::remote_generate::eligible(exec) {
        return false;
    }
    if super::fastpath_request_disqualified(exec) {
        return false;
    }
    // Has speculating over the wire actually been paying? Unknown lets one
    // request find out, and its answer steers the rest — the same shape as
    // `spec_payoff_justifies_diverting` on the local speculator, which learned
    // this lesson on 2026-08-23. This path never had it, so a workload it
    // cannot help paid the full cost on every token indefinitely.
    // Price the actual link where we can. The tail is what returns the logits,
    // so its bandwidth and our round trip to it are the two numbers that decide
    // whether speculating beats a plain step — see
    // `required_tokens_per_round_x100`.
    let required = (|| {
        let tail = exec.assignment.segments.last()?;
        if &tail.node_id == local_node_id {
            // A local tail returns its logits over a Unix socket; the payload
            // is not what limits this and the flat bar is the honest answer.
            return None;
        }
        let vocab = exec
            .shared_state
            .standalone_tokenizer(&exec.request.model_id)?
            .as_ref()
            .vocab_size() as u64;
        let peer = exec.shared_state.peer_registry.get(&tail.node_id)?;
        let bandwidth = peer.capability.as_ref().map(|c| c.bandwidth_mbps);
        required_tokens_per_round_x100(vocab * 4, bandwidth, peer.latency_ms)
    })();

    let seen = DIST_SPEC_PAYOFF_X100.load(std::sync::atomic::Ordering::Relaxed);
    if !guessed && !payoff_admits(seen, required, tail_ships_logits(exec)) {
        tracing::debug!(
            seen_x100 = seen,
            required_x100 = ?required,
            "SWARM-SPEC L1: skipping the n-gram wire — it has not been accepting \
             enough tokens per round to pay for the logits it returns"
        );
        return false;
    }
    exec.shared_state
        .standalone_tokenizer(&exec.request.model_id)
        .is_some()
}

/// Would the loop run this reply on guesses of the computer that ends the
/// split (#745)? Asked before a reply is left to it: one it then refuses is
/// written with no guess at all.
pub(super) fn takes_the_far_ends_guesses(exec: &PipelineExecutor) -> bool {
    super::far_source::FarSource::for_plan(exec).is_some() && eligible(exec, true)
}

impl PipelineExecutor {
    /// Try the draft-free n-gram-only speculative path. Returns
    /// `Ok(None)` when ineligible (caller falls back to standard
    /// non-spec loop in execute_distributed). Returns `Ok(Some(_))`
    /// on success.
    pub(super) async fn try_ngram_only_distributed(
        &mut self,
        token_tx: Option<StreamingTokenTx>,
    ) -> Result<Option<InferenceOutput>, SwarmError> {
        let out = self.ngram_only_distributed(token_tx).await;
        // A block drafter's ask ends with the loop, however it ends: a forward
        // after it (a failover's, a re-plan's) asks nothing and may chain.
        self.block_rows = None;
        self.far_guesses = None;
        out
    }

    async fn ngram_only_distributed(
        &mut self,
        token_tx: Option<StreamingTokenTx>,
    ) -> Result<Option<InferenceOutput>, SwarmError> {
        let live = self.shared_state.cfg();
        let cfg = &live.inference;
        tracing::debug!(
            request_id = %self.request.id,
            ngram_lookup_enabled = cfg.ngram_lookup_enabled,
            draft_model_path_is_some = cfg.draft_model_path.is_some(),
            temperature = self.request.sampling_params.temperature,
            num_segments = self.assignment.segments.len(),
            "DIAG: try_ngram_only_distributed entry"
        );
        let guess_slot = requester_guess_slot(self);
        let mut far_run = FarRunGuesses::for_plan(self);
        // A DFlash drafter beside this node's first segment, fed the rows of
        // the layers it reads by every segment running them (#428 stage 3).
        let block_plan = super::block_draft::SplitBlockDrafter::for_plan(self);
        // The segment that ends the split guesses the next round (#745).
        let far_plan = super::far_source::FarSource::for_plan(self);
        if !eligible(
            self,
            guess_slot.is_some() || far_run.is_some() || block_plan.is_some() || far_plan.is_some(),
        ) {
            tracing::debug!(
                request_id = %self.request.id,
                "DIAG: try_ngram_only_distributed ineligible — skipping"
            );
            return Ok(None);
        }
        tracing::info!(
            request_id = %self.request.id,
            "DIAG: try_ngram_only_distributed ELIGIBLE — entering n-gram-only path"
        );

        let request_id = self.request.id;
        let max_tokens = self.request.sampling_params.max_tokens;

        // Resolve per-segment peer ids upfront (None for local segments).
        // Eligibility pre-check only. The resolved list is deliberately NOT
        // kept: failover rewrites `assignment.segments[i].node_id` mid-request,
        // so a list captured here would name the failed node for every later
        // round. The send path resolves from the live segment instead.
        if self
            .resolve_peer_id_for_segments(request_id, "ngram-only")
            .is_none()
        {
            return Ok(None);
        }

        // ── Tokenise prompt locally for n-gram lookup ──
        let prompt = self.build_prompt().await;
        let tokenizer = match self
            .shared_state
            .standalone_tokenizer(&self.request.model_id)
        {
            Some(t) => t,
            None => {
                return Ok(None);
            }
        };
        let prompt_tokens: Vec<u32> = tokenizer
            .encode(&prompt)
            .into_iter()
            .map(|i| i as u32)
            .collect();
        if prompt_tokens.is_empty() {
            return Ok(None);
        }

        tracing::info!(
            request_id = %request_id,
            prompt_tokens_local = prompt_tokens.len(),
            num_segments = self.assignment.segments.len(),
            "SWARM-SPEC L1 ngram-only: starting"
        );

        // ── Phase 1: prefill via standard multi-segment forward ──
        // Uses existing forward_through_segments which handles N-segment
        // pipelines + local-vs-remote dispatch + retries.
        let prompt_bytes = prompt.as_bytes().to_vec();
        // From the prompt pass on, this node's worker keeps the hidden states
        // at the far run's two ends, for the guesses below; withdrawn when the
        // reply ends, however it ends.
        let _far_run_learning = far_run.as_ref().map(|g| {
            self.shared_state
                .model_process_pool
                .learn_far_run(request_id, g.far_run())
        });
        // From the prompt pass on, every segment running a layer the block
        // drafter reads sends its rows back; withdrawn by the caller.
        //
        // Not where the far end guesses better over these machines: what the
        // drafter here reads would come back with the first word and with
        // every round, for guesses the reply does not take (#808).
        let run = (super::plan_key(self), super::reply_kind(&self.request));
        let near_sits_out = far_plan.is_some()
            && block_plan.as_ref().is_some_and(|(near, _)| {
                super::whose_round::the_guessers_here_sit_out(
                    &run,
                    near.block.is_some()
                        && crate::model::huggingface::block_drafter::a_guesser_is_made_for_the_end(
                            &self.shared_state,
                            &self.request.model_id,
                        ),
                    std::time::Instant::now(),
                )
            });
        let mut block = block_plan.filter(|_| !near_sits_out).map(|(drafter, ask)| {
            self.block_rows = Some(ask);
            drafter
        });
        let block_planned = block.as_ref().is_some_and(|b| b.block.is_some());
        let head_planned = block.as_ref().is_some_and(|b| b.head.is_some());
        // Rounds whose check carried copies beside the far end's guesses.
        let mut far_joined = 0u32;
        let mut far = far_plan.map(|(source, ask)| {
            self.far_guesses = Some(ask);
            source
        });
        let (mut block_rounds, mut block_guessed, mut block_kept) = (0u32, 0u32, 0u32);
        let (mut head_rounds, mut head_guessed, mut head_kept) = (0u32, 0u32, 0u32);
        // Head rounds whose every guess was kept: the rounds the head's
        // guesses made while the check was abroad can answer (#425 (f)).
        let mut head_all_kept = 0u32;
        let prefill_result = self
            .forward_through_segments(request_id, 0, 0, prompt_bytes, None, false, &[])
            .await?;
        if prefill_result.token_ids.is_empty() {
            return Err(SwarmError::Inference(
                "ngram-only: prefill returned no tokens".into(),
            ));
        }
        let first_token = prefill_result.token_ids[0];
        let (_extract_ptc, eos_tokens, decoder) = self.extract_model_cache(&prompt, 0).await;
        let eos_tokens: std::collections::HashSet<u32> = eos_tokens.into_iter().collect();
        // Use the standalone tokenizer's count (consistent with the n-gram
        // history and with the remote worker, since both derive from the
        // same gguf_header.bin). extract_model_cache may estimate when
        // the local split_model entry isn't populated (all-remote pipelines).
        let prompt_token_count = prompt_tokens.len();
        let vocab = tokenizer.vocab_size();

        // The requester's shared noise (`inference::coupled_noise`): its
        // drafter draws each guess with the noise this reply's every sample is
        // drawn with here, so at a temperature above zero a close drafter
        // reproduces the SAMPLE (dsd.rs measured 92.5% against 71.3% fixed at
        // 1.0). Keyed by absolute position, so only where both tokenized the
        // prompt alike; otherwise its guesses are checked uncoupled — still
        // exact, agreeing less often. Prompt lookup's fixed guesses lose
        // nothing to it: each is kept with its probability either way.
        let noise = guess_slot.as_ref().and_then(|slot| {
            let asked = slot.asked();
            let seed = asked.coupling_seed?;
            if self.request.sampling_params.temperature <= 0.0 {
                return None;
            }
            if asked.prompt_tokens as usize != prompt_token_count {
                tracing::info!(
                    %request_id,
                    requester_prompt_tokens = asked.prompt_tokens,
                    prompt_tokens = prompt_token_count,
                    "requester guesses: the requester read the prompt as another length — \
                     its guesses are checked without shared noise"
                );
                return None;
            }
            Some(crate::inference::coupled_noise::CoupledNoise::new(seed))
        });
        // With nobody else's, the noise this node's own guesser draws on — the
        // guess head beside its first segment, or its far run's stand-in
        // (#686): a greedy guess is kept by a sampled
        // check only with its probability, a draw on the same noise wherever
        // the two agree.
        let noise = noise.or_else(|| {
            ((far_run.is_some()
                || far.is_some()
                || block.as_ref().is_some_and(|b| b.head.is_some()))
                && split_coupling_wanted())
            .then(|| {
                crate::inference::sampling::noise_shared_with_the_guessers(
                    &self.request.sampling_params,
                )
            })
            .flatten()
        });

        // ── Phase 2: decode loop ──
        // From the first token on: the reply's decode time, logged at the end.
        let decode_started = std::time::Instant::now();
        let mut generated: Vec<u32> = vec![first_token];
        // After prefill: remote KV holds `prompt_token_count` positions
        // (0..prompt_token_count-1). The first verify batch ships
        // `[last_token, drafts...]` and the remote appends each to KV,
        // growing it by `verify_tokens.len()` per round.
        let mut current_pos = prompt_token_count;
        let mut last_token = first_token;
        let mut finish_reason = String::new();
        // Every stop that ends this reply, matched as it is written (#544).
        let stops = self.reply_stops().await.to_vec();
        let mut ngram_rounds: u32 = 0;
        let mut fallback_rounds: u32 = 0;
        // Rounds that checked the requester's guesses, the guesses they
        // checked and the ones they kept.
        let mut guess_rounds: u32 = 0;
        let mut guesses_checked: u32 = 0;
        let mut guesses_kept: u32 = 0;

        // Every token goes into the slot BEFORE it is emitted, so the task
        // streaming the reply finds its id beside its text.
        if let Some(slot) = &guess_slot {
            slot.record(0, &[first_token]);
        }
        // Stream first token
        super::emit_first_streaming_token(
            &self.partial_reply,
            &token_tx,
            &decoder,
            first_token,
            &eos_tokens,
            &stops,
            &mut finish_reason,
        )
        .await;
        if eos_tokens.contains(&first_token) {
            finish_reason = "stop".into();
        }

        let live = self.shared_state.cfg();
        let cfg = &live.inference;
        // The owner's earlier replies (#337): looked in where the conversation
        // has no match, by who this round's guesses reach; this reply is kept
        // as seen by its peers, only if they are the peers it ends with — a
        // failover's stand-in never saw its start.
        let earlier = self
            .shared_state
            .models
            .owner_replies
            .for_the_owner(&self.request);
        let seen_at_start = self.exposure_of_a_check().seen;
        let mut peers_changed = false;
        let (mut earlier_rounds, mut earlier_checked, mut earlier_kept) = (0u32, 0u32, 0u32);
        // How many of the requester's guesses a check takes (#318): the choice
        // the requester makes when it drives (`dsd_controller::best_gamma_for_check`),
        // from this reply's own checks — what one costs by the positions it
        // reads (every check feeds the line, prompt lookup's and one-token
        // checks too) and how often a guess is kept. Guesses drafted on the
        // requester cost this node nothing, so only the check is priced. Zero
        // is an answer: on processors each position a check reads cost about
        // half a one-token pass, and guesses kept 59% of the time won nothing
        // (`~/swarmllm-318/guess318.sh`, 10-20).
        let mut guess_gamma = cfg.guesses_per_check();
        let mut check_cost = crate::inference::dsd_controller::CheckCost::for_a_plan(
            super::check_reach(&self.shared_state, &self.assignment.segments),
        );
        let mut guess_acceptance = crate::inference::dsd_controller::AcceptanceEstimate::new();
        let mut waits = GuessWaits::default();
        // SWARM-SPEC L1: pending truncate carries over to the NEXT verify
        // call. When a verify round partially rejects drafts, the remote
        // KV still holds k+1 positions from this round, but only
        // accepted+1 are valid. The NEXT verify must include
        // truncate_kv_to=Some(valid_pos) so the worker rewinds its KV
        // before applying the new tokens. Mirrors DSD's pattern.
        let mut pending_truncate: Option<u32> = None;
        // A tree of guesses from the block drafter's marginals (#437): only
        // for a family whose layers read one, where every peer segment
        // advertises what that needs (`ModelArch::block_tree_features`) and
        // the tail walks it. Its rounds are DSD's (`dsd_tree::TreeRounds`):
        // the check priced row by row, the kept path's tokens past the rows
        // in place read again by the next check, whatever it guesses. Only
        // for a reply predicted to be prose (`block_draft::block_trees_for`:
        // on a card it wrote prose faster than the chain and code slower).
        let reply_kind = super::reply_kind(&self.request);
        let trees_for_this_reply = super::block_draft::block_trees_for(reply_kind);
        if block.as_ref().is_some_and(|b| b.block.is_some()) {
            // Once a reply, so the choice can be read on any node's log.
            tracing::info!(
                request_id = %self.request.id,
                ?reply_kind,
                trees = trees_for_this_reply,
                "DIAG: the block drafter's guesses go as a tree only for a reply read as prose (#437)"
            );
        }
        let most_tree_rows = super::most_tree_rows(&self.shared_state, &self.request.model_id);
        let mut trees = block
            .as_ref()
            .filter(|b| b.block.is_some() && trees_for_this_reply)
            .and_then(|_| self.shared_state.gguf_meta_for(&self.request.model_id))
            .and_then(|m| {
                crate::inference::model_arch::ModelArch::from_gguf_arch(&m.architecture)
                    .block_tree_features()
            })
            .filter(|&needs| {
                super::tree_check_possible(&self.shared_state, &self.assignment.segments, needs)
            })
            .map(|_| super::dsd_tree::TreeRounds::new(most_tree_rows));
        // The far end's guesses go as a tree wherever the layers read one.
        if far
            .as_ref()
            .is_some_and(super::far_source::FarSource::in_trees)
        {
            trees.get_or_insert_with(|| super::dsd_tree::TreeRounds::new(most_tree_rows));
        }
        let trees_planned = trees.is_some();
        // Copied runs weighed against the guessers beside the first segment,
        // and judged by the reply on the rounds they are set aside
        // (`block_draft::CopiedRuns`).
        let mut copied = super::block_draft::CopiedRuns::new();
        // This reply's one-token rounds, timed in every split: what a check
        // of copies is weighed against where no guesser sits beside the first
        // segment (`block_draft::copies_alone`, #646).
        let mut plain_step_ms = crate::inference::dsd_controller::RecentMedian::default();
        // Whose guesses a round checks first, where both ends make them (#786).
        let mut whose = (super::whose_round::WhoseRound::weighed()
            && block.is_some()
            && far.is_some())
        .then(|| super::whose_round::WhoseRound::over(run.clone(), std::time::Instant::now()));
        let mut near_dropped_at = None;

        while finish_reason.is_empty() && (generated.len() as u32) < max_tokens {
            if self.request.is_cancelled() {
                finish_reason = "stop".into();
                break;
            }
            let round_started = std::time::Instant::now();
            // A stand-in's rounds say nothing of the machines the reply was planned over, and it may have taken over in the prompt pass.
            if let Some(w) = whose.as_mut().filter(|_| super::plan_key(self) != run.0) {
                w.of_no_one_run();
            }
            // The far end shown to guess better: the guessers here stop, and the rows they read stop crossing.
            if let Some(w) = whose
                .as_ref()
                .filter(|w| block.is_some() && w.near_is_out())
            {
                near_dropped_at = Some((generated.len(), w.said()));
                block = None;
                self.block_rows = None;
            }
            if block.is_none() || self.far_guesses.is_none() {
                whose = None;
            }
            // The guessers here have no turn before the prompt's rows are here, and a round that shares the line with those rows is timed for
            // nobody (#814): it took 600 ms where the next took 300, and as the price of a plain step and the far end's pace that chose the
            // wrong guesser for the rest of the reply.
            let rows_coming = self
                .block_rows
                .as_ref()
                .is_some_and(super::block_draft::BlockRowsAsk::the_prompts_rows_are_coming);
            let near_first = !rows_coming
                && whose
                    .as_mut()
                    .is_some_and(|w| w.begins() == super::whose_round::Side::Near);
            let remaining = max_tokens - generated.len() as u32;
            // Priced by whichever line weighs the copies below: the guessers'
            // beside the first segment, else this loop's own.
            let copies_priced = plain_step_ms.median().is_some()
                && match block.as_ref() {
                    Some(b) => b.check_fit().is_some(),
                    None => check_cost.fit().is_some(),
                };
            let this_gamma = super::block_draft::most_copies(cfg, copies_priced)
                .min(remaining)
                .max(1);
            // Kept tokens a tree check left out of place: this round's check
            // reads them again, whatever it guesses (#437).
            let rereading = trees.as_ref().is_some_and(|t| !t.reread.is_empty());

            copied.judge(&generated);
            // What the last answer brought from the far end, for this round. A
            // last segment that shows it makes none is asked no more.
            if let (Some(f), Some(ask)) = (far.as_mut(), self.far_guesses.as_mut()) {
                let next_is_near = !rows_coming && whose.as_ref().is_some_and(|w| w.stays_near());
                let price = check_cost.fit_for_rows();
                if !f.take_in(ask, current_pos, vocab, near_first, next_is_near, price) {
                    self.far_guesses = None;
                }
            }
            let far_grown = far.as_mut().and_then(|f| f.guesses()).and_then(|grown| {
                if check_cost.row_was_priced() {
                    Some(grown)
                } else {
                    grown.likeliest_of(super::far_source::UNPRICED_MOST)
                }
            });
            // In a round the guessers here are asked first, the far end's wait for one they have nothing for.
            let (far_grown, far_waiting) = if near_first {
                (None, far_grown)
            } else {
                (far_grown, None)
            };
            let far_has_it = whose.is_some() && far_grown.is_some();
            // Where the layers read a tree, copies go in ONE check with the far
            // end's guesses: a branch rated by how often such copies held, each
            // row then kept or cut by what it costs (`TreeRounds::check`).
            let joins = far_grown.is_some() && trees.is_some();
            // ── The requester's guesses, then the n-gram cascade ──
            let take = guess_gamma.min(remaining);
            let mut guessed = guess_slot
                .as_deref()
                .map(|slot| requester_drafts(slot, &generated, take as usize, vocab))
                .unwrap_or_default();
            let exposure = earlier.as_ref().map(|_| self.exposure_of_a_check());
            if let Some(exposure) = &exposure {
                peers_changed |= exposure.seen != seen_at_start;
            }
            let (looked_up, looked_up_from) = if guessed.is_empty() && cfg.ngram_lookup_enabled {
                super::speculative::ngram_lookup_drafts(
                    cfg,
                    &prompt_tokens,
                    &generated,
                    this_gamma,
                    earlier.as_ref().zip(exposure.as_ref().map(|e| &e.shown)),
                )
            } else {
                (
                    Vec::new(),
                    crate::inference::ngram_lookup::NgramHitSource::None,
                )
            };
            // Nothing to check but one position: wait for the requester's next
            // window where it is due soon enough to pay (#318 (a)).
            if guessed.is_empty() && looked_up.is_empty() && !guess_wait_switched_off() {
                if let Some(slot) = guess_slot.as_deref().filter(|_| !waits.given_up()) {
                    let due_ms = slot
                        .window_due_in(generated.len(), std::time::Instant::now())
                        .map(|due| due.as_secs_f64() * 1000.0);
                    let (one_token, guessed_check, alpha) = (
                        check_cost.predict(1),
                        check_cost.predict(take + 1),
                        guess_acceptance.alpha(),
                    );
                    waits.note(due_ms, wait_bound_ms(one_token, guessed_check, alpha, take));
                    let wait_ms = due_ms.and_then(|due| {
                        worth_waiting_ms(due, one_token, guessed_check, alpha, take)
                    });
                    if let Some(wait_ms) = wait_ms {
                        guessed = guesses_after_waiting(
                            slot,
                            &generated,
                            take as usize,
                            vocab,
                            wait_ms,
                            &mut waits,
                        )
                        .await;
                    }
                }
            }
            // A copied run goes first only while it writes faster than the
            // guessers beside the first segment (`SplitBlockDrafter::weigh_copies`)
            // or, with none, than a one-token round (`block_draft::copies_alone`,
            // #646) — and only as many of it as pay; one set aside is judged
            // by the reply.
            let looked_up = if guessed.is_empty()
                && !looked_up.is_empty()
                && !joins
                && super::block_draft::copies_weighed()
            {
                let (alpha, run) = (copied.alpha(looked_up_from), looked_up.len() as u32);
                let copies = match block.as_ref() {
                    Some(b) => b.weigh_copies(alpha, run),
                    None => super::block_draft::copies_alone(
                        alpha,
                        run,
                        plain_step_ms.median(),
                        &check_cost,
                    ),
                };
                match copies {
                    super::block_draft::Copies::Check(count) => {
                        let mut run = looked_up;
                        run.truncate(count as usize);
                        run
                    }
                    super::block_draft::Copies::SetAside => {
                        copied.set_aside(generated.len(), &looked_up, looked_up_from);
                        Vec::new()
                    }
                }
            } else {
                looked_up
            };
            let from_earlier = !looked_up.is_empty()
                && looked_up_from == crate::inference::ngram_lookup::NgramHitSource::EarlierReply;
            let from_requester = !guessed.is_empty();
            let drafts = if from_requester { guessed } else { looked_up };
            // A stand-in that cannot take a check of this model back into it
            // (an older node, on a model with recurrent state) reads it one
            // token at a time.
            let drafts = if drafts.is_empty() || super::checks_can_be_taken_back(self) {
                drafts
            } else {
                Vec::new()
            };
            let from_copies = !from_requester && !drafts.is_empty();
            // The guessers beside the first segment — the block drafter and
            // the model's guess head — take in the rows the last round's
            // segments sent every round, and one guesses where nothing else
            // will be checked and its guesses pay (`SplitBlockDrafter::gamma`;
            // zero is an answer). A failure stops the guesser it came from for
            // the reply; their caches are their own, so the target's caches
            // stay where they are.
            let mut from_block = false;
            let mut from_head = false;
            // The block's guesses as a tree (#437), and how long a chain was
            // asked for: a tree is judged along the line of it that was sent
            // (`TreeCheck::as_a_chain`), no further than that.
            let mut block_tree: Option<crate::inference::draft_tree::GrownTree> = None;
            let mut trunk = 0u32;
            let drafts = match block.as_mut().filter(|_| !rows_coming) {
                Some(b) => {
                    b.the_far_end_has_it(far_has_it);
                    let ask = if drafts.is_empty()
                        && !far_has_it
                        && super::checks_can_be_taken_back(self)
                    {
                        b.gamma(remaining)
                    } else {
                        (super::block_draft::By::Block, 0)
                    };
                    // As many guesses as one check carries beside the rows it
                    // reads again and its own last token. `trees` may stand for
                    // the far end's guesses alone: a reply read as code keeps
                    // the block's chain (#437).
                    let tree_nodes =
                        trees
                            .as_ref()
                            .filter(|_| trees_for_this_reply)
                            .map_or(0, |t| {
                                super::block_draft::BLOCK_TREE_MOST_ROWS
                                    .saturating_sub(t.reread.len() + 1)
                                    as u32
                            });
                    match b
                        .round(
                            self,
                            current_pos,
                            last_token,
                            ask,
                            remaining,
                            tree_nodes,
                            &prompt_tokens,
                            &generated,
                            noise.as_ref(),
                        )
                        .await
                    {
                        Ok(guesses) if drafts.is_empty() => {
                            from_block = !guesses.tokens.is_empty()
                                && ask.0 == super::block_draft::By::Block;
                            from_head =
                                !guesses.tokens.is_empty() && ask.0 == super::block_draft::By::Head;
                            if from_block {
                                trunk = ask.1;
                                block_tree = guesses.tree;
                            }
                            guesses.tokens
                        }
                        Ok(_) => drafts,
                        Err(e) => {
                            tracing::warn!(
                                %request_id,
                                error = %e,
                                guesser = if ask.1 > 0 { ask.0.name() } else { "every guesser" },
                                "a guesser beside the first segment stopped for this reply"
                            );
                            drafts
                        }
                    }
                }
                None => drafts,
            };
            if block.as_ref().is_some_and(|b| b.is_empty()) {
                block = None;
                self.block_rows = None;
            }
            // Nothing else to check: guess through the far run's stand-in. A
            // guess that failed stops them for the reply, and the next check
            // cuts this node's caches back to where the reply is.
            let mut from_far_run = false;
            let drafts = match far_run.as_mut() {
                Some(g) if drafts.is_empty() && g.gamma > 0 && !rereading => {
                    let take = g.gamma.min(remaining);
                    match g
                        .guess(self, current_pos, last_token, take, noise.as_ref())
                        .await
                    {
                        Ok(guesses) => {
                            from_far_run = !guesses.is_empty();
                            guesses
                        }
                        Err(e) => {
                            tracing::warn!(%request_id, error = %e, "far-run guesses stopped for this reply");
                            pending_truncate.get_or_insert(current_pos as u32);
                            far_run = None;
                            Vec::new()
                        }
                    }
                }
                _ => drafts,
            };

            // The far end's guesses, where nothing else is checked, or with the
            // copies in one tree. A tree is cut to the rows worth it by the
            // check below, a chain here.
            let mut far_chain = None;
            let mut from_far = false;
            let copied_branch = (joins && from_copies).then(|| drafts.clone());
            // A guesser here is priced against a one-token round, and takes none until this reply timed one: that round is left plain.
            let times_a_step =
                near_first && !rereading && block.as_ref().is_some_and(|b| b.waits_for_a_step());
            let far_grown = far_grown.or(far_waiting.filter(|_| !times_a_step));
            let in_a_tree = trees.is_some();
            let drafts = match far_grown {
                Some(grown) if in_a_tree && (drafts.is_empty() || copied_branch.is_some()) => {
                    from_far = true;
                    let grown = match (&copied_branch, trees.as_ref()) {
                        (Some(run), Some(t)) => t.beside_a_copied_run(
                            run,
                            copied.alpha(looked_up_from),
                            grown,
                            super::far_source::MOST_JOINED,
                        ),
                        _ => grown,
                    };
                    let tokens = grown.tokens.clone();
                    block_tree = Some(grown);
                    tokens
                }
                Some(grown) if drafts.is_empty() => {
                    let f = far.as_ref().expect("its guesses were just taken");
                    let check = f.chain_worth_sending(
                        last_token,
                        &grown.trunk(),
                        check_cost.fit_for_rows(),
                        remaining as usize,
                    )?;
                    let sent = check.guesses.clone();
                    from_far = !sent.is_empty();
                    far_chain = Some(check);
                    sent
                }
                _ => drafts,
            };

            if drafts.is_empty() && !rereading {
                // ── Fallback: single-token verify (γ=0 batch = 1 position) ──
                fallback_rounds += 1;
                // R137: bump lifetime miss counter for /api/admin/stats →
                // swarm_spec.ngram visibility.
                self.shared_state
                    .metrics
                    .ngram_misses
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let verify_tokens = vec![last_token];
                let truncate_for_this_round = pending_truncate.take();
                let checked_at = std::time::Instant::now();
                // Sample, not argmax: this is an ordinary decode step that
                // happens to have gone through the verify wire, and it must
                // honour the same sampling parameters every other step does.
                // Walked at the tail where it can be, so a miss round costs a
                // token id on the wire, not a vocabulary.
                let reply = super::forward_verify_through_segments(
                    &self.shared_state,
                    &self.network_tx,
                    request_id,
                    current_pos as u32,
                    &self.assignment.segments,
                    &verify_tokens,
                    truncate_for_this_round,
                    Some(super::TailWalk {
                        drafts: &[],
                        sampling: &self.request.sampling_params,
                        generated: &generated,
                        coupling: noise.map(|n| n.seed()),
                        parents: &[],
                    }),
                    super::worker_requester(&self.request),
                    self.verify_may_chain(),
                    &mut self.chaining_disabled,
                    self.block_rows.as_ref(),
                    self.far_guesses.as_ref(),
                )
                .await?;
                // An unusable reply fails the request, exactly as the hit arm
                // below does and as a check that never came back does (the `?`
                // above) — the same failure must not stream an error on a miss
                // round and a clean finish on a hit round. `keeping_the_partial`
                // hands back what was produced as the failure it is; ending
                // with what it had here reported a truncated reply as a
                // finished one (gotcha #746, review of 2026-09-28).
                let (_, bonus, _) = match reply.accept(
                    &[],
                    &self.request.sampling_params,
                    &generated,
                    noise.as_ref().map(|n| (n, current_pos as u64 + 1)),
                ) {
                    Ok(decided) => decided,
                    Err(e) => {
                        tracing::warn!(%request_id, error = %e, "ngram-only: unusable verify reply");
                        return Err(e);
                    }
                };
                if !rows_coming {
                    let step_ms = checked_at.elapsed().as_secs_f64() * 1000.0;
                    if let Some(b) = block.as_mut() {
                        b.record_step(step_ms);
                    }
                    // Every split's checks are timed: copies are priced by them
                    // with no guesser too (#646).
                    plain_step_ms.record(step_ms);
                    check_cost.record(1, step_ms);
                }
                guess_gamma = choose_guess_gamma(&guess_acceptance, &check_cost, guess_gamma, cfg);
                if let Some(g) = far_run.as_mut() {
                    g.choose_gamma(&check_cost, cfg);
                }
                last_token = bonus;
                if let Some(slot) = &guess_slot {
                    slot.record(generated.len(), &[bonus]);
                }
                // Through the shared helper rather than a direct send, so this
                // arm inherits the end-of-turn filter like every other emission
                // point. A hand-rolled send here is exactly how a control token
                // reaches a client (gotcha #414). It adds the token to
                // `generated` and ends the reply at a stop it completes (#544).
                super::emit_streaming_batch(
                    &self.partial_reply,
                    &token_tx,
                    &decoder,
                    &mut vec![bonus],
                    &eos_tokens,
                    &stops,
                    &mut generated,
                    &mut finish_reason,
                )
                .await;
                if let Some(b) = block.as_mut() {
                    b.reply_committed(current_pos + 1, &[bonus], generated.len());
                }
                self.block_drafter_set_aside(&mut block, generated.len());
                current_pos += 1;
                if eos_tokens.contains(&bonus) {
                    finish_reason = "stop".into();
                    break;
                }
                continue;
            }

            // ── HIT path: the requester's guesses or the n-gram's ──
            if copied_branch.is_some() {
                far_joined += 1;
            }
            if from_requester {
                guess_rounds += 1;
                guesses_checked += drafts.len() as u32;
            } else if from_block {
                block_rounds += 1;
                block_guessed += drafts.len() as u32;
            } else if from_head {
                head_rounds += 1;
                head_guessed += drafts.len() as u32;
            } else if from_far {
                if let Some(f) = far.as_mut() {
                    f.rounds += 1;
                }
            } else if from_far_run {
                if let Some(g) = far_run.as_mut() {
                    g.rounds += 1;
                    g.guessed += drafts.len() as u32;
                }
            } else if drafts.is_empty() {
                // Only kept tokens read again (#437): one token, as a miss.
                fallback_rounds += 1;
            } else {
                ngram_rounds += 1;
                // R137: bump lifetime hit counter (counts hit-rounds, not
                // accepted tokens — accept count is in the spec_logits result).
                self.shared_state
                    .metrics
                    .ngram_hits
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            // A TREE check where the block grew one or kept tokens wait to be
            // read again (#437): those rows, the last token, then the guesses
            // worth their row (`TreeRounds::check`, priced by this reply's
            // checks). Otherwise a chain: the last token, then every guess.
            // Another guesser's chain is held to the rows the tree's check may
            // carry beside the tokens read again, and rated by nobody.
            let tree_check = match trees.as_mut() {
                Some(t) if block_tree.is_some() || rereading => {
                    let fit = check_cost.fit_for_rows();
                    t.taught = if from_far {
                        super::far_source::taught_by_a_guess()
                    } else {
                        0.0
                    };
                    Some(match block_tree.take() {
                        Some(grown) => t.check(last_token, &grown, fit, remaining as usize)?,
                        None => {
                            let room = super::block_draft::BLOCK_TREE_MOST_ROWS
                                .saturating_sub(t.reread.len() + 1);
                            let chain = crate::inference::draft_tree::GrownTree::chain(
                                &drafts[..drafts.len().min(room)],
                            );
                            t.check(last_token, &chain, fit, remaining as usize)?
                                .not_rated()
                        }
                    })
                }
                _ => None,
            };
            let reread_len = trees.as_ref().map_or(0, |t| t.reread.len());
            let (verify_tokens, index_pos, sent, parents): (Vec<u32>, usize, &[u32], &[u16]) =
                match &tree_check {
                    Some(c) => (
                        c.verify_tokens.clone(),
                        current_pos - reread_len,
                        &c.guesses,
                        &c.parents,
                    ),
                    None => (
                        std::iter::once(last_token)
                            .chain(drafts.iter().copied())
                            .collect(),
                        current_pos,
                        &drafts,
                        &[],
                    ),
                };

            let truncate_for_this_round = pending_truncate.take();
            let checked_at = std::time::Instant::now();
            let reply = super::forward_verify_through_segments(
                &self.shared_state,
                &self.network_tx,
                request_id,
                index_pos as u32,
                &self.assignment.segments,
                &verify_tokens,
                truncate_for_this_round,
                Some(super::TailWalk {
                    drafts: sent,
                    sampling: &self.request.sampling_params,
                    generated: &generated,
                    coupling: noise.map(|n| n.seed()),
                    parents,
                }),
                super::worker_requester(&self.request),
                self.verify_may_chain(),
                &mut self.chaining_disabled,
                self.block_rows.as_ref(),
                self.far_guesses.as_ref(),
            )
            .await;
            let check_ms = checked_at.elapsed().as_secs_f64() * 1000.0;
            let reply = match reply {
                // A segment whose layers cannot read a tree refuses before it
                // runs anything (`model_worker::draft_tree_to_apply`). With
                // nothing waiting to be read again, the reply goes on in
                // chains, every segment cut back to where it was — those
                // before the refusal read the tree.
                Err(SwarmError::Validation(why)) if tree_check.is_some() && reread_len == 0 => {
                    tracing::warn!(
                        %request_id,
                        reason = %why,
                        "ngram-only: a segment cannot check a tree of guesses — checking chains for the rest of the reply"
                    );
                    trees = None;
                    pending_truncate = Some(current_pos as u32);
                    // The block's round is drafted again in a chain: not
                    // counted twice.
                    block_rounds = block_rounds.saturating_sub(1);
                    block_guessed = block_guessed.saturating_sub(drafts.len() as u32);
                    continue;
                }
                other => other?,
            };
            // A tree's verdict is read against the tree it went out in; it
            // says which of the forward's rows the reply now holds and how
            // many sit in place.
            let (accepted, bonus, settled) = match (&tree_check, trees.as_mut()) {
                (Some(c), Some(t)) => {
                    let super::VerifyReply::Walked(walked) = reply else {
                        return Err(SwarmError::Inference(
                            "tree check: the last segment answered logits, not a walk".into(),
                        ));
                    };
                    let o = t.settle(c, &walked).inspect_err(|e| {
                        tracing::warn!(%request_id, error = %e, "ngram-only: unusable tree check reply");
                    })?;
                    tracing::debug!(
                        %request_id,
                        rows = c.verify_tokens.len(),
                        sent = c.guesses.len(),
                        kept = o.kept.len(),
                        copied = copied_branch.as_ref().map_or(0, Vec::len),
                        from_far,
                        check_ms = check_ms.round(),
                        price = ?check_cost.fit_for_rows(),
                        calibration = t.calibration(),
                        "DIAG: a tree of guesses checked"
                    );
                    (o.kept, o.next, Some((o.rows_kept, o.rows_in_place)))
                }
                _ => match reply.accept(
                    &drafts,
                    &self.request.sampling_params,
                    &generated,
                    noise.as_ref().map(|n| (n, current_pos as u64 + 1)),
                ) {
                    Ok((accepted, bonus, _all)) => (accepted, bonus, None),
                    Err(e) => {
                        tracing::warn!(%request_id, error = %e, "ngram-only: unusable verify reply");
                        return Err(e);
                    }
                },
            };
            let mut emitted = super::round_tokens_for_reply(
                &accepted,
                bonus,
                &eos_tokens,
                (max_tokens as usize).saturating_sub(generated.len()),
            );
            // Judged by the guesses SENT: a tree check sends those worth a row.
            let sent = sent.len() as u32;
            if from_requester {
                guesses_kept += accepted.len() as u32;
                guess_acceptance.record(accepted.len() as u32, sent);
            } else if from_block || from_head {
                use super::block_draft::By;
                let by = if from_head {
                    head_kept += accepted.len() as u32;
                    if sent > 0 && accepted.len() as u32 >= sent {
                        head_all_kept += 1;
                    }
                    By::Head
                } else {
                    block_kept += accepted.len() as u32;
                    By::Block
                };
                // A tree is judged as a chain is — how far along a trunk of
                // that length the reply went — so the block's
                // choice of chain length reads what a chain would have read
                // there, and the tree's own gain shows in what it wrote.
                let (kept_of, guessed_of) = match &tree_check {
                    Some(c) if settled.is_some() && by == By::Block => {
                        c.as_a_chain(&accepted, trunk)
                    }
                    _ => (accepted.len() as u32, sent),
                };
                if let Some(b) = block.as_mut() {
                    b.record_round(by, kept_of, guessed_of, emitted.len(), check_ms);
                }
            } else if from_far {
                if let Some(f) = far.as_mut() {
                    f.settle(accepted.len() as u32, sent, check_cost.fit_for_rows());
                    if let Some(check) = &far_chain {
                        f.settle_chain(check, &accepted, bonus)?;
                    }
                }
            } else if from_far_run {
                if let Some(g) = far_run.as_mut() {
                    g.kept += accepted.len() as u32;
                    g.acceptance.record(accepted.len() as u32, sent);
                }
            } else if from_earlier {
                earlier_rounds += 1;
                earlier_checked += sent;
                earlier_kept += accepted.len() as u32;
            }
            match &copied_branch {
                // Beside the far end's guesses the copies are judged by how far
                // the reply followed THEM.
                Some(run) => {
                    let followed = accepted.iter().zip(run).take_while(|(a, b)| a == b).count();
                    copied.record(looked_up_from, followed as u32, run.len() as u32);
                }
                None if from_copies => {
                    copied.record(looked_up_from, accepted.len() as u32, sent);
                }
                None => {}
            }
            if !rows_coming {
                if let Some(b) = block.as_mut() {
                    b.record_check(verify_tokens.len() as u32, check_ms);
                }
                check_cost.record(verify_tokens.len() as u32, check_ms);
            }
            if let Some(w) = whose.as_mut().filter(|_| !rows_coming) {
                use super::whose_round::Side;
                let took = match (from_block || from_head, from_far) {
                    (true, _) => Some(Side::Near),
                    (_, true) => Some(Side::Far),
                    _ => None,
                };
                if let Some(side) = took {
                    let ms = round_started.elapsed().as_secs_f64() * 1000.0;
                    w.wrote(side, emitted.len(), ms);
                }
            }
            guess_gamma = choose_guess_gamma(&guess_acceptance, &check_cost, guess_gamma, cfg);
            if let Some(g) = far_run.as_mut() {
                g.choose_gamma(&check_cost, cfg);
            }
            if let Some(slot) = &guess_slot {
                slot.record(generated.len(), &emitted);
            }

            // Emit (stream + accumulate). The EOS token stays in `emitted` so
            // the check below still sees it and stops; `emit_streaming_batch`
            // is what keeps it off the wire, for every path at once. It adds
            // the round to `generated`, cut after a stop it completes (#544).
            super::emit_streaming_batch(
                &self.partial_reply,
                &token_tx,
                &decoder,
                &mut emitted,
                &eos_tokens,
                &stops,
                &mut generated,
                &mut finish_reason,
            )
            .await;
            // `round_tokens_for_reply` cut the round after its first EOS.
            if emitted.last().is_some_and(|t| eos_tokens.contains(t)) {
                finish_reason = "stop".into();
            }
            if let Some(b) = block.as_mut() {
                b.reply_committed(current_pos + 1, &emitted, generated.len());
            }
            self.block_drafter_set_aside(&mut block, generated.len());
            if let Some((rows_kept, rows_in_place)) = settled {
                // The block drafter reads the kept path's rows as the reply's
                // positions; the segments before the walk answered every row.
                if let Some(ask) = self.block_rows.as_ref() {
                    ask.keep_the_path(index_pos as u32, verify_tokens.len(), &rows_kept);
                }
                // Every segment's cache holds the rows before the guesses and
                // the kept path's that sit in place after them; the rest is
                // cut by the next check, which reads the tokens past them
                // again (`TreeRounds::reread`).
                let kv_after = index_pos + verify_tokens.len();
                let in_cache = index_pos + rows_in_place;
                pending_truncate = (in_cache < kv_after).then_some(in_cache as u32);
                current_pos += emitted.len();
                last_token = *emitted.last().unwrap_or(&last_token);
                super::note_budget_spent(&mut finish_reason, generated.len(), max_tokens);
                continue;
            }
            // Remote KV grew by verify_tokens.len() positions. If we
            // partially rejected (emitted.len() < verify_tokens.len()),
            // the trailing rejected positions hold incorrect content
            // (the rejected drafts ran through the forward but our
            // coordinator state diverged). Set pending_truncate to the
            // first invalid position so the NEXT verify call rewinds the
            // remote KV before applying new tokens — same pattern as DSD.
            current_pos += verify_tokens.len();
            let valid_kv_len = (current_pos - verify_tokens.len()) + emitted.len();
            if emitted.len() < verify_tokens.len() {
                pending_truncate = Some(valid_kv_len as u32);
                // After truncate fires, current_pos will reflect the
                // actual remote KV length. Adjust now so the next
                // iteration's index_pos matches.
                current_pos = valid_kv_len;
            }
            last_token = *emitted.last().unwrap_or(&last_token);
            super::note_budget_spent(&mut finish_reason, generated.len(), max_tokens);
        }

        if finish_reason.is_empty() {
            finish_reason = "length".into();
        }

        // The payoff is prompt lookup's: a reply the requester guessed for
        // says nothing about what prompt lookup earns the next one. Only a
        // plan whose tail ships logits moves it — the plans it gates (#654).
        let far_run_rounds = far_run.as_ref().map_or(0, |g| g.rounds);
        if guess_rounds == 0
            && far_run_rounds == 0
            && far.as_ref().is_none_or(|f| f.rounds == 0)
            && block_rounds == 0
            && head_rounds == 0
            && tail_ships_logits(self)
        {
            record_payoff(generated.len() as u32, ngram_rounds + fallback_rounds);
        }
        if let Some(store) = &earlier {
            peers_changed |= self.exposure_of_a_check().seen != seen_at_start;
            if !peers_changed {
                store.keep(&generated, &seen_at_start);
            }
        }

        // A stand-in's rounds say nothing of the machines the reply was planned over.
        let as_planned = super::plan_key(self) == run.0;
        if let Some(whose) = whose.as_mut().filter(|_| !as_planned) {
            whose.of_no_one_run();
        }
        if let Some(f) = far.as_ref().filter(|_| near_sits_out && as_planned) {
            super::whose_round::the_far_end_guessed_alone(
                &run,
                f.who.by,
                f.answered,
                generated.len(),
                std::time::Instant::now(),
            );
        }
        // The loop's pace, beside the small model's: a run that measures both
        // keeps the faster (`dsd_flow::the_loop_takes_this_reply`).
        if super::dsd_flow::tried_first(&self.shared_state, &self.request.model_id).is_some() {
            super::dsd_flow::note_pace(
                super::dsd_flow::run_key(self),
                super::dsd_flow::WayOfGuessing::Loop,
                generated.len().saturating_sub(1),
                decode_started.elapsed(),
                std::time::Instant::now(),
            );
        }
        tracing::info!(
            request_id = %request_id,
            generated_tokens = generated.len(),
            decode_ms = decode_started.elapsed().as_millis() as u64,
            ngram_rounds,
            fallback_rounds,
            earlier = earlier.is_some(),
            earlier_rounds,
            earlier_checked,
            earlier_kept,
            earlier_unkept = peers_changed,
            requester_guesses = guess_slot.is_some(),
            guess_rounds,
            guesses_checked,
            guesses_kept,
            guess_gamma,
            far_run_guesses = far_run.is_some(),
            far_run_rounds,
            far_run_guessed = far_run.as_ref().map_or(0, |g| g.guessed),
            far_run_kept = far_run.as_ref().map_or(0, |g| g.kept),
            far_run_empty = far_run.as_ref().map_or(0, |g| g.empty),
            far_run_gamma = far_run.as_ref().map_or(0, |g| g.gamma),
            far_run_ms_each = ?far_run.as_ref().and_then(|g| g.ms_each.median()).map(|m| (m * 10.0).round() / 10.0),
            far_guesses = far.is_some(),
            far_answered = far.as_ref().map_or(0, |f| f.answered),
            far_rounds = far.as_ref().map_or(0, |f| f.rounds),
            far_guessed = far.as_ref().map_or(0, |f| f.guessed),
            far_joined,
            far_kept = far.as_ref().map_or(0, |f| f.kept),
            // Rounds asked for one guess, the rest costing more than they saved.
            far_rested = far.as_ref().map_or(0, |f| f.asked_for.rested),
            far_ms = ?far.as_ref().and_then(|f| f.far_ms.median()).map(|m| (m * 10.0).round() / 10.0),
            // Which guesser the far end has, and what became of its block drafter (#772).
            far_by = ?far.as_ref().map(|f| f.who.by),
            far_drafter = ?far.as_ref().map(|f| f.who.drafter),
            far_calibration = ?far.as_ref().map(|f| (trees.as_ref().map_or_else(|| f.calibration(), |t| t.calibration()) * 100.0).round() / 100.0),
            // Which end wrote faster, and the words a second of each one's last rounds: here, the far end (#786). The same where the
            // guessers here were dropped, after the word it happened at.
            whose_round = ?whose.as_ref().map(|w| w.said()),
            near_dropped_at = ?near_dropped_at,
            // The guessers here took no part, the far end having written faster over these machines or being taken to (#808).
            near_sat_out = near_sits_out,
            block_drafter = block_planned,
            block_trees = trees_planned,
            block_trees_refused = trees_planned && trees.is_none(),
            block_tree_rounds = trees.as_ref().map_or(0, |t| t.rounds),
            block_tree_sent = trees.as_ref().map_or(0, |t| t.guesses_sent),
            block_tree_kept = trees.as_ref().map_or(0, |t| t.guesses_kept),
            block_tree_rows = trees.as_ref().map_or(0, |t| t.rows_carried),
            block_stopped = block_planned && !block.as_ref().is_some_and(|b| b.block.is_some()),
            block_rounds,
            block_guessed,
            block_kept,
            block_draft_ms = ?block.as_ref().and_then(|b| b.block.as_ref()?.draft_ms()).map(f64::round),
            block_step_ms = ?block.as_ref().and_then(|b| b.step_ms()).map(f64::round),
            block_check_fit = ?block.as_ref().and_then(|b| b.check_fit()).map(|(fixed, per)| (fixed.round(), per.round())),
            block_declined = block.as_ref().and_then(|b| b.block.as_ref()).map_or(0, |g| g.declined),
            block_probes = block.as_ref().and_then(|b| b.block.as_ref()).map_or(0, |g| g.probes),
            block_judged = block.as_ref().map_or(0, |b| b.shadows),
            block_judged_kept = block.as_ref().map_or(0, |b| b.shadow_kept),
            block_set_aside_at = ?block.as_ref().and_then(|b| b.set_aside_at),
            split_head = head_planned,
            copies_weighed = super::block_draft::copies_weighed(),
            plain_step_ms = ?plain_step_ms.median().map(f64::round),
            copies_set_aside = copied.rounds_set_aside,
            copies_judged = copied.judged,
            copies_judged_kept = copied.judged_kept,
            split_head_stopped = head_planned && !block.as_ref().is_some_and(|b| b.head.is_some()),
            split_head_rounds = head_rounds,
            split_head_guessed = head_guessed,
            split_head_kept = head_kept,
            split_head_all_kept = head_all_kept,
            split_head_guess_ms = ?block.as_ref().and_then(|b| b.head.as_ref()?.draft_ms()).map(|m| (m * 10.0).round() / 10.0),
            split_head_declined = block.as_ref().and_then(|b| b.head.as_ref()).map_or(0, |g| g.declined),
            split_head_probes = block.as_ref().and_then(|b| b.head.as_ref()).map_or(0, |g| g.probes),
            // Judged, answered, and the tokens eight of its words and eight fresh ones are priced at.
            split_head_kept_chain = ?block.as_ref().filter(|b| b.head.is_some()).map(|b| b.kept_chain_record()),
            guess_waits = waits.waits,
            guess_waits_paid = waits.paid,
            guess_waited_ms = waits.waited_ms.round(),
            guess_wait_asked = waits.asked,
            guess_wait_untimed = waits.untimed,
            guess_due_ms = ?waits.due_ms.median().map(f64::round),
            guess_bound_ms = ?waits.bound_ms.median().map(f64::round),
            check_fit = ?check_cost.fit().map(|(fixed, per)| (fixed.round(), per.round())),
            check_fit_floored = check_cost.fit_is_floored(),
            coupled = noise.is_some(),
            payoff_x100 = DIST_SPEC_PAYOFF_X100.load(std::sync::atomic::Ordering::Relaxed),
            ngram_hit_rate = format!(
                "{:.1}%",
                100.0 * ngram_rounds as f32 / (ngram_rounds + fallback_rounds).max(1) as f32
            ),
            "SWARM-SPEC L1 ngram-only: complete"
        );

        // Every other pipeline path sends this, and the API layer depends on
        // it: without a finish event `got_finish` stays false, so the SSE
        // encoder takes its "pipeline never streamed" fallback and emits the
        // WHOLE reply again as one delta — on top of the tokens already sent.
        // Measured on the live swarm 2026-08-30: "1\n2\n3" came back as
        // "1\n2\n3<|eot_id|>1\n2\n3".
        // Names the stop the reply ended at, if one did (#544).
        super::emit_finish(&self.partial_reply, &token_tx, &finish_reason).await;

        Ok(Some(
            self.finish_speculative(
                request_id,
                generated,
                &decoder,
                &eos_tokens,
                prompt_token_count as u32,
                finish_reason,
            )
            .await,
        ))
    }
}

#[cfg(test)]
mod payoff_tests {
    use super::{payoff_admits, payoff_justifies_the_wire, PAYOFF_WORTH_THE_WIRE_X100};

    /// A payoff under the bar keeps the loop off only a plan whose tail ships
    /// logits; a tail that walks — our own worker, a peer saying so — is never
    /// latched off by replies that copied little (#654).
    #[test]
    fn a_payoff_under_the_bar_gates_only_a_tail_that_ships_logits() {
        assert!(payoff_admits(125, None, false), "a walking tail");
        assert!(!payoff_admits(125, None, true), "a tail that ships logits");
        assert!(payoff_admits(0, None, true), "unknown still finds out");
        assert!(payoff_admits(140, None, true));
    }

    /// Unknown must try. A gate that refused on no evidence would never
    /// collect any, and the path would be dead on arrival for every workload
    /// including the one it helps.
    #[test]
    fn unknown_payoff_lets_one_request_find_out() {
        assert!(payoff_justifies_the_wire(0, None));
    }

    /// The measured failure: every round a miss, so the loop returned exactly
    /// the one token a plain decode step would have returned — while dragging
    /// back a full vocabulary to do it.
    #[test]
    fn one_token_per_round_does_not_pay_for_a_vocabulary() {
        assert!(
            !payoff_justifies_the_wire(100, None),
            "a round that yields one token is a plain decode step wearing a \
             513 KB hat"
        );
    }

    /// The workload this path exists for: copying its input back, several
    /// tokens accepted per round.
    #[test]
    fn a_copying_workload_still_speculates() {
        assert!(payoff_justifies_the_wire(880, None));
        assert!(payoff_justifies_the_wire(PAYOFF_WORTH_THE_WIRE_X100, None));
    }

    /// Just under the bar must be refused, or the constant is decorative.
    #[test]
    fn just_below_the_bar_is_refused() {
        assert!(!payoff_justifies_the_wire(
            PAYOFF_WORTH_THE_WIRE_X100 - 1,
            None
        ));
    }
}

#[cfg(test)]
mod link_price_tests {
    use super::{payoff_justifies_the_wire, required_tokens_per_round_x100};

    /// 128k vocab x 4 bytes — one miss round on llama-3.2-3b.
    const MISS_BYTES: u64 = 128_256 * 4;

    /// The whole point: the same payload is a bargain on a fast link and a
    /// waste on a slow one, at identical round-trip time. A flat threshold
    /// cannot express that.
    #[test]
    fn the_same_payload_costs_differently_on_different_links() {
        let slow = required_tokens_per_round_x100(MISS_BYTES, Some(10.0), Some(200)).unwrap();
        let fast = required_tokens_per_round_x100(MISS_BYTES, Some(100.0), Some(200)).unwrap();
        // ~410ms of shipping against a 200ms trip -> needs >3 tokens a round.
        assert!(
            (290..=320).contains(&slow),
            "10 Mbps at 200ms should need ~3.05 tokens/round, got {slow}"
        );
        // ~41ms against the same trip -> 1.2 is enough.
        assert!(
            (115..=125).contains(&fast),
            "100 Mbps at 200ms should need ~1.21 tokens/round, got {fast}"
        );
        assert!(slow > fast, "a slower link must demand more per round");
    }

    /// A longer round trip makes speculating MORE attractive, because each
    /// saved trip is worth more. This is the boomerang case.
    #[test]
    fn a_worse_round_trip_lowers_the_bar() {
        let near = required_tokens_per_round_x100(MISS_BYTES, Some(100.0), Some(60)).unwrap();
        let far = required_tokens_per_round_x100(MISS_BYTES, Some(100.0), Some(800)).unwrap();
        assert!(
            far < near,
            "a distant peer should need FEWER tokens per round to justify \
             speculating, not more: far={far} near={near}"
        );
        assert!(far >= 100, "the bar can never fall below one token a round");
    }

    /// Unknown must stay unknown. A peer that advertises no bandwidth, or that
    /// we have never timed, falls back to the flat constant rather than being
    /// assigned a number — the same rule the capacity bound follows.
    #[test]
    fn an_unpriceable_link_returns_none() {
        assert_eq!(
            required_tokens_per_round_x100(MISS_BYTES, None, Some(200)),
            None
        );
        assert_eq!(
            required_tokens_per_round_x100(MISS_BYTES, Some(100.0), None),
            None
        );
        assert_eq!(
            required_tokens_per_round_x100(MISS_BYTES, Some(0.0), Some(200)),
            None
        );
        assert_eq!(
            required_tokens_per_round_x100(MISS_BYTES, Some(f32::NAN), Some(200)),
            None
        );
    }

    /// And unknown-payoff still gets to try, whatever the link says.
    #[test]
    fn a_priced_link_still_lets_an_unmeasured_workload_find_out() {
        let required = required_tokens_per_round_x100(MISS_BYTES, Some(1.0), Some(50));
        assert!(
            required.unwrap() > 1000,
            "a 1 Mbps link should demand a lot"
        );
        assert!(
            payoff_justifies_the_wire(0, required),
            "nothing measured yet must still get one request to find out"
        );
        assert!(
            !payoff_justifies_the_wire(400, required),
            "4 tokens a round cannot pay for 513 KB on a 1 Mbps link"
        );
    }
}

#[cfg(test)]
mod requester_guess_tests {
    use super::*;
    use crate::daemon::state::requester_guesses::RequesterGuessSlots;
    use crate::types::{GuessesAsked, RequesterGuesses};

    /// A guess the model has no row for is never sent through the layers: the
    /// window is cut there, and what precedes it is still checked.
    #[test]
    fn a_guess_outside_the_vocabulary_is_never_checked() {
        let slots = std::sync::Arc::new(RequesterGuessSlots::default());
        let (wire, led) = (uuid::Uuid::new_v4(), uuid::Uuid::new_v4());
        let _open = slots.open(
            wire,
            led,
            vec![1],
            GuessesAsked {
                coupling_seed: None,
                prompt_tokens: 3,
            },
        );
        let slot = slots.for_led(&led).unwrap();
        slot.record(0, &[5]);
        assert!(slot.take_unsent().is_some());
        slots.offer_from(
            &[1],
            RequesterGuesses {
                request_id: wire,
                after: 1,
                tokens: vec![7, 8, 99_999, 9],
            },
        );
        assert_eq!(requester_drafts(&slot, &[5], 8, 1000), vec![7, 8]);
        assert_eq!(requester_drafts(&slot, &[5], 1, 1000), vec![7]);
        assert_eq!(requester_drafts(&slot, &[5, 7], 8, 1000), vec![8]);
    }

    /// The head checks as many of the requester's guesses as pay for their
    /// positions. A check that grows with every position it reads — a
    /// processor's, as the 10-20 rig measured (~0.84 s at one position,
    /// ~1.95 s at four) — with guesses kept less than half the time takes
    /// none; a check that costs the same at any length (a card's, a long
    /// link) takes all it may.
    #[test]
    fn the_head_checks_as_many_guesses_as_pay_for_their_positions() {
        use crate::inference::dsd_controller::{AcceptanceEstimate, CheckCost};
        let mut seldom = AcceptanceEstimate::new();
        for i in 0..20 {
            seldom.record(u32::from(i % 2 == 0), 4);
        }
        let mut processor = CheckCost::default();
        for i in 0..8 {
            if i % 2 == 0 {
                processor.record(1, 840.0);
            } else {
                processor.record(4, 1950.0);
            }
        }
        let mut gamma = 4;
        for _ in 0..4 {
            gamma = next_guess_gamma(&seldom, &processor, gamma, 4, false);
        }
        assert_eq!(gamma, 0, "guessing that does not pay steps aside");

        let mut often = AcceptanceEstimate::new();
        for _ in 0..20 {
            often.record(3, 4);
        }
        let mut card = CheckCost::default();
        for i in 0..8 {
            if i % 2 == 0 {
                card.record(1, 450.0);
            } else {
                card.record(5, 470.0);
            }
        }
        let mut gamma = 2;
        for _ in 0..4 {
            gamma = next_guess_gamma(&often, &card, gamma, 4, false);
        }
        assert_eq!(
            gamma, 4,
            "a check that costs the same at any length takes all it may"
        );
        assert_eq!(
            next_guess_gamma(&seldom, &processor, 0, 4, true),
            4,
            "the A/B switch keeps the old rule"
        );
    }
}

#[cfg(test)]
mod guess_wait_tests {
    use super::*;
    use crate::daemon::state::requester_guesses::RequesterGuessSlots;
    use crate::types::{GuessesAsked, RequesterGuesses};
    use rand::{Rng, SeedableRng};

    /// The TH↔AU run's figures (10-20): a one-token pass ~550 ms, a guessed
    /// one ~600, guesses kept ~60% of the time, two a check. A window due in
    /// 100 ms is worth waiting for, up to ~220 ms; one due in 300 ms is not —
    /// the plan's first rule, `W < P·(E − 1)`, would have waited for it
    /// (~530 ms allowed).
    #[test]
    fn the_head_waits_only_for_a_window_due_soon_enough_to_pay() {
        let bound = worth_waiting_ms(100.0, Some(550.0), Some(600.0), 0.6, 2)
            .expect("a window due in 100 ms pays");
        assert!((bound - 219.7).abs() < 1.0, "bound {bound}");
        assert_eq!(
            worth_waiting_ms(300.0, Some(550.0), Some(600.0), 0.6, 2),
            None
        );
        let e = crate::inference::dsd_controller::expected_tokens_per_round(0.6, 2);
        assert!(300.0 < 550.0 * (e - 1.0), "the old rule would have waited");
    }

    /// Unknown must not become a wait, and a head that chose to check no
    /// guesses has nothing to wait for.
    #[test]
    fn no_wait_on_an_unknown_cost_or_no_guesses() {
        assert_eq!(worth_waiting_ms(10.0, None, Some(600.0), 0.6, 2), None);
        assert_eq!(worth_waiting_ms(10.0, Some(550.0), None, 0.6, 2), None);
        assert_eq!(
            worth_waiting_ms(10.0, Some(550.0), Some(600.0), 0.6, 0),
            None
        );
        assert_eq!(
            worth_waiting_ms(f64::NAN, Some(550.0), Some(600.0), 0.6, 2),
            None
        );
    }

    /// The bound is under a one-token pass for every acceptance — the
    /// assumption "go now" is priced on (the window lands during that pass).
    #[test]
    fn the_wait_is_always_shorter_than_a_one_token_pass() {
        for alpha in [0.05, 0.3, 0.6, 0.9, 0.99] {
            for gamma in 1..=8 {
                for (p1, pg) in [
                    (550.0, 600.0),
                    (40.0, 41.0),
                    (800.0, 2000.0),
                    (100.0, 100.0),
                ] {
                    if let Some(bound) = worth_waiting_ms(0.0, Some(p1), Some(pg), alpha, gamma) {
                        assert!(bound < p1, "α {alpha} γ {gamma}: {bound} ≥ {p1}");
                    }
                }
            }
        }
    }

    /// Run the two policies the rule compares — wait for the window, or run a
    /// one-token pass and use the window after it if its first guess matches —
    /// and check the measured rates cross where the bound says.
    #[test]
    fn the_bound_is_where_waiting_stops_beating_a_one_token_pass() {
        let (p1, pg, alpha, gamma) = (550.0, 600.0, 0.6, 2u32);
        let bound = worth_waiting_ms(0.0, Some(p1), Some(pg), alpha, gamma).unwrap();
        // Tokens a second over many passes. A guessed pass keeps each of `gamma`
        // guesses while every one before it was kept, plus the target's own
        // token; the window it used is then spent and the next is due `w` later.
        let rate = |w: f64, wait: bool| -> f64 {
            let mut rng = rand::rngs::StdRng::seed_from_u64(7);
            let guessed = |rng: &mut rand::rngs::StdRng| {
                let mut kept = 0;
                while kept < gamma && rng.gen::<f64>() < alpha {
                    kept += 1;
                }
                f64::from(kept + 1)
            };
            let (mut tokens, mut ms) = (0.0, 0.0);
            for _ in 0..200_000 {
                if wait {
                    tokens += guessed(&mut rng);
                    ms += w + pg;
                } else {
                    tokens += 1.0;
                    ms += p1;
                    if rng.gen::<f64>() < alpha {
                        tokens += guessed(&mut rng);
                        ms += pg;
                    }
                }
            }
            tokens / ms
        };
        assert!(rate(bound * 0.8, true) > rate(bound * 0.8, false));
        assert!(rate(bound * 1.2, true) < rate(bound * 1.2, false));
    }

    fn open_slot() -> (
        std::sync::Arc<RequesterGuessSlots>,
        crate::daemon::state::requester_guesses::OpenSlot,
        uuid::Uuid,
    ) {
        let slots = std::sync::Arc::new(RequesterGuessSlots::default());
        let wire = uuid::Uuid::new_v4();
        let open = slots
            .open(
                wire,
                uuid::Uuid::new_v4(),
                vec![1],
                GuessesAsked {
                    coupling_seed: None,
                    prompt_tokens: 3,
                },
            )
            .unwrap();
        (slots, open, wire)
    }

    fn window(wire: uuid::Uuid, after: u32, tokens: &[u32]) -> RequesterGuesses {
        RequesterGuesses {
            request_id: wire,
            after,
            tokens: tokens.to_vec(),
        }
    }

    /// A window is due only from a requester that has sent one, and only
    /// while the newest does not already answer the reply as it stands.
    #[test]
    fn a_window_is_due_only_from_a_requester_that_sends_them() {
        let (slots, open, wire) = open_slot();
        let slot = open.slot();
        slot.record(0, &[5, 6]);
        let _ = slot.take_unsent();
        let now = std::time::Instant::now();
        assert_eq!(slot.window_due_in(2, now), None, "nothing heard yet");
        assert_eq!(
            slots.offer_from(&[1], window(wire, 2, &[7])),
            crate::daemon::state::requester_guesses::Offer::Taken
        );
        assert_eq!(
            slot.window_due_in(2, std::time::Instant::now()),
            None,
            "the newest window already answers this much of the reply"
        );
        slot.record(2, &[9]);
        let due = slot
            .window_due_in(3, std::time::Instant::now())
            .expect("the reply moved past the window: the next is due");
        assert!(
            due < std::time::Duration::from_secs(1),
            "timed from the first window: {due:?}"
        );
    }

    /// The wait ends when a window arrives, and at its deadline when none does.
    #[tokio::test(start_paused = true)]
    async fn the_wait_ends_on_a_window_or_its_deadline() {
        let (slots, open, wire) = open_slot();
        let slot = open.slot().clone();
        slot.record(0, &[5]);
        let _ = slot.take_unsent();
        let mut waits = GuessWaits::default();
        let got = guesses_after_waiting(&slot, &[5], 2, 1000, 200.0, &mut waits).await;
        assert!(got.is_empty());
        assert_eq!((waits.waits, waits.paid), (1, 0));
        assert!(
            waits.waited_ms >= 199.0,
            "ran to its deadline: {}",
            waits.waited_ms
        );

        let sender = tokio::spawn({
            let slots = slots.clone();
            async move {
                tokio::time::sleep(std::time::Duration::from_millis(50)).await;
                slots.offer_from(&[1], window(wire, 1, &[7, 8, 9]));
            }
        });
        let started = tokio::time::Instant::now();
        let got = guesses_after_waiting(&slot, &[5], 2, 1000, 200.0, &mut waits).await;
        sender.await.unwrap();
        assert_eq!(got, vec![7, 8]);
        assert_eq!((waits.waits, waits.paid), (2, 1));
        assert!(started.elapsed() < std::time::Duration::from_millis(100));
    }

    /// Waits that keep running out stop: the requester is not keeping up.
    #[test]
    fn a_requester_whose_windows_keep_missing_is_not_waited_for() {
        let mut waits = GuessWaits {
            waits: 2,
            ..GuessWaits::default()
        };
        assert!(!waits.given_up(), "two misses is still trying");
        waits.waits = 3;
        assert!(waits.given_up(), "three misses and nothing paid");
        waits.paid = 1;
        waits.waits = 4;
        assert!(!waits.given_up(), "one paid buys another try");
        waits.waits = 5;
        assert!(waits.given_up());
    }

    /// A reply that never waited says why: the windows came later than the
    /// bound, or none could be timed (card-tail rig, 10-21: 0 waits in 60
    /// one-token passes, with the requester as far away as the tail).
    #[test]
    fn a_reply_that_did_not_wait_says_why() {
        let mut waits = GuessWaits::default();
        waits.note(Some(300.0), Some(160.0));
        waits.note(Some(320.0), Some(170.0));
        waits.note(None, None);
        assert_eq!((waits.asked, waits.untimed, waits.waits), (3, 1, 0));
        assert_eq!(waits.due_ms.median(), Some(300.0));
        assert_eq!(waits.bound_ms.median(), Some(160.0));
        assert!(wait_bound_ms(Some(348.0), Some(440.0), 0.62, 4)
            .is_some_and(|b| (b - 157.9).abs() < 1.0));
        assert_eq!(
            worth_waiting_ms(300.0, Some(348.0), Some(440.0), 0.62, 4),
            None
        );
    }
}
