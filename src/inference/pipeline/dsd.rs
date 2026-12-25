//! Decentralized Speculative Decoding coordinator loop (Item 12 / DSD).
//!
//! See `docs/plans/archive/distributed_inference_speedup.md` § Item 12 for the
//! design and arxiv 2511.11733 / 2511.21669 for the source papers.
//!
//! # What this fixes that Item 2 doesn't
//!
//! Item 2's `try_speculative_distributed` requires the entire model to live
//! on a single remote peer (`is_first && is_last`). DSD generalizes the
//! verify pass to a multi-segment pipeline: the coordinator drafts γ tokens
//! locally, then propagates the γ-token batch through every pipeline segment
//! in one round trip. Each intermediate segment processes
//! `[1, γ, hidden]` activations through its layer range; the last segment
//! runs `forward_verify_all_positions_pre_embedded` and returns γ+1 logit
//! vectors.
//!
//! # Time-cost analysis (paper 1)
//!
//! Per-token cost without DSD: `T_std = γ · (t0 + (N-1)·t1)`
//! Per-token cost with DSD:    `T_DSD = γ · t0 + (N-1) · t1`
//!
//! The savings `(N-1)·t1·(γ-1)` grow with both pipeline depth `N` and
//! per-link RTT `t1`. Paper's regime (`3·t0 < t1 < 10·t0`) matches
//! SwarmLLM's WAN deployments (50–150 ms RTT vs 10–100 ms candle compute).
//!
//! # Eligibility (MVP)
//!
//! - `decentralized_spec_decoding && speculative_decoding` config flags both on
//! - Pipeline has 2+ segments AND no TP groups (single-segment is Item 2's job)
//! - A drafter: llama.cpp's from `draft_model_path` (the `llama` build), or a
//!   small model this node holds that shares the target's vocabulary
//!   (`inference.draft_model`, run in this engine — `pipeline::engine_drafter`)
//! - No vision or LoRA
//!
//! # Correctness
//!
//! A draft is kept only while the TARGET's own sample, drawn with the
//! caller's sampling parameters, equals it — SpecExec's walk
//! (arXiv 2406.02532), run by `sampling::sampled_accept_reject` at the last
//! segment or, for a tail that cannot walk, here on the logits it returns.
//! The drafter proposes its argmax: a draft with no distribution behind it,
//! for which accepting with probability `p(x)` and otherwise drawing from the
//! remainder IS the speculative-sampling rule. So this path is exact at any
//! temperature; it was greedy-only while it compared argmaxes.
//!
//! **That is not the same as being bit-identical to non-speculative decoding,
//! and this comment used to claim it was** (gotcha #370). A verify forward
//! computes several positions at once and reassociates, so the logits differ
//! in their last bits; where two candidates are near-tied that can flip an
//! argmax and the sampled token with it. Rare, expected, and not a bug.
//!
//! So do NOT treat divergence on a fixed prompt at `temperature = 0` as a
//! regression signal on its own — that advice was here and it points at
//! behaviour the design permits. A real regression is a distributional one
//! or a systematic drift, not one token in a long reply.

use crate::error::SwarmError;
use crate::inference::ngram_lookup::NgramHitSource;
use crate::inference::router::{InferenceOutput, StreamingTokenTx};

use super::engine_drafter::{engine_drafter_for, DrafterUse, EngineDrafter, TargetHere};
use super::speculative::{
    draft_next_gamma, draft_prefill, draft_sync_after_round, draft_sync_tokens,
    ngram_lookup_drafts, DraftState,
};
use super::PipelineExecutor;
use crate::inference::dsd_controller::{
    best_gamma_for_check, best_gamma_overall, AcceptanceEstimate, CheckCost, BEST_GAMMA_MAX,
};

/// Which model guesses for this request.
enum Drafter {
    /// llama.cpp from `inference.draft_model_path` — a build with the `llama`
    /// feature, holding the draft executor for the whole request.
    Llama {
        exec: tokio::sync::OwnedMutexGuard<crate::inference::executor::ModelExecutor>,
        state: DraftState,
    },
    /// A small model this node holds, run in this engine by its own worker
    /// (`engine_drafter`, `inference.draft_model`).
    Engine(EngineDrafter),
}

/// A split about to run without guessing, said at INFO once per (model,
/// reason) and again only after `SAY_AGAIN_AFTER` (10 min) with the count since —
/// at debug every time. A split that runs without a drafter is ~11 against
/// ~18-20 tok/s on a far link, and at info nothing said so (sweep 2026-11-13).
pub(super) fn say_running_without_guesses(
    request_id: uuid::Uuid,
    model: &crate::types::ModelId,
    why: &'static str,
) {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    use std::time::{Duration, Instant};
    const SAY_AGAIN_AFTER: Duration = Duration::from_secs(600);
    const MOST_REMEMBERED: usize = 256;
    /// (model, reason) → when it was last said, and the replies since.
    type Said = HashMap<(String, &'static str), (Instant, u32)>;
    static SAID: OnceLock<Mutex<Said>> = OnceLock::new();
    tracing::debug!(%request_id, model_id = %model, why, "a split runs without guessing");
    let Ok(mut said) = SAID.get_or_init(Default::default).lock() else {
        return;
    };
    let now = Instant::now();
    if said.len() >= MOST_REMEMBERED {
        said.retain(|_, (at, _)| now.duration_since(*at) < SAY_AGAIN_AFTER);
        // Every one said within the window: start over rather than grow — a
        // line said again early costs less than a map without a bound.
        if said.len() >= MOST_REMEMBERED {
            said.clear();
        }
    }
    let say = |not_said: u32| {
        tracing::info!(
            %request_id,
            model_id = %model,
            why,
            not_said_since = not_said,
            "DIAG: a split runs without guessing — its replies go a token a round"
        );
    };
    match said.get_mut(&(model.0.clone(), why)) {
        None => {
            say(0);
            said.insert((model.0.clone(), why), (now, 0));
        }
        Some((at, quiet)) if now.duration_since(*at) >= SAY_AGAIN_AFTER => {
            say(*quiet);
            *at = now;
            *quiet = 0;
        }
        Some((_, quiet)) => *quiet = quiet.saturating_add(1),
    }
}

/// Fast-path preconditions for the DSD coordinator loop, short of which
/// drafter will guess — that is decided in the loop, where the llama.cpp
/// executor can be asked whether it holds a model and this node's held models
/// searched for one that can draft (`engine_drafter_for`).
fn eligible(exec: &PipelineExecutor) -> bool {
    let cfg = exec.shared_state.cfg();
    cfg.inference.decentralized_spec_decoding
        // Any temperature: acceptance walks with the caller's sampler.
        && super::speculation_allowed(exec)
        // Multi-segment pipeline only — single-segment falls through to Item 2.
        && exec.assignment.segments.len() >= 2
}

/// Whether the drafter reads the prompt before the reply's shape is chosen
/// on a start with no read-ahead before the prompt pass (one starts after it).
/// `SWARMLLM_DRAFTER_READ_FIRST=0` leaves it to the first round, as before,
/// for an A/B inside one binary. Read once.
fn drafter_reads_before_the_shape_is_chosen() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_DRAFTER_READ_FIRST").as_deref() != Ok("0"))
}

/// Whether a reply writes on, a token a round, while its drafter still reads
/// the prompt (`PipelineExecutor::write_on_while_the_drafter_reads`, #704).
/// `SWARMLLM_WRITE_BESIDE_DRAFTER_READ=0` stands still until it has, for an A/B
/// inside one binary; the first token goes out at once either way. Read once.
fn writes_beside_the_drafters_read() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_WRITE_BESIDE_DRAFTER_READ").as_deref() != Ok("0"))
}

/// Whether those rounds guess from the conversation's own words (#706);
/// `SWARMLLM_COPY_BESIDE_DRAFTER_READ=0` guesses nothing until the drafter
/// joins, for an A/B inside one binary. Read once.
fn copies_beside_the_drafters_read() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_COPY_BESIDE_DRAFTER_READ").as_deref() != Ok("0"))
}

/// What a reply wrote while its drafter still read the prompt
/// (`PipelineExecutor::write_on_while_the_drafter_reads`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct BesideTheRead {
    pub(super) rounds: u32,
    /// One a round, and the copied guesses kept.
    pub(super) tokens: u32,
    /// Guesses copied from the conversation or an earlier reply, checked.
    pub(super) copies: u32,
    pub(super) copies_kept: u32,
    /// Rounds whose copies came from an earlier reply (#337).
    pub(super) earlier_rounds: u32,
}

/// Which copies the rounds beside a drafter's read check (#706): those that
/// write faster than a round of one token, by this reply's own times — the
/// n-gram loop's price (`block_draft::copies_alone`, #646). None is an answer,
/// where rows cost more than the copies keep: the run is set aside and judged
/// by the reply, so copying comes back once the reply turns to it.
struct CopiesBesideTheRead {
    copied: super::block_draft::CopiedRuns,
    step_ms: crate::inference::dsd_controller::RecentMedian,
    check: crate::inference::dsd_controller::CheckCost,
}

impl CopiesBesideTheRead {
    fn over(reach: crate::inference::dsd_controller::CheckReach) -> Self {
        Self {
            copied: super::block_draft::CopiedRuns::new(),
            step_ms: Default::default(),
            check: crate::inference::dsd_controller::CheckCost::for_a_plan(reach),
        }
    }

    /// Whether a round of one token and a check are timed, so a longer run may
    /// be looked for (`block_draft::most_copies`).
    fn priced(&self) -> bool {
        self.step_ms.median().is_some() && self.check.fit().is_some()
    }

    /// As much of `run`, copied from `source` where the reply had written
    /// `written` tokens, as pays.
    fn worth_checking(
        &mut self,
        mut run: Vec<u32>,
        source: NgramHitSource,
        written: usize,
    ) -> Vec<u32> {
        use super::block_draft::Copies;
        if run.is_empty() || !super::block_draft::copies_weighed() {
            return run;
        }
        match super::block_draft::copies_alone(
            self.copied.alpha(source),
            run.len() as u32,
            self.step_ms.median(),
            &self.check,
        ) {
            Copies::Check(count) => run.truncate(count as usize),
            Copies::SetAside => {
                self.copied.set_aside(written, &run, source);
                run.clear();
            }
        }
        run
    }

    /// A round of `sent` copies from `source` kept `kept` and took `ms`.
    fn record(&mut self, source: NgramHitSource, kept: u32, sent: u32, ms: f64) {
        self.check.record(sent + 1, ms);
        if sent == 0 {
            self.step_ms.record(ms);
        }
        self.copied.record(source, kept, sent);
    }
}

impl PipelineExecutor {
    /// Write the reply on, a round trip at a time, until its drafter has read
    /// the prompt or the reply is over. Answers what it wrote.
    ///
    /// **A drafter is there to make a reply faster, so the reply never waits
    /// for one** (#704). It reads the prompt beside the target's own pass, and
    /// a drafter on the processor reads slower than cards on two computers do:
    /// Qwen3-1.7B took 12 s over 1,970 tokens (~163 a second) where the 14B it
    /// guesses for took 2.6-2.9 s across Thailand and Australia. The reply's
    /// first word, known by then, waited for it: 11.4 s instead of ~2.9
    /// (2026-12-23, `~/swarmllm-gate/n1223eve/long_*.out`).
    ///
    /// **What it can guess without a drafter, it does** (#706): a reply that
    /// repeats its prompt — code, names, a quoted passage — is copied from
    /// there, or from an `earlier` reply of the owner's, several tokens for
    /// the same round trip and only while they pay ([`CopiesBesideTheRead`]).
    /// Never for a recurrent target, which takes a refused guess back only in
    /// a tree that flows.
    ///
    /// The caches hold every guess sent, so the round after a refused one cuts
    /// them back (gotcha #134), and a cut still owed when the drafter is ready
    /// is carried by one more round without guesses: the stream, the flow or
    /// the rounds go on from clean caches at the token this ends at, and the
    /// drafter reads what was written meanwhile with its next call. The times
    /// price these rounds alone, never the ones after: the drafter is at work
    /// on this computer beside them.
    ///
    /// Prior art: none found that lets a drafter join late. llama.cpp's server
    /// has its draft context read each batch before the target samples
    /// (`server-context.cpp`, `decode`); vllm-metal #482, SGLang PR 46784 and
    /// exo PR 2576 pay the read in line and make it smaller.
    pub(super) async fn write_on_while_the_drafter_reads(
        &mut self,
        read: &super::engine_drafter::ReadAhead,
        prompt: &[u32],
        earlier: Option<&crate::inference::owner_replies::EarlierReplies>,
        io: &super::dsd_stream::StreamIo<'_>,
        generated: &mut Vec<u32>,
        finish_reason: &mut String,
    ) -> Result<BesideTheRead, SwarmError> {
        let may_guess = copies_beside_the_drafters_read()
            && !super::dsd_flow::flows_with_the_walk(&self.shared_state, &self.request.model_id);
        let mut worth = CopiesBesideTheRead::over(super::check_reach(
            &self.shared_state,
            &self.assignment.segments,
        ));
        let mut cut_to: Option<u32> = None;
        while finish_reason.is_empty() {
            // Before the read is asked: a reply at its length is over whether
            // or not the drafter is ready, and starts no flow with no room.
            if generated.len() as u32 >= io.max_tokens {
                *finish_reason = "length".to_string();
                break;
            }
            let ready = read.is_finished();
            if ready && cut_to.is_none() {
                break;
            }
            if self.request.is_cancelled() {
                *finish_reason = "stop".to_string();
                break;
            }
            let room = (io.max_tokens as usize).saturating_sub(generated.len());
            worth.copied.judge(generated);
            let (copies, source) = if may_guess && !ready {
                let exposure = earlier.map(|_| self.exposure_of_a_check());
                let cfg = self.shared_state.cfg();
                let most = super::block_draft::most_copies(&cfg.inference, worth.priced())
                    .min(room as u32);
                let (run, source) = ngram_lookup_drafts(
                    &cfg.inference,
                    prompt,
                    generated,
                    most,
                    earlier.zip(exposure.as_ref().map(|e| &e.shown)),
                );
                (worth.worth_checking(run, source, generated.len()), source)
            } else {
                (Vec::new(), NgramHitSource::None)
            };
            let last = *generated
                .last()
                .expect("a reply holds its first token before any round");
            // Where `last` is written: every cache holds the prompt and the
            // reply up to it.
            let at = prompt.len() + generated.len() - 1;
            let mut checked = Vec::with_capacity(copies.len() + 1);
            checked.push(last);
            checked.extend_from_slice(&copies);
            let asked_at = std::time::Instant::now();
            let reply = super::forward_verify_through_segments(
                &self.shared_state,
                &self.network_tx,
                self.request.id,
                at as u32,
                &self.assignment.segments,
                &checked,
                cut_to,
                Some(super::TailWalk {
                    drafts: &copies,
                    sampling: &self.request.sampling_params,
                    generated,
                    coupling: io.noise.map(|n| n.seed()),
                    parents: &[],
                }),
                super::worker_requester(&self.request),
                self.verify_may_chain(),
                &mut self.chaining_disabled,
                None,
                None,
            )
            .await?;
            let (kept, next, _) = reply.accept(
                &copies,
                &self.request.sampling_params,
                generated,
                io.noise.as_ref().map(|n| (n, at as u64 + 1)),
            )?;
            let took_ms = asked_at.elapsed().as_secs_f64() * 1000.0;
            // A test's far computer answers in microseconds, where one wait for
            // a processor on a busy machine is most of a round: it says what a
            // round takes instead.
            #[cfg(test)]
            let took_ms = self.rounds_take_ms.unwrap_or(took_ms);
            worth.record(source, kept.len() as u32, copies.len() as u32, took_ms);
            cut_to = (kept.len() < copies.len()).then_some((at + 1 + kept.len()) as u32);
            let mut emitted = super::round_tokens_for_reply(&kept, next, io.eos, room);
            let ends_the_turn = emitted.last().is_some_and(|t| io.eos.contains(t));
            let before = generated.len();
            super::emit_streaming_batch(
                &self.partial_reply,
                io.token_tx,
                io.decoder,
                &mut emitted,
                io.eos,
                io.stops,
                generated,
                finish_reason,
            )
            .await;
            let beside = &mut self.beside_the_read;
            beside.rounds += 1;
            beside.tokens += (generated.len() - before) as u32;
            beside.copies += copies.len() as u32;
            beside.copies_kept += kept.len() as u32;
            beside.earlier_rounds +=
                u32::from(!copies.is_empty() && source == NgramHitSource::EarlierReply);
            if finish_reason.is_empty() && ends_the_turn {
                *finish_reason = "stop".to_string();
            }
        }
        Ok(self.beside_the_read)
    }

    /// Try the distributed multi-segment DSD path. Returns `Ok(None)` if any
    /// runtime precondition fails; caller falls back to standard
    /// `execute_distributed`.
    pub(super) async fn try_dsd_distributed(
        &mut self,
        token_tx: Option<StreamingTokenTx>,
    ) -> Result<Option<InferenceOutput>, SwarmError> {
        if !eligible(self) {
            return Ok(None);
        }

        let request_id = self.request.id;
        // A model with RECURRENT layers (Qwen 3.5's DeltaNet) takes a refused
        // guess back only to a tree's start, which its segments keep only in a
        // tree that flows (`docs/plans/recurrent_flow.md` stage 4), or into its
        // last check: its reply guesses here in a flow, else in rounds of one
        // chain, asked before any token (`dsd_flow::a_recurrent_reply_guesses`)
        // — a reply refused here falls through to the n-gram loop. A flow's
        // drafter must guess on a card, or grow the small tree a processor can
        // (`dsd_flow::flows_from_this_processor`); a round's may guess anywhere.
        let recurrent =
            super::dsd_flow::flows_with_the_walk(&self.shared_state, &self.request.model_id);
        let mut in_rounds = false;
        if recurrent {
            let Some(how) = super::dsd_flow::a_recurrent_reply_guesses(self) else {
                tracing::debug!(
                    %request_id,
                    "DSD: no small model guesses for this recurrent model's reply — the n-gram loop runs it"
                );
                return Ok(None);
            };
            in_rounds = how == super::dsd_flow::SmallModelGuesses::InRounds;
        }
        // A model whose split may end beside its own helper: that end's guesses,
        // which the n-gram loop takes, or the small model here, whichever
        // wrote faster on this run. A recurrent one was asked above.
        let by_pace = super::dsd_flow::tried_first(&self.shared_state, &self.request.model_id)
            .filter(|_| recurrent || super::ngram_only_spec::takes_the_far_ends_guesses(self));
        if let Some(first) = by_pace.filter(|_| !recurrent) {
            let key = super::dsd_flow::run_key(self);
            let now = std::time::Instant::now();
            if super::dsd_flow::the_loop_takes_this_reply(&key, first, now).is_some() {
                return Ok(None);
            }
        }
        let max_tokens = self.request.sampling_params.max_tokens;
        let initial_gamma = self.shared_state.cfg().inference.guesses_per_check().max(2);
        // γ is chosen each round from MEASURED costs (Leviathan et al. §3.4):
        // the verify's cost as a line in the positions it reads — its round
        // trip, plus what the far layers charge per position, which is ~0 on a
        // card and dominant on a processor (`CheckCost`) — and the time per
        // drafted guess, against the running acceptance. A long link makes long
        // runs pay; a free round trip, or a far node checking on its processor,
        // makes them waste. The multiplicative controller this replaced could
        // never leave γ = 4; the constant-cost one after it ran a processor
        // check at γ = 14-16 and 1.1-2.8 s a round.
        //
        // A request starts from what the last one on the same model and
        // machines learned (`dsd_controller::recall`) — including γ = 0, "plain
        // rounds", where guessing does not pay — rather than re-proving it from
        // the configured length every time.
        let learned_key = format!(
            "{}|{}",
            self.request.model_id.0,
            self.assignment
                .segments
                .iter()
                .map(|s| s.node_id.to_string())
                .collect::<Vec<_>>()
                .join(",")
        );
        let recalled = crate::inference::dsd_controller::recall(&learned_key);
        if recalled.as_ref().is_some_and(|l| {
            crate::inference::dsd_controller::steps_aside(l, std::time::Instant::now())
        }) {
            tracing::debug!(
                %request_id,
                "DSD: guessing did not pay on these machines last time — the ordinary loop runs this request"
            );
            return Ok(None);
        }
        // A check crossing to a peer costs at least the round trip there: the
        // floor of the check-cost line (`CheckCost::floor_ms`), read once here
        // — the trees' distance line below reads it again after the prompt
        // pass has fed the window. A peer not yet measured is still a peer.
        let reach = super::check_reach(&self.shared_state, &self.assignment.segments);
        let (mut acceptance, mut check, mut draft_cost, mut far_pace, mut gamma_now) =
            match recalled {
                Some(l) => (
                    l.acceptance,
                    l.check.on_a_plan(reach),
                    crate::inference::dsd_controller::RecentMedian::seeded(l.draft_ms_each),
                    l.far_pace,
                    l.gamma,
                ),
                None => (
                    AcceptanceEstimate::new(),
                    CheckCost::for_a_plan(reach),
                    crate::inference::dsd_controller::RecentMedian::default(),
                    crate::inference::dsd_controller::FarPace::default(),
                    initial_gamma,
                ),
            };
        let held_back_before = check.held_back();

        // Resolve peer IDs upfront. Local segments push None and dispatch to
        // the worker subprocess in `forward_verify_through_segments`; remote
        // segments need a resolved peer_id_bytes so we can fall through
        // cleanly if any are missing.
        // Eligibility pre-check only. The resolved list is deliberately NOT
        // kept: failover rewrites `assignment.segments[i].node_id` mid-request,
        // so a list captured here would name the failed node for every later
        // round. The send path resolves from the live segment instead.
        if self
            .resolve_peer_id_for_segments(request_id, "DSD")
            .is_none()
        {
            return Ok(None);
        }

        // Build prompt and settle WHICH drafter guesses BEFORE any pipeline
        // forward — we want to fail fast and fall back cleanly. llama.cpp's,
        // where the build can load `draft_model_path`; otherwise a model this
        // node holds (`inference.draft_model`), which also needs the prompt as
        // the TARGET tokenized it, since its guesses are checked as ids.
        let prompt = self.build_prompt().await;
        let llama_loaded = self.shared_state.cfg().inference.draft_model_path.is_some()
            && self.shared_state.draft_executor.lock().await.is_loaded();
        if llama_loaded && recurrent {
            tracing::debug!(
                %request_id,
                "DSD: llama.cpp's drafter grows no tree that flows — the n-gram loop runs this recurrent model"
            );
            return Ok(None);
        }
        let engine = if llama_loaded {
            None
        } else {
            let target = self.request.model_id.clone();
            let Some(tokenizer) = self.shared_state.standalone_tokenizer(&target) else {
                tracing::debug!(%request_id, "DSD: no tokenizer for the target — falling back");
                say_running_without_guesses(
                    request_id,
                    &target,
                    "no tokenizer for the target here",
                );
                return Ok(None);
            };
            let ids: Vec<u32> = tokenizer
                .encode(&prompt)
                .into_iter()
                .map(|t| t as u32)
                .collect();
            // Chosen for THIS reply's cache, the charge its load will take
            // (#275) — not a typical conversation's — beside the layers this
            // plan loads here, which on a cold start are not loaded yet.
            let conversation = crate::inference::model_worker::drafter_cache_positions(
                ids.len(),
                Some(self.request.sampling_params.max_tokens),
            );
            let me = self.shared_state.identity.node_id();
            let ranges: Vec<(u32, u32)> = self
                .assignment
                .segments
                .iter()
                .filter(|s| s.node_id == *me)
                .map(|s| s.layer_range)
                .collect();
            let here = TargetHere {
                ranges: &ranges,
                requester: super::worker_requester(&self.request),
            };
            // The one answer the planner's room and the download pass read
            // too; `None` only for a recurrent target with its flow off, which
            // `a_recurrent_reply_guesses` turned away above.
            let Some(using) = DrafterUse::for_target(&self.shared_state, &target) else {
                return Ok(None);
            };
            let chosen =
                engine_drafter_for(&self.shared_state, &target, conversation, &here, using);
            let grows_a_flow = chosen.as_ref().is_some_and(|spec| {
                super::dsd_flow::flows_from_this_processor(
                    &self.shared_state,
                    &self.assignment.segments,
                    self.verify_may_chain(),
                ) || super::engine_drafter::guesses_on_a_card(
                    &self.shared_state,
                    spec,
                    conversation,
                    &here,
                )
            });
            if recurrent && !in_rounds && !grows_a_flow {
                // One held here that grows no flow guesses in rounds.
                in_rounds = chosen.is_some()
                    && super::dsd_flow::a_recurrent_reply_may_guess_in_rounds(self);
            }
            if recurrent && !in_rounds && !grows_a_flow {
                // Recorded for the download pass, which fetches one that
                // could grow the flow (`DrafterUse::for_target`) or keeps the
                // one held; nothing said: the n-gram loop guesses next.
                super::engine_drafter::note_split_wanting_a_drafter(
                    &self.shared_state,
                    &target,
                    chosen.is_some(),
                );
                tracing::debug!(
                    %request_id,
                    drafter = ?chosen.as_ref().map(|s| &s.model_id),
                    "DSD: no drafter here grows this recurrent model's tree — the n-gram loop runs it"
                );
                return Ok(None);
            }
            let Some(spec) = chosen else {
                // None here: fetch one for the next split (#134).
                super::engine_drafter::note_split_wanting_a_drafter(
                    &self.shared_state,
                    &target,
                    false,
                );
                tracing::debug!(%request_id, "DSD: no drafter available — falling back");
                say_running_without_guesses(
                    request_id,
                    &target,
                    "no drafter this computer could load",
                );
                return Ok(None);
            };
            // One here: splits keep it, and a larger one may come beside it
            // (#134, #331).
            super::engine_drafter::note_split_wanting_a_drafter(&self.shared_state, &target, true);
            Some((spec, ids))
        };

        // Our engine's drafter reads the prompt while the target does, not
        // after it — see `engine_drafter::read_ahead` — but only once this
        // node's own segments of the target are loaded. The drafter is a guest
        // (`process_pool::Tenancy::Guest`): it takes graphics memory only as it
        // stands free, and on a cold start that is exactly the memory those
        // segments are about to be loaded into. Loaded first, it would push
        // them onto the processor; waiting, it takes what they leave. It then
        // reads the prompt once the target's prompt pass has loaded them,
        // before the reply asks where it runs, which it writes on beside (below).
        let target_segments_loaded = {
            let me = self.shared_state.identity.node_id();
            let pool = &self.shared_state.model_process_pool;
            self.assignment
                .segments
                .iter()
                .filter(|s| s.node_id == *me)
                .all(|s| pool.holds_segment(&self.request.model_id, s.layer_range))
        };
        // The attempt's own key for the drafter's cache — never the request's
        // id, which a router retry reuses (`engine_drafter::draft_key`).
        let draft_key = super::engine_drafter::draft_key();
        let read_ahead = engine
            .as_ref()
            .filter(|_| target_segments_loaded)
            .map(|(spec, ids)| {
                super::engine_drafter::read_ahead(
                    self.shared_state.clone(),
                    spec,
                    draft_key,
                    ids.clone(),
                    &self.request.sampling_params,
                    self.request.cancel.clone(),
                    super::worker_requester(&self.request),
                )
            });

        // Phase 1: standard prefill through the pipeline to produce the first
        // token AND prime every segment's KV with the prompt. We reuse the
        // existing forward_through_segments path. The first token bootstraps
        // the spec round loop.
        let prompt_bytes = prompt.as_bytes().to_vec();
        // Empty `generated_ids` for prefill — no tokens generated yet.
        let prefill_result = self
            .forward_through_segments(request_id, 0, 0, prompt_bytes.clone(), None, false, &[])
            .await?;
        if prefill_result.token_ids.is_empty() {
            return Err(SwarmError::Inference(
                "DSD: prefill returned no tokens".into(),
            ));
        }
        let first_token = prefill_result.token_ids[0];
        let (prompt_token_count, eos_tokens, decoder) = self.extract_model_cache(&prompt, 0).await;
        let eos_set: std::collections::HashSet<u32> = eos_tokens.into_iter().collect();

        // Phase 2: the drafter. llama.cpp re-acquires its lock for the rest of
        // the request and prefills now; our engine's may still be reading the
        // prompt, and the reply does not wait for it (below).
        let (mut drafter, prompt_tokens) = match engine {
            Some((spec, ids)) => {
                if ids.len() != prompt_token_count {
                    // The drafter's positions would then disagree with the
                    // target's — the shared noise is keyed by position.
                    tracing::warn!(
                        %request_id,
                        drafter_tokens = ids.len(),
                        target_tokens = prompt_token_count,
                        "DSD: the drafter's prompt is not the target's — falling back"
                    );
                    return Ok(None);
                }
                let e = EngineDrafter::new(
                    spec,
                    draft_key,
                    ids.clone(),
                    super::engine_drafter::release_of(self.shared_state.clone(), draft_key),
                    super::worker_requester(&self.request),
                );
                (Drafter::Engine(e), ids)
            }
            None => {
                let mut exec = self.shared_state.draft_executor.clone().lock_owned().await;
                let prefilled = tokio::task::block_in_place(|| draft_prefill(&mut exec, &prompt));
                match prefilled {
                    Ok(state) => {
                        let prompt_tokens = state.prompt_tokens.clone();
                        (Drafter::Llama { exec, state }, prompt_tokens)
                    }
                    Err(e) => {
                        tracing::warn!(%request_id, error = %e, "DSD: draft prefill failed — falling back");
                        return Ok(None);
                    }
                }
            }
        };
        let drafter_name = match &drafter {
            Drafter::Llama { .. } => "llama.cpp".to_string(),
            Drafter::Engine(e) => e.model_id().0.clone(),
        };

        // From the first token on: the reply's pace, kept for a run's choice
        // between the flow and the loop (`dsd_flow::note_pace`).
        let mut decode_started = std::time::Instant::now();
        let mut generated: Vec<u32> = vec![first_token];
        let mut current_pos = prompt_token_count;
        let mut last_token = first_token;
        // KV length expected on every remote segment BEFORE the next forward.
        // After prefill + 0 generated forwards, remote KV = prompt_token_count
        // (the sampled first_token came out of the prefill's last logit and
        // is NOT yet written to KV — that happens on the next forward when
        // it's used as input). Mirror Item 2's baseline at speculative.rs:205.
        let mut expected_kv_len: u32 = prompt_token_count as u32;
        let mut pending_truncate: Option<u32> = None;

        // Every stop that ends this reply, matched as it is written (#544).
        let stops = self.reply_stops().await.to_vec();
        let mut finish_reason = String::new();
        super::emit_first_streaming_token(
            &self.partial_reply,
            &token_tx,
            &decoder,
            first_token,
            &eos_set,
            &stops,
            &mut finish_reason,
        )
        .await;

        // Shared noise (`inference::coupled_noise`, split_speculation.md Phase 4c):
        // the drafter draws each guess with the same noise the sampling segment
        // will use, so a close drafter reproduces the target's SAMPLE, not just
        // its argmax — at temperature 1.0 a 3-bit copy of a 7B's far half agreed
        // 92.5% of the time this way against 71.3% for a fixed guess. Greedy
        // requests need none: both sides take the argmax.
        // `SWARMLLM_SPEC_COUPLING=0` drafts fixed guesses instead, for an A/B
        // inside one binary.
        let noise = (self.request.sampling_params.temperature > 0.0
            && std::env::var("SWARMLLM_SPEC_COUPLING").as_deref() != Ok("0"))
        .then(|| {
            crate::inference::coupled_noise::CoupledNoise::new(
                crate::inference::sampling::coupling_seed_for(&self.request.sampling_params),
            )
        });

        let mut acceptance_proposed: u32 = 0;
        let mut acceptance_accepted: u32 = 0;
        // Set when the drafter fails: the reply is finished with rounds that
        // guess nothing — a check of the one token already sampled, which is a
        // plain decode step through the same path — rather than ended where the
        // drafter broke. A zero-guess round is walked at the tail like any
        // other (`walk_verified_positions` with no drafts answers the sample),
        // and an older tail answers one row of logits, which `accept` reads.
        let mut drafting_off = false;
        // The drafter's FIRST call in a request is not a guess's cost: it reads
        // the prompt (when the read-ahead did not) and whatever it missed, and
        // on a cold worker loads — measured 902 ms "per guess" on the rig
        // (2026-09-29), which, remembered across requests and never re-measured
        // while γ sat at 0, would have kept guessing off even where it pays.
        let mut drafter_warm = false;

        if eos_set.contains(&first_token) {
            finish_reason = "stop".to_string();
        }

        // The reply writes on while the drafter reads the prompt (#704): the
        // first token is out, and a drafter on the processor may need seconds
        // more. On a cold start no read-ahead ran (above) and one starts now,
        // the target's segments loaded.
        //
        // Only then is the shape chosen: where the drafter runs is read from
        // its LIVE worker, so the answer is a fact, never "not on the card"
        // for a drafter about to load there. Asked before any read, each
        // start's first split ran `drafter_on_card=false` and streamed where
        // its tree would have flowed (2026-10-23 `flowmech`; 2026-11-13 the
        // real link, #3 (j1)). A/B `SWARMLLM_DRAFTER_READ_FIRST=0`.
        let seen_beside_the_read = self.exposure_of_a_check().seen;
        // The owner's earlier replies (#337), for the prompt lookup here and in
        // the rounds below.
        let earlier = self
            .shared_state
            .models
            .owner_replies
            .for_the_owner(&self.request);
        if let Drafter::Engine(e) = &mut drafter {
            let mut reading = read_ahead;
            if finish_reason.is_empty() {
                if reading.is_none() && drafter_reads_before_the_shape_is_chosen() {
                    reading = Some(e.read_ahead(
                        self.shared_state.clone(),
                        &self.request.sampling_params,
                        self.request.cancel.clone(),
                    ));
                }
                if let Some(read) = reading
                    .as_ref()
                    .filter(|_| writes_beside_the_drafters_read())
                {
                    let wrote = self
                        .write_on_while_the_drafter_reads(
                            read,
                            &prompt_tokens,
                            earlier.as_ref(),
                            &super::dsd_stream::StreamIo {
                                token_tx: &token_tx,
                                decoder: &decoder,
                                eos: &eos_set,
                                stops: &stops,
                                noise,
                                max_tokens,
                            },
                            &mut generated,
                            &mut finish_reason,
                        )
                        .await?;
                    if wrote.rounds > 0 {
                        tracing::info!(
                            %request_id,
                            drafter = %drafter_name,
                            prompt_tokens = prompt_token_count,
                            rounds = wrote.rounds,
                            tokens = wrote.tokens,
                            copies = wrote.copies,
                            copies_kept = wrote.copies_kept,
                            wrote_ms = decode_started.elapsed().as_millis() as u64,
                            drafter_ready = read.is_finished(),
                            "DIAG: the reply wrote on while its drafter read the prompt"
                        );
                    }
                }
            }
            // A reply that is over leaves the read: dropped, it is told to stop.
            if finish_reason.is_empty() {
                if let Some(read) = reading {
                    // On failure the next call reads the prompt instead; a
                    // drafter that cannot read at all is caught there.
                    match read.finish().await {
                        None => {}
                        Some(Ok(Ok(_))) => e.prompt_read(),
                        Some(Ok(Err(err))) => tracing::debug!(
                            %request_id,
                            error = %err,
                            "DSD: the drafter's read-ahead failed — its next call reads the prompt"
                        ),
                        Some(Err(err)) => tracing::debug!(
                            %request_id,
                            error = %err,
                            "DSD: the drafter's read-ahead task ended — its next call reads the prompt"
                        ),
                    }
                }
            }
            // After `prompt_read`: the read held none of the reply.
            e.push(&generated);
            // What was written meanwhile, and the prompt where its read failed.
            if finish_reason.is_empty() && drafter_reads_before_the_shape_is_chosen() {
                if let Err(err) = e
                    .read_up_to_the_last(
                        &self.shared_state,
                        &self.request.sampling_params,
                        self.request.cancel.clone(),
                    )
                    .await
                {
                    tracing::debug!(
                        %request_id,
                        error = %err,
                        "DSD: the drafter could not read the prompt — the first round reads it"
                    );
                }
            }
            last_token = *generated.last().expect("the prompt pass's token");
            current_pos = prompt_token_count + generated.len() - 1;
            expected_kv_len = current_pos as u32;
            // The guessing's pace is counted from here, not the plain rounds'.
            decode_started = std::time::Instant::now();
        }
        let paced_from = generated.len();
        // A reply over by now was guessed for by nobody.
        let drafter_joined = finish_reason.is_empty();
        // Trees of guesses (#134, `dsd_tree`): where every segment reads one
        // and the tail walks it, each round checks a tree from our own drafter
        // instead of a chain — the longest run along whichever branch the
        // model takes, for the same round trip. Where every segment AND the
        // drafter run on a card — a row then costs a check almost nothing, and
        // a missed tree regrows in ~40 ms rather than ~300 (`trees_wanted`) —
        // they take the reply from the continuous stream below, which
        // pipelines chains.
        // The drafter grows its tree by reading it too, so its family is asked
        // as well: a drafter that cannot would fail its first tree and end the
        // reply's guessing, where a chain would have kept it.
        let reads_trees = |model: &crate::types::ModelId| {
            self.shared_state
                .gguf_meta_for(model)
                .is_some_and(|m| m.reads_draft_trees())
        };
        let drafter_on_card = matches!(&drafter, Drafter::Engine(e)
            if self.shared_state.model_process_pool.runs_whole_on_the_card(e.model_id()));
        let farthest_round_trip_ms =
            super::farthest_segment_round_trip_ms(&self.shared_state, &self.assignment.segments);
        // Whether this reply's tree would FLOW (`dsd_flow`), and who draws its
        // rows: asked BEFORE the distance line, because a tree the far end
        // draws pays over a shorter link than tree rounds, and one drawn here
        // does not (`dsd_tree::least_round_trip_ms`). `SWARMLLM_TREE_FLOW=0`
        // keeps the tree rounds, and their line.
        let flow_shape_if_trees = (matches!(&drafter, Drafter::Engine(_))
            && !in_rounds
            && super::dsd_flow::flow_requested())
        .then(|| {
            super::dsd_stream::stream_shape(
                &self.shared_state,
                &self.assignment.segments,
                self.verify_may_chain(),
            )
        })
        .flatten()
        .filter(|shape| {
            super::dsd_flow::flow_possible(
                &self.shared_state,
                shape,
                &self.request.sampling_params,
                recurrent,
            )
        });
        // A recurrent target's line was asked before its prompt pass
        // (`dsd_flow::a_recurrent_reply_guesses`, with the drafter's place where
        // it would load): its tree flows wherever it can still, and nowhere
        // else, never in tree rounds (its family reads no tree but a flowing
        // one).
        let flow_draws = flow_shape_if_trees.as_ref().map(|shape| {
            if shape.far_walks() {
                super::dsd_tree::FlowDraws::AtTheFarEnd
            } else {
                super::dsd_tree::FlowDraws::Here
            }
        });
        let segments = &self.assignment.segments;
        let layers_on_cards = super::every_segment_runs_on_a_card(
            &self.shared_state,
            segments,
            &self.request.model_id,
            super::worker_requester(&self.request),
        );
        // This node's drafter or its layers on the processor: a tree of a few
        // rows at a time, flowing or not at all (#756).
        let on_the_processor = super::engine_drafter::guesses_for_a_processor()
            && !(layers_on_cards && drafter_on_card);
        let trees_for_this_reply = if recurrent {
            flow_shape_if_trees.is_some()
        } else {
            (super::dsd_tree::trees_wanted(
                layers_on_cards,
                drafter_on_card,
                farthest_round_trip_ms,
                flow_draws,
            ) || super::dsd_tree::flows_from_a_processor(
                super::every_peer_runs_on_a_card(&self.shared_state, segments),
                farthest_round_trip_ms,
                flow_draws,
            )) && matches!(&drafter, Drafter::Engine(e) if reads_trees(e.model_id()))
                && reads_trees(&self.request.model_id)
        };
        let mut trees = super::dsd_tree::TreeRounds::new(super::most_tree_rows(
            &self.shared_state,
            &self.request.model_id,
        ));
        let trees_from_the_start = trees_for_this_reply
            && super::tree_check_possible(
                &self.shared_state,
                &self.assignment.segments,
                swarmllm_types::node::features::DRAFT_TREES,
            );

        // The continuous stream (`dsd_stream`): where the peers' segments are
        // one run between this node's — one peer, or a chain of them (#318) —
        // and they serve a stream, the next chunk of
        // guesses goes out while the last is still being checked, instead of
        // the rounds below waiting a whole round trip between them — the peer
        // last, first, or in the middle of a boomerang, where the walk is ours.
        // On by default since it was measured over a real link (TH↔IT,
        // 2026-10-01: +20-57% over rounds); `SWARMLLM_SPEC_STREAM=0` keeps the
        // rounds.
        let mut streamed = false;
        // A tree that FLOWS (`dsd_flow`, #134 (b)): where trees are checked
        // from the start and the run reads one, the tree's rows leave a few a
        // call and the model's last layers draw every row — the far end's, or
        // this node's own where the reply starts and finishes here (#369) —
        // instead of a round trip per check. `SWARMLLM_TREE_FLOW=0` keeps the
        // tree rounds; `SWARMLLM_FLOW_FINISH_HERE=0` keeps them for a reply
        // that finishes here.
        if let Drafter::Engine(engine) = &mut drafter {
            let flow_shape =
                flow_shape_if_trees.filter(|_| trees_from_the_start && finish_reason.is_empty());
            if let Some(shape) = flow_shape {
                let chained = shape.chained();
                let flowed = self
                    .flow_checks(
                        shape,
                        engine,
                        on_the_processor,
                        current_pos as u32,
                        super::dsd_stream::StreamIo {
                            token_tx: &token_tx,
                            decoder: &decoder,
                            eos: &eos_set,
                            stops: &stops,
                            noise,
                            max_tokens,
                        },
                        super::dsd_stream::StreamReply {
                            generated: &mut generated,
                            finish_reason: &mut finish_reason,
                            acceptance: &mut acceptance,
                            check: &mut check,
                            draft_cost: &mut draft_cost,
                            far_pace: &mut far_pace,
                            proposed: &mut acceptance_proposed,
                            accepted: &mut acceptance_accepted,
                        },
                    )
                    .await;
                match flowed {
                    Ok(()) => streamed = true,
                    // The peers answered, with a refusal or something this
                    // node could not use: the tree rounds below finish the
                    // reply from the last token the flow emitted, every
                    // segment cut back to it — the flow answered every forward
                    // it had out before it returned.
                    // Every cache holds the reply only up to the tree's start:
                    // it is cut there and the reply past it read again
                    // (`dsd_flow::rounds_take_over`).
                    Err(failed) if super::dsd_flow::rounds_may_finish(&failed.error) => {
                        let take_over = super::dsd_flow::rounds_take_over(
                            prompt_token_count,
                            &generated,
                            failed.base,
                        );
                        tracing::warn!(
                            %request_id,
                            error = %failed.error,
                            emitted = generated.len(),
                            read_again = take_over.reread.len(),
                            "DSD: the tree's flow failed — finishing the reply in tree rounds"
                        );
                        if chained {
                            self.chaining_disabled = true;
                        }
                        // A computer with no room for the rows: the run's
                        // next flows keep fewer ahead of the walk (#530) —
                        // never for a client that left.
                        let room_cut = (!self.request.is_cancelled()
                            && crate::error::refused_room_to_continue(&failed.error))
                        .then(|| {
                            super::dsd_flow::note_flow_refused_for_room(
                                super::dsd_flow::run_key(self),
                                failed.live,
                                recurrent,
                                std::time::Instant::now(),
                            )
                        })
                        .flatten();
                        if let Some(live) = room_cut {
                            tracing::info!(
                                %request_id,
                                was = failed.live,
                                live,
                                "DSD: a computer on this run had no room for the flow's rows — its next flows keep fewer ahead of the walk"
                            );
                        }
                        // Its rounds guess nothing: the next replies on this
                        // run take the n-gram loop for a while — unless the
                        // client left (`a_failed_flow_holds_its_run`), or a
                        // narrower flow is to be tried first.
                        if room_cut.is_none()
                            && recurrent
                            && super::dsd_flow::failed_flow_hold_on()
                            && super::dsd_flow::a_failed_flow_holds_its_run(
                                &failed.error,
                                self.request.is_cancelled(),
                            )
                        {
                            super::dsd_flow::note_recurrent_flow_failed(
                                super::dsd_flow::run_key(self),
                                std::time::Instant::now(),
                            );
                            tracing::info!(
                                %request_id,
                                "DSD: this recurrent model's flow failed on this run — its next replies do not flow for 10 minutes"
                            );
                        }
                        last_token = *generated.last().expect("the prompt pass's token");
                        current_pos = prompt_token_count + generated.len() - 1;
                        expected_kv_len = take_over.kv_len;
                        pending_truncate = Some(take_over.kv_len);
                        trees.reread = take_over.reread;
                        // From a processor a tree flows or is not grown
                        // (`dsd_tree::flows_from_a_processor`): the round that
                        // reads the kept tokens again is the last with one.
                        if on_the_processor {
                            trees.refused = true;
                        }
                        engine.follow(prompt_token_count, &generated);
                    }
                    Err(failed) => return Err(failed.error),
                }
            }
        }
        // What is left of a recurrent target's reply after a flow that failed,
        // or one whose tree could not flow after all, goes a token a round, its
        // kept tokens read again first as a chain (`dsd_flow::rounds_take_over`;
        // a chain-shaped tree runs as an ordinary forward,
        // `model_worker::handle_forward`). A reply that began in rounds
        // (`in_rounds`) guesses there, each check taken back as the n-gram
        // loop's are.
        if recurrent && !streamed && !in_rounds {
            drafting_off = true;
            trees.refused = true;
        }
        if let Drafter::Engine(engine) = &mut drafter {
            let shape = (!streamed
                && !recurrent
                && super::dsd_stream::stream_requested()
                && !trees_from_the_start)
                .then(|| {
                    super::dsd_stream::stream_shape(
                        &self.shared_state,
                        &self.assignment.segments,
                        self.verify_may_chain(),
                    )
                })
                .flatten();
            if let Some(shape) = shape.filter(|_| finish_reason.is_empty()) {
                let chained = shape.chained();
                let streamed_through = self
                    .stream_checks(
                        shape,
                        engine,
                        current_pos as u32,
                        super::dsd_stream::StreamIo {
                            token_tx: &token_tx,
                            decoder: &decoder,
                            eos: &eos_set,
                            stops: &stops,
                            noise,
                            max_tokens,
                        },
                        super::dsd_stream::StreamReply {
                            generated: &mut generated,
                            finish_reason: &mut finish_reason,
                            acceptance: &mut acceptance,
                            check: &mut check,
                            draft_cost: &mut draft_cost,
                            far_pace: &mut far_pace,
                            proposed: &mut acceptance_proposed,
                            accepted: &mut acceptance_accepted,
                        },
                    )
                    .await;
                match streamed_through {
                    Ok(()) => {
                        streamed = true;
                        // The stream guesses a fixed chunk and walks no γ, so
                        // what the next request on these machines starts from
                        // is the rounds' verdict on the costs it measured —
                        // zero steps it aside, as for rounds ("Speculation
                        // that does not pay steps aside").
                        if let Some(each) = draft_cost.median() {
                            gamma_now = best_gamma_overall(
                                acceptance.alpha(),
                                &check,
                                each,
                                gamma_now,
                                BEST_GAMMA_MAX,
                            );
                        }
                    }
                    // A chain that failed says nothing about which hop it was
                    // (`forward_verify_through_segments`' re-run): the rounds
                    // below finish the reply unchained from the last token it
                    // emitted, every segment cut back to it — the stream
                    // answered every chunk it had out before it returned, so
                    // none is still on its way.
                    Err(e) if chained => {
                        tracing::warn!(
                            %request_id,
                            error = %e,
                            emitted = generated.len(),
                            "DSD: the chained stream failed — finishing the reply in rounds, unchained"
                        );
                        self.chaining_disabled = true;
                        last_token = *generated.last().expect("the prompt pass's token");
                        current_pos = prompt_token_count + generated.len() - 1;
                        expected_kv_len = current_pos as u32;
                        pending_truncate = Some(expected_kv_len);
                        engine.follow(prompt_token_count, &generated);
                    }
                    Err(e) => return Err(e),
                }
            }
        }

        // `earlier` is looked in by who a round's guesses reach, and the part
        // of the reply the rounds write kept as seen by the peers it began
        // with — only if they are the peers it ends with (a failover's stand-in
        // never saw its start). A flow keeps its own part; the stream's is not
        // kept.
        let seen_at_start = self.exposure_of_a_check().seen;
        // With what was written beside the drafter's read (#704), where no
        // stream or flow came between and the same peers saw it.
        let rounds_from = if generated.len() == paced_from && seen_beside_the_read == seen_at_start
        {
            1
        } else {
            generated.len()
        };
        let mut peers_changed = false;
        let mut earlier_rounds = self.beside_the_read.earlier_rounds;

        // Spec round loop.
        while !streamed && finish_reason.is_empty() && (generated.len() as u32) < max_tokens {
            // Honor external cancel between rounds — same pattern as
            // execute_distributed's per-token check / speculative.rs.
            if self.request.is_cancelled() {
                tracing::info!(
                    %request_id,
                    "DIAG: DSD inference cancelled externally"
                );
                finish_reason = "stop".to_string();
                break;
            }
            let remaining = max_tokens - generated.len() as u32;
            if let Some(each) = draft_cost.median() {
                gamma_now = best_gamma_for_check(
                    acceptance.alpha(),
                    &check,
                    each,
                    gamma_now,
                    BEST_GAMMA_MAX,
                );
            }
            // 0 = a plain round: the controller's answer where guessing costs
            // more than the round trips it saves (`best_gamma_for_check`).
            // None either where a stand-in cannot take a recurrent check back.
            let gamma = if in_rounds && !super::checks_can_be_taken_back(self) {
                0
            } else {
                gamma_now.min(remaining)
            };
            let round_start = std::time::Instant::now();

            // A tree round (`dsd_tree`). Kept guesses waiting to be read again
            // can only be carried by one, so it is a tree round whatever else
            // has changed — or the reply cannot go on.
            if !trees.reread.is_empty()
                || (trees_for_this_reply
                    && !trees.refused
                    && super::tree_check_possible(
                        &self.shared_state,
                        &self.assignment.segments,
                        swarmllm_types::node::features::DRAFT_TREES,
                    ))
            {
                if !super::tree_check_possible(
                    &self.shared_state,
                    &self.assignment.segments,
                    swarmllm_types::node::features::DRAFT_TREES,
                ) {
                    return Err(SwarmError::Inference(
                        "the guesses this reply kept can no longer be checked: a segment stopped \
                         reading trees of guesses"
                            .into(),
                    ));
                }
                // The tree: what the drafter grew beside the last check, under
                // its outcome (the seed), checked as it is where growing it
                // further would cost the round more than it adds — else grown
                // now, on the seed.
                let price = check.fit_for_rows();
                let grown = match &mut drafter {
                    Drafter::Engine(e) if !drafting_off && remaining > 1 => {
                        let seed = trees.take_seed();
                        if trees.grow_before_the_check(&seed, price) {
                            let (rows, per_step) = trees.grow_size(price);
                            let started = std::time::Instant::now();
                            match e
                                .draft_tree(
                                    &self.shared_state,
                                    &seed,
                                    rows,
                                    per_step,
                                    None,
                                    &self.request.sampling_params,
                                    &generated,
                                    noise.map(|n| n.seed()),
                                    self.request.cancel.clone(),
                                )
                                .await
                            {
                                Ok(grown) => {
                                    trees.note_grown_before(
                                        started.elapsed().as_secs_f64() * 1000.0,
                                        rows.div_ceil(per_step),
                                    );
                                    grown
                                }
                                Err(e) => {
                                    tracing::warn!(
                                        %request_id,
                                        drafter = %drafter_name,
                                        error = %e,
                                        "DSD: the drafter failed — finishing this reply without guessing ahead"
                                    );
                                    drafting_off = true;
                                    Default::default()
                                }
                            }
                        } else {
                            trees.note_seeded();
                            seed
                        }
                    }
                    _ => Default::default(),
                };
                let tree_check = trees.check(last_token, &grown, price, remaining as usize)?;
                let index_pos = current_pos as u32 - trees.reread.len() as u32;
                // While the check is on its way the drafter keeps growing the
                // tree it went out in — off the round's path, the tree version
                // of Speculative Speculative Decoding (arXiv 2603.03251), for
                // as long as the check is expected to take.
                let beside_ms = (!drafting_off
                    && remaining > 1
                    && !grown.tokens.is_empty()
                    && super::dsd_tree::grow_beside_requested())
                .then(|| trees.beside_budget_ms(price, tree_check.verify_tokens.len()))
                .flatten();
                let (beside_rows, beside_per_step) = super::dsd_tree::beside_growth();
                let beside = match (&mut drafter, beside_ms) {
                    (Drafter::Engine(e), Some(ms)) => Some(e.draft_tree(
                        &self.shared_state,
                        &grown,
                        beside_rows,
                        beside_per_step,
                        Some(ms),
                        &self.request.sampling_params,
                        &generated,
                        noise.map(|n| n.seed()),
                        self.request.cancel.clone(),
                    )),
                    _ => None,
                };
                let verify = super::forward_verify_through_segments(
                    &self.shared_state,
                    &self.network_tx,
                    request_id,
                    index_pos,
                    &self.assignment.segments,
                    &tree_check.verify_tokens,
                    pending_truncate,
                    Some(super::TailWalk {
                        drafts: &tree_check.guesses,
                        sampling: &self.request.sampling_params,
                        generated: &generated,
                        coupling: noise.map(|n| n.seed()),
                        parents: &tree_check.parents,
                    }),
                    super::worker_requester(&self.request),
                    self.verify_may_chain(),
                    &mut self.chaining_disabled,
                    None,
                    None,
                );
                let ((reply, check_ms), beside) = tokio::join!(
                    async move {
                        let sent = std::time::Instant::now();
                        let reply = verify.await;
                        (reply, sent.elapsed().as_secs_f64() * 1000.0)
                    },
                    async move {
                        let f = beside?;
                        let sent = std::time::Instant::now();
                        let grown = f.await;
                        Some((grown, sent.elapsed().as_secs_f64() * 1000.0))
                    }
                );
                let walked = match reply {
                    Ok(super::VerifyReply::Walked(walked)) => walked,
                    Ok(super::VerifyReply::Logits(_)) => {
                        return Err(SwarmError::Inference(
                            "tree check: the last segment answered logits, not a walk".into(),
                        ));
                    }
                    // A segment whose layers cannot read a tree refuses before
                    // it runs anything (`model_worker::draft_tree_to_apply`).
                    // With nothing waiting to be read again, the reply goes on
                    // in chains, every segment cut back to where it was.
                    Err(SwarmError::Validation(why)) if trees.reread.is_empty() => {
                        tracing::warn!(
                            %request_id,
                            reason = %why,
                            "DSD: a segment cannot check a tree of guesses — checking chains for the rest of the reply"
                        );
                        trees.refused = true;
                        trees.drop_seed();
                        pending_truncate = Some(expected_kv_len);
                        if let Drafter::Engine(e) = &mut drafter {
                            e.read_last_again();
                        }
                        continue;
                    }
                    Err(e) => {
                        tracing::warn!(%request_id, error = %e, "DSD: pipeline verify failed");
                        return Err(e);
                    }
                };
                let kv_after_forward = index_pos + tree_check.verify_tokens.len() as u32;
                let outcome = trees.settle(&tree_check, &walked).inspect_err(|e| {
                    tracing::warn!(%request_id, error = %e, "DSD: unusable tree check reply");
                })?;
                acceptance_proposed += tree_check.guesses.len() as u32;
                acceptance_accepted += outcome.kept.len() as u32;

                let mut emitted = super::round_tokens_for_reply(
                    &outcome.kept,
                    outcome.next,
                    &eos_set,
                    (max_tokens as usize).saturating_sub(generated.len()),
                );
                // Cut at a stop it completes; joins `generated` inside (#544).
                super::emit_streaming_batch(
                    &self.partial_reply,
                    &token_tx,
                    &decoder,
                    &mut emitted,
                    &eos_set,
                    &stops,
                    &mut generated,
                    &mut finish_reason,
                )
                .await;
                if !finish_reason.is_empty() {
                    break;
                }

                // Every segment's cache holds the rows before the guesses and
                // the kept path's rows that sit in place after them; the rest
                // of the forward is cut next time, and the kept tokens past it
                // are read again (`trees.reread`).
                let new_expected_kv = index_pos + outcome.rows_in_place as u32;
                pending_truncate = (new_expected_kv < kv_after_forward).then_some(new_expected_kv);
                expected_kv_len = new_expected_kv;
                // The check's own time: a call beside it that ran past its
                // answer is the drafter's cost, not the check's.
                check.record(tree_check.verify_tokens.len() as u32, check_ms);
                match beside {
                    Some((Ok(more), call_ms)) => {
                        trees.note_grown_beside(&more, &emitted, call_ms, check_ms)
                    }
                    Some((Err(e), _)) => {
                        tracing::warn!(
                            %request_id,
                            drafter = %drafter_name,
                            error = %e,
                            "DSD: the drafter failed — finishing this reply without guessing ahead"
                        );
                        drafting_off = true;
                        trees.drop_seed();
                    }
                    None => trees.drop_seed(),
                }
                if let Drafter::Engine(e) = &mut drafter {
                    e.push(&emitted);
                }
                current_pos += emitted.len();
                last_token = *emitted.last().expect("a round emits its sample");
                if eos_set.contains(&last_token) {
                    finish_reason = "stop".to_string();
                    break;
                }
                continue;
            }

            // Guess k lands at absolute position current_pos + 1 + k: the verify
            // writes `last_token` at `current_pos`, and its row k predicts the
            // token after it — the positions the sampling segment keys by.
            let pick = noise.as_ref().map(|n| super::speculative::DraftPick {
                noise: n,
                first: current_pos as u64 + 1,
                params: &self.request.sampling_params,
                history: &generated,
            });

            // SWARM-SPEC Layer 1 cascade (same pattern as single-segment
            // speculative.rs): try n-gram lookup first; on miss fall back
            // to the draft model. On hit, llama.cpp's draft KV is synced via
            // draft_sync_tokens so subsequent rounds remain consistent; our
            // engine's drafter reads what it missed with its next call.
            // Not with shared noise: an n-gram guess is a FIXED token, accepted
            // with probability p(guess) at temperature > 0, while the drafter
            // drawing with the shared noise reproduces the sample itself.
            // Measured on the split rig (llama-3.2-3b, 3-bit far-half shadow,
            // T=0.7, γ=4): 4.11 tokens per round with n-gram lookup skipped,
            // 3.47 with it tried first.
            let ngram_drafts = if pick.is_some() || gamma == 0 {
                Vec::new()
            } else {
                let exposure = earlier.as_ref().map(|_| self.exposure_of_a_check());
                if let Some(exposure) = &exposure {
                    peers_changed |= exposure.seen != seen_at_start;
                }
                let (drafts, from) = ngram_lookup_drafts(
                    &self.shared_state.cfg().inference,
                    &prompt_tokens,
                    &generated,
                    gamma,
                    earlier.as_ref().zip(exposure.as_ref().map(|e| &e.shown)),
                );
                earlier_rounds +=
                    u32::from(from == crate::inference::ngram_lookup::NgramHitSource::EarlierReply);
                drafts
            };
            let outcome: Result<Vec<u32>, SwarmError> = match &mut drafter {
                _ if drafting_off => Ok(Vec::new()),
                // A plain round guesses nothing. llama.cpp's drafter still takes
                // the round's first token into its cache — each drafting call
                // begins by feeding it, and a round that skipped it would leave
                // a gap in the drafter's context. Our engine's drafter reads
                // what it missed with its next call.
                Drafter::Llama { exec, state } if gamma == 0 => {
                    tokio::task::block_in_place(|| draft_sync_tokens(state, exec, last_token, &[]))
                        .map(|()| Vec::new())
                }
                Drafter::Engine(_) if gamma == 0 => Ok(Vec::new()),
                Drafter::Llama { exec, state } => {
                    let synced = if ngram_drafts.is_empty() {
                        None
                    } else {
                        match tokio::task::block_in_place(|| {
                            draft_sync_tokens(state, exec, last_token, &ngram_drafts)
                        }) {
                            Ok(()) => Some(ngram_drafts),
                            Err(e) => {
                                tracing::warn!(%request_id, error = %e, "DSD: ngram-sync failed — falling back to draft sample");
                                None
                            }
                        }
                    };
                    match synced {
                        Some(d) => Ok(d),
                        None => tokio::task::block_in_place(|| {
                            draft_next_gamma(state, exec, last_token, gamma, pick.as_ref())
                        }),
                    }
                }
                Drafter::Engine(_) if !ngram_drafts.is_empty() => Ok(ngram_drafts),
                Drafter::Engine(e) => {
                    e.draft(
                        &self.shared_state,
                        gamma,
                        &self.request.sampling_params,
                        &generated,
                        noise.map(|n| n.seed()),
                        super::engine_drafter::draft_confidence_floor(),
                        self.request.cancel.clone(),
                    )
                    .await
                }
            };
            let drafts = match outcome {
                Ok(d) => d,
                Err(e) => {
                    tracing::warn!(
                        %request_id,
                        drafter = %drafter_name,
                        error = %e,
                        "DSD: the drafter failed — finishing this reply without guessing ahead"
                    );
                    drafting_off = true;
                    Vec::new()
                }
            };

            let drafted_at = std::time::Instant::now();
            // verify_tokens = [bootstrap, q_1..q_γ]
            let mut verify_tokens: Vec<u32> = Vec::with_capacity(drafts.len() + 1);
            verify_tokens.push(last_token);
            verify_tokens.extend_from_slice(&drafts);

            // Multi-segment verify forward. The last segment walks the drafts
            // with the caller's sampler where it can and answers with the
            // tokens it kept; otherwise it returns γ+1 logit vectors and
            // `accept` walks them here — the same rule either way.
            let reply = match super::forward_verify_through_segments(
                &self.shared_state,
                &self.network_tx,
                request_id,
                current_pos as u32,
                &self.assignment.segments,
                &verify_tokens,
                pending_truncate,
                Some(super::TailWalk {
                    drafts: &drafts,
                    sampling: &self.request.sampling_params,
                    generated: &generated,
                    coupling: noise.map(|n| n.seed()),
                    parents: &[],
                }),
                super::worker_requester(&self.request),
                self.verify_may_chain(),
                &mut self.chaining_disabled,
                None,
                None,
            )
            .await
            {
                Ok(v) => v,
                // A check that did not come back is the request's failure, as
                // it is in the n-gram loop (`ngram_only_spec`, the default split
                // path): `keeping_the_partial` hands back what was produced,
                // reported as the failure it is, and the router retries a
                // request that has streamed nothing. Ending the reply here with
                // `stop` — as this did — reported a dropped connection as a
                // finished one-token answer (2026-09-28, the far node's link
                // dropping mid-reply on the TH↔BE split).
                Err(e) => {
                    tracing::warn!(%request_id, error = %e, "DSD: pipeline verify failed");
                    return Err(e);
                }
            };

            let kv_after_forward = expected_kv_len + verify_tokens.len() as u32;

            // SpecExec's walk: keep a draft while the target's own SAMPLE
            // agrees. The drafter proposes its argmax, a draft with no
            // distribution behind it, for which this is exactly the
            // speculative-sampling rule at any temperature.
            let (accepted, bonus, _all_accepted) = match reply.accept(
                &drafts,
                &self.request.sampling_params,
                &generated,
                noise.as_ref().map(|n| (n, current_pos as u64 + 1)),
            ) {
                Ok(decided) => decided,
                // A reply that cannot be read — too few rows, non-finite
                // logits, a walk claiming tokens that were never guessed — is
                // a failure of the check, reported as one exactly as a check
                // that never came back (above): ending here with `stop` would
                // hand the caller a truncated reply as a finished one.
                Err(e) => {
                    tracing::warn!(%request_id, error = %e, "DSD: unusable verify reply");
                    return Err(e);
                }
            };

            acceptance_proposed += drafts.len() as u32;
            acceptance_accepted += accepted.len() as u32;

            // Cut at the first EOS (R105) and at the room left — one helper
            // for every speculative path.
            let mut emitted = super::round_tokens_for_reply(
                &accepted,
                bonus,
                &eos_set,
                (max_tokens as usize).saturating_sub(generated.len()),
            );

            // Cut at a stop it completes; joins `generated` inside (#544).
            super::emit_streaming_batch(
                &self.partial_reply,
                &token_tx,
                &decoder,
                &mut emitted,
                &eos_set,
                &stops,
                &mut generated,
                &mut finish_reason,
            )
            .await;

            // Bail before the per-round bookkeeping when the client has
            // disconnected. Mirrors speculative.rs — the inner `break` only
            // exits the streaming for-loop, leaving the acceptance bookkeeping
            // and the synchronous `draft_sync_after_round` to run before the
            // outer `while` notices the disconnect.
            if !finish_reason.is_empty() {
                break;
            }

            // After this round, every remote KV grew by verify_tokens.len()
            // entries. Only (accepted.len() + 1) of those are valid (the
            // bootstrap token + accepted drafts; the bonus is sampled by the
            // coordinator from the target's logits and never lands in target
            // KV via this round).
            let new_expected_kv = expected_kv_len + accepted.len() as u32 + 1;
            pending_truncate = if new_expected_kv < kv_after_forward {
                Some(new_expected_kv)
            } else {
                None
            };
            expected_kv_len = new_expected_kv;

            // What this round cost and kept, for the next round's γ. A round
            // that guessed nothing says nothing about guessing.
            if !drafts.is_empty() {
                acceptance.record(accepted.len() as u32, drafts.len() as u32);
                let draft_ms = (drafted_at - round_start).as_secs_f64() * 1000.0;
                if drafter_warm {
                    draft_cost.record(draft_ms / drafts.len() as f64);
                }
                drafter_warm = true;
            }
            check.record(
                verify_tokens.len() as u32,
                drafted_at.elapsed().as_secs_f64() * 1000.0,
            );

            // Bring the drafter's cache in line with what the check kept.
            match &mut drafter {
                _ if drafting_off => {}
                Drafter::Llama { exec, state } => tokio::task::block_in_place(|| {
                    draft_sync_after_round(state, exec, &drafts, &accepted, bonus)
                })?,
                Drafter::Engine(e) => {
                    e.settle(accepted.len());
                    e.push(&emitted);
                }
            }

            current_pos += emitted.len();
            last_token = *emitted.last().unwrap();

            // R105's truncation at the first EOS guarantees that if `emitted`
            // contains an EOS token it must be the last element; checking
            // `last_token` is sufficient and lets us break out of the outer
            // `while` directly instead of waiting for the next iteration.
            if eos_set.contains(&last_token) {
                finish_reason = "stop".to_string();
                break;
            }
        }

        if finish_reason.is_empty() {
            finish_reason = if (generated.len() as u32) >= max_tokens {
                "length".to_string()
            } else {
                "stop".to_string()
            };
        }

        // Names the stop the reply ended at, if one did (#544).
        super::emit_finish(&self.partial_reply, &token_tx, &finish_reason).await;

        if let Some(store) = &earlier {
            peers_changed |= self.exposure_of_a_check().seen != seen_at_start;
            if !peers_changed {
                store.keep(&generated[rounds_from..], &seen_at_start);
            }
        }

        if by_pace.is_some() {
            super::dsd_flow::note_pace(
                super::dsd_flow::run_key(self),
                super::dsd_flow::WayOfGuessing::Flow,
                generated.len().saturating_sub(paced_from),
                decode_started.elapsed(),
                std::time::Instant::now(),
            );
        }
        // A reply that ended before its drafter joined taught nothing, and a
        // verdict kept again as new would hold guessing off for another
        // `REPROBE_AFTER` untried.
        if drafter_joined {
            crate::inference::dsd_controller::remember(
                learned_key,
                crate::inference::dsd_controller::Learned {
                    acceptance: acceptance.clone(),
                    check: check.clone(),
                    draft_ms_each: draft_cost.median(),
                    far_pace,
                    gamma: gamma_now,
                    at: std::time::Instant::now(),
                },
            );
        }
        tracing::info!(
            %request_id,
            segments = self.assignment.segments.len(),
            drafter = %drafter_name,
            proposed = acceptance_proposed,
            accepted = acceptance_accepted,
            earlier = earlier.is_some(),
            earlier_rounds,
            earlier_unkept = peers_changed,
            final_gamma = gamma_now,
            alpha = format_args!("{:.3}", acceptance.alpha()),
            check_fixed_ms = format_args!("{:.1}", check.fit().map_or(0.0, |f| f.0)),
            check_ms_per_position = format_args!("{:.1}", check.fit().map_or(0.0, |f| f.1)),
            check_floor_ms = ?check.floor_ms().map(f64::round),
            check_fit_floored = check.fit_is_floored(),
            checks_held_back = check.held_back().saturating_sub(held_back_before),
            draft_ms_each = format_args!("{:.1}", draft_cost.median().unwrap_or(0.0)),
            drafter_on_card,
            ?farthest_round_trip_ms,
            tree_rounds = trees.rounds,
            tree_guesses_a_round = format_args!(
                "{:.1}",
                f64::from(trees.guesses_sent) / f64::from(trees.rounds.max(1))
            ),
            tree_kept_a_round = format_args!(
                "{:.2}",
                f64::from(trees.guesses_kept) / f64::from(trees.rounds.max(1))
            ),
            tree_rows_a_round = format_args!(
                "{:.1}",
                f64::from(trees.rows_carried) / f64::from(trees.rounds.max(1))
            ),
            tree_calibration = format_args!("{:.2}", trees.calibration()),
            trees_refused = trees.refused,
            tree_rounds_seeded = trees.rounds_seeded,
            tree_seed_misses = trees.seed_misses,
            tree_draft_ms_waited_a_round = format_args!(
                "{:.1}",
                trees.draft_ms_waited / f64::from(trees.rounds.max(1))
            ),
            tree_draft_ms_beside_a_round = format_args!(
                "{:.1}",
                trees.draft_ms_beside / f64::from(trees.rounds.max(1))
            ),
            tree_steps_grown_before_each = format_args!(
                "{:.1}",
                f64::from(trees.steps_grown_before) / f64::from(trees.grown_before.max(1))
            ),
            tree_level_acceptance = format_args!("{:.2}", trees.level_acceptance()),
            "DSD: request complete"
        );

        Ok(Some(
            self.finish_speculative(
                request_id,
                generated,
                &decoder,
                &eos_set,
                prompt_token_count as u32,
                finish_reason,
            )
            .await,
        ))
    }
}

// forward_verify_through_segments moved to pipeline/mod.rs (R136 Layer 1
// multi-segment) so it's reachable without the `llama` feature gate.
// DSD calls super::forward_verify_through_segments now.

// Prior art for the rule under test: SmartSpec (arXiv 2406.14066), as
// `block_draft::copies_alone` takes it (#646).
#[cfg(test)]
mod copies_beside_the_read_tests {
    use super::*;
    use crate::inference::dsd_controller::CheckReach;

    const RUN: [u32; 4] = [1, 2, 3, 4];

    fn over_a_link() -> CopiesBesideTheRead {
        CopiesBesideTheRead::over(CheckReach::Peer {
            round_trip_ms: Some(40),
        })
    }

    /// Rounds whose every copy is refused, each costing `ms` for its
    /// positions, until none is worth checking: how many it took, at most 20.
    fn refused_until_none(worth: &mut CopiesBesideTheRead, ms: impl Fn(u32) -> f64) -> u32 {
        worth.record(NgramHitSource::None, 0, 0, ms(1));
        for round in 0..20 {
            let sent = worth
                .worth_checking(RUN.to_vec(), NgramHitSource::Prompt, 0)
                .len() as u32;
            if sent == 0 {
                return round;
            }
            worth.record(NgramHitSource::Prompt, 0, sent, ms(sent + 1));
        }
        20
    }

    /// #706: where every row costs — a processor's layers in the split —
    /// copies that are refused stop being sent, and come back once the reply
    /// writes what a run set aside would have said.
    #[test]
    fn refused_copies_stop_where_rows_cost_and_return_with_the_reply() {
        let mut worth = over_a_link();
        let took = refused_until_none(&mut worth, |rows| 60.0 + 40.0 * f64::from(rows));
        assert!((1..=6).contains(&took), "{took} rounds of refused copies");
        let still = |worth: &mut CopiesBesideTheRead| {
            worth
                .worth_checking(RUN.to_vec(), NgramHitSource::Prompt, 0)
                .is_empty()
        };
        assert!(still(&mut worth), "nothing has said otherwise yet");
        let back = (1..=20).find(|_| {
            worth.copied.judge(&RUN);
            !still(&mut worth)
        });
        assert!(back.is_some(), "a quoting reply brings its copies back");
    }

    /// One stalled round among the first makes a check look dear beside the
    /// median step: the copies wait a few rounds and come back.
    #[test]
    fn a_stalled_round_holds_the_copies_back_only_for_a_few_rounds() {
        let quoted: Vec<u32> = (1..=10).collect();
        for stall_ms in [500.0, 1_500.0, 5_000.0, 20_000.0] {
            for stalled in 0..3 {
                let mut worth = over_a_link();
                for round in 0..3 {
                    let ms = if round == stalled { stall_ms } else { 170.0 };
                    worth.record(NgramHitSource::None, 0, 0, ms);
                }
                let back = (0..20).find(|_| {
                    let sends = !worth
                        .worth_checking(quoted.clone(), NgramHitSource::Prompt, 0)
                        .is_empty();
                    if !sends {
                        worth.record(NgramHitSource::Prompt, 0, 0, 170.0);
                        worth.copied.judge(&quoted);
                    }
                    sends
                });
                eprintln!("stall {stall_ms} ms in round {stalled}: copies after {back:?} rounds");
                assert!(back.is_some_and(|rounds| rounds <= 8), "{back:?}");
            }
        }
    }

    /// Where the round trip is all a check costs, a refused copy costs nothing.
    #[test]
    fn copies_go_on_where_a_row_costs_nothing() {
        assert_eq!(refused_until_none(&mut over_a_link(), |_| 170.0), 20);
    }
}
