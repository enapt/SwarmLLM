//! HfWatcher — continuously polls HuggingFace's trending GGUF models so the
//! wishlist stays warm without waiting for a user to manually browse.
//!
//! Why it exists. Before R112 the swarm only learned about a model when
//! someone (a user, a peer's gossip) introduced it. Auto-manage was
//! reactive — silent until something arrived. With HfWatcher we run a
//! lightweight background task that pulls a snapshot of the HF "trending
//! GGUF" feed every hour, joins it against our local registry + trust
//! gates, and seeds the wishlist with `Discovered` candidates the user
//! can opt into.
//!
//! Design notes
//! - Cadence: 1 hour between polls. HF rate limits anonymous traffic, and
//!   trending data doesn't move faster than this anyway. Adjustable via
//!   `HF_WATCHER_INTERVAL_SECS`.
//! - Errors are non-fatal: a failed fetch leaves the prior snapshot in
//!   place. We never panic the daemon over an HF outage.
//! - The watcher is opt-in via the `auto_manage.hf_watcher_enabled`
//!   config flag (default `true`). Operators with bandwidth concerns or
//!   air-gapped deployments can disable it.
//! - We deliberately do NOT attempt to download anything ourselves — the
//!   watcher's only job is to update `state.models.hf_trending_cache`.
//!   The wishlist computation in R111 reads from that cache and the
//!   wishlist is what decides whether auto-manage acts.
//! - Trust promotion: a model with HF downloads >= `MIN_DOWNLOADS_FOR_TRUST`
//!   AND age >= `MIN_AGE_FOR_TRUST_HOURS` gets bumped to `DemandVerified`
//!   in our local trust map. The age gate stops a flash download-pump
//!   from gaming the auto-manage trust gate.
//!
//! R112.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use tokio::sync::watch;

use crate::daemon::SharedState;
use crate::error::SwarmError;

/// Default poll interval — every hour. HF rate-limits anonymous endpoints
/// at roughly 1k req/h, but we only do ~24 fetches per day, so we're far
/// under the cap. Trending lists don't move faster than this anyway.
const HF_WATCHER_INTERVAL_SECS: u64 = 3600;

/// Initial delay before the first poll. Lets the daemon finish startup
/// (peer discovery, manifest hydration) before we hit HF.
const HF_WATCHER_STARTUP_DELAY_SECS: u64 = 30;
/// The first poll's delay for a computer short of the parts it needs to use
/// the swarm ([`startup_delay`]).
const HF_WATCHER_STARTUP_DELAY_SHORT_SECS: u64 = 3;

/// How long the watcher waits before its first poll, given how many parts
/// this computer is short of using the swarm. A computer that already shares
/// waits for its noisy start to pass; one that shares nothing waits on this
/// poll, since a model it has never held is fetched only once trusted (gotcha
/// #1202), and "what people run" is what first trusts the model a new user
/// asks for: a fresh install against the real swarm (2026-12-21) skipped the
/// reference model as untrusted in its pass at ~22 s and fetched it only after
/// this poll, at ~41 s. Prior art: Chrome's component updater delays its
/// background check but fetches at once what the user waits on
/// (`OnDemandUpdate`). A/B `SWARMLLM_NEWCOMER_WATCHER_SOON=0`.
fn startup_delay(parts_short: usize) -> Duration {
    let soon =
        parts_short > 0 && std::env::var("SWARMLLM_NEWCOMER_WATCHER_SOON").as_deref() != Ok("0");
    Duration::from_secs(if soon {
        HF_WATCHER_STARTUP_DELAY_SHORT_SECS
    } else {
        HF_WATCHER_STARTUP_DELAY_SECS
    })
}

/// On error, exponential back-off doubles the wait up to this cap.
const HF_WATCHER_MAX_BACKOFF_SECS: u64 = 7200;

/// Initial back-off after the first error. Smaller than the success
/// interval so a transient blip retries within minutes rather than
/// jumping straight to MAX_BACKOFF.
const HF_WATCHER_BASE_BACKOFF_SECS: u64 = 300;

/// HF endpoint we query. `library=gguf` filters to GGUF-compatible repos
/// (where llama.cpp / our split path will work); `sort=downloads`
/// dir=-1 ranks by all-time downloads which is the most stable signal
/// for "is this model real and used". Trending is more volatile and we
/// don't want to chase fashions.
const HF_API_URL: &str =
    "https://huggingface.co/api/models?library=gguf&sort=downloads&direction=-1&limit=100&full=true";

/// Cap on how many entries we keep — match wishlist's MAX_WISHLIST_ENTRIES
/// so the watcher can fully cover the wishlist without overflow.
const MAX_TRENDING_ENTRIES: usize = 100;

/// Trust-promotion thresholds. Both must be met to lift a `Discovered`
/// model to `DemandVerified` (which lets auto-manage act on it).
///
/// Two tiers: trusted curator publishers (`TRUSTED_HF_PUBLISHERS`) get
/// a 10× lower download threshold because their releases are vetted +
/// the publisher reputation acts as anti-gaming. Random publishers
/// keep the original 100k floor. The 24h age gate applies to BOTH
/// tiers — a freshly-published repo can still be a download-pump even
/// from a trusted curator's account if compromised.
const MIN_DOWNLOADS_FOR_TRUST: u64 = 100_000;
const MIN_DOWNLOADS_FOR_TRUST_TRUSTED: u64 = 10_000;
const MIN_AGE_FOR_TRUST_HOURS: i64 = 24;

/// How many origins to ask about per tick for models that are NOT in the
/// trending feed. Bounded because this is one HTTP request each against a
/// third party; the watcher runs hourly, so a handful per tick clears any
/// realistic backlog within a few hours while never looking like a scraper.
const MAX_ORIGIN_TRUST_PROBES_PER_TICK: usize = 8;

/// A model given a new origin (`ModelMgmt::origin_trust_notify`) is asked
/// about this long after the wake, so a burst of claims — a catch-up names
/// every model a peer holds — is one round of questions.
const ORIGIN_WAKE_SETTLE: Duration = Duration::from_secs(10);

/// Rounds of questions a wake starts are at least this far apart. With
/// `MAX_ORIGIN_TRUST_PROBES_PER_TICK` that is at most 8 a minute, under
/// HuggingFace's anonymous limit (~1,000 an hour) even for a node hearing of a
/// new model every minute.
const ORIGIN_WAKE_MIN_GAP: Duration = Duration::from_secs(60);

/// Curator allowlist: HF publishers whose releases are known-good
/// quantisations / official model weights. Maintainers earn this slot
/// through track record (years of clean releases) — adding a name here
/// loosens the auto-promotion floor 10× for any GGUF they publish.
///
/// Matched against the case-insensitive `<publisher>/<repo>` prefix on
/// the HF repo_id. Update sparingly; each entry is a trust delegation.
///
/// ⚠ **The ORDER is a swarm-wide contract as well** (2026-10-02):
/// `model::canonical` prefers an upload from an earlier entry, and every node
/// must rank two uploads the same way or they settle on different files for one
/// model id. Never reorder existing entries — that moves whole models to another
/// upload on update. Inserting a new name is safe: it only changes how that
/// publisher compares.
const TRUSTED_HF_PUBLISHERS: &[&str] = &[
    // Official model authors
    "meta-llama",
    "mistralai",
    "Qwen",
    "google",
    "microsoft",
    "deepseek-ai",
    "HuggingFaceH4",
    "stabilityai",
    "tiiuae",
    "01-ai",
    "NousResearch",
    "allenai",
    "ibm-granite",
    "CohereForAI",
    "Salesforce",
    // Curator / quantiser community heavyweights
    "bartowski",
    "TheBloke",
    "unsloth",
    "lmstudio-community",
    "MaziyarPanahi",
    "QuantFactory",
    "second-state",
];

/// Return the per-tier download threshold for a given HF repo_id.
/// Repo IDs look like `publisher/model-name`; the prefix before the
/// first `/` selects the tier.
pub(crate) fn min_downloads_for_repo(repo_id: &str) -> u64 {
    if is_trusted_publisher(repo_id) {
        MIN_DOWNLOADS_FOR_TRUST_TRUSTED
    } else {
        MIN_DOWNLOADS_FOR_TRUST
    }
}

/// Whether the given HF repo_id belongs to a trusted curator/publisher.
/// Used by the wishlist (Task #2) to mark Candidate entries that bypass
/// the user's "review before adopt" friction.
pub fn is_trusted_publisher(repo_id: &str) -> bool {
    trusted_publisher_position(repo_id).is_some()
}

/// Where the repo's publisher sits in the allowlist — official authors first,
/// then curators — or `None` for anyone else. `model::canonical` ranks uploads
/// of one model by it; see the ordering note on `TRUSTED_HF_PUBLISHERS`.
pub fn trusted_publisher_position(repo_id: &str) -> Option<usize> {
    let publisher = repo_id.split('/').next().unwrap_or("");
    TRUSTED_HF_PUBLISHERS
        .iter()
        .position(|p| p.eq_ignore_ascii_case(publisher))
}

/// How many publishers the allowlist holds — the rank an unlisted one gets.
pub fn trusted_publisher_count() -> usize {
    TRUSTED_HF_PUBLISHERS.len()
}

/// R134: anti-gaming cooldown after an auto-promoted model decays back
/// to `Discovered` with zero real swarm requests. The wait grows with
/// each failed promotion attempt: `BASE_COOLDOWN_DAYS * failed_promotions`,
/// capped at `MAX_COOLDOWN_DAYS`. Defeats HF download-pump attacks
/// against newly-published models without permanently locking out
/// legitimate models that simply haven't been discovered yet.
const FAILED_PROMOTION_COOLDOWN_BASE_DAYS: i64 = 7;
const FAILED_PROMOTION_COOLDOWN_MAX_DAYS: i64 = 60;
/// Hard cap on automatic re-promotion attempts after the model has
/// repeatedly failed to attract real demand. Beyond this only a user pin
/// (via the admin API) can lift the trust level.
const MAX_AUTO_PROMOTION_FAILURES: u32 = 4;

/// Internal `poll_once` error type — separated so the run loop can
/// honour HF's `Retry-After` on 429 responses instead of applying the
/// generic exponential back-off.
pub(super) enum PollError {
    RateLimited { retry_after_secs: u64 },
    Other(SwarmError),
}

impl std::fmt::Display for PollError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PollError::RateLimited { retry_after_secs } => {
                write!(f, "rate-limited (retry-after {retry_after_secs}s)")
            }
            PollError::Other(e) => write!(f, "{e}"),
        }
    }
}

/// One model from the HF /api/models response — only the fields we use.
#[derive(Clone, Debug, Deserialize)]
struct HfApiModel {
    #[serde(rename = "id")]
    repo_id: String,
    #[serde(default)]
    downloads: u64,
    #[serde(default)]
    likes: u64,
    /// ISO-8601 timestamp of repo creation. Used in the trust-promotion
    /// age gate to defeat download-pump attacks against newly-published
    /// models.
    #[serde(rename = "createdAt", default)]
    created_at: Option<String>,
    /// HuggingFace pipeline tag — `text-generation`, `text-to-image`, etc.
    /// We filter to text-gen + a couple of friendly aliases.
    #[serde(rename = "pipeline_tag", default)]
    pipeline_tag: Option<String>,
    /// Free-form tags we use for capability inference (chat / code /
    /// vision / multilingual / reasoning).
    #[serde(default)]
    tags: Vec<String>,
    /// The repo's files (`full=true`): what quantisations it offers.
    #[serde(default)]
    siblings: Vec<HfApiSibling>,
}

impl HfApiModel {
    /// The repo's creation time in Unix seconds; 0 when HuggingFace gave none
    /// or one that does not parse (the age gate then reads it as unknown).
    fn created_at_secs(&self) -> i64 {
        self.created_at
            .as_deref()
            .and_then(|s| chrono::DateTime::parse_from_rfc3339(s).ok())
            .map(|dt| dt.with_timezone(&chrono::Utc).timestamp())
            .unwrap_or(0)
    }
}

#[derive(Clone, Debug, Deserialize)]
struct HfApiSibling {
    rfilename: String,
}

/// Cached snapshot of the HF trending feed. Stored on `state.models`
/// (added below) and read by the wishlist scorer.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct HfTrendingSnapshot {
    pub entries: Vec<HfTrendingEntry>,
    /// Unix seconds of the last successful poll (0 = never).
    pub fetched_at: i64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HfTrendingEntry {
    pub repo_id: String,
    pub downloads: u64,
    pub likes: u64,
    /// Best-effort capability tags inferred from HF metadata. Each is a
    /// stable token like `chat` / `code` / `vision` / `multilingual` /
    /// `reasoning` so the frontend can localise + filter.
    pub task_tags: Vec<String>,
    /// Created-at parsed as Unix seconds (0 = unknown).
    pub created_at_secs: i64,
    /// The quantisation a download of this repo would take
    /// (`huggingface::offered_quant` over its file list), which its size is
    /// estimated by. `None` when the list named no GGUF file.
    #[serde(default)]
    pub offered_quant: Option<String>,
}

/// HfWatcher background task. Owns its own HTTP client; keeps a
/// shutdown receiver so the daemon's graceful-stop path terminates it.
pub struct HfWatcher {
    shared_state: Arc<SharedState>,
    shutdown_rx: watch::Receiver<bool>,
    interval: Duration,
    client: reqwest::Client,
    /// When each origin was last asked about (`origins_to_ask`). Memory only:
    /// a restart asks again, as its first poll always has.
    asked: parking_lot::Mutex<HashMap<crate::types::ModelId, Instant>>,
    /// The daily read of what people run (#389 (b)), ~5 MB: an inactivity
    /// timeout, never `client`'s 30 s total, which would make a connection
    /// under ~1.3 Mbit/s a condition for the swarm's models to follow what
    /// people run (`.claude/rules/architecture.md` § Timeouts).
    list_client: reqwest::Client,
    /// Where a model registered from the reading is announced.
    network_tx: tokio::sync::mpsc::Sender<crate::types::NetworkCommand>,
    /// The Unix day, and how many models were registered from the reading in it
    /// (`popular::MOST_REGISTERED_A_DAY`).
    registered_today: parking_lot::Mutex<(i64, u32)>,
    /// Nothing is registered before `popular::REGISTER_AFTER_UPTIME` from here.
    started: Instant,
}

impl HfWatcher {
    pub fn new(
        shared_state: Arc<SharedState>,
        network_tx: tokio::sync::mpsc::Sender<crate::types::NetworkCommand>,
        shutdown_rx: watch::Receiver<bool>,
    ) -> Self {
        // Through `crate::http::build_client`, not a bare `Client::builder()`:
        // that helper exists so the build-failure fallback and any future shared
        // default reach every client, and this one is long-lived background
        // HTTP, i.e. exactly the kind that would silently miss them.
        let client = crate::http::build_client(|b| {
            // Keep the timeout tight — a stuck HF call shouldn't hold
            // up the watcher's shutdown path.
            b.timeout(Duration::from_secs(30)).user_agent(format!(
                "SwarmLLM/{} (+swarmllm.app)",
                env!("CARGO_PKG_VERSION")
            ))
        });
        let list_client = crate::http::build_client(|b| {
            b.connect_timeout(Duration::from_secs(15))
                .read_timeout(Duration::from_secs(30))
                .user_agent(format!(
                    "SwarmLLM/{} (+swarmllm.app)",
                    env!("CARGO_PKG_VERSION")
                ))
        });
        Self {
            shared_state,
            shutdown_rx,
            interval: Duration::from_secs(HF_WATCHER_INTERVAL_SECS),
            client,
            asked: parking_lot::Mutex::new(HashMap::new()),
            list_client,
            network_tx,
            registered_today: parking_lot::Mutex::new((0, 0)),
            started: Instant::now(),
        }
    }

    /// Run the watcher loop. Returns Ok when shutdown_rx fires.
    pub async fn run(mut self) -> Result<(), SwarmError> {
        // Honour the kill-switch.
        if !self.shared_state.cfg().auto_manage.hf_watcher_enabled {
            tracing::info!("HfWatcher disabled by config — exiting");
            return Ok(());
        }

        // Initial delay so the daemon's noisy startup phase completes
        // before our first network hit.
        let startup_sleep = startup_delay(self.shared_state.parts_short_of_using_the_swarm());
        tokio::select! {
            _ = tokio::time::sleep(startup_sleep) => {},
            _ = self.shutdown_rx.changed() => {
                if *self.shutdown_rx.borrow() { return Ok(()); }
            }
        }

        let mut backoff = self.interval;
        loop {
            match self.poll_once().await {
                Ok(count) => {
                    tracing::info!(count, "HfWatcher: snapshot refreshed");
                    backoff = self.interval; // reset on success
                }
                Err(PollError::RateLimited { retry_after_secs }) => {
                    let secs = retry_after_secs.clamp(60, HF_WATCHER_MAX_BACKOFF_SECS);
                    tracing::warn!(
                        retry_after = secs,
                        "HfWatcher rate-limited; honouring Retry-After"
                    );
                    backoff = Duration::from_secs(secs);
                }
                Err(PollError::Other(e)) => {
                    // Start fresh from BASE_BACKOFF instead of from
                    // self.interval, so the first retry happens in minutes
                    // (not 2h — the cap is hit immediately if we double the
                    // success interval).
                    let prev = if backoff == self.interval {
                        Duration::from_secs(HF_WATCHER_BASE_BACKOFF_SECS)
                    } else {
                        backoff
                    };
                    let next = prev
                        .saturating_mul(2)
                        .min(Duration::from_secs(HF_WATCHER_MAX_BACKOFF_SECS));
                    tracing::warn!(error = %e, next_secs = next.as_secs(), "HfWatcher poll failed; backing off");
                    backoff = next;
                }
            }

            // What people run (#389 (b)): read once a day, and the models it
            // names kept trusted and registered on every pass — so a reading
            // saved before a restart acts at once, and one HuggingFace cannot
            // refresh still acts until it goes stale.
            if let Err(e) = self.refresh_popular_if_due().await {
                tracing::warn!(error = %e, "HfWatcher: what people run was not read; the last reading stands");
            }
            self.keep_popular_models().await;

            // Until the next poll, a model given a new origin is asked about
            // within a minute: peers on auto-manage fetch no part of a model
            // they hold none of until it is trusted, and an hourly poll made
            // the swarm sit on a model seeded just after one (2026-10-25: a
            // 70B's 63 missing parts, no peer fetching any). Kubernetes'
            // controllers run the same way — act on each change event, and
            // resync on a period for whatever an event missed.
            let next_poll = Instant::now() + backoff;
            let notify = self.shared_state.models.origin_trust_notify.clone();
            let mut last_wake: Option<Instant> = None;
            loop {
                tokio::select! {
                    _ = tokio::time::sleep_until(next_poll.into()) => break,
                    _ = notify.notified() => {
                        let gap_ends = last_wake
                            .map_or_else(Instant::now, |t| t + ORIGIN_WAKE_MIN_GAP)
                            .max(Instant::now() + ORIGIN_WAKE_SETTLE);
                        if gap_ends >= next_poll {
                            continue; // the poll asks about it anyway
                        }
                        tokio::select! {
                            _ = tokio::time::sleep_until(gap_ends.into()) => {},
                            _ = self.shutdown_rx.changed() => {
                                if *self.shutdown_rx.borrow() {
                                    tracing::info!("HfWatcher shutting down");
                                    return Ok(());
                                }
                            }
                        }
                        last_wake = Some(Instant::now());
                        let promoted = promote_trust_for_known_sources(
                            &self.shared_state,
                            &self.client,
                            &[],
                            &self.asked,
                            Some(self.interval),
                        )
                        .await;
                        tracing::info!(promoted, "HfWatcher: asked about origins heard since the last poll");
                    }
                    _ = self.shutdown_rx.changed() => {
                        if *self.shutdown_rx.borrow() {
                            tracing::info!("HfWatcher shutting down");
                            return Ok(());
                        }
                    }
                }
            }
        }
    }

    async fn poll_once(&self) -> Result<usize, PollError> {
        // HF /api/models with limit=100&full=true returns ~1-2 MB; 4 MB is
        // comfortable headroom.
        let bytes = get_capped(&self.client, HF_API_URL, 4 * 1024 * 1024).await?;
        let raw: Vec<HfApiModel> = serde_json::from_slice(&bytes).map_err(|e| {
            PollError::Other(SwarmError::Internal(format!("HfWatcher decode: {e}")))
        })?;

        let mut entries: Vec<HfTrendingEntry> =
            Vec::with_capacity(raw.len().min(MAX_TRENDING_ENTRIES));
        for m in raw.iter().take(MAX_TRENDING_ENTRIES) {
            // Filter to text-generation + chat models — image / audio
            // GGUFs aren't currently runnable through our split path.
            let is_text = match m.pipeline_tag.as_deref() {
                Some("text-generation") | Some("text2text-generation") | Some("conversational") => {
                    true
                }
                _ => m
                    .tags
                    .iter()
                    .any(|t| t == "text-generation" || t == "conversational"),
            };
            // An embedding model can carry `text-generation` among its tags
            // (Qwen3-Embedding-0.6B does), which let it into this list — shown
            // as "Chat", auto-hosted, and chatted with to 30 s of one word
            // (field report 2026-10-15). Content is not judged (#389 (c)):
            // what is held follows use (`auto_manage::unused`), and a model
            // with its safety training removed is only never pre-selected for
            // someone who did not pick it (`SharedState::unchosen_uncensored_model`).
            if !is_text
                || crate::model::huggingface::is_embedding_repo(m.pipeline_tag.as_deref(), &m.tags)
            {
                continue;
            }
            // Defense-in-depth: drop malformed repo_ids (path-traversal, bad
            // chars). The trending snapshot is exposed via REST and feeds
            // wishlist scoring; gotcha #142 covers the same gate elsewhere.
            if crate::model::huggingface::validate_hf_repo_id(&m.repo_id).is_err() {
                tracing::debug!(repo_id = %m.repo_id, "HfWatcher: skipping malformed repo_id");
                continue;
            }
            let task_tags = infer_task_tags(&m.repo_id, &m.tags, m.pipeline_tag.as_deref());
            let created_at_secs = m.created_at_secs();
            entries.push(HfTrendingEntry {
                repo_id: m.repo_id.clone(),
                downloads: m.downloads,
                likes: m.likes,
                task_tags,
                created_at_secs,
                offered_quant: crate::model::huggingface::offered_quant(
                    m.siblings.iter().map(|s| s.rfilename.as_str()),
                ),
            });
        }

        // Decide trust for every model we know an origin for — from this feed
        // where it appears, and by asking the origin directly where it does not.
        promote_trust_for_known_sources(
            &self.shared_state,
            &self.client,
            &entries,
            &self.asked,
            None,
        )
        .await;

        // Publish the new snapshot.
        let snapshot = HfTrendingSnapshot {
            entries,
            fetched_at: chrono::Utc::now().timestamp(),
        };
        let count = snapshot.entries.len();
        self.shared_state
            .models
            .hf_trending_cache
            .store(Arc::new(snapshot));
        Ok(count)
    }

    /// What people run (#389 (b)), read once a day (`popular::REFRESH_EVERY_SECS`):
    /// the list (`popular::HF_POPULAR_URL`), its bases (`popular::choose`) and a
    /// file for each, from the first of a base's uploads that has one. A base
    /// whose upload is unchanged keeps the file found before — names do not
    /// move. Saved, so a restart has it at once. Not offline, not on a metered
    /// connection: it is something this node does on its own.
    async fn refresh_popular_if_due(&self) -> Result<(), PollError> {
        let state = &self.shared_state;
        let now = chrono::Utc::now().timestamp();
        if !state.models.hf_popular.load().due(now)
            || state
                .credits
                .offline_mode
                .load(std::sync::atomic::Ordering::Relaxed)
            || state.metered_hold().await
        {
            return Ok(());
        }
        let popular = crate::model::huggingface::popular::HF_POPULAR_URL;
        let most = crate::model::huggingface::popular::MOST_LIST_BYTES;
        let bytes = get_capped(&self.list_client, popular, most).await?;
        let listed: Vec<crate::model::huggingface::popular::ListedRepo> =
            serde_json::from_slice(&bytes).map_err(|e| {
                PollError::Other(SwarmError::Internal(format!(
                    "HfWatcher what people run, decode: {e}"
                )))
            })?;
        let held: std::collections::HashSet<String> = state
            .models
            .hf_sources
            .iter()
            .map(|e| e.value().repo_id.to_ascii_lowercase())
            .collect();
        let mut bases = crate::model::huggingface::popular::choose(
            &listed,
            &|arch: &str| {
                crate::inference::model_arch::ModelArch::from_gguf_arch(arch).is_supported()
            },
            &|repo: &str| held.contains(&repo.to_ascii_lowercase()),
            now,
        );
        let before = state.models.hf_popular.load_full();
        for base in &mut bases {
            if let Some(known) = before.carried_for(base) {
                base.repo_id = known.repo_id.clone();
                base.filename = known.filename.clone();
                base.model_id = known.model_id.clone();
                continue;
            }
            self.resolve_upload(base, &before.passed_over).await;
        }
        bases.retain(|b| !b.model_id.is_empty());
        let snapshot = crate::model::huggingface::popular::PopularSnapshot {
            bases,
            fetched_at: now,
            passed_over: before.passed_over.clone(),
        };
        if let Err(e) = state.db.put_json(
            crate::model::huggingface::popular::POPULAR_TREE,
            crate::model::huggingface::popular::POPULAR_KEY,
            &snapshot,
        ) {
            tracing::warn!(error = %e, "HfWatcher: what people run was not saved — read again after a restart");
        }
        tracing::info!(
            bases = snapshot.bases.len(),
            models = ?snapshot.bases.iter().map(|b| b.model_id.as_str()).collect::<Vec<_>>(),
            "HfWatcher: what people run, read"
        );
        state.models.hf_popular.store(Arc::new(snapshot));
        Ok(())
    }

    /// Keep the models people run trusted ([`keep_trusted`]), and register those
    /// the swarm has not heard of ([`crate::model::huggingface::popular::register_without_parts`])
    /// — at most `popular::MOST_REGISTERED_A_DAY` a day, once this node has been
    /// up `popular::REGISTER_AFTER_UPTIME`, so the swarm's own manifests arrive
    /// first. Nothing while the reading is stale. Cheap once all are known.
    async fn keep_popular_models(&self) {
        use crate::model::huggingface::popular::{
            register_without_parts, NotRegistered, MOST_REGISTERED_A_DAY, REGISTER_AFTER_UPTIME,
        };
        let state = &self.shared_state;
        let snapshot = state.models.hf_popular.load_full();
        let now = chrono::Utc::now().timestamp();
        if !snapshot.fresh(now) {
            return;
        }
        let mut woke = false;
        for base in &snapshot.bases {
            let mid = crate::types::ModelId(base.model_id.clone());
            if state.model_registry.get_manifest(&mid).is_none() {
                if self.started.elapsed() < REGISTER_AFTER_UPTIME
                    || state
                        .credits
                        .offline_mode
                        .load(std::sync::atomic::Ordering::Relaxed)
                    || state.metered_hold().await
                {
                    continue;
                }
                {
                    let mut day = self.registered_today.lock();
                    if day.0 != now / 86_400 {
                        *day = (now / 86_400, 0);
                    }
                    if day.1 >= MOST_REGISTERED_A_DAY {
                        continue;
                    }
                    day.1 += 1;
                }
                match register_without_parts(state, &self.network_tx, &base.repo_id, &base.filename)
                    .await
                {
                    Ok(registered) => tracing::info!(
                        model = %registered,
                        base = %base.base,
                        downloads = base.downloads,
                        "HfWatcher: registered a model people run"
                    ),
                    Err(NotRegistered::PassOver(e)) => {
                        tracing::warn!(model = %mid, repo = %base.repo_id, file = %base.filename, error = %e, "HfWatcher: this build cannot hold a model people run from this upload — its next upload is tried");
                        self.pass_over(base).await;
                        continue;
                    }
                    Err(NotRegistered::Failed(e)) => {
                        tracing::warn!(model = %mid, repo = %base.repo_id, error = %e, "HfWatcher: a model people run was not registered");
                        continue;
                    }
                }
            }
            woke |= keep_trusted(state, &mid);
        }
        if woke {
            state.models.auto_manage_notify.notify_one();
        }
    }

    /// Point `base` at the first of its uploads, best first, with a file the
    /// swarm holds (`popular::pick_file_of`) that was not passed over. Left
    /// unresolved (an empty `model_id`) when none has one.
    async fn resolve_upload(
        &self,
        base: &mut crate::model::huggingface::popular::PopularBase,
        passed_over: &[crate::model::huggingface::popular::PassedOver],
    ) {
        for upload in base.uploads.clone() {
            let Some(files) = self.repo_files(&upload).await else {
                continue;
            };
            if let Some(file) = crate::model::huggingface::popular::pick_file_of(
                &upload,
                &files,
                base.parameters,
                passed_over,
            ) {
                base.model_id = crate::model::canonical::model_id_for_gguf_filename(&file);
                base.repo_id = upload;
                base.filename = file;
                return;
            }
        }
    }

    /// `base`'s file cannot be held (`NotRegistered::PassOver`): never pick it
    /// again, and point the base at its next upload now — the next pass
    /// registers that one — instead of failing on this file every day. Saved,
    /// so a restart does not ask the file again.
    async fn pass_over(&self, base: &crate::model::huggingface::popular::PopularBase) {
        let state = &self.shared_state;
        let mut next = (*state.models.hf_popular.load_full()).clone();
        next.pass_over(&base.repo_id, &base.filename);
        let passed_over = next.passed_over.clone();
        if let Some(held) = next.bases.iter_mut().find(|b| b.base == base.base) {
            self.resolve_upload(held, &passed_over).await;
            if !held.model_id.is_empty() {
                tracing::info!(base = %held.base, repo = %held.repo_id, file = %held.filename, "HfWatcher: a model people run moved to its next upload");
            }
        }
        next.bases.retain(|b| !b.model_id.is_empty());
        if let Err(e) = state.db.put_json(
            crate::model::huggingface::popular::POPULAR_TREE,
            crate::model::huggingface::popular::POPULAR_KEY,
            &next,
        ) {
            tracing::warn!(error = %e, "HfWatcher: a passed-over upload was not saved — asked again after a restart");
        }
        state.models.hf_popular.store(Arc::new(next));
    }

    /// A repo's file names, or `None` on any failure.
    async fn repo_files(&self, repo_id: &str) -> Option<Vec<String>> {
        crate::model::huggingface::validate_hf_repo_id(repo_id).ok()?;
        let url = format!("https://huggingface.co/api/models/{repo_id}");
        let bytes = get_capped(&self.client, &url, 4 * 1024 * 1024).await.ok()?;
        let model: HfApiModel = serde_json::from_slice(&bytes).ok()?;
        Some(model.siblings.into_iter().map(|s| s.rfilename).collect())
    }
}

/// GET `url`, its body capped at `most` bytes as it arrives — a server
/// answering more is refused before more is read. A 429 is `RateLimited`
/// with HuggingFace's `Retry-After`.
pub(super) async fn get_capped(
    client: &reqwest::Client,
    url: &str,
    most: usize,
) -> Result<Vec<u8>, PollError> {
    let mut resp = client.get(url).send().await.map_err(|e| {
        let why = crate::http::why_it_failed(&e);
        PollError::Other(SwarmError::Internal(format!("HfWatcher fetch: {why}")))
    })?;
    if resp.status() == reqwest::StatusCode::TOO_MANY_REQUESTS {
        let retry_after_secs = resp
            .headers()
            .get(reqwest::header::RETRY_AFTER)
            .and_then(|v| v.to_str().ok())
            .and_then(crate::model::huggingface::parse_retry_after)
            .unwrap_or(HF_WATCHER_BASE_BACKOFF_SECS);
        return Err(PollError::RateLimited { retry_after_secs });
    }
    if !resp.status().is_success() {
        return Err(PollError::Other(SwarmError::Internal(format!(
            "HfWatcher status {}",
            resp.status()
        ))));
    }
    let too_large = |n: usize| {
        PollError::Other(SwarmError::Internal(format!(
            "HfWatcher response too large (over {most} bytes, {n} read)"
        )))
    };
    if resp.content_length().is_some_and(|n| n > most as u64) {
        return Err(too_large(0));
    }
    let mut body = Vec::new();
    while let Some(chunk) = resp
        .chunk()
        .await
        .map_err(|e| PollError::Other(SwarmError::Internal(format!("HfWatcher body: {e}"))))?
    {
        if body.len() + chunk.len() > most {
            return Err(too_large(body.len() + chunk.len()));
        }
        body.extend_from_slice(&chunk);
    }
    Ok(body)
}

/// A model people run is trusted for the download pass (`DemandVerified`)
/// whatever its strikes (`should_auto_promote`): those count promotions that
/// drew no request HERE, and while the swarm is small, people outside it are
/// the evidence (#389). Never over an owner's pin. True when it changed.
fn keep_trusted(state: &SharedState, model_id: &crate::types::ModelId) -> bool {
    let mut entry = state
        .models
        .model_trust
        .entry(model_id.clone())
        .or_insert_with(crate::types::ModelTrustInfo::new_discovered);
    if entry.pinned_by_user || entry.trust_level >= crate::types::ModelTrustLevel::DemandVerified {
        return false;
    }
    entry.trust_level = crate::types::ModelTrustLevel::DemandVerified;
    entry.last_auto_promoted_at = Some(chrono::Utc::now());
    let value = entry.value().clone();
    drop(entry);
    if let Err(e) = state.db.put_json("model_trust", &model_id.0, &value) {
        tracing::warn!(model = %model_id, error = %e, "HfWatcher: trust for a model people run not saved");
    }
    true
}

/// Infer a small set of capability tags from HF metadata. Stable tokens
/// the frontend can localise via `wishlist.task.<tag>` keys (added with
/// the rest of the wishlist i18n; this returns the bare token). `vision` only
/// for a model whose pictures this build reads: HuggingFace files every Qwen 3.5
/// under pictures, and here it is read as text only.
pub(super) fn infer_task_tags(
    repo_id: &str,
    tags: &[String],
    pipeline_tag: Option<&str>,
) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    // A repo's name says as much as its tags, and an upload may carry none.
    let lower: Vec<String> = tags
        .iter()
        .map(|t| t.to_lowercase())
        .chain(std::iter::once(repo_id.to_lowercase()))
        .collect();
    let pl = pipeline_tag.unwrap_or("").to_lowercase();

    let has = |needles: &[&str]| -> bool {
        lower.iter().any(|t| needles.iter().any(|n| t.contains(n)))
            || needles.iter().any(|n| pl.contains(n))
    };

    if has(&["chat", "instruct", "instruction"]) {
        out.push("chat".to_string());
    }
    if has(&["code", "coder", "starcoder", "deepseek-coder"]) {
        out.push("code".to_string());
    }
    if crate::daemon::state::pictures::reads_pictures_by_name(repo_id) {
        out.push("vision".to_string());
    }
    if has(&["multilingual", "translation"]) {
        out.push("multilingual".to_string());
    }
    if has(&["reasoning", "math", "logic"]) {
        out.push("reasoning".to_string());
    }
    // Default fallback — always at least one tag so the UI has something
    // to render.
    if out.is_empty() {
        out.push("chat".to_string());
    }
    out
}

/// R134: check whether HfWatcher is allowed to auto-promote a model
/// given its prior strike count. Returns `true` if either we've never
/// auto-promoted before, or the cooldown after the last attempt has
/// elapsed AND we haven't exceeded `MAX_AUTO_PROMOTION_FAILURES`.
pub(crate) fn should_auto_promote(trust: &crate::types::ModelTrustInfo) -> bool {
    if trust.pinned_by_user {
        return false; // user already has authority; don't touch
    }
    if !matches!(trust.trust_level, crate::types::ModelTrustLevel::Discovered) {
        return false; // only Discovered is eligible for auto-promotion
    }
    if trust.failed_promotions >= MAX_AUTO_PROMOTION_FAILURES {
        return false; // give up on this model — user pin only from here
    }
    if trust.failed_promotions == 0 {
        return true; // first attempt or never been auto-promoted
    }
    // Linear back-off: each strike extends the cooldown by BASE_DAYS
    // up to the MAX cap.
    let cooldown_days = (FAILED_PROMOTION_COOLDOWN_BASE_DAYS * trust.failed_promotions as i64)
        .min(FAILED_PROMOTION_COOLDOWN_MAX_DAYS);
    match trust.last_auto_promoted_at {
        Some(t) => (chrono::Utc::now() - t).num_days() >= cooldown_days,
        None => true,
    }
}

/// Walk the local model_trust map and promote any `Discovered` entry
/// whose HF repo_id appears in the trending list with downloads above
/// the threshold AND age above the gate. Idempotent — re-running this
/// is safe.
///
/// R134: skips models in cooldown after one or more failed promotions
/// (auto-promoted but the model never attracted real swarm requests
/// during the inactivity window — see `should_auto_promote`).
/// Decide trust for every model we know an origin for — from the trending
/// feed when it is there, and by **asking the origin directly** when it is not.
///
/// **Trending membership is a discovery signal, not a verification one, and
/// conflating the two left a hole.** Promotion used to require the repo to
/// appear in the current trending snapshot, so a model that someone
/// deliberately seeded onto the swarm could never be promoted, and every peer
/// on auto-manage therefore declined to help host it — `AutoShardManager: no
/// candidate shards to download` with budget to spare, for ever. Measured
/// 2026-08-31: a 16-shard model seeded with `peer_fair_share` sat at 1/16
/// shards with one holder while six peers with auto-manage enabled ignored it,
/// because a two-year-old 14B is not "trending" and never will be.
///
/// The thresholds are unchanged and are what makes this safe: a peer's
/// manifest cannot make this node download anything. It can only make us ASK
/// HuggingFace about a repo, and we act only on what HuggingFace itself
/// reports — downloads over the bar for that publisher, and old enough to
/// defeat a download pump. That is the same evidence the trending path uses,
/// obtained the same way, about a repo we were told about rather than one that
/// happened to be popular this week. Peer agreement still proves nothing; the
/// origin does (see `origin_verified`, gotcha #382).
///
/// Which origins are asked, and how many, is `origins_to_ask`'s answer over
/// `asked` (when each was last asked); `fresh_within` asks only about those
/// not asked within it (a wake, between polls). A model promoted wakes the
/// download pass, which would otherwise wait out its interval. Returns how many
/// were promoted.
async fn promote_trust_for_known_sources(
    state: &SharedState,
    client: &reqwest::Client,
    entries: &[HfTrendingEntry],
    asked: &parking_lot::Mutex<HashMap<crate::types::ModelId, Instant>>,
    fresh_within: Option<Duration>,
) -> usize {
    let by_repo: HashMap<&str, &HfTrendingEntry> =
        entries.iter().map(|e| (e.repo_id.as_str(), e)).collect();

    // Snapshot first: holding a DashMap iterator across an await would keep a
    // shard of the map locked for the length of an HTTP request.
    let sources: Vec<(crate::types::ModelId, String)> = state
        .models
        .hf_sources
        .iter()
        .map(|e| (e.key().clone(), e.value().repo_id.clone()))
        .collect();

    let mut promoted = 0usize;
    let mut not_in_the_feed = Vec::new();
    for (model_id, repo_id) in sources {
        if already_trusted_enough(state, &model_id) {
            continue;
        }
        match by_repo.get(repo_id.as_str()) {
            Some(e) => {
                promoted += usize::from(apply_trust_promotion(
                    state,
                    &model_id,
                    &repo_id,
                    e.downloads,
                    e.created_at_secs,
                ));
            }
            None => not_in_the_feed.push((model_id, repo_id)),
        }
    }
    let due = {
        let mut asked = asked.lock();
        // Forget what is no longer a candidate, so the map stays as small
        // as `hf_sources` (itself capped).
        let candidates: std::collections::HashSet<&crate::types::ModelId> =
            not_in_the_feed.iter().map(|(m, _)| m).collect();
        asked.retain(|m, _| candidates.contains(m));
        origins_to_ask(not_in_the_feed, &asked, Instant::now(), fresh_within)
    };
    for (model_id, repo_id) in due {
        asked.lock().insert(model_id.clone(), Instant::now());
        if let Some((downloads, created_at_secs)) = fetch_repo_stats(client, &repo_id).await {
            promoted += usize::from(apply_trust_promotion(
                state,
                &model_id,
                &repo_id,
                downloads,
                created_at_secs,
            ));
        }
    }
    if promoted > 0 {
        state.models.auto_manage_notify.notify_one();
    }
    promoted
}

/// Which of `candidates` (models with an origin, untrusted, not in the feed)
/// to ask HuggingFace about now: those never asked first, then the longest
/// since, at most `MAX_ORIGIN_TRUST_PROBES_PER_TICK` — so a backlog past the
/// cap is worked through instead of the same few being asked every poll (the
/// map's iteration order decided that before 2026-10-25). With `fresh_within`,
/// only those not asked within it.
fn origins_to_ask(
    mut candidates: Vec<(crate::types::ModelId, String)>,
    asked: &HashMap<crate::types::ModelId, Instant>,
    now: Instant,
    fresh_within: Option<Duration>,
) -> Vec<(crate::types::ModelId, String)> {
    if let Some(within) = fresh_within {
        candidates.retain(|(m, _)| {
            asked
                .get(m)
                .is_none_or(|t| now.saturating_duration_since(*t) >= within)
        });
    }
    candidates.sort_by_key(|(m, _)| asked.get(m).copied());
    candidates.truncate(MAX_ORIGIN_TRUST_PROBES_PER_TICK);
    candidates
}

/// Ask HuggingFace about one repo: downloads and creation time, the two
/// figures the trust thresholds are expressed in. `None` on any failure —
/// an unreachable origin is not evidence of anything, so the model simply
/// keeps whatever trust it already had.
///
/// `repo_id` can be a peer's claim (`hf_sources` takes origin claims from
/// gossip), so it is checked like every other HuggingFace URL before one is
/// built from it.
async fn fetch_repo_stats(client: &reqwest::Client, repo_id: &str) -> Option<(u64, i64)> {
    if let Err(e) = super::validate_hf_repo_id(repo_id) {
        tracing::debug!(repo = %repo_id, error = %e, "HfWatcher: not asking about a malformed repo id");
        return None;
    }
    let url = format!("https://huggingface.co/api/models/{repo_id}");
    let resp = client.get(&url).send().await.ok()?;
    if !resp.status().is_success() {
        tracing::debug!(repo = %repo_id, status = %resp.status(), "HfWatcher: origin lookup failed");
        return None;
    }
    let m: HfApiModel = resp.json().await.ok()?;
    Some((m.downloads, m.created_at_secs()))
}

/// Apply the trust thresholds to ONE model whose origin statistics we have,
/// wherever they came from. Idempotent. True when it promoted the model.
fn apply_trust_promotion(
    state: &SharedState,
    model_id: &crate::types::ModelId,
    repo_id: &str,
    downloads: u64,
    created_at_secs: i64,
) -> bool {
    let now = chrono::Utc::now().timestamp();
    if downloads < min_downloads_for_repo(repo_id) {
        return false;
    }
    if created_at_secs > 0 && (now - created_at_secs) < MIN_AGE_FOR_TRUST_HOURS * 3600 {
        return false;
    }
    // Promote — only if currently Discovered (don't override an
    // explicit user pin, and don't downgrade higher trust) AND
    // the anti-gaming cooldown allows it.
    let mut upgraded = false;
    let mut cooldown_skip = false;
    state
        .models
        .model_trust
        .entry(model_id.clone())
        .and_modify(|t| {
            if !should_auto_promote(t) {
                if matches!(t.trust_level, crate::types::ModelTrustLevel::Discovered)
                    && t.failed_promotions > 0
                {
                    cooldown_skip = true;
                }
                return;
            }
            t.trust_level = crate::types::ModelTrustLevel::DemandVerified;
            t.last_auto_promoted_at = Some(chrono::Utc::now());
            upgraded = true;
        })
        .or_insert_with(|| {
            upgraded = true;
            let mut info = crate::types::ModelTrustInfo::new_discovered();
            info.trust_level = crate::types::ModelTrustLevel::DemandVerified;
            info.last_auto_promoted_at = Some(chrono::Utc::now());
            info
        });
    if upgraded {
        tracing::info!(
            model = %model_id,
            repo = %repo_id,
            downloads,
            "HfWatcher: promoted to DemandVerified"
        );
    } else if cooldown_skip {
        tracing::debug!(
            model = %model_id,
            repo = %repo_id,
            "HfWatcher: re-promotion blocked by failed-promotion cooldown"
        );
    }
    upgraded
}

/// Does this model already sit at or above `DemandVerified`? Used to avoid
/// asking HuggingFace about a repo whose answer cannot change anything.
fn already_trusted_enough(state: &SharedState, model_id: &crate::types::ModelId) -> bool {
    state
        .models
        .model_trust
        .get(model_id)
        .map(|t| t.trust_level >= crate::types::ModelTrustLevel::DemandVerified)
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A computer short of the parts it needs to use the swarm polls 3 s after
    /// its start, one that shares waits out its start (2026-12-21).
    #[test]
    fn a_newcomers_watcher_polls_soon_after_the_start() {
        assert_eq!(startup_delay(2), Duration::from_secs(3));
        assert_eq!(startup_delay(1), Duration::from_secs(3));
        assert_eq!(startup_delay(0), Duration::from_secs(30));
    }

    #[test]
    fn task_tag_inference_basics() {
        let tags = vec!["text-generation".into(), "instruct".into()];
        let out = infer_task_tags("someone/model-GGUF", &tags, Some("text-generation"));
        assert!(out.contains(&"chat".to_string()));
    }

    #[test]
    fn task_tag_code_detection() {
        let tags = vec!["code".into(), "starcoder".into()];
        let out = infer_task_tags("someone/model-GGUF", &tags, Some("text-generation"));
        assert!(out.contains(&"code".to_string()));
    }

    #[test]
    fn task_tag_default_fallback() {
        let tags: Vec<String> = vec![];
        let out = infer_task_tags("someone/model-GGUF", &tags, Some("text-generation"));
        assert!(out.contains(&"chat".to_string()));
    }

    #[test]
    fn a_model_is_tagged_vision_only_where_its_pictures_are_read_here() {
        let tags = vec!["multimodal".into(), "image-text".into()];
        for (repo, reads) in [
            ("ggml-org/gemma-3-4b-it-GGUF", true),
            ("unsloth/Qwen3.5-9B-GGUF", false),
        ] {
            let out = infer_task_tags(repo, &tags, Some("image-text-to-text"));
            assert_eq!(out.contains(&"vision".to_string()), reads, "{repo}");
        }
    }

    #[test]
    fn snapshot_serialises() {
        let snap = HfTrendingSnapshot::default();
        let json = serde_json::to_value(&snap).unwrap();
        assert_eq!(json["fetched_at"], 0);
        assert!(json["entries"].is_array());
    }

    /// R134: virgin entry is always eligible for auto-promotion — no
    /// previous strikes, no cooldown.
    #[test]
    fn should_auto_promote_virgin_discovered() {
        let info = crate::types::ModelTrustInfo::new_discovered();
        assert!(should_auto_promote(&info));
    }

    /// R134: user-pinned models are never auto-promoted (user already has
    /// the trust level they want).
    #[test]
    fn should_auto_promote_skips_pinned() {
        let mut info = crate::types::ModelTrustInfo::new_pinned();
        info.trust_level = crate::types::ModelTrustLevel::Discovered;
        assert!(!should_auto_promote(&info));
    }

    /// R134: once the failure cap is hit, no further auto-promotion fires.
    #[test]
    fn should_auto_promote_blocks_at_failure_cap() {
        let mut info = crate::types::ModelTrustInfo::new_discovered();
        info.failed_promotions = MAX_AUTO_PROMOTION_FAILURES;
        info.last_auto_promoted_at = Some(chrono::Utc::now() - chrono::Duration::days(365));
        assert!(!should_auto_promote(&info));
    }

    /// R134: one strike → 7-day cooldown. Within the window: blocked.
    #[test]
    fn should_auto_promote_respects_cooldown() {
        let mut info = crate::types::ModelTrustInfo::new_discovered();
        info.failed_promotions = 1;
        info.last_auto_promoted_at = Some(chrono::Utc::now() - chrono::Duration::days(3));
        assert!(!should_auto_promote(&info), "3 days < 7-day cooldown");

        info.last_auto_promoted_at = Some(chrono::Utc::now() - chrono::Duration::days(10));
        assert!(
            should_auto_promote(&info),
            "past 7-day cooldown is eligible"
        );
    }

    /// R134: cooldown grows with each strike — `BASE_DAYS * failed_promotions`.
    #[test]
    fn should_auto_promote_cooldown_grows_with_strikes() {
        let mut info = crate::types::ModelTrustInfo::new_discovered();
        info.failed_promotions = 3; // 21-day cooldown expected
        info.last_auto_promoted_at = Some(chrono::Utc::now() - chrono::Duration::days(20));
        assert!(!should_auto_promote(&info), "20d < 3*7=21d cooldown");

        info.last_auto_promoted_at = Some(chrono::Utc::now() - chrono::Duration::days(22));
        assert!(should_auto_promote(&info));
    }

    /// R134: auto-promoted model that decays with 0 requests bumps the
    /// strike count via `maybe_decay`.
    #[test]
    fn maybe_decay_bumps_strikes_on_auto_promoted_zero_requests() {
        let mut info = crate::types::ModelTrustInfo::new_discovered();
        info.trust_level = crate::types::ModelTrustLevel::DemandVerified;
        info.last_auto_promoted_at = Some(chrono::Utc::now() - chrono::Duration::days(8));
        info.first_seen = chrono::Utc::now() - chrono::Duration::days(8);
        info.total_requests = 0;
        info.maybe_decay();
        assert_eq!(info.trust_level, crate::types::ModelTrustLevel::Discovered);
        assert_eq!(info.failed_promotions, 1);
    }

    /// R134: model that earned real requests, then decayed, does NOT
    /// take the strike — `record_request` already cleared the counter.
    #[test]
    fn maybe_decay_no_strike_when_real_usage() {
        let mut info = crate::types::ModelTrustInfo::new_discovered();
        info.trust_level = crate::types::ModelTrustLevel::DemandVerified;
        info.last_auto_promoted_at = Some(chrono::Utc::now() - chrono::Duration::days(30));
        info.total_requests = 50;
        info.last_request_at = Some(chrono::Utc::now() - chrono::Duration::days(8));
        // failed_promotions stays at 0 because record_request was called.
        info.maybe_decay();
        assert_eq!(info.trust_level, crate::types::ModelTrustLevel::Discovered);
        assert_eq!(info.failed_promotions, 0);
    }

    /// Trusted publishers get the 10× lower threshold.
    #[test]
    fn min_downloads_threshold_trusted_publisher() {
        assert_eq!(
            min_downloads_for_repo("bartowski/Mistral-7B-Instruct-v0.3-GGUF"),
            MIN_DOWNLOADS_FOR_TRUST_TRUSTED
        );
        assert_eq!(
            min_downloads_for_repo("Qwen/Qwen2.5-7B-Instruct-GGUF"),
            MIN_DOWNLOADS_FOR_TRUST_TRUSTED
        );
        // Case-insensitive match
        assert_eq!(
            min_downloads_for_repo("UNSLOTH/Phi-3-mini-4k-instruct-GGUF"),
            MIN_DOWNLOADS_FOR_TRUST_TRUSTED
        );
    }

    /// Unknown publishers retain the original 100k floor.
    #[test]
    fn min_downloads_threshold_unknown_publisher() {
        assert_eq!(
            min_downloads_for_repo("rando-user/some-model-GGUF"),
            MIN_DOWNLOADS_FOR_TRUST
        );
        assert_eq!(min_downloads_for_repo("no-slash"), MIN_DOWNLOADS_FOR_TRUST);
        assert_eq!(min_downloads_for_repo(""), MIN_DOWNLOADS_FOR_TRUST);
    }

    /// is_trusted_publisher mirrors the threshold helper.
    #[test]
    fn is_trusted_publisher_matches_allowlist() {
        assert!(is_trusted_publisher("meta-llama/Llama-3.1-8B-Instruct"));
        assert!(is_trusted_publisher("bartowski/anything"));
        assert!(is_trusted_publisher("Bartowski/Anything"));
        assert!(!is_trusted_publisher("random/repo"));
        assert!(!is_trusted_publisher("/no-publisher"));
    }

    /// R134: `record_request` clears strikes when real demand finally
    /// arrives — defeats permanent lockout from a one-time download spike.
    #[test]
    fn record_request_clears_strikes() {
        let mut info = crate::types::ModelTrustInfo::new_discovered();
        info.failed_promotions = 2;
        info.record_request();
        assert_eq!(info.failed_promotions, 0);
        assert_eq!(info.total_requests, 1);
    }

    /// The origins asked about: never-asked first, then the longest since,
    /// at most the per-tick cap — and a wake (`fresh_within`) asks only about
    /// those not asked within it, so a model seeded between polls is asked at
    /// once and a backlog past the cap is worked through, not the same few.
    #[test]
    fn origins_are_asked_never_asked_first_and_a_wake_asks_only_fresh_ones() {
        let base = Instant::now();
        let now = base + Duration::from_secs(10_000);
        let ago = |secs: u64| base + Duration::from_secs(10_000 - secs);
        let id = |i: usize| crate::types::ModelId(format!("m{i}"));
        let candidates: Vec<_> = (0..12).map(|i| (id(i), format!("org/repo{i}"))).collect();
        let mut asked = HashMap::new();
        // m0..m5 asked, m0 longest ago; m6..m11 never.
        for i in 0..6 {
            asked.insert(id(i), ago(5_000 - 100 * i as u64));
        }
        let names = |v: Vec<(crate::types::ModelId, String)>| -> Vec<String> {
            v.into_iter().map(|(m, _)| m.0).collect()
        };
        let poll = names(origins_to_ask(candidates.clone(), &asked, now, None));
        assert_eq!(
            poll,
            ["m6", "m7", "m8", "m9", "m10", "m11", "m0", "m1"],
            "the never-asked come first, then the longest since"
        );
        // A wake between polls: m4 and m5 were asked within the hour, so it
        // asks the never-asked and the two longest since, not them.
        asked.insert(id(4), ago(60));
        asked.insert(id(5), ago(600));
        let wake = names(origins_to_ask(
            candidates,
            &asked,
            now,
            Some(Duration::from_secs(3600)),
        ));
        assert!(!wake.contains(&"m4".to_string()) && !wake.contains(&"m5".to_string()));
        assert_eq!(wake.len(), MAX_ORIGIN_TRUST_PROBES_PER_TICK);
        assert_eq!(&wake[..6], ["m6", "m7", "m8", "m9", "m10", "m11"]);
    }
}
