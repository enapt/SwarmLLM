use std::path::PathBuf;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use tokio::sync::{watch, RwLock};

use crate::config::UpdateConfig;
use crate::error::SwarmError;

/// Canonical GitHub repo slug used by both the daemon's UpdateChecker
/// subsystem and the standalone `swarmllm update` CLI. Single source of
/// truth — keep `swarmllm::update::SWARMLLM_GITHUB_REPO` in sync if the
/// repository moves.
pub const SWARMLLM_GITHUB_REPO: &str = "enapt/SwarmLLM";

/// How long an update-check request may go SILENT before it is given up on. It
/// was the time for the whole answer until 2026-12-28, by when the list of 30
/// releases had grown to 3 MB: a bound on the connection a computer must have,
/// and tighter with every release.
const UPDATE_CHECK_SILENT_SECS: u64 = 15;
/// And the most one takes, however it trickles.
const UPDATE_CHECK_AT_MOST_SECS: u64 = 300;
/// Releases one check asks for, newest first: about 100 KB each, nearly all of
/// it their lists of files. One is installed; the others count how far behind a
/// peer is (`UpdateState::releases_listed`), and the page's own feed names ten.
const RELEASES_ASKED_FOR: usize = 10;
/// How long the update download may go SILENT before we give up.
///
/// This was a *total* timeout of 300s, which quietly decided the minimum
/// connection speed a user needs to update at all: the GPU build is ~933 MB, so
/// finishing inside five minutes takes a sustained ~3.1 MB/s. Anyone slower
/// than that could never complete an update — it would fail at the same point
/// every time, with no indication that speed was the reason. The size cap was
/// raised to 2 GB for exactly these binaries without revisiting the clock.
///
/// Measuring silence instead bounds a download that has genuinely stalled while
/// letting a slow but healthy one finish, however long it takes.
const UPDATE_DOWNLOAD_STALL_SECS: u64 = 120;
/// Delay between daemon start and the first update check — lets the rest of
/// the node finish initializing before we touch the network.
const UPDATE_STARTUP_DELAY_SECS: u64 = 30;
/// How often a node with updates OFF looks again at whether they still are.
///
/// It slept a whole `check_interval_hours` instead, so someone who turned
/// updates on in Settings waited up to that long for anything to happen (#107's
/// residual; "Check now" was immediate, which made the wait look like a bug in
/// the setting). Nothing signals a settings save to this task, and re-reading
/// the live config is a memory read, so a short poll is the whole fix.
const UPDATE_OFF_RECHECK: std::time::Duration = std::time::Duration::from_secs(60);

/// How long the loop sleeps before re-reading its settings while updates are
/// off: the check interval, but never longer than [`UPDATE_OFF_RECHECK`].
fn sleep_while_off(interval: std::time::Duration) -> std::time::Duration {
    interval.min(UPDATE_OFF_RECHECK)
}

static UPDATE_CHECK_CLIENT: std::sync::LazyLock<reqwest::Client> = std::sync::LazyLock::new(|| {
    crate::http::build_client(|b| {
        b.user_agent(concat!("SwarmLLM/", env!("CARGO_PKG_VERSION")))
            .connect_timeout(std::time::Duration::from_secs(UPDATE_CHECK_SILENT_SECS))
            .read_timeout(std::time::Duration::from_secs(UPDATE_CHECK_SILENT_SECS))
            .timeout(std::time::Duration::from_secs(UPDATE_CHECK_AT_MOST_SECS))
    })
});

static UPDATE_DOWNLOAD_CLIENT: std::sync::LazyLock<reqwest::Client> =
    std::sync::LazyLock::new(|| {
        crate::http::build_client(|b| {
            b.user_agent(concat!("SwarmLLM/", env!("CARGO_PKG_VERSION")))
                .read_timeout(std::time::Duration::from_secs(UPDATE_DOWNLOAD_STALL_SECS))
        })
    });

/// How far this computer's clock may be from GitHub's, either way, before its
/// owner is told (#416). A peer drops a pool notice stamped more than 30 s ahead
/// of its own clock, and peers on v0.3.275 and older drop gossip past 30 s too:
/// told at 20, the owner can set the clock before either. A `Date` header is
/// whole seconds and the reading includes the request's own trip, so a reading
/// is good to a second or two.
///
/// Prior art: Bitcoin Core tells its owner when the clock is out of sync and
/// changes nothing (`node/timeoffsets.cpp`: the median of outbound peers'
/// offsets; PR #28956 stopped adjusting the clock by it); `htpdate` reads time
/// from HTTP `Date` headers. Here the one reading is GitHub's answer over HTTPS
/// — no peer can move it — and only where updates are checked at all.
const CLOCK_OFF_TELL_SECS: i64 = 20;

/// Whose `Date` the clock is read against (#674): GitHub's answer about the
/// caller's own request quota, which no cache may keep (`cache-control:
/// no-cache`) and which costs none of that quota. It was read off the release
/// list, which GitHub answers from a cache for a minute or more under the
/// OLD date and with no `Age` header: owners of computers with a correct clock
/// were told it ran 38-176 seconds fast (2026-12-22: the list 58.7 s behind
/// this address in the same second).
///
/// Prior art: `htpdate` asks with `Cache-Control: no-cache`, which GitHub's
/// cache ignores (measured), as RFC 9111 § 5.2.1 lets it; Chromium's network
/// time tracker has a time service of its own. So the ADDRESS is the one that
/// is never kept, and [`clock_ahead_of`] reads no other.
const CLOCK_PATH: &str = "/rate_limit";

/// How many seconds this computer's clock is AHEAD of the server that answered,
/// from its `Date` header (`now` read as the answer arrived) — negative when it
/// runs slow; `None` when the header is missing or unreadable, or the answer
/// may be a cache's copy: a copy keeps the date it was made with, and a correct
/// clock then reads as fast. Such an answer says how long it may be kept, or
/// carries an `Age` (RFC 9111 § 4, § 5.2.2); only one saying `no-cache` or
/// `no-store` is read.
fn clock_ahead_of(
    headers: &reqwest::header::HeaderMap,
    now: chrono::DateTime<chrono::Utc>,
) -> Option<i64> {
    let never_kept = headers
        .get_all(reqwest::header::CACHE_CONTROL)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .flat_map(|v| v.split(','))
        .any(|d| {
            matches!(
                d.trim().to_ascii_lowercase().as_str(),
                "no-cache" | "no-store"
            )
        });
    if !never_kept || headers.contains_key(reqwest::header::AGE) {
        return None;
    }
    let date = headers.get(reqwest::header::DATE)?.to_str().ok()?;
    let server = chrono::DateTime::parse_from_rfc2822(date).ok()?;
    Some(now.timestamp() - server.timestamp())
}

/// The longest request trip a clock reading is taken from. The server stamped
/// its answer somewhere inside the trip; read at the trip's midpoint, the
/// reading is off by at most half the trip plus the header's lost fraction of
/// a second — under 4 s here, against a 20 s line.
const CLOCK_READ_MAX_TRIP: std::time::Duration = std::time::Duration::from_secs(5);

/// [`clock_ahead_of`] for an answer asked for at `asked_at` that took `trip`
/// to arrive: read against the trip's MIDPOINT, and not at all when the trip
/// was longer than [`CLOCK_READ_MAX_TRIP`] — a slow answer would otherwise read
/// a correct clock as fast by its return leg. Prior art: NTP/SNTP's offset is
/// taken at the round trip's midpoint, and a sample with a long delay is the
/// one discarded (RFC 5905 § 8 clock filter, RFC 4330 § 5).
fn clock_ahead_over_trip(
    headers: &reqwest::header::HeaderMap,
    asked_at: chrono::DateTime<chrono::Utc>,
    trip: std::time::Duration,
) -> Option<i64> {
    if trip > CLOCK_READ_MAX_TRIP {
        return None;
    }
    clock_ahead_of(
        headers,
        asked_at + chrono::Duration::from_std(trip / 2).ok()?,
    )
}

/// This computer's clock against that of `api` (GitHub's API) now, seconds ahead ([`CLOCK_PATH`]).
/// `None`: no answer within [`CLOCK_READ_MAX_TRIP`], or none to read it from.
async fn clock_ahead_now(api: &str) -> Option<i64> {
    let asked_at = chrono::Utc::now();
    let asked = std::time::Instant::now();
    let answer = UPDATE_CHECK_CLIENT
        .get(format!("{api}{CLOCK_PATH}"))
        .timeout(CLOCK_READ_MAX_TRIP)
        .send()
        .await
        .ok()?;
    clock_ahead_over_trip(answer.headers(), asked_at, asked.elapsed())
}

/// What a clock reading tells the owner: only that the clock has just gone
/// [`CLOCK_OFF_TELL_SECS`] or more off — the first reading of a run, or one
/// after a reading inside the line. A clock that stays off is told once.
#[derive(Debug, PartialEq, Eq)]
enum ClockNews {
    Fast(i64),
    Slow(i64),
}

fn clock_news(before: Option<i64>, ahead: i64) -> Option<ClockNews> {
    let off = |a: i64| a.abs() >= CLOCK_OFF_TELL_SECS;
    if !off(ahead) || before.is_some_and(off) {
        return None;
    }
    Some(if ahead > 0 {
        ClockNews::Fast(ahead)
    } else {
        ClockNews::Slow(-ahead)
    })
}

/// Information about an available update.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UpdateInfo {
    pub latest_version: String,
    pub current_version: String,
    pub download_url: String,
    pub changelog: String,
    pub published_at: String,
    /// SHA256 checksum (hex) if a .sha256 sidecar asset exists.
    pub checksum_sha256: Option<String>,
    /// The `.sha256` sidecar EXACTLY as downloaded, kept because the release
    /// signature covers those bytes — `checksum_sha256` above has already been
    /// through `sidecar_hash`, and a re-serialised sidecar will not verify.
    ///
    /// `#[serde(default)]` so an `UpdateInfo` persisted by an older build still
    /// deserialises; it then arrives as `None` and the update is refused for
    /// want of a signature, which is the correct answer rather than a failure.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sidecar_body: Option<String>,
    /// Detached minisign signature over `sidecar_body`, from the
    /// `<asset>.sha256.minisig` release asset. Verified against the key
    /// compiled into this binary — see `crate::update_signature`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signature_minisig: Option<String>,
    /// The release asset this update installs, e.g.
    /// `swarmllm-linux-x86_64-cuda`. Held because the signature's trusted
    /// comment names it, and the check is what stops a genuine signature for
    /// one asset being replayed onto another.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub asset_name: Option<String>,
    /// The release's signature checked out against this build's key when the
    /// check found it (the sidecar and its `.minisig` are small, so no binary
    /// is fetched for it). Read by `SharedState::releases_known`: a tag
    /// alone is GitHub's word, and the swarm-use gate refuses computers by
    /// how far behind it they are — an unsigned or mistyped tag must not cut
    /// the swarm off (security review, 2026-11-04). `false` from an older
    /// build's saved record, until the next check.
    #[serde(default)]
    pub signature_verified: bool,
    /// Whether the update binary has been downloaded and is ready to apply.
    #[serde(default)]
    pub downloaded: bool,
    /// Whether this installation can replace its own binary at all.
    ///
    /// False for every managed install: a `.deb`/`.rpm` service runs under
    /// `ProtectSystem=strict` with only its data directory writable, and the
    /// hardened anchor unit is the same but stricter. Those are updated by the
    /// package manager or, for an anchor, by the root-run
    /// `swarmllm-update.timer` in `deploy/anchor/` — which is the correct
    /// design, not a limitation to work around. Surfaced so the dashboard can
    /// say how THIS node updates instead of offering a button that cannot work.
    #[serde(default)]
    pub self_update_supported: bool,
    /// WHY it cannot, as a stable key the dashboard translates:
    /// `packaged`, `install_dir_not_writable`, or `other`. `None` when it can.
    ///
    /// A key rather than a sentence, for the reason `error_hint_with_key`
    /// exists: the dashboard ships in 21 languages and English prose from the
    /// daemon can only ever be shown to a third of the people who read it. The
    /// key is the contract; `SelfUpdateBlocker::advice` is the same decision in
    /// English for the log and the terminal.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub self_update_blocked: Option<String>,
    /// The folder the running binary lives in — what the person has to act on
    /// when the answer is "move it somewhere you own".
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub install_dir: Option<String>,
}

/// State for the update checker, stored in SharedState.
/// redb tree holding update bookkeeping.
pub const TREE_UPDATE: &str = "update";
/// Last version the updater reported installing successfully.
pub const KEY_INSTALLED_VERSION: &str = "installed_version";

/// Compare what was last installed against what is running.
///
/// `None` when they agree, when nothing has been installed yet, or when the
/// running version is NEWER than the record (a manual upgrade, or a rollback
/// followed by a fresh install — either way not a stuck restart).
///
/// Deliberately a pure function of two strings so the comparison is testable
/// without a daemon, a disk or an update.
pub fn restart_required_for(running: &str, installed: Option<&str>) -> Option<RestartRequired> {
    let installed = installed?;
    if installed == running {
        return None;
    }
    // Only flag the case that matters: installed something, still running the
    // older image. A deliberate rollback leaves `installed` behind `running`
    // and must not nag.
    if !is_newer_version(running, installed) {
        return None;
    }
    Some(RestartRequired {
        running: running.to_string(),
        installed: installed.to_string(),
    })
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct UpdateState {
    pub update_available: Option<UpdateInfo>,
    pub last_checked: Option<String>,
    pub last_error: Option<String>,
    /// Set when a newer version was installed on disk but this process is still
    /// running an older image — i.e. the restart into it did not happen.
    ///
    /// An operator reported (2026-08-09, again 2026-08-10) believing their node
    /// had silently missed eight releases. The install path `exec`s into the new
    /// binary, which KEEPS the process id and the kernel's start time, so `ps`
    /// shows the original launch either way and cannot distinguish "updated in
    /// place" from "never restarted" (gotcha #277). Nothing else could either:
    /// the node knew what it had installed and what it was running and never
    /// compared them. This is that comparison, so the question stops needing
    /// forensics.
    pub restart_required: Option<RestartRequired>,
    /// GitHub star count, refreshed on the same pass as the release check.
    ///
    /// It rides along with the update check deliberately: same host, same
    /// HTTP client, same cadence, and the same gate — a node with updates
    /// switched Off makes no GitHub request at all, so this adds no outbound
    /// counterparty a user had not already accepted. `None` until a check has
    /// succeeded, and a failed refresh LEAVES THE PREVIOUS VALUE rather than
    /// clearing it: a number that blinks out on one rate-limited request
    /// reads as "the project lost its stars".
    #[serde(default)]
    pub github_stars: Option<u64>,
    /// The versions of the published releases the last check's list named
    /// ([`RELEASES_ASKED_FOR`], drafts left out), newest first. Read only by
    /// `SharedState::releases_known`, so "how many releases behind" counts
    /// releases that were PUBLISHED — a number never published (.263, .267)
    /// does not count. Unsigned, so it may only LOWER that count
    /// (`swarm_use::ReleasesKnown::behind`). Kept from the last check that
    /// listed any.
    #[serde(default)]
    pub releases_listed: Vec<String>,
    /// How many seconds this computer's clock was AHEAD of GitHub's at the last
    /// release check (negative: behind), read off the answer's `Date` header
    /// (`clock_ahead_of`, #416). Written only by `UpdateChecker::note_clock`;
    /// `None` until a check has read one.
    #[serde(default)]
    pub clock_ahead_secs: Option<i64>,
    /// The looks for an update that failed in a row, and what the last one met;
    /// `None` once one worked. The swarm is told (`NodeCapability::update_trouble`):
    /// a computer that stayed a release behind for hours said nothing of why.
    /// Written only by [`UpdateChecker::run`].
    #[serde(default)]
    pub trouble: Option<swarmllm_types::UpdateTrouble>,
}

/// A newer version is installed on disk than the one running.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq)]
pub struct RestartRequired {
    /// Version this process is actually running (compiled in — cannot be stale).
    pub running: String,
    /// Version the updater last reported installing successfully.
    pub installed: String,
}

/// Where to find the project's community chat.
///
/// Kept beside the update checker because both are "how this node reaches the
/// project": the repository URL comes from the manifest, and this is the one
/// piece that has nowhere else to live. Changing it changes the dashboard, and
/// the README link is maintained separately — check both.
pub const DISCORD_INVITE_URL: &str = "https://discord.gg/nq9be3u828";

/// How the file a node runs from was delivered, as far as updating it goes:
/// which release asset replaces it (#538).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Packaging {
    /// A program file of its own: the single-file download, a `.tar.gz`'s,
    /// a `.deb`'s, the Mac and Windows downloads.
    Bare,
    /// A Linux AppImage: ONE file holding the program and the libraries it
    /// needs, which the AppImage runtime mounts read-only while it runs.
    AppImage,
}

/// The file the self-updater replaces, and how it was packaged — the ONE
/// answer every update path reads: the swap, the asset asked for, the staging
/// file beside it, the restart into it, and the dashboard's Apply button
/// (`api::admin_providers::apply_update`).
///
/// **Inside an AppImage the running program is not the file to replace** (#538).
/// `current_exe` there is `$APPDIR/usr/bin/swarmllm`, on the runtime's
/// read-only mount, so swapping it fails every time; and a restart that exec'd
/// that path would start the OLD image again. The file is `$APPIMAGE`, the image
/// itself: replaced like a bare binary (one rename beside it), then exec'd, so
/// the runtime mounts the new image. Worker processes keep spawning
/// `current_exe` — the mount lives as long as the node, and it is the version
/// running.
///
/// **Both variables, and the program inside `APPDIR`.** `APPIMAGE` alone is
/// inherited: a bare binary started from a terminal that is itself an AppImage
/// (a terminal emulator shipped as one) sees that program's `APPIMAGE`, and
/// would replace THAT program's file with ours.
///
/// Prior art: electron-builder's `AppImageUpdater` (the updater Electron apps
/// shipped as AppImages use) downloads the new image, replaces the file at
/// `process.env.APPIMAGE` and relaunches it — the pattern taken here. The
/// variables are the type2 runtime's (`runtime.c`: `APPIMAGE` the image's full
/// path, `APPDIR` the mount point, or the extracted folder under
/// `--appimage-extract-and-run`, where the same answer holds).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InstallTarget {
    /// The file replaced, and exec'd after the replacement.
    pub file: PathBuf,
    pub packaging: Packaging,
}

impl InstallTarget {
    /// This process's: the AppImage it was started from, or else its own
    /// program file. Fails only where `current_exe` does.
    pub fn of_this_process() -> std::io::Result<Self> {
        let exe = crate::current_exe_path()?;
        if !cfg!(target_os = "linux") {
            return Ok(Self::bare(exe));
        }
        Ok(Self::from_parts(
            exe,
            std::env::var_os("APPIMAGE"),
            std::env::var_os("APPDIR"),
        ))
    }

    /// A program file of its own.
    pub fn bare(file: PathBuf) -> Self {
        Self {
            file,
            packaging: Packaging::Bare,
        }
    }

    /// The pure half of [`Self::of_this_process`]: the running program, and
    /// the AppImage runtime's two variables as this process received them.
    fn from_parts(
        exe: PathBuf,
        appimage: Option<std::ffi::OsString>,
        appdir: Option<std::ffi::OsString>,
    ) -> Self {
        if let (Some(image), Some(dir)) = (appimage, appdir) {
            let image = PathBuf::from(image);
            let dir = PathBuf::from(dir);
            // `exe` is the kernel's path, every link resolved; the runtime
            // builds `APPDIR` from `TMPDIR` as given (`runtime.c`), so a TMPDIR
            // that is a link never prefixes it. Both are compared resolved; a
            // path that is not there stays as named. (`APPIMAGE` is
            // `readlink("/proc/self/exe")`, resolved already.) macOS's temp
            // folder is such a link (`/var` → `/private/var`): resolving one
            // side only read a program inside the mount as outside it.
            let resolved = |p: &std::path::Path| std::fs::canonicalize(p).ok();
            let dir = resolved(&dir).unwrap_or(dir);
            let inside = resolved(&exe).unwrap_or_else(|| exe.clone());
            // A mount point is an absolute folder below the root; `/` would
            // hold every program on the machine.
            let a_mount = dir.is_absolute() && dir.parent().is_some();
            if image.is_absolute() && a_mount && inside.starts_with(&dir) {
                return Self {
                    file: image,
                    packaging: Packaging::AppImage,
                };
            }
        }
        Self::bare(exe)
    }
}

/// Performs update checks against the GitHub releases API.
pub struct UpdateChecker {
    config: UpdateConfig,
    /// GitHub repo in "owner/repo" format (e.g. "enapt/SwarmLLM").
    repo: String,
    /// The file an update replaces and how it was packaged — never re-derived
    /// from `current_exe` (`InstallTarget`).
    target: InstallTarget,
    /// Shared update state.
    state: Arc<RwLock<UpdateState>>,
    /// Dashboard signal sender for update notifications.
    dashboard_tx: tokio::sync::broadcast::Sender<crate::daemon::state::DashboardSignal>,
    /// Present only when running inside the daemon. The standalone
    /// `swarmllm update` CLI has no node to drain, so it stays `None`.
    shared: Option<Arc<crate::daemon::SharedState>>,
    /// The key releases must be signed by, when it is not the one compiled in.
    ///
    /// `#[cfg(test)]` — the field does not exist in a shipped binary, so there
    /// is no configuration, environment variable or API that can point a real
    /// node at a different signing key. Tests need it because the download and
    /// apply paths now refuse an unsigned release, and the key in
    /// `release_pubkey.txt` is the maintainer's, not something a checkout can
    /// sign with.
    #[cfg(test)]
    release_key_override: Option<minisign_verify::PublicKey>,
    /// Where a test's stand-in for GitHub's hosts answers ([`Self::github`]).
    #[cfg(test)]
    github_at: Option<String>,
    /// GitHub's API asked not to be asked again before this
    /// ([`asked_to_stay_away_for`]); the release page is read instead.
    api_shut_until: std::sync::Mutex<Option<std::time::Instant>>,
    /// What a check that got no list met, in the swarm's words
    /// (`UpdateTrouble::met`), until the loop has told it.
    met: std::sync::Mutex<Option<String>>,
}

/// GitHub release API response (subset of fields we need).
#[derive(Debug, Deserialize)]
struct GitHubRelease {
    tag_name: String,
    body: Option<String>,
    published_at: Option<String>,
    assets: Vec<GitHubAsset>,
    /// Pre-release flag (alpha/beta/rc). `/releases/latest` never returns these,
    /// which is why we list `/releases` and filter by mode instead.
    #[serde(default)]
    prerelease: bool,
    /// Draft releases are only visible to authenticated requests; filtered out
    /// defensively so an unpublished release is never selected.
    #[serde(default)]
    draft: bool,
    /// Read from the release page's feed, which names no files: those asked for
    /// here are this computer's, by the names every release gives them.
    #[serde(skip)]
    from_the_page: bool,
}

#[derive(Debug, Deserialize)]
struct GitHubAsset {
    name: String,
    browser_download_url: String,
}

/// The single answer to "was this release published by us?".
///
/// Both the download and the apply path call it, and `apply_update` takes the
/// whole `UpdateInfo` so neither can be reached without the material this
/// needs. Everything it can refuse is refused the same way — a release that is
/// unsigned, signed by another key, or signed for a different artifact is not
/// installable, and this build says which.
///
/// `SwarmError::Validation` matches what the rest of this path already returns
/// for a refused release (the SSRF check, the size cap, a missing sidecar);
/// nothing here is an internal fault or an upstream one.
fn verify_release_authenticity_with(
    key: &minisign_verify::PublicKey,
    info: &UpdateInfo,
) -> Result<(), SwarmError> {
    let Some(asset_name) = info.asset_name.as_deref() else {
        return Err(SwarmError::Validation(
            "Update rejected: this release record predates signature checking. \
             Run an update check again to re-fetch it."
                .to_string(),
        ));
    };
    let Some(sidecar) = info.sidecar_body.as_deref() else {
        return Err(SwarmError::Validation(format!(
            "Update rejected: no {asset_name}.sha256 checksum file was published with this release."
        )));
    };
    let Some(signature) = info.signature_minisig.as_deref() else {
        return Err(SwarmError::Validation(format!(
            "Update rejected: this release is not signed — {asset_name}.sha256.minisig is missing. \
             Install it by hand if you trust it, or wait for a signed release."
        )));
    };

    crate::update_signature::verify_release_sidecar_with(
        key,
        sidecar.as_bytes(),
        signature,
        asset_name,
        &info.latest_version,
    )
    .map_err(|e| SwarmError::Validation(format!("Update rejected: {e}")))?;

    tracing::info!(
        asset = %asset_name,
        version = %info.latest_version,
        "Release signature verified (minisign)"
    );
    Ok(())
}

/// Fetch a small text asset (a `.sha256` sidecar or its `.minisig`) from a
/// release, by exact asset name.
///
/// Returns the body **verbatim** — no trimming. A detached signature covers
/// the bytes as published, so the caller decides what may be normalised and
/// what may not.
///
/// A missing asset and a failed fetch both answer `None`, deliberately: the
/// only caller treats an unverifiable release as one it will not install, and
/// there is no useful difference between "the maintainer did not sign this"
/// and "we could not read the signature" at that decision.
async fn fetch_release_text(assets: &[GitHubAsset], want: &str) -> Option<String> {
    let asset = assets.iter().find(|a| a.name == want)?;
    match answer_of(&asset.browser_download_url, FILE_AT_MOST_BYTES).await {
        Ok(bytes) => String::from_utf8(bytes).ok(),
        Err(e) => {
            tracing::debug!(asset = %want, error = %e, "release asset fetch failed");
            None
        }
    }
}

/// An update held from an earlier check that is newer than `newest_published`
/// — the newest release the check finds now — was WITHDRAWN (.199): it is no
/// longer offered, nor the newest release this node judges peers by
/// (`swarm_use::releases_known`; security review, 2026-11-04). It stayed until
/// a restart.
fn forget_a_withdrawn_update(state: &mut UpdateState, newest_published: &str) {
    if state
        .update_available
        .as_ref()
        .is_some_and(|held| is_newer_version(newest_published, &held.latest_version))
    {
        state.update_available = None;
    }
}

/// The releases the page's feed (`releases.atom`) names, newest version first:
/// each one's tag, and when it was last changed. Only a tag that is a version is
/// kept, and nothing is read from the notes, which are HTML and name others.
fn releases_in_the_feed(feed: &str) -> Vec<(String, Option<String>)> {
    fn between<'a>(text: &'a str, from: &str, to: &str) -> Option<&'a str> {
        text.split_once(from)?.1.split_once(to).map(|(it, _)| it)
    }
    let mut found: Vec<(String, Option<String>)> = feed
        .split("<entry>")
        .skip(1)
        .filter_map(|entry| {
            let head = entry.split("<content").next()?;
            let tag = between(head, "/releases/tag/", "\"")?;
            crate::daemon::state::swarm_use::peer_version_name(tag.trim_start_matches('v'))?;
            let changed = between(head, "<updated>", "</updated>").map(str::to_owned);
            Some((tag.to_owned(), changed))
        })
        .collect();
    found.sort_by_key(|(tag, _)| std::cmp::Reverse(version_triple(tag)));
    found
}

/// A file every release has had since the first that was signed.
const IN_EVERY_RELEASE: &str = "swarmllm-linux-x86_64";

/// The most read of one answer: ten releases are 1 MB and their feed 93 KB, a
/// checksum and a signature a few hundred bytes.
const LIST_AT_MOST_BYTES: usize = 16 * 1024 * 1024;
const FILE_AT_MOST_BYTES: usize = 64 * 1024;

/// Why an address gave no answer to read.
#[derive(Debug)]
enum NoAnswer {
    /// It refused or failed, and for how long it asks to be left alone.
    Status(reqwest::StatusCode, Option<std::time::Duration>),
    InTime,
    /// The name of its computer was not found.
    NoName(String),
    /// It was reached, and no secure connection came of it.
    NotSecure(String),
    NotReached(String),
    Unreadable(String),
}

impl NoAnswer {
    /// As the swarm is told (`UpdateTrouble::met`).
    fn word(&self) -> &'static str {
        match self {
            Self::Status(s, _) if matches!(s.as_u16(), 403 | 429) => "refused",
            Self::Status(..) => "server_error",
            Self::InTime => "no_answer",
            Self::NoName(_) => "no_name",
            Self::NotSecure(_) => "not_secure",
            Self::NotReached(_) => "not_reached",
            Self::Unreadable(_) => "unreadable",
        }
    }
}

impl From<reqwest::Error> for NoAnswer {
    fn from(e: reqwest::Error) -> Self {
        if e.is_timeout() {
            return Self::InTime;
        }
        let why = crate::http::why_it_failed(&e);
        // hyper's connect error is private, so its own words tell the stages of
        // a connection apart ("dns error", "tcp connect error"; "tunnel error"
        // and "socks" are a proxy's). What is left is the secure part, whose
        // words are each system's own: a Mac says "record overflow", Windows a
        // sentence in its owner's language.
        let line = ["tcp ", "tunnel error", "socks", "SOCKS"];
        if why.contains("dns error") {
            Self::NoName(why)
        } else if e.is_connect() && !line.iter().any(|w| why.contains(w)) {
            Self::NotSecure(why)
        } else {
            Self::NotReached(why)
        }
    }
}

/// The bytes `url` answers with, up to `at_most`, or why there are none.
async fn answer_of(url: &str, at_most: usize) -> Result<Vec<u8>, NoAnswer> {
    use futures::StreamExt;
    let answer = UPDATE_CHECK_CLIENT.get(url).send().await?;
    let status = answer.status();
    if !status.is_success() {
        let now = chrono::Utc::now().timestamp();
        let away = asked_to_stay_away_for(status, answer.headers(), now);
        return Err(NoAnswer::Status(status, away));
    }
    let mut bytes = Vec::new();
    let mut coming = answer.bytes_stream();
    while let Some(piece) = coming.next().await {
        let piece = piece?;
        if bytes.len() + piece.len() > at_most {
            return Err(NoAnswer::Unreadable(format!(
                "sent more than {at_most} bytes"
            )));
        }
        bytes.extend_from_slice(&piece);
    }
    Ok(bytes)
}

impl std::fmt::Display for NoAnswer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Status(status, _) => write!(f, "returned {status}"),
            Self::InTime => f.write_str("did not answer in time"),
            Self::NoName(why) | Self::NotSecure(why) | Self::NotReached(why) => {
                write!(f, "was not reached: {why}")
            }
            Self::Unreadable(why) => f.write_str(why),
        }
    }
}

/// How long GitHub's API asks to be left alone in an answer that refuses:
/// `Retry-After`, else until its count starts again (`x-ratelimit-reset`, by
/// this computer's clock), else a minute, and never more than the hour the count
/// is kept for. `None` where it refuses nothing.
///
/// Prior art: GitHub's own rules for using its API ask for exactly this, and
/// that programs which go on asking may be shut out; cargo-binstall remembers
/// the time and sends nothing before it.
fn asked_to_stay_away_for(
    status: reqwest::StatusCode,
    headers: &reqwest::header::HeaderMap,
    now_secs: i64,
) -> Option<std::time::Duration> {
    if !matches!(status.as_u16(), 403 | 429) {
        return None;
    }
    let number = |name: &str| headers.get(name)?.to_str().ok()?.trim().parse::<i64>().ok();
    let secs = number("retry-after")
        .or_else(|| number("x-ratelimit-reset").map(|at| at.saturating_sub(now_secs)))
        .unwrap_or(60);
    let secs = u64::try_from(secs).unwrap_or(0).clamp(60, 3600);
    Some(std::time::Duration::from_secs(secs))
}

/// How soon a look for an update that failed is made again, after `failed` in a
/// row: 2, 5, 15, then 30 minutes, and never later than the ordinary check. It
/// waited the whole interval, so one refused or broken answer cost an hour
/// (field report, 2026-12-28).
fn after_a_failed_look(failed: u32, interval: std::time::Duration) -> std::time::Duration {
    let minutes = match failed {
        0 => return interval,
        1 => 2,
        2 => 5,
        3 => 15,
        _ => 30,
    };
    std::time::Duration::from_secs(minutes * 60).min(interval)
}

/// The versions of the published releases in a list (drafts left out), as
/// listed: newest first.
fn releases_listed(releases: &[GitHubRelease]) -> Vec<String> {
    releases
        .iter()
        .filter(|r| !r.draft)
        .map(|r| r.tag_name.trim_start_matches('v').to_string())
        .collect()
}

/// Pick the newest applicable release from a `/releases` list (GitHub returns
/// them newest-first). Always skips drafts; skips pre-releases unless
/// `include_prereleases` (i.e. `AutoUpdateMode::All`). Returns `None` when no
/// release qualifies — e.g. a fresh repo with only draft/pre-release tags in
/// Stable mode.
fn select_target_release(
    releases: &[GitHubRelease],
    include_prereleases: bool,
) -> Option<&GitHubRelease> {
    releases
        .iter()
        .find(|r| !r.draft && (include_prereleases || !r.prerelease))
}

/// Whether a discovered update should be staged to disk.
///
/// **The single rule, because there are two callers and they had diverged.**
/// The background check loop and `POST /api/admin/update/check` both decide
/// this; the manual endpoint used to decide it from the legacy
/// `updates.auto_update` field while the loop used `effective_mode()`, and its
/// comment said it mirrored the loop. It did not.
///
/// The consequence was that the modern setting did nothing on that path: a user
/// who set `mode = "download"` still has `auto_update` at its `Disabled`
/// default, so pressing "check for updates" in the dashboard refused to stage
/// anything while the background loop happily staged the same release. Two
/// answers to one question, and the one the user triggered was the wrong one.
///
/// A managed install (deb/rpm, hardened anchor) can never replace its own
/// binary, so it does not download at all — otherwise it re-fetches the release
/// on every check, forever.
///
/// **Who asked is a REQUIRED argument** (2026-10-30). `Notify` promises that
/// nothing is downloaded until the person asks, and the dashboard's "Download
/// & Apply" IS the ask — but this rule could not tell an ask from a check, so
/// on a `notify` node that button checked, staged nothing and went quiet, every
/// time. `Off` stays off whoever asks.
pub(crate) fn should_stage_download(
    mode: crate::config::UpdateMode,
    info: &UpdateInfo,
    asked: DownloadAsked,
) -> bool {
    use crate::config::UpdateMode;
    let wanted = match asked {
        DownloadAsked::No => mode >= UpdateMode::Download,
        DownloadAsked::ByThePerson => mode >= UpdateMode::Notify,
    };
    wanted && info.self_update_supported
}

/// Whether the person asked for an update to be downloaded, or this is only a
/// check — see [`should_stage_download`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DownloadAsked {
    /// A check: the background loop, or `POST /api/admin/update/check`.
    No,
    /// The person pressed Download: `POST /api/admin/update/check?download=1`.
    ByThePerson,
}

/// Peers advertising a newer version than ours, and whether enough of them
/// agree for the next GitHub check to be brought forward.
///
/// A peer's advertised version is SELF-ATTESTED — nothing proves a node runs
/// what it claims — so this signal is never load-bearing. It may only bring the
/// next check forward; it never selects, names or fetches an artifact. GitHub's
/// signed release stays the only source of what gets installed, and the SHA256
/// verification the only thing that decides it is genuine. Without that rule,
/// announcing `9.9.9` would be a one-gossip-message way to make every node in
/// the swarm hit the update path at once.
///
/// Three more guards, each cheap: a single node's claim is worth nothing
/// ([`MIN_CORROBORATING_PEERS`] distinct peers must agree); a version has to be
/// plausibly adjacent to ours ([`plausibly_adjacent`] — a jump of several
/// releases is more likely a lie or a stale field); and one version nudges
/// once, so a swarm that has moved on does not re-trigger a check every time a
/// capability update lands.
#[derive(Debug, Default)]
pub struct PeerVersionWatch {
    /// The newer version each peer most recently advertised.
    seen: std::collections::HashMap<crate::types::NodeId, String>,
    /// The version the last nudge was issued for.
    nudged_for: Option<String>,
}

/// Distinct peers that must advertise the same newer version before it counts.
pub const MIN_CORROBORATING_PEERS: usize = 2;

/// How many patch releases ahead of ours a peer's version may be and still be
/// believed. This project ships several patch releases a week and a node can
/// miss a few, so the window is wide; a different major or minor is a lie or
/// a stale field until GitHub says otherwise.
const MAX_PLAUSIBLE_PATCH_JUMP: u64 = 25;

/// Bound on remembered peers, so a flood of fabricated node ids cannot grow
/// the map. Far above any real swarm size.
const MAX_PEER_VERSIONS: usize = 4096;

fn version_triple(v: &str) -> (u64, u64, u64) {
    let mut it = v.trim_start_matches('v').split('.');
    let mut next = || {
        it.next()
            .and_then(|p| p.split('-').next())
            .and_then(|n| n.parse::<u64>().ok())
            .unwrap_or(0)
    };
    (next(), next(), next())
}

/// Same major and minor as ours, and no more than [`MAX_PLAUSIBLE_PATCH_JUMP`]
/// patch releases ahead.
pub(crate) fn plausibly_adjacent(current: &str, candidate: &str) -> bool {
    let (cm, cn, cp) = version_triple(current);
    let (lm, ln, lp) = version_triple(candidate);
    cm == lm && cn == ln && lp <= cp.saturating_add(MAX_PLAUSIBLE_PATCH_JUMP)
}

impl PeerVersionWatch {
    /// Record what `peer` advertises. Returns the version to check for when this
    /// observation is the one that reaches corroboration — `None` otherwise.
    pub fn observe(
        &mut self,
        peer: crate::types::NodeId,
        advertised: &str,
        current: &str,
    ) -> Option<String> {
        let advertised = advertised.trim_start_matches('v');
        let named = crate::daemon::state::swarm_use::peer_version_name(advertised).is_some();
        if !named
            || !is_newer_version(current, advertised)
            || !plausibly_adjacent(current, advertised)
        {
            // Not a release name, not ahead of us, or not believably so: forget
            // whatever this peer said before, so a downgraded or corrected peer
            // stops counting.
            self.seen.remove(&peer);
            return None;
        }
        if self.seen.len() >= MAX_PEER_VERSIONS && !self.seen.contains_key(&peer) {
            return None;
        }
        self.seen.insert(peer, advertised.to_string());
        let agreeing = self
            .seen
            .values()
            .filter(|v| v.as_str() == advertised)
            .count();
        if agreeing < MIN_CORROBORATING_PEERS || self.nudged_for.as_deref() == Some(advertised) {
            return None;
        }
        self.nudged_for = Some(advertised.to_string());
        Some(advertised.to_string())
    }

    /// The check a nudge brought forward did not find the version (GitHub had
    /// not published it yet, or the check failed): the next corroborating
    /// observation nudges again. How soon the check then comes is the update
    /// loop's `nudged_check_spacing`, never this.
    pub fn rearm(&mut self) {
        self.nudged_for = None;
    }

    /// The newest release that at least [`MIN_CORROBORATING_PEERS`] distinct
    /// peers say they run — that one or newer — among those believably ahead of
    /// ours. The same self-attested word as the nudge, so it is for DISPLAY
    /// only (`SharedState::release_peers_run_unconfirmed`): it never selects or
    /// fetches anything, and never moves the swarm-use verdict.
    pub fn newest_several_run(&self) -> Option<String> {
        let mut seen: Vec<&String> = self.seen.values().collect();
        seen.sort_by_key(|v| std::cmp::Reverse(version_triple(v)));
        seen.get(MIN_CORROBORATING_PEERS - 1).map(|v| (*v).clone())
    }
}

/// Shortest gap between two checks brought forward by peer gossip. The
/// periodic poll is hourly; a nudge pulls a check inside that hour — one, or a
/// few at doubling gaps while its checks find nothing (`nudged_check_spacing`) —
/// never one per capability update.
const NUDGED_CHECK_MIN_SPACING: std::time::Duration = std::time::Duration::from_secs(10 * 60);

/// How far a nudge brings a check forward, after `empty` nudged checks in a row
/// that did not find what the peers advertise: 10, then 20, then 40 minutes.
///
/// A nudge used to be spent for good once its check ran (`nudged_for`). On
/// 2026-11-18 two test nodes running v0.3.298 before it was published spent it on
/// every peer they reached; after the publish no peer was nudged again, and each
/// waited for its hourly poll (up to an hour) where a fresh node updated in 43 s.
/// So a check that does not find the version re-arms the nudge
/// (`PeerVersionWatch::rearm`): level-triggered, the way a Kubernetes controller
/// acts on the state as it stands rather than on an event it may have missed,
/// with the hourly poll as the resync behind it. The spacing doubles so that two
/// peers advertising a version nobody published cost a node a few GitHub
/// requests an hour, not six.
fn nudged_check_spacing(empty: u32) -> std::time::Duration {
    NUDGED_CHECK_MIN_SPACING * 2u32.pow(empty.min(2))
}

/// Upper bound of the random delay before a nudged check. The motivating case
/// is every node seeing the anchor jump at once, which is precisely a
/// thundering herd against one API; the periodic poll already spreads itself
/// and a triggered one needs it more, not less.
const NUDGED_CHECK_MAX_JITTER_SECS: u64 = 90;

/// Why a node cannot install its own updates.
///
/// Built by [`UpdateChecker::self_update_blocker`] and rendered by
/// [`Self::advice`], which is the ONE wording for this situation: the daemon
/// logs it, the dashboard shows it and `swarmllm update` prints it, so a node
/// cannot give three different answers to "why won't this update?".
#[derive(Debug, Clone)]
pub struct SelfUpdateBlocker {
    /// The folder the running binary lives in — the thing the user has to act
    /// on, and the thing no previous message named.
    pub install_dir: PathBuf,
    /// The probe failed for want of permission, as opposed to a read-only
    /// mount, a missing directory or a full disk.
    pub permission_denied: bool,
    /// There is evidence this node was installed from a package.
    pub packaged: bool,
    /// The underlying I/O error, for the log rather than the user.
    pub reason: String,
}

impl SelfUpdateBlocker {
    /// Stable key for this situation, for the dashboard to translate. Paired
    /// with [`Self::advice`], which is the same three cases in English — they
    /// are written together so a new case cannot reach one surface only.
    pub fn key(&self) -> &'static str {
        if self.packaged {
            "packaged"
        } else if self.permission_denied {
            "install_dir_not_writable"
        } else {
            "other"
        }
    }

    /// What to tell the person running this node, in their terms.
    pub fn advice(&self) -> String {
        if self.packaged {
            return format!(
                "This node was installed from a package, so it updates through your package \
                 manager rather than by itself: `sudo apt install --only-upgrade swarmllm` \
                 (or `dnf upgrade swarmllm`). On a hardened anchor, swarmllm-update.timer \
                 does it. Install folder: {}.",
                self.install_dir.display()
            );
        }
        if self.permission_denied {
            return format!(
                "SwarmLLM cannot update itself because it does not have permission to write to \
                 the folder it is installed in ({}). Folders like /Applications and /usr/bin \
                 need administrator rights. Move SwarmLLM to a folder you own — anywhere under \
                 your home folder works, and nothing else needs changing — and it will update \
                 itself from then on. Otherwise download the new version and replace the file \
                 yourself.",
                self.install_dir.display()
            );
        }
        format!(
            "SwarmLLM cannot write to the folder it is installed in ({}), so it cannot replace \
             its own binary: {}. Download the new version and replace the file yourself, or \
             install SwarmLLM somewhere writable.",
            self.install_dir.display(),
            self.reason
        )
    }
}

/// Is there evidence this node came from a `.deb`/`.rpm` rather than a
/// downloaded binary?
///
/// The packaging installs this unit file; nothing else in this project writes
/// it. Deliberately evidence-based rather than inferred from the binary's
/// path — `/usr/local/bin` is equally a manual install — because the advice
/// that follows is wrong for the other case, which is the whole reason this
/// distinction exists.
pub(crate) fn looks_like_packaged_install() -> bool {
    std::path::Path::new("/usr/lib/systemd/system/swarmllm.service").exists()
}

impl UpdateChecker {
    pub fn new(
        config: UpdateConfig,
        repo: String,
        state: Arc<RwLock<UpdateState>>,
        dashboard_tx: tokio::sync::broadcast::Sender<crate::daemon::state::DashboardSignal>,
    ) -> Self {
        // current_exe() can fail in sandboxed environments (seccomp, certain
        // container runtimes, missing /proc/self/exe). The "swarmllm" fallback
        // resolves against CWD at apply-time, which is almost never the install
        // dir — log loudly so operators know auto-update will fail.
        let target = InstallTarget::of_this_process().unwrap_or_else(|e| {
            tracing::warn!(
                error = %e,
                "current_exe() failed — auto-update disabled (binary path unknown)"
            );
            InstallTarget::bare(PathBuf::from("swarmllm"))
        });
        if target.packaging == Packaging::AppImage {
            tracing::info!(
                image = %target.file.display(),
                "Running from an AppImage: an update replaces this AppImage file and starts it again"
            );
        }
        Self {
            config,
            repo,
            target,
            state,
            dashboard_tx,
            shared: None,
            // The real checker always uses the key compiled into this build.
            #[cfg(test)]
            release_key_override: None,
            #[cfg(test)]
            github_at: None,
            api_shut_until: std::sync::Mutex::new(None),
            met: std::sync::Mutex::new(None),
        }
    }

    /// Attach the node's state so an automatic install can wait for in-flight
    /// work to finish first. Without it, `Install` mode declines to restart
    /// rather than interrupting a request it cannot see.
    pub fn with_shared_state(mut self, shared: Arc<crate::daemon::SharedState>) -> Self {
        self.shared = Some(shared);
        self
    }

    /// The update settings the daemon is running RIGHT NOW.
    ///
    /// `self.config` is the snapshot this checker was constructed with, so
    /// reading it inside the loop froze the update mode and the check interval
    /// at whatever they were when the daemon started: changing "Automatic
    /// updates" in Settings saved, reported success, and changed nothing until
    /// a restart. That is gotcha #281, and it is worse here than in most places
    /// because the setting governs whether the machine installs software by
    /// itself — the direction a user is most likely to want to change in a
    /// hurry.
    ///
    /// Falls back to the constructor snapshot when no shared state is attached,
    /// which is the case in tests.
    fn live_update_config(&self) -> crate::config::UpdateConfig {
        match &self.shared {
            Some(shared) => shared.cfg().updates.clone(),
            None => self.config.clone(),
        }
    }

    /// How many people have starred the repository. Surfaced in the dashboard
    /// header beside the version, because the one thing a stranger evaluating
    /// a peer-to-peer network wants to know is whether anyone else is on it.
    ///
    /// Best-effort by design: the caller keeps the last good value on `Err`,
    /// and an unauthenticated GitHub request is rate-limited per IP, so a busy
    /// address will sometimes get nothing back. That is not worth a log line
    /// at anything above debug.
    pub async fn fetch_star_count(&self) -> Result<u64, SwarmError> {
        let url = format!("{}/repos/{}", self.github("api.github.com"), self.repo);
        let resp = UPDATE_CHECK_CLIENT.get(&url).send().await.map_err(|e| {
            let why = crate::http::why_it_failed(&e);
            SwarmError::Network(format!("GitHub API request failed: {why}"))
        })?;
        if !resp.status().is_success() {
            return Err(SwarmError::Network(format!(
                "GitHub API returned {}",
                resp.status()
            )));
        }
        let body: serde_json::Value = resp
            .json()
            .await
            .map_err(|e| SwarmError::Network(format!("GitHub API response unreadable: {e}")))?;
        body.get("stargazers_count")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| SwarmError::Network("no stargazers_count in response".into()))
    }

    /// Keep the clock reading taken beside a release check, and tell the owner when it
    /// has just gone [`CLOCK_OFF_TELL_SECS`] or more off GitHub's (#416): a
    /// computer whose clock is off has what it says ignored by its peers, or
    /// ignores theirs, without a word anywhere else.
    async fn note_clock(&self, ahead: Option<i64>) {
        let Some(ahead) = ahead else {
            return;
        };
        let before = self.state.write().await.clock_ahead_secs.replace(ahead);
        let Some(news) = clock_news(before, ahead) else {
            return;
        };
        let (kind, secs, message) = match news {
            ClockNews::Fast(secs) => (
                "clock_fast",
                secs,
                format!(
                    "Your computer's clock is {secs} seconds fast. When it is more than half \
                     a minute off, other computers can ignore some of what yours tells them. \
                     Turn on automatic time in your computer's date and time settings."
                ),
            ),
            ClockNews::Slow(secs) => (
                "clock_slow",
                secs,
                format!(
                    "Your computer's clock is {secs} seconds slow. When it is more than half \
                     a minute off, your computer can ignore some of what other computers tell \
                     it. Turn on automatic time in your computer's date and time settings."
                ),
            ),
        };
        tracing::warn!(
            clock_ahead_secs = ahead,
            "This computer's clock is {} s off GitHub's (read from its answer's Date \
             header): {message}",
            ahead
        );
        if let Some(shared) = &self.shared {
            shared.emit_activity(
                crate::daemon::state::ActivityEvent::new("system", kind, message)
                    .with_detail_str(secs.to_string())
                    .with_toast("warning", 20000),
            );
        }
    }

    /// `https://<host>`, or a test's stand-in for it.
    fn github(&self, host: &str) -> String {
        #[cfg(test)]
        if let Some(at) = &self.github_at {
            return format!("{at}/{host}");
        }
        format!("https://{host}")
    }

    /// The published releases, newest first: from GitHub's API or, where that
    /// does not answer, from the release page itself.
    ///
    /// The API allows 60 requests an hour to one internet ADDRESS, whoever is
    /// behind it, and a rented computer shares its address with strangers; the
    /// page is not under that limit. Neither is trusted with what is installed:
    /// the signature is checked against the version and the file either way
    /// ([`Self::verify_release_authenticity`]).
    ///
    /// Prior art: electron-updater's GitHub provider reads `releases.atom`.
    async fn published_releases(&self) -> Result<Vec<GitHubRelease>, SwarmError> {
        let api = match self.releases_from_the_api().await {
            Ok(found) => return Ok(found),
            Err(why) => why,
        };
        match self.releases_from_the_page().await {
            Ok(found) => {
                tracing::info!(
                    api = %api,
                    newest = found.first().map(|r| r.tag_name.as_str()),
                    "GitHub's API did not answer the update check — read the release page instead"
                );
                Ok(found)
            }
            Err(page) => {
                *self.met.lock().unwrap_or_else(|e| e.into_inner()) =
                    Some(format!("{}_then_{}", api.word(), page.word()));
                Err(SwarmError::Network(format!(
                    "GitHub API {api}; its release page {page}"
                )))
            }
        }
    }

    async fn releases_from_the_api(&self) -> Result<Vec<GitHubRelease>, NoAnswer> {
        // `/releases/latest` only ever returns the newest STABLE, non-draft
        // release — it silently skips pre-releases. SwarmLLM ships alpha/beta
        // tags AS pre-releases, so we list `/releases` (returned newest-first)
        // and select ourselves; otherwise auto-update would never see an alpha.
        let url = format!(
            "{}/repos/{}/releases?per_page={RELEASES_ASKED_FOR}",
            self.github("api.github.com"),
            self.repo
        );
        if self.api_is_shut() {
            // It said so with a refusal, and is not asked to say it again.
            return Err(NoAnswer::Status(
                reqwest::StatusCode::TOO_MANY_REQUESTS,
                None,
            ));
        }
        let list = answer_of(&url, LIST_AT_MOST_BYTES).await;
        if let Err(NoAnswer::Status(_, Some(away))) = &list {
            *self
                .api_shut_until
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = Some(std::time::Instant::now() + *away);
        }
        serde_json::from_slice(&list?)
            .map_err(|e| NoAnswer::Unreadable(format!("sent a list that does not parse: {e}")))
    }

    /// Does GitHub's API want no request of this computer now?
    fn api_is_shut(&self) -> bool {
        let until = self
            .api_shut_until
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        until.is_some_and(|until| std::time::Instant::now() < until)
    }

    async fn releases_from_the_page(&self) -> Result<Vec<GitHubRelease>, NoAnswer> {
        let page = format!("{}/{}/releases", self.github("github.com"), self.repo);
        let feed = answer_of(&format!("{page}.atom"), LIST_AT_MOST_BYTES).await?;
        let file = host_asset_name(&update_asset_name(self.target.packaging));
        let mut found: Vec<GitHubRelease> = releases_in_the_feed(&String::from_utf8_lossy(&feed))
            .into_iter()
            .take(RELEASES_ASKED_FOR)
            .map(|(tag_name, published_at)| GitHubRelease {
                assets: ["", ".sha256", ".sha256.minisig"]
                    .iter()
                    .map(|end| GitHubAsset {
                        name: format!("{file}{end}"),
                        browser_download_url: format!("{page}/download/{tag_name}/{file}{end}"),
                    })
                    .collect(),
                // The feed does not say; a version's own name does (`-alpha`).
                prerelease: tag_name.contains('-'),
                tag_name,
                body: None,
                published_at,
                draft: false,
                from_the_page: true,
            })
            .collect();
        // The feed lists bare tags too, and a release that was withdrawn leaves
        // its tag: the newest is the newest that has a signature for this file.
        // One that has another computer's is a release with nothing for this
        // one, kept without files so that its owner is told (`check_for_update`).
        while let Some(newest) = found.first() {
            let version = newest.tag_name.trim_start_matches('v');
            if !is_newer_version(env!("CARGO_PKG_VERSION"), version) {
                break;
            }
            let signature = &newest.assets[2].browser_download_url;
            match answer_of(signature, FILE_AT_MOST_BYTES).await {
                Err(NoAnswer::Status(s, _)) if s == reqwest::StatusCode::NOT_FOUND => {
                    let tag = &newest.tag_name;
                    let others = format!("{page}/download/{tag}/{IN_EVERY_RELEASE}.sha256.minisig");
                    if answer_of(&others, FILE_AT_MOST_BYTES).await.is_ok() {
                        found[0].assets.clear();
                        break;
                    }
                    found.remove(0);
                }
                _ => break,
            }
        }
        match found.is_empty() {
            true => Err(NoAnswer::Unreadable(
                "names no release for this computer".into(),
            )),
            false => Ok(found),
        }
    }

    /// Check GitHub for a newer release. Returns `Some(UpdateInfo)` if an update is available.
    pub async fn check_for_update(&self) -> Result<Option<UpdateInfo>, SwarmError> {
        tracing::debug!("DIAG: check_for_update starting");
        let current = env!("CARGO_PKG_VERSION");
        // Beside the list, so the check waits for the slower of the two.
        let api = self.github("api.github.com");
        let clock = async {
            match self.api_is_shut() {
                true => None,
                false => clock_ahead_now(&api).await,
            }
        };
        let (releases, clock) = tokio::join!(self.published_releases(), clock);
        self.note_clock(clock).await;
        let releases = releases?;
        let listed = releases_listed(&releases);
        // The page's feed names bare tags too, of releases never published or
        // withdrawn, and a peer is judged by how many PUBLISHED ones it lacks.
        let published_only = !releases.iter().any(|r| r.from_the_page);
        if !listed.is_empty() && published_only {
            self.state.write().await.releases_listed = listed;
        }

        // Defaults true: every release this project publishes is tagged
        // `-alpha`, so filtering pre-releases out means finding nothing, ever.
        let include_prereleases = self.config.include_prereleases;
        let release = match select_target_release(&releases, include_prereleases) {
            Some(r) => r,
            None => {
                let mut state = self.state.write().await;
                state.last_checked = Some(chrono::Utc::now().to_rfc3339());
                state.last_error = None;
                return Ok(None);
            }
        };

        let latest_tag = release.tag_name.trim_start_matches('v').to_string();

        tracing::debug!(current, latest = %latest_tag, "DIAG: check_for_update version compare");

        if !is_newer_version(current, &latest_tag) {
            // Update last_checked even when no update is found
            let mut state = self.state.write().await;
            state.last_checked = Some(chrono::Utc::now().to_rfc3339());
            state.last_error = None;
            forget_a_withdrawn_update(&mut state, &latest_tag);
            return Ok(None);
        }

        // Find the binary asset matching this platform AND build variant.
        //
        // Assets are built for x86-64-v3 (AVX2). A processor older than that
        // is redirected to the `-baseline` asset — see `host_asset_name`.
        let default_asset = update_asset_name(self.target.packaging);
        let asset_name = host_asset_name(&default_asset);
        if asset_name != default_asset {
            tracing::warn!(
                asset = %asset_name,
                "This processor does not support AVX2, so it needs the baseline build. \
                 The ordinary download is compiled for processors from 2013 onwards and \
                 would not start here. If no baseline build is published for this \
                 platform the update is skipped, which leaves this node on its current \
                 working version"
            );
        }

        // A CPU build on a GPU machine will keep resolving the CPU asset for
        // ever. Say so here, where the user is about to be handed one, rather
        // than leaving them to notice the GPU is idle.
        if let Some(gpu) = cpu_build_on_gpu_host() {
            // This platform's graphics-card build: `-gpu` on Windows, `-cuda`
            // elsewhere. A literal `-cuda` sent Windows users to a file no
            // release has published (#768).
            let cuda_asset = asset_name_for(
                std::env::consts::OS,
                std::env::consts::ARCH,
                variant_suffix_for(cfg!(windows), true),
                cfg!(windows),
                self.target.packaging,
            );
            tracing::warn!(
                gpu = %gpu,
                running_variant = %asset_name,
                gpu_variant = %cuda_asset,
                "This is the CPU build, but a GPU is present — the update will keep it \
                 on CPU, because updates never switch build variant. To use the GPU, \
                 install the {cuda_asset} asset from the release page once; updates \
                 after that will stay on the GPU build"
            );
        }

        let binary_asset = release.assets.iter().find(|a| a.name == asset_name);

        let download_url = match binary_asset {
            Some(asset) => asset.browser_download_url.clone(),
            None => {
                // Offer nothing rather than fall back to a same-platform asset
                // of a different variant — that path silently swaps a GPU
                // build for a CPU one. Releases before the variant-suffixed
                // assets existed legitimately land here on GPU builds.
                tracing::warn!(
                    expected = %asset_name,
                    available = ?release.assets.iter().map(|a| &a.name).collect::<Vec<_>>(),
                    "No matching binary asset for this platform and build variant — \
                     skipping update rather than installing a different variant"
                );
                // Say so where a user will see it. `Ok(None)` is this
                // function's way of saying "you are already up to date", so
                // returning it here tells the owner of a node that CANNOT
                // update that there is nothing to install — which is how an
                // Apple Silicon Mac sat nine releases behind with auto-update
                // switched on and no symptom its owner could have noticed. The
                // log line above existed the whole time and is not a surface a
                // non-technical user reads.
                if let Some(shared) = &self.shared {
                    shared.emit_activity(
                        crate::daemon::state::ActivityEvent::new(
                            "update",
                            "no_build_for_this_computer",
                            format!(
                                "Version {latest_tag} is available, but there is no download \
                                 for this type of computer. This node will keep running \
                                 v{current} — it is not broken, but it cannot update itself. \
                                 Worth reporting."
                            ),
                        )
                        .with_toast("warning", 12000),
                    );
                }
                return Ok(None);
            }
        };

        // Look for a .sha256 checksum sidecar, and the detached signature over
        // it. Both are kept: `checksum_sha256` is the trimmed body the hash
        // comparison uses, `sidecar_body` the bytes the signature covers.
        //
        // These MUST NOT be conflated. The signature is over what the release
        // published, trailing newline and all, so trimming first — which the
        // checksum path does, and must keep doing — turns a valid signature
        // into an invalid one.
        let sidecar_body =
            fetch_release_text(&release.assets, &format!("{asset_name}.sha256")).await;
        let checksum_sha256 = sidecar_body.as_deref().map(|t| t.trim().to_string());

        let signature_minisig =
            fetch_release_text(&release.assets, &format!("{asset_name}.sha256.minisig")).await;

        // The page's feed names a release, not its files: one without them for
        // this computer is no update to offer, and is looked for again soon.
        if release.from_the_page && (sidecar_body.is_none() || signature_minisig.is_none()) {
            return Err(SwarmError::Network(format!(
                "GitHub's API did not answer, and its release page has no signed {asset_name} \
                 for v{latest_tag} yet"
            )));
        }

        // Say so at CHECK time rather than only at install time. A release
        // without a signature is not installable by this build, and an
        // operator watching the log should learn that when the release
        // appears, not an hour later when the install is refused.
        if signature_minisig.is_none() {
            tracing::warn!(
                asset = %asset_name,
                version = %latest_tag,
                "This release has no detached signature ({asset_name}.sha256.minisig) — \
                 it can be downloaded but will not be installed automatically"
            );
        }

        let blocker = self.self_update_blocker().await;
        let mut info = UpdateInfo {
            latest_version: latest_tag,
            current_version: current.to_string(),
            download_url,
            changelog: release.body.clone().unwrap_or_default(),
            published_at: release.published_at.clone().unwrap_or_default(),
            checksum_sha256,
            sidecar_body,
            signature_minisig,
            asset_name: Some(asset_name.clone()),
            signature_verified: false,
            downloaded: false,
            // One probe, three fields: whether it can, why not, and where. A
            // second call to `can_self_update` here would create and delete
            // the staging file twice for the same answer.
            self_update_supported: blocker.is_none(),
            self_update_blocked: blocker.as_ref().map(|b| b.key().to_string()),
            install_dir: blocker
                .as_ref()
                .map(|b| b.install_dir.display().to_string()),
        };
        // Checked here, once per check, by the one authenticity answer the
        // install asks too — the trusted comment names this version and asset.
        info.signature_verified = self.verify_release_authenticity(&info).is_ok();

        Ok(Some(info))
    }

    /// Download the update binary to a temp file alongside the current binary.
    /// Path that `download_update` will stage to when the install dir is
    /// writable — same filesystem as the running binary, so the atomic
    /// rename in `apply_update` succeeds.
    pub fn preferred_tmp_path(&self) -> PathBuf {
        self.target.file.with_extension("update.tmp")
    }

    /// The file an update replaces, and the one a restart into it starts
    /// ([`InstallTarget`]).
    pub fn install_file(&self) -> &std::path::Path {
        &self.target.file
    }

    /// Can this installation replace its own binary?
    ///
    /// Probes by creating and removing the staging file, because the question
    /// is not "am I root" but "is this exact path writable by this exact
    /// process" — under `ProtectSystem=strict` even root cannot write
    /// `/usr/bin`, and a `.deb` service runs as `swarmllm` besides. Every
    /// managed install answers false: packages update through apt/dnf, and the
    /// hardened anchor updates through the root-run `swarmllm-update.timer`.
    ///
    /// Checked BEFORE downloading rather than after, so a node that can never
    /// apply an update does not fetch ~1 GB every hour to stage a file it will
    /// then refuse to use.
    pub async fn can_self_update(&self) -> bool {
        self.self_update_blocker().await.is_none()
    }

    /// Why this installation cannot replace its own binary, or `None` when it
    /// can. Same probe as [`Self::can_self_update`], which is a thin wrapper.
    ///
    /// The REASON matters because the advice differs completely, and until now
    /// there was only a boolean: the daemon's log line named a package manager
    /// and the anchor's timer, which is right for a `.deb` and useless to
    /// someone on a Mac who put the binary in `/Applications` — a folder that
    /// needs administrator rights to write. That person is not running a
    /// package manager and has nothing to act on (reported 2026-09-03, Mac
    /// mini M4: `swarmllm update` downloaded the release and then failed with
    /// a bare "Permission denied" from the backup step).
    pub async fn self_update_blocker(&self) -> Option<SelfUpdateBlocker> {
        let probe = self.target.file.with_extension("update.probe");
        match tokio::fs::File::create(&probe).await {
            Ok(_) => {
                let _ = tokio::fs::remove_file(&probe).await;
                None
            }
            Err(e) => Some(SelfUpdateBlocker {
                install_dir: self
                    .target
                    .file
                    .parent()
                    .unwrap_or(&self.target.file)
                    .to_path_buf(),
                permission_denied: e.kind() == std::io::ErrorKind::PermissionDenied,
                packaged: looks_like_packaged_install(),
                reason: e.to_string(),
            }),
        }
    }

    /// Resolve the signing key this node trusts, then check the release
    /// against it. The one entry point for authenticity; both the download and
    /// the apply path call this and nothing else.
    fn verify_release_authenticity(&self, info: &UpdateInfo) -> Result<(), SwarmError> {
        #[cfg(test)]
        if let Some(key) = self.release_key_override.as_ref() {
            return verify_release_authenticity_with(key, info);
        }

        let key = crate::update_signature::release_public_key().map_err(|e| {
            // A build with no usable key is a packaging fault, not a bad
            // release, and saying so is the difference between "our release is
            // broken" and "your build is". It still refuses to install.
            SwarmError::Validation(format!("Update rejected: {e}"))
        })?;
        verify_release_authenticity_with(&key, info)
    }

    /// Build a checker with an explicit binary path, for tests that need to
    /// control where the staging file lives.
    #[cfg(test)]
    fn for_test(binary_path: PathBuf) -> Self {
        Self::for_test_target(InstallTarget::bare(binary_path))
    }

    /// [`Self::for_test`] for any install target — an AppImage's included.
    #[cfg(test)]
    fn for_test_target(target: InstallTarget) -> Self {
        let (tx, _rx) = tokio::sync::broadcast::channel(4);
        Self {
            config: UpdateConfig::default(),
            repo: "example/repo".to_string(),
            target,
            state: Arc::new(RwLock::new(UpdateState::default())),
            dashboard_tx: tx,
            shared: None,
            release_key_override: Some(crate::update_signature::test_fixtures::public_key()),
            github_at: None,
            api_shut_until: std::sync::Mutex::new(None),
            met: std::sync::Mutex::new(None),
        }
    }

    pub async fn download_update(&self, info: &UpdateInfo) -> Result<PathBuf, SwarmError> {
        // SEC: authenticity first, before a byte is fetched or a staged file is
        // reused. This sits ABOVE the reuse shortcut deliberately — that path
        // returns early on a hash match alone, so a check placed after it would
        // be skipped for exactly the file that has been sitting on disk longest.
        self.verify_release_authenticity(info)?;

        // A verified binary for this exact release may already be staged beside
        // the running one — reuse it rather than fetching ~1 GB again.
        //
        // Nothing in the periodic loop remembers what is already on disk, so
        // without this a node in `download` mode re-downloaded the SAME release
        // on every check (hourly by default) for as long as the update went
        // unapplied. `download` is precisely the mode that leaves an update
        // unapplied indefinitely — it stages and stops by design, pending
        // binary signing — so this repeats for that mode rather than being an
        // edge case.
        //
        // Decided by hashing the file, never by its name, size or mtime: a
        // truncated or superseded staging file must not be mistaken for a good
        // one, and a release whose sidecar checksum is missing is not
        // reusable at all (the download path rejects those outright).
        //
        // This must stay ABOVE the writability probe below, which uses
        // `File::create` and therefore TRUNCATES an existing staging file
        // before anything has had a chance to look at it.
        if let Some(expected) = info.checksum_sha256.as_deref() {
            let staged = self.preferred_tmp_path();
            if staged_file_matches(&staged, expected).await {
                tracing::info!(
                    version = %info.latest_version,
                    path = %staged.display(),
                    "Update for this release is already staged and verified — reusing it \
                     rather than downloading again"
                );
                return Ok(staged);
            }
        }

        // SECURITY: Only allow downloads from GitHub to prevent SSRF via poisoned API response
        if !info.download_url.starts_with("https://github.com/")
            && !info
                .download_url
                .starts_with("https://objects.githubusercontent.com/")
        {
            return Err(SwarmError::Validation(format!(
                "Update rejected: download URL is not from GitHub: {}",
                info.download_url
            )));
        }

        // Pick a writable location for the staging file. The natural choice is
        // alongside the binary so apply_update's atomic rename stays on the same
        // filesystem. But systemd-installed deb/rpm packages run as user
        // `swarmllm` with no write access to /usr/bin/, so File::create EPERMs.
        // Probe once, then fall back to the OS temp dir on PermissionDenied so
        // the download still completes (apply_update will fail loudly with the
        // real permission error or EXDEV across filesystems — that's the user's
        // signal to update via their package manager instead).
        let preferred_tmp = self.target.file.with_extension("update.tmp");
        let tmp_path = match tokio::fs::File::create(&preferred_tmp).await {
            Ok(f) => {
                drop(f);
                preferred_tmp
            }
            Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => {
                let pid = std::process::id();
                let fallback = std::env::temp_dir().join(format!("swarmllm-{pid}.update.tmp"));
                tracing::warn!(
                    install_dir = %self.target.file.parent().map(|p| p.display().to_string()).unwrap_or_default(),
                    fallback = %fallback.display(),
                    "Install dir not writable for daemon user — staging update in temp dir. \
                     `apply_update` will likely fail; consider updating via your package manager (deb/rpm) instead."
                );
                fallback
            }
            Err(e) => return Err(SwarmError::Io(e)),
        };

        let client = &*UPDATE_DOWNLOAD_CLIENT;

        tracing::info!(
            url = %info.download_url,
            dest = %tmp_path.display(),
            "Downloading update"
        );

        // GitHub's release-asset CDN can return a transient 504 (or 502/503/429)
        // while it warms up on a freshly-uploaded binary — the minutes right
        // after a release is cut. Retry a few times on transient failures so an
        // auto-update doesn't fail just because it ran seconds after the release.
        const DOWNLOAD_RETRIES: u32 = 5;
        const DOWNLOAD_RETRY_DELAY: std::time::Duration = std::time::Duration::from_secs(15);
        let mut attempt = 0u32;
        let resp = loop {
            attempt += 1;
            match client.get(&info.download_url).send().await {
                Ok(r) if r.status().is_success() => break r,
                Ok(r) => {
                    let status = r.status();
                    let transient = status.is_server_error() || status.as_u16() == 429;
                    if transient && attempt < DOWNLOAD_RETRIES {
                        tracing::warn!(%status, attempt, "update download got a transient status — retrying");
                        tokio::time::sleep(DOWNLOAD_RETRY_DELAY).await;
                        continue;
                    }
                    return Err(SwarmError::Network(format!(
                        "Download failed with status {status}"
                    )));
                }
                Err(e) => {
                    let why = crate::http::why_it_failed(&e);
                    if attempt < DOWNLOAD_RETRIES {
                        tracing::warn!(error = %why, attempt, "update download request failed — retrying");
                        tokio::time::sleep(DOWNLOAD_RETRY_DELAY).await;
                        continue;
                    }
                    return Err(SwarmError::Network(format!(
                        "Download request failed: {why}"
                    )));
                }
            }
        };

        // Check Content-Length to reject absurdly large downloads before buffering.
        // The CUDA/GPU release binary bundles candle + llama.cpp CUDA kernels and
        // is ~1 GB (978 MB as of v0.3.19); the old 500 MB cap silently broke
        // `swarmllm update` for every CUDA user (external report 2026-07-25).
        // 2 GB leaves headroom for further kernel/arch growth while still
        // rejecting a runaway download.
        const MAX_UPDATE_SIZE: u64 = 2 * 1024 * 1024 * 1024; // 2 GB
        if let Some(content_length) = resp.content_length() {
            if content_length > MAX_UPDATE_SIZE {
                return Err(SwarmError::Validation(format!(
                    "Update binary too large: {} bytes (max {} bytes)",
                    content_length, MAX_UPDATE_SIZE
                )));
            }
        }

        // Stream the body to disk while incrementally hashing.
        // Avoids buffering up to MAX_UPDATE_SIZE in RAM and lets us abort early
        // on oversize bodies that omit Content-Length.
        use sha2::{Digest, Sha256};
        use tokio::io::AsyncWriteExt;
        let mut hasher = Sha256::new();
        let mut total: u64 = 0;
        let mut file = tokio::fs::File::create(&tmp_path)
            .await
            .map_err(SwarmError::Io)?;
        {
            use futures::StreamExt;
            let mut stream = resp.bytes_stream();
            let cleanup = |tp: &std::path::Path| {
                let tp = tp.to_path_buf();
                tokio::spawn(async move {
                    let _ = tokio::fs::remove_file(&tp).await;
                });
            };
            while let Some(chunk) = stream.next().await {
                let chunk = match chunk {
                    Ok(c) => c,
                    Err(e) => {
                        drop(file);
                        cleanup(&tmp_path);
                        return Err(SwarmError::Network(format!(
                            "Failed to read response body: {e}"
                        )));
                    }
                };
                total = total.saturating_add(chunk.len() as u64);
                if total > MAX_UPDATE_SIZE {
                    drop(file);
                    let _ = tokio::fs::remove_file(&tmp_path).await;
                    return Err(SwarmError::Validation(format!(
                        "Update binary too large (>{} bytes) — aborting download",
                        MAX_UPDATE_SIZE
                    )));
                }
                hasher.update(&chunk);
                if let Err(e) = file.write_all(&chunk).await {
                    drop(file);
                    cleanup(&tmp_path);
                    return Err(SwarmError::Io(e));
                }
            }
            // On the disk before it is renamed over the program: the checksum
            // below reads what was RECEIVED, and a power cut after the rename
            // could leave the new name on a file whose bytes were never written.
            let written = match file.flush().await {
                Ok(()) => file.sync_all().await,
                Err(e) => Err(e),
            };
            if let Err(e) = written {
                drop(file);
                cleanup(&tmp_path);
                return Err(SwarmError::Io(e));
            }
        }
        drop(file);

        // Verify SHA256 checksum — MANDATORY for security.
        // Reject updates without a .sha256 sidecar to prevent accepting unverified binaries.
        match info.checksum_sha256 {
            Some(ref expected_hash) => {
                let actual_hash = hex::encode(hasher.finalize());
                if !checksum_matches(expected_hash, &actual_hash) {
                    let _ = tokio::fs::remove_file(&tmp_path).await;
                    return Err(SwarmError::ShardIntegrity {
                        expected: sidecar_hash(expected_hash).to_string(),
                        actual: actual_hash,
                    });
                }
                tracing::info!("Update checksum verified (SHA256)");
            }
            None => {
                let _ = tokio::fs::remove_file(&tmp_path).await;
                return Err(SwarmError::Validation(
                    "Update rejected: no SHA256 checksum available. Release must include a .sha256 sidecar file.".to_string(),
                ));
            }
        }

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let tp = tmp_path.clone();
            tokio::task::spawn_blocking(move || -> Result<(), std::io::Error> {
                std::fs::set_permissions(&tp, std::fs::Permissions::from_mode(0o755))
            })
            .await
            .map_err(|e| SwarmError::Internal(format!("spawn_blocking: {e}")))?
            .map_err(SwarmError::Io)?;
        }

        tracing::info!(
            bytes = total,
            path = %tmp_path.display(),
            "Update binary downloaded"
        );

        Ok(tmp_path)
    }

    /// Apply the downloaded update: atomic rename of binaries.
    /// Does NOT restart the daemon — the user must restart manually.
    ///
    /// `latest_version` must be strictly newer than the running version.
    /// This guards against downgrade-by-replay: a stored `UpdateInfo`
    /// pointing at an older release must not be silently re-applied even
    /// if the SHA256 still matches.
    ///
    /// The staged file's hash is re-verified before the rename. Between
    /// download (where the hash was first verified) and apply, the staging
    /// file sits on disk for an unbounded interval (the dashboard "check /
    /// apply" buttons are separate calls). A process running as the same user
    /// can swap the staging file during that window. Re-hashing here closes
    /// that TOCTOU.
    ///
    /// Takes the whole [`UpdateInfo`] rather than a version and a checksum
    /// **so that the release signature cannot be left behind**. Three call
    /// sites reach this — the automatic installer, the dashboard button and
    /// `swarmllm update` — and every one of them already held an `UpdateInfo`
    /// and was passing two fields out of it. Passing the object means a caller
    /// cannot express "apply this, unverified"; see `.claude/rules/architecture.md`
    /// § "One invariant, N paths", rule 2.
    pub fn apply_update(
        &self,
        tmp_path: &std::path::Path,
        info: &UpdateInfo,
    ) -> Result<(), SwarmError> {
        self.apply_update_with_version(tmp_path, info)
    }

    fn apply_update_with_version(
        &self,
        tmp_path: &std::path::Path,
        info: &UpdateInfo,
    ) -> Result<(), SwarmError> {
        let latest_version = info.latest_version.as_str();
        let expected_checksum_sha256 = info.checksum_sha256.as_deref();
        tracing::debug!(path = %tmp_path.display(), "DIAG: apply_update starting");
        if !tmp_path.exists() {
            return Err(SwarmError::ServiceUnavailable(
                "Update file not found — download first".to_string(),
            ));
        }

        // SEC: the release must be signed by the key compiled into this build.
        // Re-checked here and not only at download time for the same reason the
        // hash is: the `UpdateInfo` and the staging file both sit around between
        // a dashboard "check" and a later "apply".
        self.verify_release_authenticity(info)?;

        // SEC: re-verify the version is strictly newer than the running build at
        // apply time. The version was checked in `check_for_update`, but the
        // UpdateInfo can sit in shared state for arbitrary time and a downgrade
        // would otherwise bypass the version gate.
        let current = env!("CARGO_PKG_VERSION");
        if !is_newer_version(current, latest_version) {
            return Err(SwarmError::Validation(format!(
                "Refusing to apply update: target version {latest_version} is not newer than running {current}"
            )));
        }

        // SEC: re-hash the staged file before rename. Closes the TOCTOU
        // between download (which verifies hash) and apply (which until
        // now only checked tmp_path.exists()). A local process can swap
        // the staged file during the gap; without re-verifying we'd then
        // rename adversary-supplied bytes onto the binary path.
        if let Some(expected) = expected_checksum_sha256 {
            use sha2::{Digest, Sha256};
            let bytes = std::fs::read(tmp_path)
                .map_err(|e| SwarmError::ServiceUnavailable(format!("read staged file: {e}")))?;
            let actual = hex::encode(Sha256::digest(&bytes));
            let expected_trimmed = sidecar_hash(expected);
            if !checksum_matches(expected, &actual) {
                let _ = std::fs::remove_file(tmp_path);
                return Err(SwarmError::Validation(format!(
                    "Staged update file SHA256 mismatch (expected {expected_trimmed}, got {actual}) — staging file rejected"
                )));
            }
        }

        // Put the new build at the canonical path, keeping the one it replaces
        // beside it. Which order that happens in is the only thing that differs
        // by platform, and it is settled inside `install_staged_binary`.
        let backup_path = install_staged_binary(tmp_path, &self.target.file)?;

        tracing::info!(
            new = %self.target.file.display(),
            backup = %backup_path.display(),
            version = %latest_version,
            "Update applied — restart required to use new version"
        );
        // Remember what we installed. If the restart does not take effect,
        // the next start compares this against the version compiled into
        // the running image and says so, instead of leaving an operator to
        // deduce it from process ids.
        if let Some(shared) = self.shared.as_ref() {
            if let Err(e) = shared
                .db
                .put_json(TREE_UPDATE, KEY_INSTALLED_VERSION, &latest_version)
            {
                tracing::warn!(error = %e, "Could not record the installed version");
            }
        }

        Ok(())
    }

    /// Wait for the node to go quiet, swap the binary, and restart into it.
    ///
    /// Only reached in `Install` mode. Everything here is best-effort: a node
    /// that cannot install must carry on serving on the old version, never fall
    /// over. Each failure therefore logs and returns, leaving the dashboard
    /// banner in place so a human can act.
    ///
    /// **A node asked to stop stops** — `shutdown` is asked before the install
    /// and after the drain, and `update_restart::restart_into` asks it again
    /// before the restart. On 2026-10-14 the live node took
    /// a SIGTERM while its update was still downloading, finished the download
    /// a second later inside the supervisor's 10 s grace, installed it and
    /// `exec`ed into it: the stop restarted the node, and the deploy that had
    /// sent it found the database held by a process it had just stopped. Under
    /// systemd the same `exec` keeps the stopped unit's process alive until
    /// `TimeoutStopSec` kills it. A staged download is reused at the next start
    /// (`download_update`), so nothing is lost by stopping.
    async fn install_and_restart(&self, info: &UpdateInfo, shutdown: &watch::Receiver<bool>) {
        let stop_asked = |stage: &str| {
            let asked = *shutdown.borrow();
            if asked {
                tracing::info!(
                    version = %info.latest_version,
                    stage,
                    "Stopping as asked rather than restarting into the update — the next start runs it"
                );
            }
            asked
        };
        if stop_asked("before installing") {
            return;
        }
        let Some(shared) = self.shared.as_ref() else {
            tracing::warn!("Automatic install skipped — no node state to drain against");
            return;
        };

        shared.emit_activity(
            crate::daemon::state::ActivityEvent::new(
                "update",
                "installing",
                format!(
                    "Installing v{} — finishing current work first",
                    info.latest_version
                ),
            )
            .with_toast("info", 8000),
        );

        // Waiting out in-flight work is the whole point: replacing the binary
        // under a running request is what made an "updated" node fail every
        // inference until someone restarted it by hand. From its start, no
        // new work for other computers until the restart (#444); a return
        // below drops the hold and the node takes work again.
        let drained = crate::update_restart::drain(shared).await;
        if stop_asked("after finishing current work") {
            return;
        }
        tracing::info!(
            drained_cleanly = drained.went_idle(),
            version = %info.latest_version,
            "Applying update"
        );

        let staged = self.preferred_tmp_path();
        if let Err(e) = self.apply_update(&staged, info) {
            tracing::error!(error = %e, "Update apply failed — staying on the current version");
            shared.emit_activity(
                crate::daemon::state::ActivityEvent::new(
                    "update",
                    "install_failed",
                    format!("Could not install v{}: {e}", info.latest_version),
                )
                .with_toast("error", 10000),
            );
            return;
        }
        // A stop asked by now is honoured inside `restart_into`, which logs it.
        if let crate::update_restart::NotRestarted::Failed(err) =
            crate::update_restart::restart_into(shared, &self.target.file, &drained).await
        {
            // exec only returns on failure. The binary IS updated at this point,
            // so the node keeps running the old image until something restarts
            // it — say so loudly rather than leaving it looking healthy (gotcha
            // #188).
            tracing::error!(
                error = %err,
                "Update installed but restarting into it failed — restart this node manually"
            );
        }
    }

    /// Compare the last recorded install against the running image, and say so
    /// loudly if a newer version is sitting on disk unused.
    async fn report_pending_restart(&self) {
        let Some(shared) = self.shared.as_ref() else {
            return;
        };
        let installed: Option<String> = shared
            .db
            .get_json::<String>(TREE_UPDATE, KEY_INSTALLED_VERSION)
            .ok()
            .flatten();
        let running = env!("CARGO_PKG_VERSION");
        let Some(pending) = restart_required_for(running, installed.as_deref()) else {
            return;
        };

        tracing::warn!(
            running = %pending.running,
            installed = %pending.installed,
            "A newer version is installed on disk than the one running — the restart into it \
             did not take effect. Restart this node to pick up v{}. (Process id and start time \
             are NOT evidence either way: an in-place update keeps both.)",
            pending.installed
        );
        shared.emit_activity(
            crate::daemon::state::ActivityEvent::new(
                "update",
                "restart_required",
                format!(
                    "v{} is installed but this computer is still running v{} — restart to use it",
                    pending.installed, pending.running
                ),
            )
            .with_toast("warning", 15000),
        );
        self.state.write().await.restart_required = Some(pending);
    }

    /// Download an update; `info.downloaded` says whether it can be installed.
    async fn fetch(&self, info: &mut UpdateInfo) -> Result<(), SwarmError> {
        let path = self.download_update(info).await?;
        // Only mark `downloaded = true` if the staging file is alongside the
        // running binary — that path is on the same filesystem so the atomic
        // rename in apply_update will succeed. The EPERM-fallback to temp_dir
        // typically lives on a different filesystem; apply will fail with
        // EXDEV. The dashboard "ready to apply" banner would otherwise mislead
        // the operator.
        info.downloaded = path == self.preferred_tmp_path();
        if info.downloaded {
            tracing::info!("Update downloaded and ready to apply");
        } else {
            tracing::warn!(
                path = %path.display(),
                "Update staged in temp dir — apply via package manager required"
            );
        }
        Ok(())
    }

    /// The look of a start whose last run ended by itself before it could have updated
    /// (`SharedState::looks_for_an_update_first`): made before anything else runs, for
    /// whatever ended that run may end this one too. Only where updates install by
    /// themselves. Never back to the version before: it may not read what this one wrote.
    ///
    /// Prior art: expo-updates' error recovery looks for a newer version after a crash
    /// at launch and starts that; WLED counts its crashes before it reads its settings.
    pub async fn look_before_the_start(&self, shutdown: &watch::Receiver<bool>) {
        use crate::config::UpdateMode;
        let mode = self.live_update_config().effective_mode();
        if mode != UpdateMode::Install || crate::http::offline_now() {
            return;
        }
        tracing::info!(
            "The last run ended by itself soon after its start — looking for a newer version \
             before this one goes on"
        );
        let looked = async {
            let Some(mut info) = self.check_for_update().await? else {
                tracing::info!("No newer version yet — starting as usual");
                return Ok(());
            };
            if should_stage_download(mode, &info, DownloadAsked::No) {
                self.fetch(&mut info).await?;
            }
            if info.downloaded {
                self.install_and_restart(&info, shutdown).await;
            }
            Ok::<_, SwarmError>(())
        };
        if let Err(e) = looked.await {
            tracing::warn!(error = %e, "Could not look for a newer version — starting as usual");
        }
    }

    /// Background update loop — checks periodically and stores results in shared state.
    pub async fn run(&self, mut shutdown_rx: watch::Receiver<bool>) {
        use crate::config::UpdateMode;

        // Did the last install actually take effect? The updater `exec`s into
        // the new binary, which keeps the process id and the kernel's start
        // time, so `ps` cannot tell "updated in place" from "never restarted"
        // (gotcha #277) — and an operator reported twice that they believed
        // their node had missed eight releases on exactly that evidence. Only
        // the node can answer it: it knows what it installed and what it is
        // running. Say so at every start rather than leaving it to forensics.
        self.report_pending_restart().await;

        let mode = self.config.effective_mode();
        // Say the resolved mode out loud, every start.
        //
        // An operator reported on 2026-08-09 that their node installed two
        // versions while they believed it was set to notify. Whether that was a
        // mistyped key, a `[update]` section that does not exist, or something
        // else could not be established from the outside, because nothing ever
        // stated what the node had actually concluded. The setting is resolved
        // from two fields (`mode`, falling back to the legacy `auto_update`),
        // which is exactly the kind of derivation worth printing rather than
        // leaving someone to infer from behaviour.
        tracing::info!(
            ?mode,
            configured_mode = ?self.config.mode,
            legacy_auto_update = ?self.config.auto_update,
            "Update mode resolved — 'install' is the only value that installs by itself"
        );
        if mode == UpdateMode::Off {
            // Deliberately does NOT return. Returning ended the task, so a user
            // who started with updates off and later turned them on got nothing
            // until the next restart — and "off" is exactly the state someone
            // changes their mind about. The loop below re-reads the mode each
            // pass and sleeps quietly while it stays off.
            tracing::info!(
                "Update checking is off (updates.mode = \"off\") — turning it on in \
                 Settings takes effect without a restart"
            );
        }

        // Initial check after a short delay (let daemon finish starting)
        tokio::select! {
            _ = tokio::time::sleep(std::time::Duration::from_secs(UPDATE_STARTUP_DELAY_SECS)) => {}
            _ = shutdown_rx.changed() => {
                if *shutdown_rx.borrow() { return; }
            }
        }

        // Whether the check about to run was brought forward by peers, and how
        // many such checks in a row found nothing (`nudged_check_spacing`).
        let mut nudged = false;
        let mut empty_nudged_checks = 0u32;
        // Looks in a row that failed: at the check, or at the download after it.
        let mut failed_looks = 0u32;
        // Those of them that GitHub or the line did not answer.
        let mut unanswered_looks = 0u32;
        loop {
            // Both of these are re-read every pass: a settings change has to
            // reach a task that sleeps for hours at a time.
            let live = self.live_update_config();
            let mode = live.effective_mode();
            let interval =
                std::time::Duration::from_secs(live.check_interval_hours.max(1) as u64 * 3600);

            // "Local network only" (#564) pauses the check as "off" does, and
            // for as long: GitHub is on the internet. Re-read every pass, so
            // turning the switch off resumes checking within the off recheck.
            if mode == UpdateMode::Off || crate::http::offline_now() {
                // Nothing is looked for, so nothing is wrong with looking.
                self.state.write().await.trouble = None;
                tokio::select! {
                    _ = tokio::time::sleep(sleep_while_off(interval)) => continue,
                    _ = shutdown_rx.changed() => {
                        if *shutdown_rx.borrow() { return; }
                        continue;
                    }
                }
            }

            // Same pass, same gate: anything past `Off` already talks to this
            // host. A failure leaves whatever we had. Not on a repeated look:
            // where GitHub counts requests, that one is for the release.
            if unanswered_looks == 0 && !self.api_is_shut() {
                match self.fetch_star_count().await {
                    Ok(stars) => self.state.write().await.github_stars = Some(stars),
                    Err(e) => tracing::debug!("star count refresh failed: {e}"),
                }
            }

            let mut found_an_update = false;
            let mut failed: Option<SwarmError> = None;
            match self.check_for_update().await {
                Ok(Some(info)) => {
                    found_an_update = true;
                    tracing::info!(
                        current = %info.current_version,
                        latest = %info.latest_version,
                        "Update available"
                    );

                    // Download from `Download` up; `Notify` only surfaces it.
                    // A managed install (package / hardened anchor) can never
                    // apply what it downloads, so it does not download at all —
                    // otherwise it re-fetches the release every check forever.
                    let mut info = info;
                    let should_download = should_stage_download(mode, &info, DownloadAsked::No);
                    if mode >= UpdateMode::Download && !info.self_update_supported {
                        // One wording for this, shared with `swarmllm update`
                        // and the dashboard: it names the folder and what to
                        // do about it, which "use your package manager" did
                        // not on a Mac with the binary in /Applications.
                        let advice = match self.self_update_blocker().await {
                            Some(b) => b.advice(),
                            None => "This installation cannot replace its own binary.".to_string(),
                        };
                        tracing::info!(
                            latest = %info.latest_version,
                            "Update available, but this node cannot install it. {advice}"
                        );
                    }
                    if should_download {
                        if let Err(e) = self.fetch(&mut info).await {
                            tracing::warn!(error = %e, "Failed to auto-download update");
                            failed = Some(e);
                        }
                    }

                    // Store in shared state and notify WebSocket clients
                    {
                        let mut state = self.state.write().await;
                        state.update_available = Some(info.clone());
                        state.last_checked = Some(chrono::Utc::now().to_rfc3339());
                        state.last_error = None;
                    }
                    let _ = self.dashboard_tx.send(
                        crate::daemon::state::DashboardSignal::UpdateAvailable(Box::new(
                            info.clone(),
                        )),
                    );

                    // Install mode finishes the job. Announce first (above) so
                    // the dashboard shows what is happening before the node
                    // goes away for a few seconds.
                    if mode == UpdateMode::Install && info.downloaded {
                        self.install_and_restart(&info, &shutdown_rx).await;
                    }
                }
                Ok(None) => {
                    tracing::debug!("No update available");
                }
                Err(e) => {
                    tracing::warn!(error = %e, "Update check failed");
                    let mut state = self.state.write().await;
                    state.last_checked = Some(chrono::Utc::now().to_rfc3339());
                    state.last_error = Some(e.to_string());
                    failed = Some(e);
                }
            }
            // Only what GitHub or the line did is tried again soon: a full disk or
            // a file that is refused would be fetched whole again to fail the same.
            unanswered_looks = match failed {
                Some(SwarmError::Network(_)) => unanswered_looks.saturating_add(1),
                _ => 0,
            };
            failed_looks = match failed {
                Some(_) => failed_looks.saturating_add(1),
                None => 0,
            };
            let met = self.met.lock().unwrap_or_else(|e| e.into_inner()).take();
            self.state.write().await.trouble = failed.map(|e| swarmllm_types::UpdateTrouble {
                looks_failed: failed_looks,
                met: match (e, met) {
                    (_, Some(met)) => met,
                    (SwarmError::Network(_), None) => "download".into(),
                    (SwarmError::Io(_), None) => "disk".into(),
                    (SwarmError::Validation(_) | SwarmError::ShardIntegrity { .. }, None) => {
                        "rejected".into()
                    }
                    _ => "other".into(),
                },
            });

            // A check peers brought forward that found nothing leaves the nudge
            // armed for the next time they say it (`nudged_check_spacing`).
            if nudged {
                if found_an_update {
                    empty_nudged_checks = 0;
                } else {
                    empty_nudged_checks = empty_nudged_checks.saturating_add(1);
                    if let Some(s) = self.shared.as_ref() {
                        s.events.rearm_update_nudge();
                    }
                }
            }
            nudged = false;

            // Wait for the next check interval, a corroborated peer-version
            // nudge, or shutdown. The nudge only brings the next GitHub check
            // forward — it names nothing and fetches nothing (see
            // `PeerVersionWatch`) — jittered so a whole swarm noticing one
            // release does not poll GitHub in the same second, and no closer
            // than `nudged_check_spacing` to the previous check.
            // A look that failed is made again within minutes
            // ([`after_a_failed_look`]), which no nudge puts off.
            let checked_at = std::time::Instant::now();
            let interval = match unanswered_looks {
                0 => interval,
                // Not all of a swarm at once, after an hour in which none got through.
                _ => {
                    after_a_failed_look(unanswered_looks, interval)
                        + std::time::Duration::from_secs(rand::random::<u64>() % 31)
                }
            };
            let nudge = self.shared.as_ref().map(|s| &s.events.update_nudge);
            tokio::select! {
                _ = tokio::time::sleep(interval) => {}
                _ = async {
                    match nudge {
                        Some(n) => n.notified().await,
                        None => std::future::pending::<()>().await,
                    }
                } => {
                    let since = checked_at.elapsed();
                    nudged = true;
                    let wait = nudged_check_spacing(empty_nudged_checks)
                        .saturating_sub(since)
                        .saturating_add(std::time::Duration::from_secs(
                            rand::random::<u64>() % (NUDGED_CHECK_MAX_JITTER_SECS + 1),
                        ))
                        .min(interval.saturating_sub(since));
                    tracing::info!(
                        in_secs = wait.as_secs(),
                        "Peers report a newer version — checking GitHub for it ahead of the \
                         hourly poll"
                    );
                    tokio::select! {
                        _ = tokio::time::sleep(wait) => {}
                        _ = shutdown_rx.changed() => {
                            if *shutdown_rx.borrow() {
                                tracing::debug!("Update checker shutting down");
                                return;
                            }
                        }
                    }
                }
                _ = shutdown_rx.changed() => {
                    if *shutdown_rx.borrow() {
                        tracing::debug!("Update checker shutting down");
                        return;
                    }
                }
            }
        }
    }
}

/// Compare two semver strings. Returns true if `latest` is newer than `current`.
pub(crate) fn is_newer_version(current: &str, latest: &str) -> bool {
    let parse = |s: &str| -> (u64, u64, u64) {
        let parts: Vec<&str> = s.split('.').collect();
        let major = parts.first().and_then(|p| p.parse().ok()).unwrap_or(0);
        let minor = parts.get(1).and_then(|p| p.parse().ok()).unwrap_or(0);
        let patch = parts
            .get(2)
            .and_then(|p| {
                // Handle pre-release suffixes like "1.0.0-rc1"
                p.split('-').next().and_then(|n| n.parse().ok())
            })
            .unwrap_or(0);
        (major, minor, patch)
    };

    let (c_major, c_minor, c_patch) = parse(current);
    let (l_major, l_minor, l_patch) = parse(latest);

    if (l_major, l_minor, l_patch) > (c_major, c_minor, c_patch) {
        return true;
    }
    // Same base version: promote pre-release to stable (e.g., 0.2.0-rc1 → 0.2.0)
    if (l_major, l_minor, l_patch) == (c_major, c_minor, c_patch) {
        let current_is_prerelease = current.contains('-');
        let latest_is_stable = !latest.contains('-');
        if current_is_prerelease && latest_is_stable {
            return true;
        }
    }
    false
}

/// Is this the Intel Mac build, running translated on an Apple chip?
///
/// Someone who downloaded the wrong of the two Mac files kept updating to it,
/// and translated code has none of the ARM kernels. Apple's own test
/// (developer.apple.com, "About the Rosetta translation environment").
fn translated_by_rosetta() -> bool {
    #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
    {
        let mut translated: libc::c_int = 0;
        let mut size = std::mem::size_of::<libc::c_int>();
        // SAFETY: the name is a C string, and `size` says how much the kernel
        // may write into the one integer it is given.
        let answered = unsafe {
            libc::sysctlbyname(
                c"sysctl.proc_translated".as_ptr(),
                std::ptr::from_mut(&mut translated).cast(),
                &mut size,
                std::ptr::null_mut(),
                0,
            )
        };
        answered == 0 && translated == 1
    }
    #[cfg(not(all(target_os = "macos", target_arch = "x86_64")))]
    {
        false
    }
}

/// The processor an update is fetched for: the machine's own, where the
/// running build is one it only translates.
fn arch_to_update_to(built_for: &'static str, translated: bool) -> &'static str {
    if translated {
        "aarch64"
    } else {
        built_for
    }
}

/// Return (os, arch) strings matching GitHub release asset naming.
fn platform_strings() -> (&'static str, &'static str) {
    let os = if cfg!(target_os = "linux") {
        "linux"
    } else if cfg!(target_os = "macos") {
        "macos"
    } else if cfg!(target_os = "windows") {
        "windows"
    } else {
        "unknown"
    };

    let arch = if cfg!(target_arch = "x86_64") {
        "x86_64"
    } else if cfg!(target_arch = "aarch64") {
        "aarch64"
    } else {
        "unknown"
    };

    (os, arch_to_update_to(arch, translated_by_rosetta()))
}

/// Put `staged` at `binary`, keeping the build it replaces beside it, and
/// answer with the path that older build now lives at.
///
/// The platforms differ in exactly one respect — whether the destination can be
/// replaced while a process is running it — and that difference is confined to
/// this function, so everything around it (verifying the download, logging what
/// happened, recording what was installed) has one implementation.
fn install_staged_binary(
    staged: &std::path::Path,
    binary: &std::path::Path,
) -> Result<PathBuf, SwarmError> {
    #[cfg(not(target_os = "windows"))]
    {
        let backup = binary.with_extension("old");

        // Keep a rollback copy WITHOUT moving the original out of the way, then
        // replace the binary in a single atomic step. See
        // `preserve_current_binary` for why the order matters.
        if binary.exists() {
            preserve_current_binary(binary, &backup).map_err(|e| {
                SwarmError::ServiceUnavailable(format!("Failed to back up current binary: {e}"))
            })?;
        }

        // Nothing to roll back on failure: the binary was never moved. It is
        // still the old version, which is exactly what a failed update should
        // leave behind.
        swap_binary_into_place(staged, binary).map_err(|e| {
            SwarmError::ServiceUnavailable(format!(
                "Failed to install update (binary left untouched): {e}"
            ))
        })?;

        Ok(backup)
    }

    #[cfg(target_os = "windows")]
    {
        // `.old.exe` rather than `.old`: if the machine dies between the two
        // renames, this file is the only build left on disk, and a name Windows
        // will still run is the difference between "rename one file" and
        // "work out what happened and download the release again" for the
        // person it happens to.
        let backup = binary.with_extension("old.exe");
        swap_by_moving_aside(staged, binary, &backup)
            .map_err(|e| SwarmError::ServiceUnavailable(format!("Failed to install update: {e}")))
    }
}

/// Replace a binary that is running, by moving it out of the way first.
///
/// **Windows does allow the image of a running process to be renamed.** It
/// refuses to WRITE to that image or DELETE it — which is what makes the Unix
/// swap below impossible there — but a rename only rewrites the directory
/// entry, and the loader holds the file with `FILE_SHARE_DELETE`, so moving the
/// running `.exe` aside succeeds and frees its path for the replacement. This
/// is the mechanism Windows self-updaters use; `self-replace` is the reference
/// implementation, and is this same pair of renames:
/// <https://github.com/mitsuhiko/self-replace/blob/main/src/windows.rs>.
///
/// Until 2026-09-14 this was an unconditional refusal whose comment asserted
/// the opposite — *"Windows locks the running .exe — rename fails with
/// ACCESS_DENIED"* — so no Windows node had ever installed an update, by the
/// daemon's own setting or by `swarmllm update`, in any release (report #033).
/// The claim was never measured: it is true of *overwriting* a running image,
/// which is a different operation, and the two were conflated.
///
/// **The order here is forced, and it is the dangerous one.** Unix keeps a
/// rollback copy and then replaces the binary with a single atomic rename, so
/// the canonical path is never empty — `preserve_current_binary` records the
/// two-day outage that bought that rule. Windows cannot do it in that order:
/// the destination has to be vacated before anything can be put there. The
/// window is two directory updates wide and cannot be closed, so it is made
/// survivable instead — the rename back below for the failure we can see, and a
/// backup a person can double-click for the one we cannot.
///
/// Answers with the path the previous build now lives at.
#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
fn swap_by_moving_aside(
    staged: &std::path::Path,
    binary: &std::path::Path,
    backup: &std::path::Path,
) -> std::io::Result<PathBuf> {
    // Reclaim what the last update left. On Unix the backup is a hard link and
    // costs nothing; here it is a whole second copy of the program, so leaving
    // them to accumulate costs the user a release per update. Best-effort, because
    // a previous build that a process is still RUNNING cannot be removed — and
    // that is precisely the case the numbered fallback covers.
    let _ = std::fs::remove_file(backup);

    let moved_to = rename_to_first_free(binary, backup)?;

    match std::fs::rename(staged, binary) {
        Ok(()) => Ok(moved_to),
        Err(swap_err) => match std::fs::rename(&moved_to, binary) {
            // Put it back. Without this the node has no program at the path
            // that starts it, which is the same brick the Unix ordering exists
            // to avoid — reached here by a failure we can both see and undo.
            Ok(()) => Err(std::io::Error::new(
                swap_err.kind(),
                format!(
                    "could not put the new version at {} ({swap_err}) — the previous version was \
                     put back, and this node is unchanged",
                    binary.display()
                ),
            )),
            Err(rollback_err) => Err(std::io::Error::new(
                swap_err.kind(),
                format!(
                    "could not put the new version at {} ({swap_err}), and could not put the \
                     previous one back either ({rollback_err}). This node's program is now the \
                     file at {} — rename it to {} to start it again",
                    binary.display(),
                    moved_to.display(),
                    binary.display()
                ),
            )),
        },
    }
}

/// Rename `from` to `preferred`, falling back to `preferred` numbered `.1`,
/// `.2`, … when that name is held by something that will not move.
///
/// The name is held when a previous update's binary is still being RUN — a node
/// that updated twice without being restarted in between. Windows will not let
/// that file be replaced while a process has it open, and failing a whole
/// update over the choice of a name is a poor trade when the folder has room
/// for another one.
#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
fn rename_to_first_free(
    from: &std::path::Path,
    preferred: &std::path::Path,
) -> std::io::Result<PathBuf> {
    // The FIRST error is the one worth reporting: it describes the name the
    // caller asked for, and the numbered attempts after it are this function's
    // own business.
    let first_err = match std::fs::rename(from, preferred) {
        Ok(()) => return Ok(preferred.to_path_buf()),
        Err(e) => e,
    };
    for n in 1..=9u32 {
        let alt = numbered_sibling(preferred, n);
        if alt.exists() {
            continue;
        }
        if std::fs::rename(from, &alt).is_ok() {
            return Ok(alt);
        }
    }
    Err(first_err)
}

/// `swarmllm.old.exe` + 2 → `swarmllm.old.2.exe`.
///
/// The number lands BEFORE the extension so the result is still a file Windows
/// will run — the whole reason the backup is named `.exe` in the first place.
#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
fn numbered_sibling(path: &std::path::Path, n: u32) -> PathBuf {
    let stem = path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let name = match path.extension() {
        Some(ext) => format!("{stem}.{n}.{}", ext.to_string_lossy()),
        None => format!("{stem}.{n}"),
    };
    path.with_file_name(name)
}

/// Keep a rollback copy of the running binary at `backup`, **without removing
/// the original**.
///
/// The distinction is the whole point. The previous implementation *renamed*
/// the binary to `.old` and then renamed the download into place, which leaves
/// a window — however short — where the path systemd invokes does not exist. If
/// the machine dies in that window the service is bricked: systemd reports
/// `status=203/EXEC` in a restart loop with no binary on disk.
///
/// **That is not hypothetical.** Reported on 0.3.57 → 0.3.58 (Debian 13 LXC,
/// `mode = "install"`): the host became unresponsive mid-swap, leaving a valid
/// `swarmllm.old` (0.3.57) and a valid `swarmllm.update.tmp` (0.3.58) and
/// nothing at `swarmllm`. It took **two days** to surface, because the running
/// process kept serving from its open inode and reported the new version over
/// the API the entire time — so the failure appeared long after the update that
/// caused it, pointing at nothing.
///
/// Hard-links first: the release binary is ~1 GB, and a link is instant and
/// costs no space while still pinning the old inode as a rollback target. Falls
/// back to a copy on filesystems that refuse links.
#[cfg(not(target_os = "windows"))]
fn preserve_current_binary(
    binary: &std::path::Path,
    backup: &std::path::Path,
) -> std::io::Result<()> {
    // `hard_link` fails if the destination exists, and a previous update will
    // have left one.
    if backup.exists() {
        std::fs::remove_file(backup)?;
    }
    match std::fs::hard_link(binary, backup) {
        Ok(()) => Ok(()),
        Err(_) => std::fs::copy(binary, backup).map(|_| ()),
    }
}

/// Replace `binary` with `staged` in one atomic step.
///
/// `rename(2)` over an existing destination is atomic: any observer sees either
/// the old file or the new one, never nothing. That is what keeps the service
/// startable if the machine dies mid-update.
///
/// Permissions are set on the staged file BEFORE the rename, so the destination
/// is never briefly non-executable either. `download_update` already chmods what
/// it writes; this covers a file staged by an older build or restored by hand.
#[cfg(not(target_os = "windows"))]
fn swap_binary_into_place(
    staged: &std::path::Path,
    binary: &std::path::Path,
) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(staged, std::fs::Permissions::from_mode(0o755))?;
    }
    std::fs::rename(staged, binary)
}

/// Extract the bare hash from a `.sha256` sidecar body.
///
/// Sidecars are written as `"<hash>  <filename>"` by both `shasum -a 256`
/// (Linux/macOS) and the PowerShell step in `release.yml` (Windows), so take
/// only the first whitespace-delimited token.
fn sidecar_hash(sidecar_body: &str) -> &str {
    sidecar_body
        .split_whitespace()
        .next()
        .unwrap_or(sidecar_body)
}

/// Whether a freshly computed hex digest matches a `.sha256` sidecar body.
///
/// Single source of truth for the checksum contract, shared by the download
/// path and the pre-rename re-verification. Two things it must get right:
///
/// - **Sidecar format**: `"<hash>  <filename>"`, not a bare hash.
/// - **Case**: hex is case-insensitive, and the sidecars are produced by a
///   different tool per platform (`shasum` lowercases; PowerShell's
///   `Get-FileHash` uppercases and `release.yml` re-lowercases it). Comparing
///   case-sensitively would make every Windows update fail with a
///   tamper-looking integrity error the day that `.ToLower()` is dropped.
fn checksum_matches(sidecar_body: &str, actual_hash: &str) -> bool {
    actual_hash.eq_ignore_ascii_case(sidecar_hash(sidecar_body))
}

/// Whether an already-staged file is exactly the binary `expected` describes.
///
/// Streams the file rather than reading it whole: the CUDA release binary is
/// ~1 GB, and this runs on a node that may be busy serving. Any read failure —
/// no such file, unreadable, a directory — answers `false`, which is the safe
/// direction: the caller then downloads, rather than trusting something it
/// could not check.
async fn staged_file_matches(staged: &std::path::Path, expected: &str) -> bool {
    use sha2::{Digest, Sha256};
    use tokio::io::AsyncReadExt;

    let Ok(mut file) = tokio::fs::File::open(staged).await else {
        return false;
    };
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        match file.read(&mut buf).await {
            Ok(0) => break,
            Ok(n) => hasher.update(&buf[..n]),
            Err(_) => return false,
        }
    }
    checksum_matches(expected, &hex::encode(hasher.finalize()))
}

/// Build-variant suffix for release asset names (`""` for a CPU build).
///
/// The OS/arch pair alone does not identify a release binary: a GPU build and a
/// CPU build share both. Without this, a CUDA node matched
/// `swarmllm-linux-x86_64` — the *CPU* asset — and updated itself into a
/// GPU-less binary, silently losing the only capability that made the machine
/// worth running. The variant is a compile-time property of the running
/// binary, so read it from cfg rather than probing the host for a GPU: what
/// matters is which artefact this binary was built from, not what hardware it
/// happens to be sitting on.
///
/// Keep in sync with the `bare_asset` names in `.github/workflows/release.yml` —
/// `every_published_build_asks_for_its_own_asset` checks each build there,
/// with its features expanded through `Cargo.toml`.
/// `candle-cuda` is included here, not just `cuda`. The published Linux GPU
/// asset is built `--features cuda`, which pulls in `candle-cuda` — but the
/// documented local GPU build is `--features candle-cuda` alone, and the split
/// engine (which is what actually runs inference) is GPU-capable with just
/// that. Keying only on `cuda` classified those builds as CPU, so they resolved
/// the CPU asset and updated their own GPU support away.
fn build_variant_suffix() -> &'static str {
    variant_suffix_for(
        cfg!(feature = "windows-gpu"),
        cfg!(any(feature = "cuda", feature = "candle-cuda")),
    )
}

/// The variant a build with these features asks for, apart from `cfg!` so every
/// published build can be checked, not only the one a test binary happens to be.
///
/// **`windows-gpu` is asked FIRST because it enables `candle-cuda`** (Cargo.toml).
/// Asked second, behind the CUDA test, every Windows graphics-card build asked for
/// `swarmllm-windows-x86_64-cuda.exe` — a file no release has published — and
/// skipped every update from v0.3.53 on, with only a log line to say so
/// (#768: a Windows RTX 4060 node sat on v0.3.204 through eleven releases). The
/// unit test beside this asserted the same order it was checking, so it passed.
fn variant_suffix_for(windows_gpu: bool, cuda: bool) -> &'static str {
    if windows_gpu {
        "-gpu"
    } else if cuda {
        "-cuda"
    } else {
        ""
    }
}

/// Is this a CPU-variant build sitting on a machine that has a usable GPU?
///
/// The variant is a compile-time property, deliberately: what may be installed
/// is decided by which artefact is running, not by what hardware it happens to
/// find. That is right, but it makes the CPU variant a **one-way trapdoor** —
/// a node that lands on the CPU binary once will resolve the CPU asset forever
/// after, because the running binary is the thing being asked. It keeps
/// updating "successfully" while the GPU sits idle, and nothing says so.
///
/// Reported 2026-07-29 by a tester who had been manually reinstalling the
/// `-cuda` asset after every update and could find nothing in the UI or logs
/// explaining why it kept reverting.
///
/// So: detect the mismatch and say it out loud. We do NOT silently switch
/// variants — a GPU being present is not proof its driver stack can run the
/// CUDA build, and installing an unusable binary is worse than a slow one.
pub fn cpu_build_on_gpu_host() -> Option<String> {
    if !build_variant_suffix().is_empty() {
        return None;
    }
    let (name, _vram) = crate::model::auto_manage::vram::detect_gpu();
    name
}

/// Compose a release asset name. Pure so every published variant can be
/// pinned by tests, not just the one this binary happens to be.
///
/// `packaging` is REQUIRED (#538): an AppImage that asked for the bare
/// binary would write a program over the image that holds it — a file the
/// AppImage runtime cannot start.
fn asset_name_for(
    os: &str,
    arch: &str,
    variant: &str,
    windows: bool,
    packaging: Packaging,
) -> String {
    let ext = match packaging {
        Packaging::AppImage => ".AppImage",
        Packaging::Bare if windows => ".exe",
        Packaging::Bare => "",
    };
    format!("swarmllm-{os}-{arch}{variant}{ext}")
}

/// Does this processor support AVX2?
///
/// A genuine runtime check of the CPU, unlike the GPU question — there is no
/// equivalent of "the hardware is present but its driver stack cannot use it".
/// If the instruction set is reported, a binary compiled for it will run.
fn host_has_avx2() -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        false
    }
}

/// Redirect a pre-AVX2 processor to the `-baseline` asset.
///
/// **Every x86-64 asset is built for the `x86-64-v3` baseline**, which requires
/// AVX2 (Intel Haswell 2013, AMD Excavator 2015). That is what makes the default
/// download fast: candle gates its hand-written quantized kernels on
/// `#[cfg(target_feature = "avx2")]`, so at the old default target they were
/// compiled out and every processor ran a scalar fallback — measured 3.09x
/// slower. Upstream candle knows (huggingface/candle#1818) and has not fixed it.
///
/// A processor older than that cannot execute those binaries at all, so it gets
/// a `-baseline` asset built with no raised target.
///
/// **When no baseline asset exists the returned name will not resolve and the
/// caller skips the update.** That is deliberate and is the safe direction:
/// staying on a working older binary beats installing one that dies on its first
/// instruction, which for a node that updates itself is unrecoverable (gotcha
/// #246 — a node was once left with no working binary at all). It is why this
/// asks `is_x86_feature_detected!` rather than inferring anything.
///
/// GPU builds get the same treatment. No `-cuda-baseline` is published — a
/// pre-2013 processor with a modern GPU is vanishingly rare — so such a host
/// stops updating and says so, rather than being handed something broken.
fn host_asset_name(default_name: &str) -> String {
    if wants_baseline_asset(
        cfg!(any(target_arch = "x86", target_arch = "x86_64")) && !translated_by_rosetta(),
        host_has_avx2(),
    ) {
        return baseline_asset_name(default_name);
    }
    default_name.to_string()
}

/// Should this host be redirected to the `-baseline` asset?
///
/// **The AVX2 question is x86-only, and asking it of any other architecture
/// gets a `false` that means something completely different.**
/// `host_has_avx2` returns `false` on a non-x86 target because there is no such
/// instruction set to detect — not because the processor is old. Feeding that
/// straight into the redirect sent **every Apple Silicon Mac** to
/// `swarmllm-macos-aarch64-baseline`, which is not published and never will be,
/// so the caller found no matching asset and returned `Ok(None)`.
///
/// `Ok(None)` is how this module says *you are already up to date*. So an M4 Mac
/// mini had auto-update switched on, was told there was nothing to install, and
/// sat nine releases behind — while its log gave the reason as "this processor
/// does not support AVX2", which is not true of any Apple Silicon machine and
/// would have sent anyone reading it in the wrong direction. Reported by a
/// non-technical user 2026-09-01, who had no way to see any of that.
///
/// Pure and taking both facts as arguments for the reason
/// [`baseline_asset_name`] is split out: the interesting cases are exactly the
/// hardware the machine running the tests does not have.
fn wants_baseline_asset(is_x86: bool, has_avx2: bool) -> bool {
    is_x86 && !has_avx2
}

/// The `-baseline` sibling of an asset name.
///
/// Split out from [`host_asset_name`] so it can be tested on any machine: the
/// redirect only fires on a processor without AVX2, which is exactly the
/// hardware a developer or CI runner is least likely to have — a test routed
/// through the host check silently asserts nothing on almost every machine that
/// runs it. This is the safety-critical half: a wrong name here means an old
/// processor asks for an asset nobody publishes and stops updating.
fn baseline_asset_name(default_name: &str) -> String {
    // Insert before any extension: `...x86_64.exe` -> `...x86_64-baseline.exe`.
    match default_name.rsplit_once('.') {
        Some((stem, ext)) => format!("{stem}-baseline.{ext}"),
        None => format!("{default_name}-baseline"),
    }
}

/// Name of the release asset this build, packaged this way, updates itself from.
fn update_asset_name(packaging: Packaging) -> String {
    let (os, arch) = platform_strings();
    asset_name_for(
        os,
        arch,
        build_variant_suffix(),
        cfg!(target_os = "windows"),
        packaging,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rel(tag: &str, prerelease: bool, draft: bool) -> GitHubRelease {
        GitHubRelease {
            tag_name: tag.to_string(),
            body: None,
            published_at: None,
            assets: vec![],
            prerelease,
            draft,
            from_the_page: false,
        }
    }

    /// **A withdrawn release is forgotten at the next check** — no longer
    /// offered, nor the newest release peers are judged by. It stayed until a
    /// restart (security review, 2026-11-04). A held update the check still
    /// finds, or one older than it, is kept.
    #[test]
    fn a_withdrawn_release_is_forgotten_at_the_next_check() {
        let held = |version: &str| UpdateState {
            update_available: Some(UpdateInfo {
                latest_version: version.into(),
                current_version: "0.3.270-alpha".into(),
                download_url: String::new(),
                changelog: String::new(),
                published_at: String::new(),
                checksum_sha256: None,
                sidecar_body: None,
                signature_minisig: None,
                asset_name: None,
                signature_verified: true,
                downloaded: false,
                self_update_supported: true,
                self_update_blocked: None,
                install_dir: None,
            }),
            ..Default::default()
        };
        let mut withdrawn = held("0.3.272-alpha");
        forget_a_withdrawn_update(&mut withdrawn, "0.3.271-alpha");
        assert!(withdrawn.update_available.is_none());
        let mut still_out = held("0.3.271-alpha");
        forget_a_withdrawn_update(&mut still_out, "0.3.271-alpha");
        assert!(still_out.update_available.is_some());
        let mut nothing = UpdateState::default();
        forget_a_withdrawn_update(&mut nothing, "0.3.271-alpha");
        assert!(nothing.update_available.is_none());
    }

    /// #107's residual: with updates off, turning them on must be noticed in
    /// about a minute, not after a whole check interval.
    #[test]
    fn turning_updates_on_is_noticed_within_a_minute_whatever_the_interval() {
        let hour = std::time::Duration::from_secs(3600);
        for hours in [1u64, 6, 24] {
            assert_eq!(sleep_while_off(hour * hours as u32), UPDATE_OFF_RECHECK);
        }
        assert!(UPDATE_OFF_RECHECK <= std::time::Duration::from_secs(60));
        // Never LONGER than the interval the node was configured with.
        let short = std::time::Duration::from_secs(10);
        assert_eq!(sleep_while_off(short), short);
    }

    #[test]
    fn select_target_release_respects_mode() {
        // Newest-first, as GitHub returns them: a draft alpha, a published
        // alpha, then a stable release.
        let releases = vec![
            rel("v0.4.0-alpha", true, true),  // draft — never selected
            rel("v0.3.0-alpha", true, false), // published pre-release
            rel("v0.2.0", false, false),      // stable
        ];

        // Stable/Disabled (include_prereleases = false) → newest *stable*.
        assert_eq!(
            select_target_release(&releases, false).unwrap().tag_name,
            "v0.2.0"
        );
        // All (include_prereleases = true) → newest non-draft, incl. pre-release.
        assert_eq!(
            select_target_release(&releases, true).unwrap().tag_name,
            "v0.3.0-alpha"
        );
    }

    #[test]
    fn select_target_release_none_when_only_prereleases_in_stable() {
        // A fresh repo whose only published releases are alphas: Stable mode
        // finds nothing (so auto-update stays quiet instead of downgrading).
        let releases = vec![
            rel("v0.3.0-alpha", true, false),
            rel("v0.2.0-alpha", true, false),
        ];
        assert!(select_target_release(&releases, false).is_none());
        assert_eq!(
            select_target_release(&releases, true).unwrap().tag_name,
            "v0.3.0-alpha"
        );
    }

    #[test]
    fn select_target_release_skips_drafts() {
        let releases = vec![rel("v0.3.0", false, true), rel("v0.2.0", false, false)];
        // Even in "include prereleases" mode, drafts are skipped.
        assert_eq!(
            select_target_release(&releases, true).unwrap().tag_name,
            "v0.2.0"
        );
    }

    #[test]
    fn semver_newer() {
        assert!(is_newer_version("0.1.0", "0.2.0"));
        assert!(is_newer_version("0.1.0", "1.0.0"));
        assert!(is_newer_version("1.0.0", "1.0.1"));
        assert!(is_newer_version("0.9.9", "1.0.0"));
    }

    #[test]
    fn semver_same_or_older() {
        assert!(!is_newer_version("0.1.0", "0.1.0"));
        assert!(!is_newer_version("1.0.0", "0.9.0"));
        assert!(!is_newer_version("2.0.0", "1.99.99"));
    }

    /// The patch number rolls past 99 at this release, and a string compare
    /// would send every node the wrong way: "0.3.100" sorts BEFORE "0.3.99"
    /// lexicographically, so an updater comparing text would decide the new
    /// release is older and silently never offer it. The parse is numeric, so
    /// it is right — this pins that it stays right, at the point where a
    /// regression would first bite.
    #[test]
    fn a_three_digit_patch_is_newer_than_a_two_digit_one() {
        assert!(is_newer_version("0.3.99-alpha", "0.3.100-alpha"));
        assert!(!is_newer_version("0.3.100-alpha", "0.3.99-alpha"));
        assert!(is_newer_version("0.3.100-alpha", "0.3.101-alpha"));
        // And across the minor boundary, where the same trap exists.
        assert!(is_newer_version("0.9.0", "0.10.0"));
        assert!(!is_newer_version("0.10.0", "0.9.0"));
    }

    #[test]
    fn semver_with_v_prefix() {
        // The tag is stripped of 'v' before calling is_newer_version
        assert!(is_newer_version("0.1.0", "0.2.0"));
    }

    #[test]
    fn semver_prerelease_stripped() {
        assert!(is_newer_version("0.1.0", "0.2.0-rc1"));
        assert!(!is_newer_version("0.2.0", "0.2.0-rc1"));
    }

    #[test]
    fn platform_detection() {
        let (os, arch) = platform_strings();
        // Just verify they return non-"unknown" on common platforms
        #[cfg(target_os = "linux")]
        assert_eq!(os, "linux");
        #[cfg(target_arch = "x86_64")]
        assert_eq!(arch, "x86_64");
        // Suppress warnings on other platforms
        let _ = (os, arch);
    }

    /// The redirect that stopped every Apple Silicon Mac from ever updating.
    ///
    /// `host_has_avx2` answers `false` on a non-x86 target because the question
    /// does not apply there, and that `false` used to be read as "old
    /// processor, send it to the baseline build". No `-baseline` is published
    /// for macOS aarch64, so the update was skipped — and skipped is reported
    /// as *up to date*.
    #[test]
    fn only_an_x86_processor_without_avx2_wants_the_baseline_asset() {
        // Apple Silicon, and any other non-x86 host: the plain asset, always.
        assert!(!wants_baseline_asset(false, false));
        // A non-x86 host claiming AVX2 is not a real configuration, but the
        // answer must not depend on the irrelevant argument.
        assert!(!wants_baseline_asset(false, true));
        // The case the redirect exists for: pre-2013 x86 (gotcha #246).
        assert!(wants_baseline_asset(true, false));
        // Ordinary x86: the default asset, which is built for x86-64-v3.
        assert!(!wants_baseline_asset(true, true));
    }

    /// The whole point is the name that gets requested, so pin that too — a
    /// predicate can be right while the string it feeds is still wrong.
    #[test]
    fn an_apple_silicon_host_asks_for_the_asset_that_is_actually_published() {
        // What `update_asset_name()` produces on macOS aarch64.
        let published = "swarmllm-macos-aarch64";
        let requested = if wants_baseline_asset(false, false) {
            baseline_asset_name(published)
        } else {
            published.to_string()
        };
        assert_eq!(
            requested, published,
            "an Apple Silicon node is asking for an asset the release does not contain, \
             so it will report itself up to date for ever"
        );
    }

    /// Pins the bare-binary asset names against
    /// `.github/workflows/release.yml`'s `bare_asset` matrix fields. If a name
    /// changes on either side without the other, auto-update silently stops
    /// finding a binary — the failure is a quiet "no update available", not an
    /// error, so nothing else would catch the drift.
    /// The Intel build running translated on an Apple chip updates to the
    /// Apple build, whose name is one the release publishes; every other build
    /// keeps its own processor's.
    #[test]
    fn an_intel_build_on_an_apple_chip_updates_to_the_apple_build() {
        let asks_for = |built_for, translated| {
            let arch = arch_to_update_to(built_for, translated);
            asset_name_for("macos", arch, "", false, Packaging::Bare)
        };
        assert_eq!(asks_for("x86_64", true), "swarmllm-macos-aarch64");
        assert_eq!(asks_for("x86_64", false), "swarmllm-macos-x86_64");
        assert_eq!(asks_for("aarch64", false), "swarmllm-macos-aarch64");
    }

    #[test]
    fn asset_names_match_the_published_release_matrix() {
        use Packaging::{AppImage, Bare};
        for (os, arch, variant, windows, packaging, expected) in [
            ("linux", "x86_64", "", false, Bare, "swarmllm-linux-x86_64"),
            (
                "linux",
                "x86_64",
                "-cuda",
                false,
                Bare,
                "swarmllm-linux-x86_64-cuda",
            ),
            (
                "linux",
                "x86_64",
                "",
                false,
                AppImage,
                "swarmllm-linux-x86_64.AppImage",
            ),
            (
                "linux",
                "x86_64",
                "-cuda",
                false,
                AppImage,
                "swarmllm-linux-x86_64-cuda.AppImage",
            ),
            (
                "macos",
                "aarch64",
                "",
                false,
                Bare,
                "swarmllm-macos-aarch64",
            ),
            // An Intel Mac (#557): before the release matrix built it, the name
            // an Intel Mac's source build asked for and never found.
            ("macos", "x86_64", "", false, Bare, "swarmllm-macos-x86_64"),
            (
                "windows",
                "x86_64",
                "",
                true,
                Bare,
                "swarmllm-windows-x86_64.exe",
            ),
            (
                "windows",
                "x86_64",
                "-gpu",
                true,
                Bare,
                "swarmllm-windows-x86_64-gpu.exe",
            ),
        ] {
            assert_eq!(
                asset_name_for(os, arch, variant, windows, packaging),
                expected
            );
        }
    }

    /// Inside an AppImage the file an update replaces — and the restart
    /// starts — is the image, never the program on its read-only mount; and
    /// the asset that replaces it is the AppImage (#538).
    #[test]
    fn an_appimage_updates_the_image_file_not_the_program_on_its_mount() {
        let target = InstallTarget::from_parts(
            PathBuf::from("/tmp/.mount_swarmlAbC123/usr/bin/swarmllm"),
            Some("/home/me/Apps/swarmllm-linux-x86_64-cuda.AppImage".into()),
            Some("/tmp/.mount_swarmlAbC123".into()),
        );
        assert_eq!(
            target,
            InstallTarget {
                file: PathBuf::from("/home/me/Apps/swarmllm-linux-x86_64-cuda.AppImage"),
                packaging: Packaging::AppImage,
            }
        );
        assert_eq!(
            asset_name_for("linux", "x86_64", "-cuda", false, target.packaging),
            "swarmllm-linux-x86_64-cuda.AppImage"
        );
        // `--appimage-extract-and-run`: APPDIR is the extracted folder, and the
        // answer is the same.
        let extracted = InstallTarget::from_parts(
            PathBuf::from("/tmp/appimage_extracted_0f3c/usr/bin/swarmllm"),
            Some("/home/me/swarmllm-linux-x86_64.AppImage".into()),
            Some("/tmp/appimage_extracted_0f3c".into()),
        );
        assert_eq!(extracted.packaging, Packaging::AppImage);
        assert_eq!(
            extracted.file,
            PathBuf::from("/home/me/swarmllm-linux-x86_64.AppImage")
        );
    }

    /// A `TMPDIR` that is a link: the runtime names the mount through the
    /// link, the kernel names the running program through the real folder. The
    /// image is still the file an update replaces (#538).
    #[cfg(unix)]
    #[test]
    fn an_appimage_mounted_under_a_linked_temp_folder_still_updates_the_image() {
        let tmp = tempfile::tempdir().unwrap();
        let real = tmp.path().join("real-tmp");
        let mount = real.join(".mount_swarmlXyZ");
        std::fs::create_dir_all(mount.join("usr/bin")).unwrap();
        let linked = tmp.path().join("linked-tmp");
        std::os::unix::fs::symlink(&real, &linked).unwrap();
        let exe = std::fs::canonicalize(mount.join("usr/bin"))
            .unwrap()
            .join("swarmllm");

        let target = InstallTarget::from_parts(
            exe,
            Some("/home/me/swarmllm-linux-x86_64.AppImage".into()),
            Some(linked.join(".mount_swarmlXyZ").into_os_string()),
        );
        assert_eq!(target.packaging, Packaging::AppImage);
        assert_eq!(
            target.file,
            PathBuf::from("/home/me/swarmllm-linux-x86_64.AppImage")
        );

        // Both named through the link (macOS's temp folder, `/var` →
        // `/private/var`, where the suite names the program as it made it):
        // resolving the mount alone read the program as outside it (CI,
        // 2026-12-06).
        std::fs::write(mount.join("usr/bin/swarmllm"), b"program").unwrap();
        let through_the_link = InstallTarget::from_parts(
            linked.join(".mount_swarmlXyZ/usr/bin/swarmllm"),
            Some("/home/me/swarmllm-linux-x86_64.AppImage".into()),
            Some(linked.join(".mount_swarmlXyZ").into_os_string()),
        );
        assert_eq!(through_the_link.packaging, Packaging::AppImage);
    }

    /// `APPIMAGE` is inherited. A bare binary started from a terminal that is
    /// itself an AppImage sees that program's variables — and must replace its
    /// own file, never the terminal's (#538).
    #[test]
    fn a_program_outside_the_appimages_mount_updates_its_own_file() {
        let exe = PathBuf::from("/home/me/bin/swarmllm");
        for (appimage, appdir) in [
            // A terminal shipped as an AppImage started this node.
            (
                Some("/home/me/Apps/Terminal.AppImage"),
                Some("/tmp/.mount_TermiXyz"),
            ),
            // Half the pair, or a pair that is no mount.
            (Some("/home/me/Apps/Terminal.AppImage"), None),
            (None, Some("/tmp/.mount_TermiXyz")),
            (Some("/home/me/Apps/Terminal.AppImage"), Some("/")),
            (Some("/home/me/Apps/Terminal.AppImage"), Some("")),
            (Some("relative.AppImage"), Some("/home/me")),
        ] {
            let target = InstallTarget::from_parts(
                exe.clone(),
                appimage.map(Into::into),
                appdir.map(Into::into),
            );
            assert_eq!(
                target,
                InstallTarget::bare(exe.clone()),
                "APPIMAGE={appimage:?} APPDIR={appdir:?}"
            );
        }
    }

    /// Sidecars ship as `"<hash>  <filename>"`, so a bare-hash assumption
    /// would compare the digest against the whole line and reject every
    /// update. Body text is the real v0.3.20-alpha Linux CUDA sidecar.
    #[test]
    fn sidecar_hash_ignores_the_trailing_filename() {
        let real = "284cf42ebb952c76d41c083de26bf247fe919ca39e727593b198ee892da987bd  swarmllm-linux-x86_64-cuda";
        assert_eq!(
            sidecar_hash(real),
            "284cf42ebb952c76d41c083de26bf247fe919ca39e727593b198ee892da987bd"
        );
        // A bare hash with no filename must survive unchanged.
        let bare = "284cf42ebb952c76d41c083de26bf247fe919ca39e727593b198ee892da987bd";
        assert_eq!(sidecar_hash(bare), bare);
        // Trailing newline is normal for `shasum > file`.
        assert_eq!(sidecar_hash("abc123  name\n"), "abc123");
    }

    /// Hex is case-insensitive. `shasum` lowercases and PowerShell's
    /// `Get-FileHash` uppercases (release.yml re-lowercases it) — a
    /// case-sensitive compare would fail every Windows update with a
    /// tamper-looking integrity error if that `.ToLower()` were dropped.
    #[test]
    fn checksum_comparison_is_case_insensitive_both_ways() {
        let lower = "284cf42ebb952c76d41c083de26bf247fe919ca39e727593b198ee892da987bd";
        let upper = lower.to_ascii_uppercase();

        // Sidecar and computed digest, in every case combination.
        assert!(checksum_matches(lower, lower));
        assert!(checksum_matches(&upper, lower));
        assert!(checksum_matches(lower, &upper));
        // …and with the filename suffix the real sidecars carry.
        assert!(checksum_matches(
            &format!("{upper}  swarmllm-windows-x86_64-gpu.exe"),
            lower
        ));
    }

    /// The security property that matters more than any of the above: a
    /// genuinely different binary must still be rejected.
    #[test]
    fn checksum_mismatch_is_still_rejected() {
        let expected =
            "284cf42ebb952c76d41c083de26bf247fe919ca39e727593b198ee892da987bd  swarmllm-linux-x86_64-cuda";
        // One nibble different.
        let tampered = "284cf42ebb952c76d41c083de26bf247fe919ca39e727593b198ee892da987be";
        assert!(!checksum_matches(expected, tampered));
        // Truncated digest must not pass as a prefix match.
        assert!(!checksum_matches(expected, "284cf42e"));
        assert!(!checksum_matches(expected, ""));
    }

    /// A GPU build must never resolve to the CPU asset: same os/arch, no GPU.
    #[test]
    fn gpu_variants_do_not_collide_with_the_cpu_asset() {
        let cpu = asset_name_for("linux", "x86_64", "", false, Packaging::Bare);
        let cuda = asset_name_for("linux", "x86_64", "-cuda", false, Packaging::Bare);
        assert_ne!(cpu, cuda);

        let win_cpu = asset_name_for("windows", "x86_64", "", true, Packaging::Bare);
        let win_gpu = asset_name_for("windows", "x86_64", "-gpu", true, Packaging::Bare);
        assert_ne!(win_cpu, win_gpu);
    }

    /// The variant for each feature combination. `candle-cuda` counts as a GPU
    /// build, not just `cuda` — the documented LOCAL GPU build is
    /// `--features candle-cuda` alone, and classifying it as CPU made it update
    /// its own GPU support away. And `windows-gpu` wins over CUDA, because it
    /// enables `candle-cuda` (#768).
    #[test]
    fn a_windows_gpu_build_asks_for_the_gpu_asset_although_it_enables_cuda() {
        assert_eq!(variant_suffix_for(true, true), "-gpu");
        assert_eq!(variant_suffix_for(true, false), "-gpu");
        assert_eq!(variant_suffix_for(false, true), "-cuda");
        assert_eq!(variant_suffix_for(false, false), "");
        assert!(update_asset_name(Packaging::Bare).starts_with("swarmllm-"));
    }

    /// Every build the release workflow publishes, with its features expanded
    /// through `Cargo.toml`, must ask for the asset that build is published as.
    ///
    /// The tests above this one pinned names against constants in this file, and
    /// the variant test asserted the same `if` order it was checking — so nothing
    /// compared a BUILD to its asset. `windows-gpu` enables `candle-cuda`, the
    /// CUDA test came first, and every Windows graphics-card build asked for
    /// `swarmllm-windows-x86_64-cuda.exe` from v0.3.53 on: no update, ever, and
    /// only a log line to say so (#768). Expanding the features is the point —
    /// the workflow's own `--features windows-gpu` string never says "cuda".
    #[test]
    fn every_published_build_asks_for_its_own_asset() {
        let root = env!("CARGO_MANIFEST_DIR");
        let cargo: toml::Table =
            toml::from_str(&std::fs::read_to_string(format!("{root}/Cargo.toml")).unwrap())
                .unwrap();
        let features = cargo["features"].as_table().unwrap();
        let expand = |requested: Vec<String>| {
            let mut on = std::collections::BTreeSet::new();
            let mut todo = requested;
            todo.push("default".to_string());
            while let Some(f) = todo.pop() {
                if let Some(implied) = features.get(f.as_str()).and_then(|v| v.as_array()) {
                    if on.insert(f.clone()) {
                        todo.extend(implied.iter().filter_map(|v| v.as_str().map(String::from)));
                    }
                }
            }
            on
        };

        let workflow =
            std::fs::read_to_string(format!("{root}/.github/workflows/release.yml")).unwrap();
        // One matrix entry per `- name:`; the four keys this needs.
        let mut builds: Vec<std::collections::HashMap<&str, String>> = Vec::new();
        for line in workflow.lines().map(str::trim) {
            if line.starts_with("- name:") {
                builds.push(Default::default());
            }
            for key in ["target", "bare_asset", "features", "appimage"] {
                if let (Some(b), Some(v)) =
                    (builds.last_mut(), line.strip_prefix(&format!("{key}:")))
                {
                    b.insert(key, v.trim().trim_matches('"').to_string());
                }
            }
        }
        builds.retain(|b| b.contains_key("bare_asset") && b.contains_key("target"));
        assert!(
            builds.len() >= 6,
            "found {} published builds in release.yml — the parse broke, not the workflow",
            builds.len()
        );

        let mut checked_windows_gpu = false;
        let mut appimages = 0;
        for b in &builds {
            let requested: Vec<String> = b
                .get("features")
                .map(|f| {
                    f.split_whitespace()
                        .filter(|t| *t != "--features")
                        .flat_map(|t| t.split(','))
                        .map(String::from)
                        .collect()
                })
                .unwrap_or_default();
            let on = expand(requested);
            let variant = variant_suffix_for(
                on.contains("windows-gpu"),
                on.contains("cuda") || on.contains("candle-cuda"),
            );
            let target = &b["target"];
            let (os, arch) = match target.as_str() {
                t if t.contains("windows") => ("windows", t.split('-').next().unwrap()),
                t if t.contains("linux") => ("linux", t.split('-').next().unwrap()),
                t if t.contains("apple") => ("macos", t.split('-').next().unwrap()),
                t => panic!("release.yml builds for {t}, which this test does not know"),
            };
            // The AppImage a build also ships (#538) is what an AppImage of
            // that build asks for.
            if let Some(appimage) = b.get("appimage") {
                let asked = asset_name_for(os, arch, variant, false, Packaging::AppImage);
                assert_eq!(
                    &asked, appimage,
                    "the {target} AppImage with features {on:?} would ask for {asked}, but is \
                     published as {appimage} — it would never find an update"
                );
                appimages += 1;
            }
            let name = asset_name_for(os, arch, variant, os == "windows", Packaging::Bare);
            let asked = if b["bare_asset"].contains("-baseline") {
                baseline_asset_name(&name)
            } else {
                name
            };
            assert_eq!(
                asked, b["bare_asset"],
                "the {target} build with features {on:?} would ask for {asked}, but is published \
                 as {} — it would never find an update",
                b["bare_asset"]
            );
            checked_windows_gpu |= on.contains("windows-gpu");
        }
        assert!(
            checked_windows_gpu,
            "the Windows GPU build was not found in release.yml"
        );
        assert_eq!(
            appimages, 2,
            "release.yml should ship two AppImages (any computer, NVIDIA) — the parse broke or \
             one was dropped"
        );
    }

    /// The variant is compile-time on purpose, so a CPU build never installs
    /// itself a GPU binary it may not be able to run. The cost is that landing
    /// on the CPU asset is a one-way trapdoor, so the mismatch has to be
    /// *reported* — a tester spent weeks manually reinstalling the `-cuda`
    /// asset with nothing in the logs explaining why it kept reverting.
    #[test]
    fn cpu_build_on_gpu_host_only_fires_for_cpu_builds() {
        if build_variant_suffix().is_empty() {
            // CPU build: the answer depends on whether this machine has a GPU,
            // so only the shape is assertable here.
            let _ = cpu_build_on_gpu_host();
        } else {
            assert!(
                cpu_build_on_gpu_host().is_none(),
                "a GPU build must never report itself as a CPU build on a GPU host"
            );
        }
    }

    #[test]
    fn update_config_defaults() {
        let config = UpdateConfig::default();
        // The legacy literal is unchanged — it is written into every config
        // file on disk and `effective_mode` no longer reads it for meaning.
        assert_eq!(config.auto_update, crate::config::AutoUpdateMode::Disabled);
        // Automatic installing became the default on 2026-09-19, once a
        // release had to carry a signature this node can verify (C1 closed).
        // Before that it was `Notify`, and a default fleet simply never moved.
        assert_eq!(config.effective_mode(), crate::config::UpdateMode::Install);
        // Often enough to matter when several releases can ship in one day.
        assert!(config.check_interval_hours <= 1);
    }

    #[test]
    fn update_info_serde_roundtrip() {
        let info = UpdateInfo {
            latest_version: "1.0.0".into(),
            current_version: "0.1.0".into(),
            download_url: "https://example.com/bin".into(),
            changelog: "Bug fixes".into(),
            published_at: "2026-01-01T00:00:00Z".into(),
            checksum_sha256: Some("abc123".into()),
            sidecar_body: Some("abc123  swarmllm-linux-x86_64\n".into()),
            signature_minisig: Some(
                "untrusted comment: x\nAAAA\ntrusted comment: y\nBBBB\n".into(),
            ),
            asset_name: Some("swarmllm-linux-x86_64".into()),
            signature_verified: false,
            downloaded: false,
            self_update_supported: true,
            self_update_blocked: None,
            install_dir: None,
        };
        let json = serde_json::to_string(&info).unwrap();
        let parsed: UpdateInfo = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed.latest_version, "1.0.0");
        assert_eq!(parsed.checksum_sha256, Some("abc123".into()));
        assert_eq!(parsed.asset_name.as_deref(), Some("swarmllm-linux-x86_64"));
        assert_eq!(
            parsed.sidecar_body.as_deref(),
            Some("abc123  swarmllm-linux-x86_64\n"),
            "the sidecar must survive a round-trip byte for byte — the \
             signature is over these bytes"
        );
    }

    /// `Notify` downloads nothing on a check, and does when the person asks —
    /// the dashboard's Download & Apply did nothing on a `notify` node, because
    /// the one rule could not tell the two apart (2026-10-30).
    #[test]
    fn a_notify_node_downloads_when_the_person_asks_and_not_on_a_check() {
        use crate::config::UpdateMode::{Download, Install, Notify, Off};
        let info = |self_update_supported| UpdateInfo {
            latest_version: "1.0.0".into(),
            current_version: "0.1.0".into(),
            download_url: "https://example.com/bin".into(),
            changelog: String::new(),
            published_at: "2026-01-01T00:00:00Z".into(),
            checksum_sha256: None,
            sidecar_body: None,
            signature_minisig: None,
            asset_name: None,
            signature_verified: false,
            downloaded: false,
            self_update_supported,
            self_update_blocked: None,
            install_dir: None,
        };
        let (check, ask) = (DownloadAsked::No, DownloadAsked::ByThePerson);
        assert!(!should_stage_download(Notify, &info(true), check));
        assert!(should_stage_download(Notify, &info(true), ask));
        assert!(should_stage_download(Download, &info(true), check));
        assert!(should_stage_download(Install, &info(true), ask));
        // Off stays off, and a node that cannot replace itself never fetches.
        assert!(!should_stage_download(Off, &info(true), ask));
        assert!(!should_stage_download(Install, &info(false), ask));
    }

    #[test]
    fn update_state_default() {
        let state = UpdateState::default();
        assert!(state.update_available.is_none());
        assert!(state.last_checked.is_none());
        assert!(state.last_error.is_none());
    }

    /// A node asked to stop while its update downloaded stops: it neither
    /// installs the update nor restarts into it (2026-10-14 — the live node
    /// restarted itself three seconds after a SIGTERM). Never reaches `exec`
    /// either way: no staged file sits beside the test binary, so without the
    /// check the install is announced and then fails.
    #[tokio::test]
    async fn a_node_asked_to_stop_does_not_install_and_restart_into_its_update() {
        let dir = tempfile::tempdir().unwrap();
        let mut config = crate::config::Config::default();
        config.node.data_dir = dir.path().to_path_buf();
        let db = crate::storage::db::Database::open(dir.path()).unwrap();
        let executor = Arc::new(tokio::sync::Mutex::new(
            crate::inference::executor::ModelExecutor::new(),
        ));
        let (shared, _, _) = crate::daemon::SharedState::new(
            config,
            crate::identity::Identity::generate(),
            db,
            executor,
            None,
        );
        let (dash_tx, _dash_rx) = tokio::sync::broadcast::channel(4);
        let checker = UpdateChecker::new(
            UpdateConfig::default(),
            SWARMLLM_GITHUB_REPO.to_string(),
            Arc::new(RwLock::new(UpdateState::default())),
            dash_tx,
        )
        .with_shared_state(shared.clone());
        let info = UpdateInfo {
            latest_version: "99.0.0".into(),
            current_version: env!("CARGO_PKG_VERSION").into(),
            download_url: String::new(),
            changelog: String::new(),
            published_at: String::new(),
            checksum_sha256: None,
            sidecar_body: None,
            signature_minisig: None,
            asset_name: None,
            signature_verified: false,
            downloaded: true,
            self_update_supported: true,
            self_update_blocked: None,
            install_dir: None,
        };
        let (stop_tx, stop_rx) = watch::channel(false);
        stop_tx.send(true).unwrap();

        checker.install_and_restart(&info, &stop_rx).await;
        let kinds: Vec<&str> = shared
            .events
            .activity_history
            .lock()
            .iter()
            .map(|e| e.kind)
            .collect();
        assert!(
            kinds.is_empty(),
            "a stopping node announced or attempted an install: {kinds:?}"
        );
    }

    /// #674: a correct clock was called up to 176 s fast, read off an answer a
    /// cache had kept. Only one that is never kept is read: the headers GitHub
    /// sent on 2026-12-22 for the release list, for its quota answer, and the
    /// same with an `Age` a cache added.
    #[test]
    fn the_clock_is_never_read_from_an_answer_a_cache_may_have_kept() {
        let now = chrono::DateTime::parse_from_rfc3339("2026-12-22T08:44:59Z")
            .unwrap()
            .to_utc();
        let answer = |of: &[(&'static str, &'static str)]| {
            let mut headers = reqwest::header::HeaderMap::new();
            for (name, value) in of {
                headers.append(*name, value.parse().unwrap());
            }
            clock_ahead_of(&headers, now)
        };
        let kept = ("date", "Tue, 22 Dec 2026 08:44:00 GMT");
        let fresh = ("date", "Tue, 22 Dec 2026 08:44:58 GMT");
        assert_eq!(
            answer(&[kept, ("cache-control", "public, max-age=60, s-maxage=60")]),
            None,
            "the release list, a minute old and without an Age"
        );
        assert_eq!(answer(&[kept]), None, "it does not say");
        assert_eq!(
            answer(&[kept, ("cache-control", "no-cache"), ("age", "59")]),
            None
        );
        assert_eq!(answer(&[fresh, ("cache-control", "no-cache")]), Some(1));
        assert_eq!(
            answer(&[fresh, ("cache-control", "private, No-Store")]),
            Some(1)
        );
    }

    /// Where the clock is read still answers with a date no cache kept. Asks
    /// GitHub, so not part of a normal run.
    #[tokio::test]
    #[ignore = "asks api.github.com"]
    async fn githubs_quota_answer_gives_a_clock_reading() {
        let ahead = clock_ahead_now("https://api.github.com")
            .await
            .expect("a reading");
        assert!(ahead.abs() < CLOCK_OFF_TELL_SECS, "{ahead} s");
    }

    /// #416: the clock is read off the answer's `Date` header — fast is positive,
    /// slow negative, no header nothing — and the owner hears of it once, when
    /// it goes off, not at every check while it stays off.
    #[test]
    fn a_clock_off_githubs_is_read_from_the_date_header_and_told_once() {
        let mut headers = reqwest::header::HeaderMap::new();
        headers.insert(
            reqwest::header::DATE,
            "Fri, 06 Nov 2026 12:23:07 GMT".parse().unwrap(),
        );
        headers.insert(reqwest::header::CACHE_CONTROL, "no-cache".parse().unwrap());
        let at = |s: &str| chrono::DateTime::parse_from_rfc3339(s).unwrap().to_utc();
        assert_eq!(
            clock_ahead_of(&headers, at("2026-11-06T12:23:40Z")),
            Some(33)
        );
        assert_eq!(
            clock_ahead_of(&headers, at("2026-11-06T12:22:07Z")),
            Some(-60)
        );
        assert_eq!(
            clock_ahead_of(
                &reqwest::header::HeaderMap::new(),
                at("2026-11-06T12:23:40Z")
            ),
            None
        );
        // Read at the trip's midpoint: asked at :38, a 4 s trip, the server's
        // :07 — 33 s ahead, not the 35 s the arrival alone would read. A trip
        // longer than CLOCK_READ_MAX_TRIP is not read at all.
        let asked = at("2026-11-06T12:23:38Z");
        let secs = std::time::Duration::from_secs;
        assert_eq!(clock_ahead_over_trip(&headers, asked, secs(4)), Some(33));
        assert_eq!(clock_ahead_over_trip(&headers, asked, secs(6)), None);

        assert_eq!(clock_news(None, 33), Some(ClockNews::Fast(33)));
        assert_eq!(clock_news(Some(2), -60), Some(ClockNews::Slow(60)));
        assert_eq!(clock_news(Some(33), 35), None, "still off: told already");
        assert_eq!(clock_news(None, CLOCK_OFF_TELL_SECS - 1), None);
        assert_eq!(clock_news(Some(-1), 1), None);
    }
}

#[cfg(test)]
mod staged_reuse_tests {
    use super::*;

    fn sha256_hex(bytes: &[u8]) -> String {
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        h.update(bytes);
        hex::encode(h.finalize())
    }

    fn info_for(checksum: Option<String>) -> UpdateInfo {
        use crate::update_signature::test_fixtures as sig;
        UpdateInfo {
            latest_version: sig::STAGED_VERSION.to_string(),
            current_version: "0.9.8".to_string(),
            // A syntactically valid GitHub URL that would fail to connect.
            // Reaching it at all is the failure this test detects.
            download_url: "https://github.com/example/repo/releases/download/v0/x".to_string(),
            changelog: String::new(),
            published_at: String::new(),
            checksum_sha256: checksum,
            // Genuinely signed by the suite's throwaway key — `download_update`
            // refuses an unsigned release before it looks at anything else, so
            // these fixtures have to carry a real signature to reach the
            // staging behaviour they are about.
            sidecar_body: Some(sig::STAGED_SIDECAR.to_string()),
            signature_minisig: Some(sig::STAGED_SIGNATURE.to_string()),
            asset_name: Some(sig::STAGED_ASSET.to_string()),
            signature_verified: false,
            downloaded: false,
            self_update_supported: true,
            self_update_blocked: None,
            install_dir: None,
        }
    }

    #[tokio::test]
    async fn a_matching_staged_file_is_recognised() {
        let dir = tempfile::tempdir().unwrap();
        let staged = dir.path().join("swarmllm.update.tmp");
        std::fs::write(&staged, b"pretend binary").unwrap();
        assert!(staged_file_matches(&staged, &sha256_hex(b"pretend binary")).await);
    }

    /// Everything that is not a verified match must answer false, because the
    /// caller treats false as "download it". Trusting a stale or truncated
    /// staging file would install the wrong binary.
    #[tokio::test]
    async fn anything_unverified_is_not_reused() {
        let dir = tempfile::tempdir().unwrap();
        let staged = dir.path().join("swarmllm.update.tmp");

        // Missing.
        assert!(!staged_file_matches(&staged, &sha256_hex(b"x")).await);

        // Present but stale — the shape left behind when a newer release
        // supersedes a staged one.
        std::fs::write(&staged, b"an older release").unwrap();
        assert!(!staged_file_matches(&staged, &sha256_hex(b"the new release")).await);

        // Truncated.
        std::fs::write(&staged, b"pretend bin").unwrap();
        assert!(!staged_file_matches(&staged, &sha256_hex(b"pretend binary")).await);

        // A directory in the way.
        let as_dir = dir.path().join("dir.update.tmp");
        std::fs::create_dir(&as_dir).unwrap();
        assert!(!staged_file_matches(&as_dir, &sha256_hex(b"")).await);
    }

    /// The sidecar is `"<hash>  <filename>"` and its case varies by platform,
    /// so reuse has to accept the same spellings the download path does —
    /// otherwise a Windows node re-downloads every hour forever.
    #[tokio::test]
    async fn sidecar_format_and_case_are_accepted() {
        let dir = tempfile::tempdir().unwrap();
        let staged = dir.path().join("swarmllm.update.tmp");
        std::fs::write(&staged, b"pretend binary").unwrap();
        let hash = sha256_hex(b"pretend binary");

        assert!(staged_file_matches(&staged, &format!("{hash}  swarmllm-linux-x86_64")).await);
        assert!(staged_file_matches(&staged, &hash.to_uppercase()).await);
    }

    /// The behaviour that matters: with the release already staged and
    /// verified, `download_update` returns it WITHOUT going to the network.
    ///
    /// Before this, nothing in the periodic loop remembered what was on disk,
    /// so a node in `download` mode re-fetched the same ~1 GB release every
    /// check — hourly by default — for as long as the update stayed unapplied,
    /// which in that mode is indefinitely.
    ///
    /// The URL points at a host this test cannot reach, so if the reuse path
    /// were removed this would attempt a real download and fail rather than
    /// silently passing.
    #[tokio::test]
    async fn an_already_staged_release_is_not_downloaded_again() {
        let dir = tempfile::tempdir().unwrap();
        let binary = dir.path().join("swarmllm");
        std::fs::write(&binary, b"running binary").unwrap();

        let checker = UpdateChecker::for_test(binary.clone());
        let staged = checker.preferred_tmp_path();
        std::fs::write(&staged, b"pretend binary").unwrap();

        let info = info_for(Some(sha256_hex(b"pretend binary")));
        let got = checker.download_update(&info).await.expect("reuses staged");
        assert_eq!(got, staged);
        assert_eq!(
            std::fs::read(&staged).unwrap(),
            b"pretend binary",
            "the staged binary must survive — the writability probe truncates, \
             so the reuse check has to run before it"
        );
    }

    /// A release with no `.minisig` is not installable, however good its hash
    /// is. This is the whole point of audit item C1: a matching checksum from
    /// the same place as the binary proves only that nothing was corrupted in
    /// transit.
    #[tokio::test]
    async fn an_unsigned_release_is_refused_before_anything_is_fetched() {
        let dir = tempfile::tempdir().unwrap();
        let binary = dir.path().join("swarmllm");
        std::fs::write(&binary, b"running binary").unwrap();
        let checker = UpdateChecker::for_test(binary);

        let mut info = info_for(Some(sha256_hex(b"pretend binary")));
        info.signature_minisig = None;

        let err = checker
            .download_update(&info)
            .await
            .expect_err("an unsigned release must not be downloaded");
        assert!(
            err.to_string().contains("not signed"),
            "the refusal should say the release is unsigned, got: {err}"
        );
    }

    /// The ordering the comment in `download_update` insists on: the signature
    /// gate sits ABOVE the staged-reuse shortcut. Without that, the one file
    /// that has been sitting on disk longest is the one that skips the check.
    #[tokio::test]
    async fn the_staged_reuse_shortcut_cannot_skip_the_signature() {
        let dir = tempfile::tempdir().unwrap();
        let binary = dir.path().join("swarmllm");
        std::fs::write(&binary, b"running binary").unwrap();

        let checker = UpdateChecker::for_test(binary);
        // A staged file whose hash matches perfectly — the reuse path would
        // return it immediately if it ran first.
        let staged = checker.preferred_tmp_path();
        std::fs::write(&staged, b"pretend binary").unwrap();

        let mut info = info_for(Some(sha256_hex(b"pretend binary")));
        info.signature_minisig = None;

        assert!(
            checker.download_update(&info).await.is_err(),
            "a staged file with a matching hash must still not be reused \
             when the release carries no signature"
        );
    }

    /// The cross-asset replay, at the level that matters: a genuine signature
    /// for one asset, presented as the release record for another.
    #[tokio::test]
    async fn a_signature_minted_for_another_asset_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let binary = dir.path().join("swarmllm");
        std::fs::write(&binary, b"running binary").unwrap();
        let checker = UpdateChecker::for_test(binary);

        let mut info = info_for(Some(sha256_hex(b"pretend binary")));
        info.asset_name = Some("swarmllm-linux-x86_64-cuda".to_string());

        let err = checker
            .download_update(&info)
            .await
            .expect_err("the signature names a different asset");
        assert!(
            err.to_string().contains("different download"),
            "the refusal should name the mismatch, got: {err}"
        );
    }

    /// An `UpdateInfo` persisted by a build that predates signing deserialises
    /// with `None` in the new fields. It must be refused and re-fetched, not
    /// treated as "nothing to check".
    #[tokio::test]
    async fn an_update_record_from_before_signing_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let binary = dir.path().join("swarmllm");
        std::fs::write(&binary, b"running binary").unwrap();
        let checker = UpdateChecker::for_test(binary);

        let mut info = info_for(Some(sha256_hex(b"pretend binary")));
        info.asset_name = None;
        info.sidecar_body = None;
        info.signature_minisig = None;

        let err = checker
            .download_update(&info)
            .await
            .expect_err("a pre-signing record cannot be verified");
        assert!(
            err.to_string().contains("predates signature checking"),
            "the refusal should tell the operator to re-check, got: {err}"
        );
    }

    /// The whole install, end to end on an AppImage's target: the update is
    /// staged beside the image, replaces the image, leaves the program inside
    /// the "mount" alone, and the file a restart is handed is the image (#538).
    #[test]
    fn an_appimage_install_replaces_the_image_and_restarts_into_it() {
        let dir = tempfile::tempdir().unwrap();
        let image = dir.path().join("swarmllm-linux-x86_64.AppImage");
        std::fs::write(&image, b"old image").unwrap();
        let mount = dir.path().join(".mount_swarmlQ1w2e3");
        std::fs::create_dir_all(mount.join("usr/bin")).unwrap();
        let program = mount.join("usr/bin/swarmllm");
        std::fs::write(&program, b"old program").unwrap();

        let target = InstallTarget::from_parts(
            program.clone(),
            Some(image.clone().into()),
            Some(mount.clone().into()),
        );
        let checker = UpdateChecker::for_test_target(target);
        let staged = checker.preferred_tmp_path();
        assert_eq!(staged.parent(), image.parent(), "staged beside the image");
        std::fs::write(&staged, b"pretend binary").unwrap();

        let info = info_for(Some(sha256_hex(b"pretend binary")));
        checker.apply_update(&staged, &info).expect("installs");

        assert_eq!(std::fs::read(&image).unwrap(), b"pretend binary");
        assert_eq!(std::fs::read(&program).unwrap(), b"old program");
        assert_eq!(checker.install_file(), image.as_path());
    }
}

/// The move-aside swap Windows installs updates with.
///
/// Deliberately NOT gated on the platform, unlike its sibling below: the
/// functions under test are compiled everywhere so that the machines running
/// this suite actually run them, and so the Windows job exercises them too.
#[cfg(test)]
mod move_aside_tests {
    use super::{numbered_sibling, swap_by_moving_aside};

    /// The Windows swap, exercised on whatever platform is running the suite.
    ///
    /// `swap_by_moving_aside` is compiled everywhere and called only on Windows
    /// precisely so it can be tested here: renaming a file out of the way and
    /// another into its place is the same filesystem operation on Linux, and a
    /// Windows-gated implementation would be code no local build ever compiles,
    /// let alone runs (gotcha #264).
    #[test]
    fn moving_the_running_binary_aside_installs_the_new_one() {
        let dir = tempfile::tempdir().unwrap();
        let binary = dir.path().join("swarmllm.exe");
        let backup = dir.path().join("swarmllm.old.exe");
        let staged = dir.path().join("swarmllm.update.tmp");
        std::fs::write(&binary, b"old version 0.3.180").unwrap();
        std::fs::write(&staged, b"new version 0.3.181").unwrap();

        let moved_to = swap_by_moving_aside(&staged, &binary, &backup).unwrap();

        assert_eq!(moved_to, backup);
        assert_eq!(std::fs::read(&binary).unwrap(), b"new version 0.3.181");
        assert_eq!(
            std::fs::read(&backup).unwrap(),
            b"old version 0.3.180",
            "the previous build must survive as a rollback target"
        );
        assert!(
            !staged.exists(),
            "the staged file is consumed by the rename"
        );
    }

    /// The half that the Unix ordering never has to do, and that `self-replace`
    /// does not do either: when the second rename fails, the first one is
    /// undone. Without it the node is left with NO program at the path that
    /// starts it — the 0.3.57 brick, reached on purpose.
    ///
    /// A staged file that has gone is the portable way to fail the second
    /// rename, and a real one: the download is verified and then renamed as two
    /// separate steps, so anything that removes it in between lands here.
    ///
    /// A directory in the destination — the first thing tried — is NOT a
    /// failure: the path has just been vacated, and renaming a directory onto a
    /// free name succeeds.
    #[test]
    fn a_failed_windows_swap_puts_the_previous_version_back() {
        let dir = tempfile::tempdir().unwrap();
        let binary = dir.path().join("swarmllm.exe");
        let backup = dir.path().join("swarmllm.old.exe");
        let staged = dir.path().join("swarmllm.update.tmp");
        std::fs::write(&binary, b"old version").unwrap();

        let err = swap_by_moving_aside(&staged, &binary, &backup).unwrap_err();

        assert!(
            binary.exists(),
            "a node that fails to update must still have a program to run"
        );
        assert_eq!(std::fs::read(&binary).unwrap(), b"old version");
        let msg = err.to_string();
        assert!(
            msg.contains("put back") && msg.contains("unchanged"),
            "the message must say the node was left as it was, got: {msg}"
        );
    }

    /// A node that updated twice without restarting still has a process running
    /// the previous backup, so that name cannot be reused. Windows refuses the
    /// rename; the update must take the next name rather than fail.
    ///
    /// Stood up here with a directory again, since a locked file is not
    /// something a portable test can arrange.
    #[test]
    fn a_backup_name_that_will_not_move_does_not_fail_the_update() {
        let dir = tempfile::tempdir().unwrap();
        let binary = dir.path().join("swarmllm.exe");
        let backup = dir.path().join("swarmllm.old.exe");
        let staged = dir.path().join("swarmllm.update.tmp");
        std::fs::write(&binary, b"current").unwrap();
        std::fs::write(&staged, b"next").unwrap();
        std::fs::create_dir(&backup).unwrap();
        std::fs::write(backup.join("held"), b"x").unwrap();

        let moved_to = swap_by_moving_aside(&staged, &binary, &backup).unwrap();

        assert_eq!(
            moved_to,
            dir.path().join("swarmllm.old.1.exe"),
            "the number lands before the extension, so the backup is still runnable"
        );
        assert_eq!(std::fs::read(&moved_to).unwrap(), b"current");
        assert_eq!(std::fs::read(&binary).unwrap(), b"next");
    }

    /// The previous update's backup is reclaimed rather than left to pile up.
    /// Unix hard-links its backup and pays nothing for it; a Windows backup is
    /// a second full copy of the program.
    #[test]
    fn the_previous_backup_is_reclaimed_by_the_next_update() {
        let dir = tempfile::tempdir().unwrap();
        let binary = dir.path().join("swarmllm.exe");
        let backup = dir.path().join("swarmllm.old.exe");
        let staged = dir.path().join("swarmllm.update.tmp");
        std::fs::write(&binary, b"current").unwrap();
        std::fs::write(&staged, b"next").unwrap();
        std::fs::write(&backup, b"ancient").unwrap();

        let moved_to = swap_by_moving_aside(&staged, &binary, &backup).unwrap();

        assert_eq!(moved_to, backup);
        assert_eq!(std::fs::read(&backup).unwrap(), b"current");
        assert!(
            !dir.path().join("swarmllm.old.1.exe").exists(),
            "a reclaimable backup must be reused, not add a numbered sibling"
        );
    }

    /// The number goes before the extension. `swarmllm.old.exe.1` is not
    /// something Windows will run, which defeats the reason the backup carries
    /// an extension at all.
    #[test]
    fn a_numbered_backup_is_still_an_executable_name() {
        use std::path::Path;
        assert_eq!(
            numbered_sibling(Path::new("/x/swarmllm.old.exe"), 2),
            Path::new("/x/swarmllm.old.2.exe")
        );
        // No `.exe` to protect (the Unix backup name): the number still lands
        // before the last dot, so the `.old` marker survives too.
        assert_eq!(
            numbered_sibling(Path::new("/x/swarmllm.old"), 3),
            Path::new("/x/swarmllm.3.old")
        );
    }
}

#[cfg(all(test, not(target_os = "windows")))]
mod atomic_replace_tests {
    use super::{preserve_current_binary, swap_binary_into_place};

    /// **The regression test for the bricked-service report.**
    ///
    /// A node updating on 0.3.57 → 0.3.58 was left with no binary at all: the
    /// host died between "move the old one aside" and "put the new one in
    /// place", and systemd then failed with `203/EXEC` in a restart loop.
    ///
    /// So the property is not about the end state — the old code reached the
    /// same end state — it is that **the canonical path is never absent part
    /// way through**. This asserts exactly that, at the point the reporter's
    /// machine stopped: after the backup exists and before the swap.
    ///
    /// Implementing `preserve_current_binary` as a rename again makes this fail.
    #[test]
    fn the_binary_is_never_absent_part_way_through_an_update() {
        let dir = tempfile::tempdir().unwrap();
        let binary = dir.path().join("swarmllm");
        let backup = dir.path().join("swarmllm.old");
        let staged = dir.path().join("swarmllm.update.tmp");
        std::fs::write(&binary, b"old version 0.3.57").unwrap();
        std::fs::write(&staged, b"new version 0.3.58").unwrap();

        preserve_current_binary(&binary, &backup).unwrap();

        // The crash point. systemd must still find something to exec here.
        assert!(
            binary.exists(),
            "the binary must never be moved aside — a crash here bricks the service"
        );
        assert_eq!(std::fs::read(&binary).unwrap(), b"old version 0.3.57");
        assert!(backup.exists(), "a rollback target must exist by now");

        swap_binary_into_place(&staged, &binary).unwrap();

        assert_eq!(std::fs::read(&binary).unwrap(), b"new version 0.3.58");
        assert_eq!(
            std::fs::read(&backup).unwrap(),
            b"old version 0.3.57",
            "the backup must still hold the OLD build for rollback"
        );
        assert!(
            !staged.exists(),
            "the staged file is consumed by the rename"
        );
    }

    /// A backup left by a previous update must not block this one. `hard_link`
    /// refuses an existing destination, so a stale `.old` would otherwise fail
    /// every update after the first.
    #[test]
    fn a_stale_backup_from_a_previous_update_is_replaced() {
        let dir = tempfile::tempdir().unwrap();
        let binary = dir.path().join("swarmllm");
        let backup = dir.path().join("swarmllm.old");
        std::fs::write(&binary, b"current").unwrap();
        std::fs::write(&backup, b"ancient").unwrap();

        preserve_current_binary(&binary, &backup).unwrap();

        assert_eq!(std::fs::read(&backup).unwrap(), b"current");
        assert!(binary.exists());
    }

    /// If the staged file is missing or unreadable the running binary must be
    /// left exactly as it was — a failed update is not allowed to cost the node
    /// its working build.
    #[test]
    fn a_failed_swap_leaves_the_running_binary_in_place() {
        let dir = tempfile::tempdir().unwrap();
        let binary = dir.path().join("swarmllm");
        let backup = dir.path().join("swarmllm.old");
        std::fs::write(&binary, b"old version").unwrap();

        preserve_current_binary(&binary, &backup).unwrap();
        let missing = dir.path().join("swarmllm.update.tmp");
        assert!(swap_binary_into_place(&missing, &binary).is_err());

        assert!(binary.exists(), "binary must survive a failed update");
        assert_eq!(std::fs::read(&binary).unwrap(), b"old version");
    }

    /// The replacement must be executable the instant it lands, not a moment
    /// later — the destination is what systemd execs.
    #[cfg(unix)]
    #[test]
    fn the_installed_binary_is_executable() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let binary = dir.path().join("swarmllm");
        let staged = dir.path().join("swarmllm.update.tmp");
        std::fs::write(&binary, b"old").unwrap();
        std::fs::write(&staged, b"new").unwrap();
        std::fs::set_permissions(&staged, std::fs::Permissions::from_mode(0o600)).unwrap();

        swap_binary_into_place(&staged, &binary).unwrap();

        let mode = std::fs::metadata(&binary).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o755, "installed binary must be executable");
    }
}

#[cfg(test)]
mod cpu_baseline_asset_tests {
    use super::*;

    /// The safety-critical half, asserted against the REAL function rather than
    /// a copy of it. The suffix must land before the extension, or Windows asks
    /// for `swarmllm-windows-x86_64.exe-baseline`, which nobody publishes — and
    /// the update is skipped on exactly the machines that most need one that
    /// runs. These are the names `release.yml` publishes.
    #[test]
    fn the_suffix_lands_before_a_file_extension() {
        assert_eq!(
            baseline_asset_name("swarmllm-linux-x86_64"),
            "swarmllm-linux-x86_64-baseline"
        );
        assert_eq!(
            baseline_asset_name("swarmllm-windows-x86_64.exe"),
            "swarmllm-windows-x86_64-baseline.exe"
        );
    }

    /// Every x86-64 asset is built for x86-64-v3, so a processor without AVX2
    /// cannot run any of them and must be sent to `-baseline`.
    #[test]
    fn the_host_check_picks_the_right_side() {
        // Was `if host_has_avx2() { plain } else { baseline }`, which asserted
        // the redirect on ANY host answering `false` — including every non-x86
        // one, where `false` means "no such instruction set", not "old
        // processor". On an Apple Silicon machine this test passed while
        // asserting precisely the behaviour that stopped that machine updating.
        // A guard can be green and still be pointed at the wrong invariant.
        let picked = host_asset_name("swarmllm-linux-x86_64");
        let x86 = cfg!(any(target_arch = "x86", target_arch = "x86_64"));
        if x86 && !host_has_avx2() {
            assert_eq!(picked, "swarmllm-linux-x86_64-baseline");
        } else {
            assert_eq!(picked, "swarmllm-linux-x86_64");
        }
    }

    /// A modern processor must never be diverted to the slow asset — that would
    /// silently undo a measured 3x on every processor-side inference.
    #[test]
    fn an_avx2_processor_is_never_diverted_to_baseline() {
        if !host_has_avx2() {
            return;
        }
        for name in [
            "swarmllm-linux-x86_64",
            "swarmllm-linux-x86_64-cuda",
            "swarmllm-windows-x86_64.exe",
            "swarmllm-windows-x86_64-gpu.exe",
        ] {
            assert_eq!(host_asset_name(name), name);
        }
    }
}

#[cfg(test)]
mod pending_restart_tests {
    use super::restart_required_for;

    /// The reported case: a newer version installed, an older one still running.
    /// Nothing could previously distinguish this from a healthy node, because
    /// an in-place update keeps the process id and start time (gotcha #277) and
    /// `ps` is therefore silent either way.
    #[test]
    fn an_installed_but_unused_version_is_reported() {
        let r = restart_required_for("0.3.81-alpha", Some("0.3.88-alpha"))
            .expect("installed newer than running must be reported");
        assert_eq!(r.running, "0.3.81-alpha");
        assert_eq!(r.installed, "0.3.88-alpha");
    }

    /// The normal case after a successful restart: they agree, say nothing.
    #[test]
    fn agreement_is_silent() {
        assert!(restart_required_for("0.3.89-alpha", Some("0.3.89-alpha")).is_none());
    }

    /// A node that has never installed an update has nothing to compare.
    #[test]
    fn no_record_is_silent() {
        assert!(restart_required_for("0.3.89-alpha", None).is_none());
    }

    /// A deliberate rollback leaves the record ahead of nothing — the running
    /// binary is NEWER than the last recorded install (e.g. installed manually,
    /// or a later release was put in place by hand). Nagging about that would
    /// be telling someone to undo a choice they made.
    #[test]
    fn a_newer_running_version_is_not_a_pending_restart() {
        assert!(restart_required_for("0.3.89-alpha", Some("0.3.85-alpha")).is_none());
    }

    /// The peer signal brings a check forward only when two DISTINCT peers agree
    /// on a believably newer version — and only once per version.
    #[test]
    fn two_peers_agreeing_on_a_newer_version_nudge_once() {
        use super::PeerVersionWatch;
        use crate::types::NodeId;
        let mut w = PeerVersionWatch::default();
        let a = NodeId([1u8; 32]);
        let b = NodeId([2u8; 32]);
        let current = "0.3.152-alpha";
        // One peer is a claim, not evidence.
        assert_eq!(w.observe(a.clone(), "0.3.153-alpha", current), None);
        // The same peer repeating itself is still one peer.
        assert_eq!(w.observe(a.clone(), "0.3.153-alpha", current), None);
        // A second, distinct peer corroborates.
        assert_eq!(
            w.observe(b.clone(), "0.3.153-alpha", current),
            Some("0.3.153-alpha".to_string())
        );
        // The same version does not nudge again on the next gossip round.
        assert_eq!(w.observe(a, "0.3.153-alpha", current), None);
        assert_eq!(w.observe(b, "0.3.153-alpha", current), None);
    }

    /// A nudge spent before the release was published — its check found nothing
    /// — comes back once re-armed: the next peer saying the version nudges
    /// again (v0.3.298: peers spent it on draft-build test nodes and then waited
    /// for their hourly poll).
    #[test]
    fn a_nudge_whose_check_found_nothing_is_armed_again() {
        use super::PeerVersionWatch;
        use crate::types::NodeId;
        let mut w = PeerVersionWatch::default();
        let (a, b) = (NodeId([1u8; 32]), NodeId([2u8; 32]));
        let current = "0.3.297-alpha";
        assert_eq!(w.observe(a.clone(), "0.3.298-alpha", current), None);
        assert_eq!(
            w.observe(b.clone(), "0.3.298-alpha", current),
            Some("0.3.298-alpha".to_string())
        );
        assert_eq!(
            w.observe(a.clone(), "0.3.298-alpha", current),
            None,
            "spent"
        );
        w.rearm();
        assert_eq!(
            w.observe(a, "0.3.298-alpha", current),
            Some("0.3.298-alpha".to_string()),
            "a re-armed nudge fires on the next peer that says it"
        );
        assert_eq!(w.observe(b, "0.3.298-alpha", current), None);
    }

    /// A re-armed nudge comes no faster than 10, 20, then 40 minutes after the
    /// check before it, however many empty checks in a row.
    #[test]
    fn a_re_armed_nudge_waits_longer_each_time_it_finds_nothing() {
        use super::nudged_check_spacing;
        let min = |m: u64| std::time::Duration::from_secs(m * 60);
        assert_eq!(nudged_check_spacing(0), min(10));
        assert_eq!(nudged_check_spacing(1), min(20));
        assert_eq!(nudged_check_spacing(2), min(40));
        assert_eq!(nudged_check_spacing(u32::MAX), min(40));
    }

    /// Nothing behind or level with us counts, and neither does a jump no real
    /// release cadence produces — `9.9.9` from two colluding peers must not make
    /// the swarm hit GitHub.
    #[test]
    fn an_older_or_implausible_version_never_nudges() {
        use super::{plausibly_adjacent, PeerVersionWatch};
        use crate::types::NodeId;
        let mut w = PeerVersionWatch::default();
        let current = "0.3.152-alpha";
        for (i, v) in [
            "0.3.152-alpha",
            "0.3.151-alpha",
            "9.9.9",
            "0.4.0-alpha",
            "1.3.152",
        ]
        .iter()
        .enumerate()
        {
            assert_eq!(w.observe(NodeId([i as u8; 32]), v, current), None, "{v}");
            assert_eq!(
                w.observe(NodeId([100 + i as u8; 32]), v, current),
                None,
                "{v}"
            );
        }
        // A wide-but-real patch jump is still believed (a node can miss a week).
        assert!(plausibly_adjacent(current, "0.3.170-alpha"));
        assert!(!plausibly_adjacent(current, "0.3.999-alpha"));
    }

    /// A peer that corrects itself downward stops counting.
    #[test]
    fn a_peer_that_downgrades_withdraws_its_vote() {
        use super::PeerVersionWatch;
        use crate::types::NodeId;
        let mut w = PeerVersionWatch::default();
        let current = "0.3.152-alpha";
        let a = NodeId([1u8; 32]);
        assert_eq!(w.observe(a.clone(), "0.3.153-alpha", current), None);
        assert_eq!(w.observe(a, "0.3.152-alpha", current), None);
        // Only one OTHER peer now says 153: not enough.
        assert_eq!(w.observe(NodeId([2u8; 32]), "0.3.153-alpha", current), None);
    }

    /// The advice a Mac user gets when the binary sits in a folder needing
    /// administrator rights. It has to name the folder and a next step; the
    /// message it replaces named a package manager they are not running.
    #[test]
    fn an_unwritable_install_folder_is_explained_in_terms_a_user_can_act_on() {
        use super::SelfUpdateBlocker;
        let b = SelfUpdateBlocker {
            install_dir: std::path::PathBuf::from("/Applications"),
            permission_denied: true,
            packaged: false,
            reason: "Permission denied (os error 13)".into(),
        };
        let a = b.advice();
        assert!(a.contains("/Applications"), "must name the folder: {a}");
        assert!(a.contains("permission"), "must say what is wrong: {a}");
        assert!(
            a.contains("home folder"),
            "must say what to do about it: {a}"
        );
        assert!(
            !a.contains("apt") && !a.contains("dnf"),
            "a package manager is not the answer here: {a}"
        );
    }

    /// A packaged install gets the package-manager answer, which for it is the
    /// correct one — the two situations must not share a message.
    #[test]
    fn a_packaged_install_is_pointed_at_its_package_manager() {
        use super::SelfUpdateBlocker;
        let b = SelfUpdateBlocker {
            install_dir: std::path::PathBuf::from("/usr/bin"),
            permission_denied: true,
            packaged: true,
            reason: "Permission denied (os error 13)".into(),
        };
        let a = b.advice();
        assert!(a.contains("apt") || a.contains("dnf"), "{a}");
        assert!(
            !a.contains("home folder"),
            "moving a packaged install is not the advice: {a}"
        );
    }

    /// A failure that is not about permission says so rather than telling the
    /// user to move a folder they can already write.
    #[test]
    fn a_non_permission_failure_reports_what_actually_happened() {
        use super::SelfUpdateBlocker;
        let b = SelfUpdateBlocker {
            install_dir: std::path::PathBuf::from("/mnt/ro"),
            permission_denied: false,
            packaged: false,
            reason: "Read-only file system (os error 30)".into(),
        };
        let a = b.advice();
        assert!(a.contains("Read-only file system"), "{a}");
        assert!(a.contains("/mnt/ro"), "{a}");
    }
}

/// GitHub's API refuses or does not answer (field report, 2026-12-28).
#[cfg(test)]
mod no_answer_tests {
    use super::*;
    use std::sync::Mutex;
    use std::time::Duration;

    /// A stand-in for GitHub's hosts: its address, and what it was asked for.
    /// `answer` gives a path's status line, further headers and body.
    async fn stand_in(
        answer: fn(&str) -> (&'static str, &'static str, String),
    ) -> (String, Arc<Mutex<Vec<String>>>) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let at = format!("http://{}", listener.local_addr().unwrap());
        let asked: Arc<Mutex<Vec<String>>> = Arc::default();
        let kept = asked.clone();
        tokio::spawn(async move {
            while let Ok((mut socket, _)) = listener.accept().await {
                let kept = kept.clone();
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 8192];
                    let n = socket.read(&mut buf).await.unwrap_or(0);
                    let request = String::from_utf8_lossy(&buf[..n]).to_string();
                    let path = request.split(' ').nth(1).unwrap_or("").to_string();
                    let (status, headers, body) = answer(&path);
                    kept.lock().unwrap().push(path);
                    let reply = format!(
                        "HTTP/1.1 {status}\r\n{headers}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = socket.write_all(reply.as_bytes()).await;
                });
            }
        });
        (at, asked)
    }

    fn entry(tag: &str) -> String {
        format!(
            "<entry><id>tag:github.com,2008:Repository/1/{tag}</id>\
             <updated>2026-12-28T09:28:22Z</updated>\
             <link rel=\"alternate\" type=\"text/html\" \
             href=\"https://github.com/example/repo/releases/tag/{tag}\"/>\
             <title>{tag}</title><content type=\"html\">see /releases/tag/v9.9.9\"</content></entry>"
        )
    }

    fn feed(tags: &[&str]) -> String {
        let entries: String = tags.iter().map(|t| entry(t)).collect();
        format!("<?xml version=\"1.0\"?><feed><title>Release notes</title>{entries}</feed>")
    }

    /// The API refuses, as it does an address that asked 60 times in the hour;
    /// the page names a withdrawn release's bare tag, then the newest release.
    fn refused_with_a_page(path: &str) -> (&'static str, &'static str, String) {
        if path.starts_with("/api.github.com/") {
            return ("403 Forbidden", "Retry-After: 900\r\n", String::new());
        }
        if path.ends_with("/releases.atom") {
            let tags = ["v0.3.998-alpha", "v0.3.1-alpha", "v0.3.999-alpha"];
            return ("200 OK", "", feed(&tags));
        }
        match path.contains("/download/v0.3.998-alpha/") {
            true => ("200 OK", "", format!("the bytes of {path}")),
            false => ("404 Not Found", "", String::new()),
        }
    }

    fn checker_at(at: &str) -> UpdateChecker {
        let mut checker = UpdateChecker::for_test(PathBuf::from("/nonexistent/swarmllm"));
        checker.github_at = Some(at.to_string());
        checker
    }

    /// The look before a start is for those whose updates install by themselves, and
    /// one that brings nothing lets the start go on.
    #[tokio::test]
    async fn the_look_before_a_start_is_made_only_where_updates_install_themselves() {
        use crate::config::UpdateMode;
        let (_stop, shutdown) = watch::channel(false);
        for (mode, looks) in [
            (UpdateMode::Off, false),
            (UpdateMode::Notify, false),
            (UpdateMode::Download, false),
            (UpdateMode::Install, true),
        ] {
            let (at, asked) = stand_in(refused_with_a_page).await;
            let mut checker = checker_at(&at);
            checker.config.mode = Some(mode);
            checker.look_before_the_start(&shutdown).await;
            assert_eq!(!asked.lock().unwrap().is_empty(), looks, "{mode:?}");
        }
    }

    #[tokio::test]
    async fn a_refused_api_is_left_alone_and_the_release_page_names_the_update() {
        let (at, asked) = stand_in(refused_with_a_page).await;
        let checker = checker_at(&at);
        for _ in 0..2 {
            let found = checker.check_for_update().await.expect("the page answered");
            let found = found.expect("a newer release");
            assert_eq!(found.latest_version, "0.3.998-alpha", "999 has no files");
            let file = found.asset_name.expect("this computer's file");
            assert_eq!(
                found.download_url,
                format!("{at}/github.com/example/repo/releases/download/v0.3.998-alpha/{file}")
            );
            let signature = found.signature_minisig.expect("its signature");
            assert!(signature.ends_with(&format!("/{file}.sha256.minisig")));
            assert!(
                !found.signature_verified,
                "nothing is trusted for its address"
            );
        }
        let judged_by = checker.state.read().await.releases_listed.clone();
        assert!(
            judged_by.is_empty(),
            "bare tags count nobody as behind: {judged_by:?}"
        );
        let asked = asked.lock().unwrap();
        let lists = asked.iter().filter(|p| p.contains("/releases?")).count();
        assert_eq!(lists, 1, "asked again within its Retry-After: {asked:?}");
    }

    /// Read off the page, a release without a file for this computer was dropped
    /// as a bare tag is, and its owner told they are up to date (review, 2026-12-28).
    #[tokio::test]
    async fn a_release_without_a_file_for_this_computer_is_not_taken_for_a_bare_tag() {
        fn only_the_others_file(path: &str) -> (&'static str, &'static str, String) {
            if path.ends_with("/releases.atom") {
                return (
                    "200 OK",
                    "",
                    feed(&["v0.3.999-alpha", "v0.3.998-alpha", "v0.3.1-alpha"]),
                );
            }
            match path.ends_with("/v0.3.998-alpha/swarmllm-linux-x86_64.sha256.minisig") {
                true => ("200 OK", "", "a signature".into()),
                false => ("404 Not Found", "", String::new()),
            }
        }
        let (at, _) = stand_in(only_the_others_file).await;
        let mut checker = checker_at(&at);
        // On every system a file of another name than the one there is.
        checker.target.packaging = Packaging::AppImage;
        let found = checker.releases_from_the_page().await.unwrap();
        assert_eq!(found[0].tag_name, "v0.3.998-alpha");
        assert!(found[0].assets.is_empty());
        assert!(checker.check_for_update().await.unwrap().is_none());
    }

    #[tokio::test]
    async fn an_answering_api_is_the_one_read() {
        fn api_answers(path: &str) -> (&'static str, &'static str, String) {
            match path.contains("/releases?") {
                true => ("200 OK", "", "[]".into()),
                false => ("404 Not Found", "", String::new()),
            }
        }
        let (at, asked) = stand_in(api_answers).await;
        assert!(checker_at(&at).check_for_update().await.unwrap().is_none());
        assert!(!asked.lock().unwrap().iter().any(|p| p.ends_with(".atom")));
    }

    #[tokio::test]
    async fn a_look_that_meets_no_answer_at_all_says_what_both_said() {
        let (at, _) = stand_in(|_| ("503 Service Unavailable", "", String::new())).await;
        let checker = checker_at(&at);
        let e = checker.check_for_update().await.unwrap_err().to_string();
        let met = checker.met.lock().unwrap().take();
        assert_eq!(met.as_deref(), Some("server_error_then_server_error"));
        assert!(e.contains("API returned 503"), "{e}");
        assert!(e.contains("release page returned 503"), "{e}");
    }

    /// What the send met is told apart, so that a computer that stays behind
    /// says from afar whether it is its name lookup or its line (#803).
    #[tokio::test]
    async fn a_send_that_fails_is_told_by_what_it_met() {
        // `.invalid` is no name anywhere (RFC 2606).
        let met = answer_of("https://github.invalid/", 10).await.unwrap_err();
        assert!(matches!(met.word(), "no_name" | "no_answer"), "{met}");
        // A server that speaks no TLS.
        let (at, _) = stand_in(|_| ("200 OK", "", String::new())).await;
        let met = answer_of(&at.replace("http:", "https:"), 10).await;
        let met = met.unwrap_err();
        assert_eq!(met.word(), "not_secure", "{met}");
        // Nobody listens.
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .and_then(|l| l.local_addr())
            .unwrap()
            .port();
        let met = answer_of(&format!("http://127.0.0.1:{port}/"), 10).await;
        let met = met.unwrap_err();
        assert_eq!(met.word(), "not_reached", "{met}");
        // The longest pair still crosses the wire as a word.
        assert!("not_secure_then_not_reached".len() <= 32);
        assert!("not_reached_then_not_reached".len() <= 32);
    }

    #[tokio::test]
    async fn an_answer_is_read_up_to_its_bound_and_no_further() {
        let (at, _) = stand_in(|_| ("200 OK", "", "x".repeat(1_000))).await;
        assert_eq!(answer_of(&at, 1_000).await.unwrap().len(), 1_000);
        let past_it = answer_of(&at, 999).await;
        assert!(matches!(past_it, Err(NoAnswer::Unreadable(_))));
    }

    #[test]
    fn a_feed_gives_its_versions_newest_first_and_nothing_from_the_notes() {
        let tags = [
            "v0.3.364-alpha",
            "nightly",
            "v0.3.366-alpha",
            "v0.3.365-alpha",
        ];
        let found = releases_in_the_feed(&feed(&tags));
        let names: Vec<&str> = found.iter().map(|(t, _)| t.as_str()).collect();
        assert_eq!(
            names,
            ["v0.3.366-alpha", "v0.3.365-alpha", "v0.3.364-alpha"]
        );
        assert_eq!(found[0].1.as_deref(), Some("2026-12-28T09:28:22Z"));
        assert!(releases_in_the_feed("<html>an outage page</html>").is_empty());
    }

    #[test]
    fn a_failed_look_is_made_again_within_minutes_never_past_the_ordinary_check() {
        let min = |m: u64| Duration::from_secs(m * 60);
        let hour = min(60);
        let waits: Vec<_> = (0..6).map(|n| after_a_failed_look(n, hour)).collect();
        assert_eq!(waits, [hour, min(2), min(5), min(15), min(30), min(30)]);
        assert_eq!(after_a_failed_look(9, min(10)), min(10));
    }

    #[test]
    fn the_api_is_left_alone_for_as_long_as_it_asks() {
        use reqwest::{header::HeaderMap, StatusCode};
        let with = |name: &'static str, value: &str| {
            let mut headers = HeaderMap::new();
            headers.insert(name, value.parse().unwrap());
            headers
        };
        let now = 1_798_456_000;
        let wait = |status, headers: HeaderMap| {
            asked_to_stay_away_for(status, &headers, now).map(|d| d.as_secs())
        };
        let (refused, busy) = (StatusCode::FORBIDDEN, StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(wait(busy, with("retry-after", "120")), Some(120));
        assert_eq!(
            wait(refused, with("x-ratelimit-reset", "1798456734")),
            Some(734)
        );
        // This computer's clock is ahead, or far behind.
        assert_eq!(
            wait(refused, with("x-ratelimit-reset", "1798450000")),
            Some(60)
        );
        assert_eq!(
            wait(refused, with("x-ratelimit-reset", "1798999999")),
            Some(3600)
        );
        assert_eq!(wait(refused, HeaderMap::new()), Some(60));
        assert_eq!(wait(StatusCode::BAD_GATEWAY, HeaderMap::new()), None);
    }
}
