//! Draining and restarting into a freshly-applied binary.
//!
//! Replacing the binary on disk does not change the running process: it goes on
//! executing the old image, and `current_exe()` starts reporting
//! `".../swarmllm (deleted)"` (gotcha #188). Until v0.3.39 that also broke every
//! inference on the node, because worker spawning used that path — so a node
//! that had "updated" kept advertising its shards while being unable to serve
//! any of them. The fix made the daemon survive it; this module removes the
//! reason to be in that state at all.
//!
//! A tester hit the visible half of this on 2026-07-28: `swarmllm update`
//! replaced the binary, the daemon kept reporting the old version, and only a
//! manual SIGTERM and relaunch actually applied it. The dashboard button said
//! "Apply & Restart" while the code deliberately did not restart.

use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::daemon::SharedState;

/// How long to wait for in-flight work to finish before restarting anyway.
///
/// Generous because the work being waited on is somebody's answer: a long
/// prompt on a CPU node can legitimately take minutes (prefill is ~99% of a
/// long request), and cutting it off to install an update is a worse outcome
/// than installing a few minutes later. Bounded because a wedged request must
/// not defer an update forever.
pub const DRAIN_TIMEOUT: Duration = Duration::from_secs(600);

/// How often to re-check whether the node has gone idle.
const DRAIN_POLL: Duration = Duration::from_secs(2);

/// Wait until this node is neither running nor serving any inference.
///
/// Returns `true` if the node went idle, `false` if [`DRAIN_TIMEOUT`] expired
/// first (the caller decides whether that is still worth restarting for).
///
/// Busy is [`SharedState::active_inference_load`] — the requests this node
/// started and those it computes for peers, by their IN-FLIGHT counts — and
/// `active_pipelines` beside it. `active_pipelines` alone is the
/// *coordinator's* map and never contains work done on a peer's behalf, so a
/// node that only answers other people looked permanently idle through it
/// (gotcha #194 — that blind spot got a worker killed mid-answer). And
/// `serving_models` keeps an entry for every model ever served (prune reads
/// its `last_served_at`): read by its LENGTH, as it was until 2026-11-08, a node
/// that had once served peers waited out the whole window before every update
/// and restarted calling itself busy (`drained_cleanly=false`, `serving=7`
/// with nothing running — field report 2026-11-08).
///
/// A reply between two of its forwards is busy too: a peer's split reply
/// passes through here once a word, and between two of its forwards nothing is
/// in flight. The pool's answer counts it — a worker holding a conversation
/// that sent a forward within the gap (`WorkerHandle::in_use`, through
/// `models_with_inflight_requests`) — or an update restarted mid-reply in the
/// first quiet two seconds (pre-release review, 2026-11-09). A reply nobody
/// releases stops counting after `CONVERSATION_GAP_SECS`. Prior art: Envoy's
/// drain and Kubernetes' connection draining wait for ACTIVE requests and
/// open streams to reach zero — a stream counts between its frames.
///
/// **New work for other computers stops FIRST** (#444): from the drain's
/// start this node refuses a peer's new request (`PeerWorkHold::Updating`,
/// through `SharedState::peer_work_hold_now`, the one answer every admission
/// asks), its capability says it takes no inference work, and the health
/// monitor sends that at once ([`UpdateDrain::started`]) rather than at its
/// next round. Work already running here goes on. Without it, a node peers
/// kept busy took new work all through the wait and its restart cut whatever
/// was running (field report 2026-11-12). The hold lasts as long as the
/// returned [`Drained`], which [`restart_into`] requires: dropped — the update
/// abandoned, its restart failed — the node takes work again. Prior art:
/// Kubernetes marks a terminating pod not-ready (it leaves the Service's
/// endpoints) before its grace period runs; Envoy fails its health check
/// (`/healthcheck/fail`) before `--drain-time-s`. Both stop admission, then
/// wait.
pub async fn drain(state: &Arc<SharedState>) -> Drained {
    let hold = DrainHold::start(state);
    // Tokio's clock, the one its sleep below runs on: the same instant in a
    // running node, and the one a paused-time test advances.
    let started = tokio::time::Instant::now();
    loop {
        let coordinating = state.active_pipelines.len();
        let in_flight = state.active_inference_load();
        let replies_held = state
            .model_process_pool
            .models_with_inflight_requests()
            .len();
        if coordinating == 0 && in_flight == 0 && replies_held == 0 {
            return Drained {
                went_idle: true,
                _hold: hold,
            };
        }
        if started.elapsed() >= DRAIN_TIMEOUT {
            tracing::warn!(
                coordinating,
                in_flight,
                replies_held,
                timeout_secs = DRAIN_TIMEOUT.as_secs(),
                "Still busy after the drain window — restarting into the update anyway"
            );
            return Drained {
                went_idle: false,
                _hold: hold,
            };
        }
        tokio::time::sleep(DRAIN_POLL).await;
    }
}

/// What [`drain`] ends with: whether the node went idle, and the hold on new
/// work for other computers, which lasts until this is dropped. [`restart_into`]
/// takes it, so no restart skips the drain and a caller keeps the hold up to
/// the restart — or, the restart failing, until it gives up.
#[must_use = "dropping it lets other computers' new work in before the restart"]
pub struct Drained {
    went_idle: bool,
    _hold: DrainHold,
}

impl Drained {
    /// `true` when nothing was running by the end; `false` when
    /// [`DRAIN_TIMEOUT`] expired first.
    pub fn went_idle(&self) -> bool {
        self.went_idle
    }
}

/// Whether an update is draining this node (#444), and the wake-up that tells
/// the swarm so at once. Started ONLY by [`drain`] (its `DrainHold`); read by
/// `SharedState::peer_work_hold_now` and, through [`Self::started`], by the
/// health monitor's loop.
#[derive(Default)]
pub struct UpdateDrain {
    /// Drains under way — two when the dashboard's Apply & Restart and the
    /// automatic install overlap, so the first to end lifts nothing.
    draining: std::sync::atomic::AtomicUsize,
    started: tokio::sync::Notify,
}

impl UpdateDrain {
    /// Is an update draining this node now? Read without waiting.
    pub fn now(&self) -> bool {
        self.draining.load(std::sync::atomic::Ordering::Acquire) > 0
    }

    /// Resolves once a drain has started. A start while the listener was busy
    /// elsewhere is kept until it asks (`Notify::notify_one`'s one permit).
    pub async fn started(&self) {
        self.started.notified().await
    }
}

/// Holds new work for other computers back from the start of a drain until it
/// is dropped.
struct DrainHold(Arc<SharedState>);

impl DrainHold {
    fn start(state: &Arc<SharedState>) -> Self {
        let drain = &state.events.update_drain;
        if drain
            .draining
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel)
            == 0
        {
            tracing::info!(
                "Finishing current work before the update — taking no new work from other computers meanwhile"
            );
        }
        drain.started.notify_one();
        Self(state.clone())
    }
}

impl Drop for DrainHold {
    fn drop(&mut self) {
        let before = self
            .0
            .events
            .update_drain
            .draining
            .fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
        if before == 1 && !*self.0.shutdown_rx().borrow() {
            tracing::info!(
                "No restart followed the update's drain — taking work from other computers again"
            );
        }
    }
}

/// Carries the process id of the build that spawned this one, so a replacement
/// can wait for its predecessor to let go before it tries to take over.
///
/// Only ever set by [`exec_into`] on Windows, and always to the CURRENT process
/// id — never inherited unchanged, or a node that updated twice would wait on
/// the id of a process two generations back (and, after id reuse, on whatever
/// holds it now).
pub const HANDOFF_PID_VAR: &str = "SWARMLLM_UPDATE_HANDOFF_PID";

/// Set on the process an update restarts into, on every platform, so it knows
/// the user did not just launch it. Syncthing's `STRESTART` is the precedent:
/// its browser opens on start unless the start is an internal restart. Ours
/// opened a dashboard tab after every automatic update, and an open tab
/// reconnects by itself (#267).
pub const RESTARTED_BY_UPDATE_VAR: &str = "SWARMLLM_RESTARTED_BY_UPDATE";

/// Did an update restart this process, rather than the user starting it?
///
/// The handoff variable answers too: a Windows build from before the marker
/// existed still sets it on the replacement, so the first update off such a
/// build is recognised as well. A Unix build that old execs with neither, and
/// that one update still opens a tab.
pub fn restarted_by_update() -> bool {
    std::env::var_os(RESTARTED_BY_UPDATE_VAR).is_some()
        || std::env::var_os(HANDOFF_PID_VAR).is_some()
}

/// Longest a replacement waits for its predecessor. Generous relative to what
/// it is waiting for — a process that has already called `exit` — and bounded
/// because waiting forever on a predecessor that will not die is worse than
/// starting and reporting the port conflict.
const HANDOFF_WAIT: Duration = Duration::from_secs(30);

/// How often to re-check.
const HANDOFF_POLL: Duration = Duration::from_millis(100);

/// Wait for the build that spawned this one during an update to exit.
///
/// **Unix does not need this and never calls it.** There, `exec_into` replaces
/// the process image: same pid, same open files, so nothing is ever held twice.
/// Windows has no `exec`, so the replacement is a SECOND process that starts
/// while the first is still exiting — and the two things it needs, the API port
/// and the redb lock, are both exclusive and neither is retried. Losing that
/// race costs the user their node: the predecessor has gone, the replacement
/// refuses to start, and nothing tries again.
///
/// Ordinary starts are unaffected — with no handoff variable set this returns
/// immediately, so the `Port … is already in use` message still means what it
/// has always meant.
pub fn await_predecessor_exit() {
    let Ok(raw) = std::env::var(HANDOFF_PID_VAR) else {
        return;
    };
    // Deliberately NOT removed from the environment afterwards. It is tempting
    // — worker subprocesses inherit it and it means nothing to them — but
    // `std::env::remove_var` mutates a global while every Tokio worker thread
    // is already running, which is the hazard that made it `unsafe` in edition
    // 2024. It buys nothing here either: `exec_into` writes this variable
    // afresh on every handoff, so a value from an earlier generation can never
    // be the one acted on.
    let Ok(pid) = raw.trim().parse::<u32>() else {
        tracing::warn!(value = %raw, "Ignoring an unreadable update handoff process id");
        return;
    };

    tracing::info!(
        predecessor_pid = pid,
        "Started by an update — waiting for the previous version to finish exiting"
    );
    let waited = wait_while(
        || process_is_running(pid),
        HANDOFF_WAIT,
        HANDOFF_POLL,
        std::time::Instant::now,
    );
    match waited {
        Some(elapsed) => tracing::info!(
            waited_ms = elapsed.as_millis() as u64,
            "The previous version has exited — starting"
        ),
        None => tracing::warn!(
            predecessor_pid = pid,
            timeout_secs = HANDOFF_WAIT.as_secs(),
            "The previous version is still running. Starting anyway; if it still holds the API \
             port or the database this node will say so and stop, and starting it again by hand \
             will work"
        ),
    }
}

/// A socket this node is about to claim, which the build it replaced held.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PortClaim {
    Tcp(std::net::SocketAddr),
    Udp(std::net::SocketAddr),
}

impl PortClaim {
    /// Could this node bind it right now? Binds and lets go at once.
    fn is_free(&self) -> bool {
        match self {
            PortClaim::Tcp(addr) => std::net::TcpListener::bind(addr).is_ok(),
            PortClaim::Udp(addr) => std::net::UdpSocket::bind(addr).is_ok(),
        }
    }
}

/// Set on a replacement that has already relaunched itself without inherited
/// handles, so it never does so twice.
const CLEAN_RELAUNCH_VAR: &str = "SWARMLLM_UPDATE_CLEAN_RELAUNCH";

/// The variables a restart sets on the program that takes over, which hands
/// them on to the next: nobody's switches (`config::switches`).
pub(crate) const SET_BY_A_RESTART: [&str; 3] =
    [HANDOFF_PID_VAR, RESTARTED_BY_UPDATE_VAR, CLEAN_RELAUNCH_VAR];

/// After an update handoff, make sure the ports the previous version held can be
/// bound — called once the configuration has said which ports those are.
///
/// **On Windows the replacement itself held the old version's QUIC port** (#769,
/// measured 2026-10-01): `exec_into` up to v0.3.217 started it with std's
/// `Command`, which hands the child every inheritable handle — and the old QUIC
/// socket was one. Nine seconds after the old process was gone, UDP 8950 was still
/// registered to it; killing the replacement freed it 99 ms later. So the
/// replacement could never bind it, waited or not: every automatic update on
/// Windows ended with the node stopped (v0.3.204 → .216 and → .217, 3 of 3).
/// (`Get-NetUDPEndpoint` names the process that CREATED a socket, which is why it
/// first read as "the port outlives the old process".)
///
/// So a replacement that finds a port held relaunches itself once with no
/// inherited handle and exits; its exit closes the inherited socket, and the
/// relaunched node waits for it as for any predecessor. That is what rescues a
/// swap done by an OLDER version — which still hands the socket down — and
/// `exec_into` no longer passes it at all. The bounded wait stays for anything
/// else holding a port.
pub fn await_ports_released(claims: &[PortClaim]) {
    if std::env::var_os(HANDOFF_PID_VAR).is_none() {
        return;
    }
    #[cfg(windows)]
    if std::env::var_os(CLEAN_RELAUNCH_VAR).is_none() && claims.iter().any(|c| !c.is_free()) {
        let args: Vec<std::ffi::OsString> = std::env::args_os().skip(1).collect();
        let me = std::process::id().to_string();
        match std::env::current_exe().and_then(|exe| {
            spawn_without_inherited_handles(
                &exe,
                &args,
                &[(HANDOFF_PID_VAR, me.as_str()), (CLEAN_RELAUNCH_VAR, "1")],
            )
        }) {
            Ok(pid) => {
                tracing::info!(
                    relaunched_pid = pid,
                    still_held = ?claims.iter().filter(|c| !c.is_free()).collect::<Vec<_>>(),
                    "A port is held by a handle this process inherited from the version it \
                     replaced — relaunching without inherited handles"
                );
                crate::logging::flush_before_exit();
                std::process::exit(0);
            }
            Err(e) => tracing::warn!(
                error = %e,
                "Could not relaunch without inherited handles — waiting for the ports instead"
            ),
        }
    }
    match wait_for_ports(claims, HANDOFF_WAIT, HANDOFF_POLL) {
        Some(elapsed) => tracing::info!(
            waited_ms = elapsed.as_millis() as u64,
            "The previous version's ports are free — starting"
        ),
        None => tracing::warn!(
            still_held = ?claims.iter().filter(|c| !c.is_free()).collect::<Vec<_>>(),
            timeout_secs = HANDOFF_WAIT.as_secs(),
            "A port this node needs is still taken after the update handoff. Starting anyway; if it \
             is still taken this node will say so and stop, and starting it again by hand will work"
        ),
    }
}

/// Wait until every claim can be bound; how long that took, or `None` at the
/// timeout. Apart from the handoff variable so it can be tested on real sockets.
fn wait_for_ports(claims: &[PortClaim], timeout: Duration, poll: Duration) -> Option<Duration> {
    wait_while(
        || claims.iter().any(|c| !c.is_free()),
        timeout,
        poll,
        Instant::now,
    )
}

/// Is a process with this id running?
fn process_is_running(pid: u32) -> bool {
    let mut sys = sysinfo::System::new();
    let pid = sysinfo::Pid::from_u32(pid);
    sys.refresh_processes(sysinfo::ProcessesToUpdate::Some(&[pid]), true);
    sys.process(pid).is_some()
}

/// Poll `busy` until it answers false, and say how long that took — or `None`
/// if it never did.
///
/// The clock is a parameter so this can be tested without one: what is being
/// asserted is the loop's shape, and a test that waits out real timeouts to
/// check a timeout is a test nobody runs twice.
fn wait_while(
    mut busy: impl FnMut() -> bool,
    timeout: Duration,
    poll: Duration,
    now: impl Fn() -> Instant,
) -> Option<Duration> {
    let started = now();
    loop {
        if !busy() {
            return Some(now().saturating_duration_since(started));
        }
        if now().saturating_duration_since(started) >= timeout {
            return None;
        }
        std::thread::sleep(poll);
    }
}

/// Why [`restart_into`] came back: it returns only when this node did NOT
/// restart.
#[derive(Debug)]
pub enum NotRestarted {
    /// The node has been asked to stop, and a stop must not become a restart
    /// (2026-10-14, FUTURE_WORK #271). Whatever was staged or installed is what
    /// the next start runs.
    StopAsked,
    /// The exec (on Windows, the replacement's spawn) failed.
    Failed(std::io::Error),
}

/// Restart this node into the updated binary at `exe` — unless it has been
/// asked to stop, which wins.
///
/// The only way into [`exec_into`], so no restart path can skip the check. Two
/// paths restart into an update: the automatic install and the dashboard's
/// Apply & Restart. Both wait out in-flight work first, for up to
/// [`DRAIN_TIMEOUT`], and a stop that lands meanwhile — or in the supervisor's
/// 10 s shutdown grace after it — used to `exec` anyway: the live node did,
/// three seconds after a SIGTERM, and the deploy that sent it found the
/// database held (`exec` keeps the pid, gotcha #277).
///
/// Before it restarts, the network manager closes every connection
/// ([`CloseBeforeRestart`]), for at most [`CLOSE_BEFORE_RESTART_WAIT`]; the stop
/// is asked about again after that wait.
///
/// `_drained` is REQUIRED (#444): a restart follows a [`drain`], and the drain's
/// hold on new work for other computers lasts up to the exec.
pub async fn restart_into(
    state: &SharedState,
    exe: &std::path::Path,
    _drained: &Drained,
) -> NotRestarted {
    if stop_asked(state) {
        return NotRestarted::StopAsked;
    }
    state
        .events
        .close_before_restart
        .close_and_wait(CLOSE_BEFORE_RESTART_WAIT)
        .await;
    if stop_asked(state) {
        return NotRestarted::StopAsked;
    }
    // `exec` stops no task, so the auto-manager never writes its demand
    // figures at a stop here: write them now, or the asks of the last ten
    // minutes are lost to every update (#491).
    crate::model::auto_manage::demand_kept::keep_now(state);
    // Nothing after the exec can write it.
    state.note_run_ends(crate::daemon::state::last_run::UPDATED);
    let failed = exec_into(exe);
    state.note_run_goes_on();
    NotRestarted::Failed(failed)
}

fn stop_asked(state: &SharedState) -> bool {
    let asked = *state.shutdown_rx().borrow();
    if asked {
        tracing::info!(
            "Stopping as asked rather than restarting into the update — the next start runs it"
        );
    }
    asked
}

/// The longest a restart waits for the network manager to close this node's
/// connections: its own bound ([`CLOSE_CONNECTIONS_WITHIN`] plus
/// [`CLOSE_FRAMES_FLUSH`]) with a second to spare for a busy loop.
pub const CLOSE_BEFORE_RESTART_WAIT: Duration = Duration::from_secs(3);

/// How long the network manager waits for every connection it closed to
/// report closed. Peers re-dial no sooner than 2 s after a close
/// (`REDIAL_JITTER_MIN_MS`), so a peer's redial does not hold it open.
pub const CLOSE_CONNECTIONS_WITHIN: Duration = Duration::from_secs(1);

/// After the closes are reported, time for quinn's connection drivers to send
/// the CONNECTION_CLOSE frames: libp2p reports a QUIC connection closed as soon
/// as the close is ASKED (`closed()` resolves `LocallyClosed`), and the frame
/// goes out on the driver task's next poll.
pub const CLOSE_FRAMES_FLUSH: Duration = Duration::from_millis(200);

/// A node closes its connections before it restarts into an update
/// (2026-11-05).
///
/// `exec` replaces the process without closing anything. A TCP socket is
/// closed by the kernel (close-on-exec) and the peer sees it go, but QUIC runs
/// over UDP: the peer is told nothing and holds the dead connection until its
/// idle timeout — quinn's own docs: exiting without closing "could force them
/// to wait out the idle timeout period" (`Endpoint::wait_idle`). Meanwhile the
/// restarted node reconnects beside that dead connection, and gossipsub told
/// it nothing (`vendor/libp2p-gossipsub`, `Behaviour::send_our_subscriptions`):
/// an updated computer's capability reached nobody for hours. go-libp2p's
/// `Host::Close` closes every connection for the same reason.
///
/// [`restart_into`] asks ([`Self::close_and_wait`]); the network manager, the
/// only holder of the connections, answers on its loop
/// (`NetworkManager::close_every_connection`) and says when it is done. With
/// no network manager running nothing is asked and nothing waits.
#[derive(Default)]
pub struct CloseBeforeRestart {
    listening: std::sync::atomic::AtomicBool,
    asked: tokio::sync::Notify,
    closed: tokio::sync::Notify,
}

/// Held by the network manager while its loop runs: a restart asks it to close
/// only while it can answer.
pub struct ListeningForClose<'a>(&'a CloseBeforeRestart);

impl Drop for ListeningForClose<'_> {
    fn drop(&mut self) {
        self.0
            .listening
            .store(false, std::sync::atomic::Ordering::Release);
    }
}

impl CloseBeforeRestart {
    /// The network manager answers from now until the guard drops.
    pub fn listen(&self) -> ListeningForClose<'_> {
        self.listening
            .store(true, std::sync::atomic::Ordering::Release);
        ListeningForClose(self)
    }

    /// Resolves when a restart has asked for every connection to close. A
    /// request made while the loop was busy elsewhere is kept until it asks.
    pub async fn asked(&self) {
        self.asked.notified().await
    }

    /// The network manager has closed what it held.
    pub fn closed(&self) {
        self.closed.notify_waiters();
    }

    /// Ask the network manager to close every connection and wait for it, at
    /// most `wait`. `true` when it said it was done; `false` when nothing was
    /// listening or it did not answer in time (the restart goes ahead).
    pub async fn close_and_wait(&self, wait: Duration) -> bool {
        if !self.listening.load(std::sync::atomic::Ordering::Acquire) {
            return false;
        }
        let done = self.closed.notified();
        tokio::pin!(done);
        // Registered before the ask, so an answer that comes at once is heard.
        done.as_mut().enable();
        self.asked.notify_one();
        let answered = tokio::time::timeout(wait, done).await.is_ok();
        if !answered {
            tracing::warn!(
                wait_ms = wait.as_millis() as u64,
                "Connections not closed in time before the restart — restarting anyway"
            );
        }
        answered
    }
}

/// Replace this process with the binary at `exe`, keeping the original argv.
/// Reached only through [`restart_into`].
///
/// On Unix this is `execv`: same PID, same parent, same standard input, output
/// and error, so it works identically under systemd (no `Restart=` policy
/// involved — the service never exits), under a plain `swarmllm run` in a
/// terminal, and under a process supervisor. Exiting and hoping something
/// restarts us would only work for the first of those, and the packaged unit is
/// `Restart=on-failure`, which deliberately does not restart a clean exit.
/// Every other descriptor is closed at the exec ([`close_inherited_at_exec`]).
///
/// Only returns on failure — success never returns.
fn exec_into(exe: &std::path::Path) -> std::io::Error {
    let args: Vec<std::ffi::OsString> = std::env::args_os().skip(1).collect();
    tracing::info!(exe = %exe.display(), "Restarting into the updated binary");

    #[cfg(unix)]
    {
        // The log's own thread ends at the exec: write what it holds first.
        crate::logging::flush_before_exit();
        crate::inference::chat_template::apart::let_go();
        close_inherited_at_exec();
        become_the(&replacement_command(exe, &args))
    }

    #[cfg(windows)]
    {
        // Windows has no exec: spawn a replacement and let this process exit.
        // The new process keeps the console, so an interactive user keeps their
        // window. A service wrapper sees the old process exit cleanly.
        //
        // Unlike `exec`, this leaves two processes alive for an instant, both
        // wanting the API port and the redb lock. `HANDOFF_PID_VAR` is how the
        // replacement knows to wait for this one — see `await_predecessor_exit`.
        // And it passes NO handle but stdio: std's `Command` handed the
        // replacement our QUIC socket, which it then could not bind (#769).
        let me = std::process::id().to_string();
        match spawn_without_inherited_handles(
            exe,
            &args,
            &[
                (HANDOFF_PID_VAR, me.as_str()),
                (RESTARTED_BY_UPDATE_VAR, "1"),
            ],
        ) {
            Ok(_) => {
                tracing::info!("Replacement process spawned — exiting");
                crate::logging::flush_before_exit();
                std::process::exit(0);
            }
            Err(e) => e,
        }
    }

    #[cfg(not(any(unix, windows)))]
    {
        let _ = args;
        std::io::Error::other("restarting into an update is not supported on this platform")
    }
}

/// Mark every descriptor but standard input, output and error close-on-exec, so
/// the restarted node starts with none of this process's (#538).
///
/// What this process opened itself is close-on-exec already (std and tokio ask
/// for it); what it INHERITED, or a C library opened without asking, is not, and
/// `exec` hands it on. The case that matters: a node started from an AppImage
/// holds the runtime's keepalive pipe (`runtime.c`: `pipe()`, no `O_CLOEXEC`)
/// and its mount folder. The runtime's mount process unmounts only once every
/// copy of that pipe's read end is closed, so after an update's exec into the
/// new image the OLD mount stayed up for the node's life, holding the replaced
/// ~750 MB image on disk — one more per update (reproduced 2026-12-06: an
/// AppImage re-exec'ing itself left 2 mounts; closing descriptors above 2 first
/// left 1). Prior art: Python's `subprocess` closes inherited descriptors by
/// default (`close_fds=True`), systemd and glibc's `closefrom` the same.
/// Linux only: it reads `/proc/self/fd`; elsewhere this is a no-op.
#[cfg(unix)]
fn close_inherited_at_exec() {
    #[cfg(target_os = "linux")]
    {
        let Ok(entries) = std::fs::read_dir("/proc/self/fd") else {
            return;
        };
        let fds: Vec<libc::c_int> = entries
            .filter_map(|e| e.ok()?.file_name().to_str()?.parse().ok())
            .filter(|fd| *fd > 2)
            .collect();
        for fd in fds {
            // SAFETY: F_GETFD/F_SETFD only read and set this descriptor's flags;
            // a descriptor closed meanwhile (the directory read above) answers -1.
            unsafe {
                let flags = libc::fcntl(fd, libc::F_GETFD);
                if flags >= 0 && flags & libc::FD_CLOEXEC == 0 {
                    libc::fcntl(fd, libc::F_SETFD, flags | libc::FD_CLOEXEC);
                }
            }
        }
    }
}

/// The command `exec_into` replaces this process with on Unix: the same
/// arguments, and the marker that says an update started it.
#[cfg(unix)]
fn replacement_command(
    exe: &std::path::Path,
    args: &[std::ffi::OsString],
) -> std::process::Command {
    let mut command = std::process::Command::new(exe);
    command.args(args).env(RESTARTED_BY_UPDATE_VAR, "1");
    command
}

/// Put `command` in this process's place (`execve`). Returns only on failure, and then
/// this process is as it was: a node whose restart into an update fails runs on.
///
/// Not `CommandExt::exec`, which changes the process BEFORE it knows. It points the
/// C library's variable list (`environ`) at the new one and frees that when the exec
/// fails, so another thread reading a variable just then — anything in C may, a lookup
/// of a name does — reads freed memory: two runs of two crashed within 10 s of failing
/// execs, and one whole test run did (2026-12-29, #807). And it leaves `SIGPIPE` at its
/// default, so the node dies without a word at its next write to a pipe nobody reads,
/// a model worker's that has just ended. `clippy.toml` refuses it.
///
/// Prior art: Go's `syscall.Exec` hands the new variables straight to `execve`.
#[cfg(unix)]
fn become_the(command: &std::process::Command) -> std::io::Error {
    use std::ffi::{CString, OsStr, OsString};
    use std::os::unix::ffi::{OsStrExt, OsStringExt};
    let as_c = |text: &OsStr| CString::new(text.as_bytes());
    let mut variables: std::collections::BTreeMap<OsString, OsString> =
        std::env::vars_os().collect();
    for (name, value) in command.get_envs() {
        match value {
            Some(value) => variables.insert(name.to_owned(), value.to_owned()),
            None => variables.remove(name),
        };
    }
    let program = command.get_program();
    let owned = (|| {
        let arguments = std::iter::once(program)
            .chain(command.get_args())
            .map(as_c)
            .collect::<Result<Vec<_>, _>>()?;
        let variables = variables
            .into_iter()
            .map(|(mut name, value)| {
                name.push("=");
                name.push(value);
                CString::new(name.into_vec())
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok::<_, std::ffi::NulError>((as_c(program)?, arguments, variables))
    })();
    let (program, arguments, variables) = match owned {
        Ok(owned) => owned,
        Err(e) => return e.into(),
    };
    let ended_by_null = |list: &[CString]| -> Vec<*const libc::c_char> {
        list.iter()
            .map(|text| text.as_ptr())
            .chain([std::ptr::null()])
            .collect()
    };
    let (argv, envp) = (ended_by_null(&arguments), ended_by_null(&variables));
    // SAFETY: both lists end in a null pointer and point into `CString`s that outlive
    // the call, which only reads them.
    unsafe { libc::execve(program.as_ptr(), argv.as_ptr(), envp.as_ptr()) };
    std::io::Error::last_os_error()
}

/// Start `exe` with `args` and the given environment additions, passing it NO
/// handle of ours except standard input, output and error (#769).
///
/// std's `Command` always calls `CreateProcessW` with `bInheritHandles = TRUE`,
/// so the child receives every inheritable handle in the process; on Windows
/// that included the QUIC socket, despite `socket2` asking for a non-inheritable
/// one. std has no stable way to say otherwise: `CommandExt::inherit_handles`
/// and `spawn_with_attributes` are both still nightly-only
/// (`windows_process_extensions_inherit_handles`, rust-lang/rust#146407, and
/// `…_raw_attribute`, #114854 — checked against the stable docs 2026-10-04;
/// this comment used to say the first was stabilised, which it is not). This is the
/// approach Python's `subprocess` takes (`close_fds` + `handle_list`):
/// `bInheritHandles = TRUE` restricted by `PROC_THREAD_ATTRIBUTE_HANDLE_LIST` to
/// the stdio handles that are inheritable — logs redirected to a file keep
/// flowing — or `FALSE` when there are none, where the child simply attaches to
/// the same console. Returns the new process id.
#[cfg(windows)]
fn spawn_without_inherited_handles(
    exe: &std::path::Path,
    args: &[std::ffi::OsString],
    env: &[(&str, &str)],
) -> std::io::Result<u32> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Foundation::{
        CloseHandle, GetHandleInformation, HANDLE, HANDLE_FLAG_INHERIT, INVALID_HANDLE_VALUE,
    };
    use windows_sys::Win32::System::Console::{
        GetStdHandle, STD_ERROR_HANDLE, STD_INPUT_HANDLE, STD_OUTPUT_HANDLE,
    };
    use windows_sys::Win32::System::Threading::{
        CreateProcessW, DeleteProcThreadAttributeList, InitializeProcThreadAttributeList,
        UpdateProcThreadAttribute, CREATE_UNICODE_ENVIRONMENT, EXTENDED_STARTUPINFO_PRESENT,
        LPPROC_THREAD_ATTRIBUTE_LIST, PROCESS_INFORMATION, PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
        STARTF_USESTDHANDLES, STARTUPINFOEXW,
    };

    // The stdio handles that can be passed on: valid, inheritable, each once
    // (a handle listed twice fails the whole call — stdout and stderr are often
    // the same file).
    let stdio = [STD_INPUT_HANDLE, STD_OUTPUT_HANDLE, STD_ERROR_HANDLE].map(|which| {
        // SAFETY: GetStdHandle has no preconditions.
        let h = unsafe { GetStdHandle(which) };
        let mut flags = 0u32;
        // SAFETY: `h` is a handle this process holds (or null/invalid, which
        // GetHandleInformation rejects); `flags` is a valid out-pointer.
        let ok = !h.is_null()
            && h != INVALID_HANDLE_VALUE
            && unsafe { GetHandleInformation(h, &mut flags) } != 0
            && flags & HANDLE_FLAG_INHERIT != 0;
        if ok {
            h
        } else {
            std::ptr::null_mut()
        }
    });
    let mut pass: Vec<HANDLE> = Vec::new();
    for h in stdio {
        if !h.is_null() && !pass.contains(&h) {
            pass.push(h);
        }
    }

    let mut command_line = windows_command_line(exe.as_os_str(), args);
    let mut block = Vec::<u16>::new();
    for (k, v) in std::env::vars_os() {
        if env.iter().any(|(name, _)| k.eq_ignore_ascii_case(name)) {
            continue;
        }
        block.extend(k.encode_wide());
        block.push(u16::from(b'='));
        block.extend(v.encode_wide());
        block.push(0);
    }
    for (k, v) in env {
        block.extend(std::ffi::OsStr::new(k).encode_wide());
        block.push(u16::from(b'='));
        block.extend(std::ffi::OsStr::new(v).encode_wide());
        block.push(0);
    }
    block.push(0);

    // SAFETY: zeroed STARTUPINFOEXW / PROCESS_INFORMATION are valid "empty"
    // values for these plain-data structs.
    let mut si: STARTUPINFOEXW = unsafe { std::mem::zeroed() };
    si.StartupInfo.cb = std::mem::size_of::<STARTUPINFOEXW>() as u32;
    let mut pi: PROCESS_INFORMATION = unsafe { std::mem::zeroed() };
    let mut flags = CREATE_UNICODE_ENVIRONMENT;
    let mut attributes: Vec<usize> = Vec::new();
    if !pass.is_empty() {
        let mut size = 0usize;
        // SAFETY: the documented size query — a null list with a size pointer;
        // it fails by design and writes the size needed.
        unsafe { InitializeProcThreadAttributeList(std::ptr::null_mut(), 1, 0, &mut size) };
        // usize-aligned storage for the opaque attribute list.
        attributes.resize(size.div_ceil(std::mem::size_of::<usize>()), 0);
        let list = attributes.as_mut_ptr() as LPPROC_THREAD_ATTRIBUTE_LIST;
        // SAFETY: `list` points at `size` writable bytes, kept alive in
        // `attributes` until after CreateProcessW; `pass` outlives the call too.
        unsafe {
            if InitializeProcThreadAttributeList(list, 1, 0, &mut size) == 0 {
                return Err(std::io::Error::last_os_error());
            }
            if UpdateProcThreadAttribute(
                list,
                0,
                PROC_THREAD_ATTRIBUTE_HANDLE_LIST as usize,
                pass.as_ptr() as *const core::ffi::c_void,
                pass.len() * std::mem::size_of::<HANDLE>(),
                std::ptr::null_mut(),
                std::ptr::null(),
            ) == 0
            {
                let e = std::io::Error::last_os_error();
                DeleteProcThreadAttributeList(list);
                return Err(e);
            }
        }
        si.lpAttributeList = list;
        si.StartupInfo.dwFlags |= STARTF_USESTDHANDLES;
        si.StartupInfo.hStdInput = stdio[0];
        si.StartupInfo.hStdOutput = stdio[1];
        si.StartupInfo.hStdError = stdio[2];
        flags |= EXTENDED_STARTUPINFO_PRESENT;
    }
    // SAFETY: every pointer is valid for the call: the NUL-terminated mutable
    // command line, the double-NUL-terminated UTF-16 environment block, the
    // startup info (with its attribute list, when present) and `pi`.
    let created = unsafe {
        CreateProcessW(
            std::ptr::null(),
            command_line.as_mut_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            i32::from(!pass.is_empty()),
            flags,
            block.as_ptr() as *const core::ffi::c_void,
            std::ptr::null(),
            &si.StartupInfo,
            &mut pi,
        )
    };
    let error = std::io::Error::last_os_error();
    if !si.lpAttributeList.is_null() {
        // SAFETY: initialised above and not yet deleted.
        unsafe { DeleteProcThreadAttributeList(si.lpAttributeList) };
    }
    if created == 0 {
        return Err(error);
    }
    // SAFETY: both handles were just returned to us by CreateProcessW.
    unsafe {
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
    }
    Ok(pi.dwProcessId)
}

/// A Windows command line for `exe` + `args`, NUL-terminated: the program name
/// in quotes, and each argument quoted by the rules `CommandLineToArgvW` and the
/// MSVC runtime parse with — the same quoting std's `Command` applies.
#[cfg_attr(not(windows), allow(dead_code))]
fn windows_command_line(exe: &std::ffi::OsStr, args: &[std::ffi::OsString]) -> Vec<u16> {
    let mut out: Vec<u16> = Vec::new();
    let quote = u16::from(b'"');
    let backslash = u16::from(b'\\');
    out.push(quote);
    out.extend(exe.to_string_lossy().encode_utf16());
    out.push(quote);
    for arg in args {
        out.push(u16::from(b' '));
        let units: Vec<u16> = arg.to_string_lossy().encode_utf16().collect();
        let plain = !units.is_empty()
            && !units
                .iter()
                .any(|&c| c == u16::from(b' ') || c == u16::from(b'\t') || c == quote);
        if plain {
            out.extend(units);
            continue;
        }
        out.push(quote);
        let mut backslashes = 0usize;
        for c in units {
            if c == backslash {
                backslashes += 1;
            } else if c == quote {
                out.extend(std::iter::repeat_n(backslash, backslashes * 2 + 1));
                out.push(quote);
                backslashes = 0;
            } else {
                out.extend(std::iter::repeat_n(backslash, backslashes));
                out.push(c);
                backslashes = 0;
            }
        }
        out.extend(std::iter::repeat_n(backslash, backslashes * 2));
        out.push(quote);
    }
    out.push(0);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A descriptor this process inherited open across exec — an AppImage
    /// runtime's keepalive pipe — is closed at the restart's exec, and standard
    /// input, output and error are left as they are (#538).
    #[cfg(target_os = "linux")]
    #[test]
    fn a_restart_hands_the_new_image_no_inherited_descriptor() {
        let cloexec = |fd: libc::c_int| {
            // SAFETY: reads one descriptor's flags.
            unsafe { libc::fcntl(fd, libc::F_GETFD) & libc::FD_CLOEXEC != 0 }
        };
        let mut pipe = [0 as libc::c_int; 2];
        // SAFETY: `pipe` writes two descriptors into the array; plain `pipe`,
        // as the AppImage runtime calls it — open across exec.
        assert_eq!(unsafe { libc::pipe(pipe.as_mut_ptr()) }, 0);
        assert!(!cloexec(pipe[0]) && !cloexec(pipe[1]));
        let stdio_before: Vec<bool> = (0..3).map(cloexec).collect();

        close_inherited_at_exec();

        assert!(
            cloexec(pipe[0]),
            "the inherited read end must close at exec"
        );
        assert!(cloexec(pipe[1]));
        assert_eq!((0..3).map(cloexec).collect::<Vec<_>>(), stdio_before);
        // SAFETY: closes the two descriptors this test opened.
        unsafe {
            libc::close(pipe[0]);
            libc::close(pipe[1]);
        }
    }

    /// The predecessor going away ends the wait, and the answer says how long
    /// it took rather than merely that it happened.
    #[test]
    fn the_wait_ends_when_the_previous_version_exits() {
        let mut polls = 0;
        let waited = wait_while(
            || {
                polls += 1;
                polls < 3
            },
            Duration::from_secs(30),
            Duration::from_millis(1),
            Instant::now,
        );
        assert!(
            waited.is_some(),
            "a predecessor that exits must end the wait"
        );
        assert_eq!(polls, 3);
    }

    /// A predecessor that never exits must not hold the replacement for ever.
    /// Starting and reporting the port conflict is the better failure: the node
    /// says something, and starting it again by hand then works.
    ///
    /// Driven by a fake clock — a test that waits out a 30-second timeout to
    /// check a 30-second timeout is one nobody runs twice.
    #[test]
    fn a_predecessor_that_never_exits_does_not_block_startup_for_ever() {
        let start = Instant::now();
        let ticks = std::cell::Cell::new(0u32);
        let waited = wait_while(
            || true,
            Duration::from_secs(30),
            Duration::from_millis(1),
            || {
                let t = ticks.get();
                ticks.set(t + 1);
                start + Duration::from_secs(u64::from(t) * 10)
            },
        );
        assert!(
            waited.is_none(),
            "the wait must give up rather than hang a node's startup on a stuck predecessor"
        );
    }

    /// A node asked to stop is not restarted into its update, on either path
    /// that restarts one (#271), and one not asked to stop still is. The binary
    /// does not exist, so a missing check shows as a failed exec — the test
    /// process is never replaced.
    #[tokio::test]
    async fn a_node_asked_to_stop_is_not_restarted_into_its_update() {
        let dir = tempfile::tempdir().unwrap();
        let mut config = crate::config::Config::default();
        config.node.data_dir = dir.path().to_path_buf();
        let db = crate::storage::db::Database::open(dir.path()).unwrap();
        let executor = Arc::new(tokio::sync::Mutex::new(
            crate::inference::executor::ModelExecutor::new(),
        ));
        let (state, _, _) = SharedState::new(
            config,
            crate::identity::Identity::generate(),
            db,
            executor,
            None,
        );
        let missing = dir.path().join("no-such-swarmllm");
        let drained = drain(&state).await;

        assert!(
            matches!(
                restart_into(&state, &missing, &drained).await,
                NotRestarted::Failed(_)
            ),
            "a node not asked to stop must still try to restart into its update"
        );
        state.shutdown();
        let outcome = restart_into(&state, &missing, &drained).await;
        assert!(
            matches!(outcome, NotRestarted::StopAsked),
            "a node asked to stop tried to restart into its update: {outcome:?}"
        );
    }

    /// A restart that failed leaves the run going: how it ends is still to come, and
    /// is not "updated" (#815).
    #[tokio::test]
    async fn a_restart_that_failed_is_not_how_the_run_ended() {
        let (dir, state) = restart_test_state();
        state.begin_run();
        let drained = drain(&state).await;
        let missing = dir.path().join("no-such-swarmllm");
        let outcome = restart_into(&state, &missing, &drained).await;
        assert!(matches!(outcome, NotRestarted::Failed(_)), "{outcome:?}");
        // The next start, after this one was killed.
        state.begin_run();
        let last = state.last_run().expect("it ended unasked");
        assert_eq!(last.ended, "killed");
    }

    fn restart_test_state() -> (tempfile::TempDir, Arc<SharedState>) {
        let dir = tempfile::tempdir().unwrap();
        let mut config = crate::config::Config::default();
        config.node.data_dir = dir.path().to_path_buf();
        let db = crate::storage::db::Database::open(dir.path()).unwrap();
        let executor = Arc::new(tokio::sync::Mutex::new(
            crate::inference::executor::ModelExecutor::new(),
        ));
        let (state, _, _) = SharedState::new(
            config,
            crate::identity::Identity::generate(),
            db,
            executor,
            None,
        );
        (dir, state)
    }

    /// Stands in for the network manager: listens, and when asked runs
    /// `on_ask` and says the connections are closed.
    fn answer_the_close(
        state: &Arc<SharedState>,
        on_ask: impl FnOnce(&SharedState) + Send + 'static,
    ) -> (
        Arc<std::sync::atomic::AtomicBool>,
        tokio::sync::oneshot::Receiver<()>,
    ) {
        let asked = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (listening_tx, listening_rx) = tokio::sync::oneshot::channel();
        let (state, flag) = (state.clone(), asked.clone());
        tokio::spawn(async move {
            let close = &state.events.close_before_restart;
            let _listening = close.listen();
            let _ = listening_tx.send(());
            close.asked().await;
            flag.store(true, std::sync::atomic::Ordering::SeqCst);
            on_ask(&state);
            close.closed();
        });
        (asked, listening_rx)
    }

    /// A restart asks the network manager to close every connection BEFORE it
    /// execs, and waits for it (2026-11-05): without it a QUIC peer held the
    /// dead connection until its idle timeout and the restarted node's gossip
    /// reached nobody holding one.
    #[tokio::test]
    async fn a_restart_closes_every_connection_before_it_execs() {
        let (dir, state) = restart_test_state();
        let (asked, listening) = answer_the_close(&state, |_| {});
        listening.await.unwrap();

        let drained = drain(&state).await;
        let outcome = restart_into(&state, &dir.path().join("no-such-swarmllm"), &drained).await;
        assert!(matches!(outcome, NotRestarted::Failed(_)), "{outcome:?}");
        assert!(
            asked.load(std::sync::atomic::Ordering::SeqCst),
            "the restart went ahead without asking for the connections to close"
        );
    }

    /// A stop that lands while the connections close is still a stop (#271).
    #[tokio::test]
    async fn a_stop_asked_while_connections_close_is_not_a_restart() {
        let (dir, state) = restart_test_state();
        let (_, listening) = answer_the_close(&state, |state| state.shutdown());
        listening.await.unwrap();

        let drained = drain(&state).await;
        let outcome = restart_into(&state, &dir.path().join("no-such-swarmllm"), &drained).await;
        assert!(
            matches!(outcome, NotRestarted::StopAsked),
            "a stop asked while the connections closed became a restart: {outcome:?}"
        );
    }

    /// Nothing listening: nothing is asked and nothing waits. A listener that
    /// never answers holds the restart only for the wait it was given.
    #[tokio::test]
    async fn a_close_nobody_answers_never_holds_a_restart_past_its_wait() {
        let close = CloseBeforeRestart::default();
        let started = Instant::now();
        assert!(!close.close_and_wait(Duration::from_secs(60)).await);
        assert!(
            started.elapsed() < Duration::from_secs(1),
            "waited with nobody listening"
        );

        let _listening = close.listen();
        let started = Instant::now();
        assert!(!close.close_and_wait(Duration::from_millis(50)).await);
        assert!(started.elapsed() < Duration::from_secs(5));
    }

    /// The process an update execs into is told an update started it, so it
    /// does not open a dashboard tab beside the one already reconnecting (#267).
    /// An ordinary start carries no marker, or no launch would ever open one.
    #[cfg(unix)]
    #[test]
    fn the_process_an_update_starts_knows_an_update_started_it() {
        let args = [std::ffi::OsString::from("run"), "-p".into(), "8800".into()];
        let command = replacement_command(std::path::Path::new("/opt/swarmllm"), &args);
        let marker = command
            .get_envs()
            .find(|(name, _)| *name == std::ffi::OsStr::new(RESTARTED_BY_UPDATE_VAR))
            .and_then(|(_, value)| value);
        assert_eq!(marker, Some(std::ffi::OsStr::new("1")));
        assert_eq!(
            command.get_args().collect::<Vec<_>>(),
            args.iter().map(|a| a.as_os_str()).collect::<Vec<_>>()
        );
        assert!(
            !restarted_by_update(),
            "the test process was not started by an update, and must not read as one"
        );
    }

    /// A restart that fails leaves the node running, so it must leave it whole (#807):
    /// std's exec left the next write to a closed pipe fatal, and the variables pointing
    /// at a list it had freed.
    #[cfg(unix)]
    #[test]
    fn a_restart_that_fails_leaves_this_process_as_it_was() {
        extern "C" {
            static environ: *const *const libc::c_char;
        }
        let a_closed_pipe_is = || unsafe {
            let mut now: libc::sigaction = std::mem::zeroed();
            assert_eq!(
                libc::sigaction(libc::SIGPIPE, std::ptr::null(), &mut now),
                0
            );
            now.sa_sigaction
        };
        assert_eq!(
            a_closed_pipe_is(),
            libc::SIG_IGN,
            "as Rust starts a program"
        );
        let before = unsafe { environ };
        let missing = std::path::Path::new("/no/such/swarmllm");
        let error = become_the(&replacement_command(missing, &["run".into()]));
        assert_eq!(error.kind(), std::io::ErrorKind::NotFound);
        assert_eq!(a_closed_pipe_is(), libc::SIG_IGN);
        assert_eq!(unsafe { environ }, before);
    }

    /// And one that works starts the program it names, with its arguments, this
    /// process's variables and the marker — under the same process id. Run in a child:
    /// it is this test again, told to do it.
    #[cfg(unix)]
    #[test]
    fn a_restart_becomes_the_program_with_its_arguments_and_variables() {
        const TOLD: &str = "SWARMLLM_TEST_BECOMES_ANOTHER_PROGRAM";
        if std::env::var_os(TOLD).is_some() {
            let script = format!(r#"echo "became $$ $0 $1 ${RESTARTED_BY_UPDATE_VAR} ${TOLD}""#);
            let args = ["-c".into(), script.into(), "run".into(), "a b".into()];
            let error = become_the(&replacement_command(std::path::Path::new("/bin/sh"), &args));
            panic!("still this program: {error}");
        }
        let child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "--nocapture"])
            .arg("update_restart::tests::a_restart_becomes_the_program_with_its_arguments_and_variables")
            .env(TOLD, "kept")
            .stdout(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let expected = format!("became {} run a b 1 kept", child.id());
        let out = child.wait_with_output().unwrap();
        let out = String::from_utf8_lossy(&out.stdout);
        assert!(out.contains(&expected), "{expected:?} not in {out}");
    }

    /// An ordinary start — no update, no variable — must not wait at all, or
    /// every node start pays for a case that only arises on Windows after an
    /// update.
    #[test]
    fn an_ordinary_start_does_not_wait() {
        assert!(
            std::env::var(HANDOFF_PID_VAR).is_err(),
            "test environment must not carry a handoff id"
        );
        let before = Instant::now();
        await_predecessor_exit();
        // Nor for the ports, even when one of them is genuinely taken: outside a
        // handoff a taken port is reported by the bind, as it always was.
        let taken = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
        await_ports_released(&[PortClaim::Udp(taken.local_addr().unwrap())]);
        assert!(before.elapsed() < Duration::from_secs(1));
    }

    /// #769's shape on real sockets: the previous version still holds the port
    /// when the replacement starts, and lets go a moment later. The wait must
    /// last until then — and a claim it can bind must cost nothing.
    #[test]
    fn the_replacement_waits_until_the_previous_versions_ports_are_free() {
        let udp = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
        let tcp = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let claims = [
            PortClaim::Udp(udp.local_addr().unwrap()),
            PortClaim::Tcp(tcp.local_addr().unwrap()),
        ];
        // Held: the probe must see it — the null control for everything below.
        assert!(claims.iter().all(|c| !c.is_free()));

        let release_after = Duration::from_millis(300);
        let holder = std::thread::spawn(move || {
            std::thread::sleep(release_after);
            drop((udp, tcp));
        });
        let waited = wait_for_ports(&claims, Duration::from_secs(10), Duration::from_millis(10))
            .expect("the ports were released, so the wait must end");
        holder.join().unwrap();
        assert!(
            waited >= release_after.saturating_sub(Duration::from_millis(50)),
            "returned after {waited:?}, before the previous version let go"
        );

        // Free from the start: no wait at all.
        let free = wait_for_ports(&claims, Duration::from_secs(10), Duration::from_millis(10))
            .expect("free ports");
        assert!(free < Duration::from_millis(100));
    }

    /// The replacement's command line must parse back into the same arguments —
    /// a data directory with spaces, a trailing backslash before the closing
    /// quote, an embedded quote, an empty argument. These are the
    /// `CommandLineToArgvW` / MSVC rules std's `Command` quotes by.
    #[test]
    fn a_relaunch_command_line_quotes_like_windows_parses() {
        let line = |exe: &str, args: &[&str]| {
            let args: Vec<std::ffi::OsString> = args.iter().map(|a| a.into()).collect();
            let mut v = windows_command_line(std::ffi::OsStr::new(exe), &args);
            assert_eq!(v.pop(), Some(0), "NUL-terminated");
            String::from_utf16(&v).unwrap()
        };
        assert_eq!(
            line(r"C:\SwarmLLM\swarmllm.exe", &["-p", "8800", "run"]),
            r#""C:\SwarmLLM\swarmllm.exe" -p 8800 run"#
        );
        assert_eq!(
            line(r"C:\x.exe", &["-d", r"C:\Users\A B\data\", "run"]),
            r#""C:\x.exe" -d "C:\Users\A B\data\\" run"#
        );
        assert_eq!(
            line(r"C:\x.exe", &[r#"say "hi""#]),
            r#""C:\x.exe" "say \"hi\"""#
        );
        assert_eq!(line(r"C:\x.exe", &[""]), r#""C:\x.exe" """#);
        assert_eq!(line(r"C:\x.exe", &[r"a\b"]), r#""C:\x.exe" a\b"#);
    }

    /// A model this node served a peer earlier is history, not work: its
    /// entry stays for prune's `last_served_at`, and read by its presence it
    /// held every update for the whole drain window (field report 2026-11-08).
    /// Work under way still holds it.
    #[tokio::test(start_paused = true)]
    async fn a_model_served_earlier_does_not_hold_an_update() {
        let dir = tempfile::tempdir().unwrap();
        let mut config = crate::config::Config::default();
        config.node.data_dir = dir.path().to_path_buf();
        let db = crate::storage::db::Database::open(dir.path()).unwrap();
        let executor = Arc::new(tokio::sync::Mutex::new(
            crate::inference::executor::ModelExecutor::new(),
        ));
        let (state, _, _) = SharedState::new(
            config,
            crate::identity::Identity::generate(),
            db,
            executor,
            None,
        );
        let model = crate::types::ModelId("served-earlier".into());
        drop(crate::daemon::state::ServingGuard::new(
            &state,
            model.clone(),
        ));
        assert!(state.serving_models.contains_key(&model));
        assert!(
            drain(&state).await.went_idle(),
            "nothing is running: the drain is over"
        );

        let _serving = crate::daemon::state::ServingGuard::new(&state, model);
        assert!(
            !drain(&state).await.went_idle(),
            "a peer's request under way holds the update to the window"
        );
    }

    /// A peer's split reply passes through here once a word: between two of
    /// its forwards nothing is in flight, yet its conversation is held here.
    /// Read by the in-flight count alone, the drain returned in that gap and
    /// the update cut the reply (pre-release review, 2026-11-09).
    #[tokio::test(start_paused = true)]
    async fn a_peers_reply_between_two_forwards_holds_an_update() {
        let dir = tempfile::tempdir().unwrap();
        let mut config = crate::config::Config::default();
        config.node.data_dir = dir.path().to_path_buf();
        let db = crate::storage::db::Database::open(dir.path()).unwrap();
        let executor = Arc::new(tokio::sync::Mutex::new(
            crate::inference::executor::ModelExecutor::new(),
        ));
        let (state, _, _) = SharedState::new(
            config,
            crate::identity::Identity::generate(),
            db,
            executor,
            None,
        );
        let reply = uuid::Uuid::new_v4();
        state
            .model_process_pool
            .hold_a_conversation_for_test(crate::types::ModelId("a-split".into()), reply)
            .await;
        assert_eq!(
            state.active_inference_load(),
            0,
            "between two forwards nothing is in flight"
        );
        assert!(
            !drain(&state).await.went_idle(),
            "the reply's conversation holds the update to the window"
        );
        state.model_process_pool.release_request_kv(reply).await;
        assert!(
            drain(&state).await.went_idle(),
            "the reply is over: the drain is too"
        );
    }

    /// #444: from the moment an update starts draining, this node takes no new
    /// work for other computers — the one hold every admission asks names it,
    /// and the health monitor is woken to say so at once — while the work
    /// already running here goes on to the end of the drain. The hold lasts
    /// until the drain's result is dropped (a restart that never came), and
    /// two drains at once hold it until both end.
    #[tokio::test(start_paused = true)]
    async fn an_update_takes_no_new_work_from_other_computers_while_it_drains() {
        use crate::daemon::host_heat::PeerWorkHold;
        let (_dir, state) = restart_test_state();
        assert_eq!(state.peer_work_hold_now(), None);
        let serving = crate::daemon::state::ServingGuard::new(
            &state,
            crate::types::ModelId("running-for-a-peer".into()),
        );
        let draining = tokio::spawn({
            let state = state.clone();
            async move { drain(&state).await }
        });
        tokio::time::timeout(Duration::from_secs(1), state.events.update_drain.started())
            .await
            .expect("the health monitor is woken when a drain starts");
        assert_eq!(
            state.peer_work_hold_now(),
            Some(PeerWorkHold::Updating),
            "new work from other computers stops at the drain's start"
        );
        assert!(
            !PeerWorkHold::Updating.stops_running_work(),
            "the work already running here goes on"
        );

        drop(serving);
        let drained = draining.await.unwrap();
        assert!(drained.went_idle());
        assert_eq!(
            state.peer_work_hold_now(),
            Some(PeerWorkHold::Updating),
            "held from the drain's end up to the restart"
        );
        let second = drain(&state).await;
        drop(drained);
        assert_eq!(
            state.peer_work_hold_now(),
            Some(PeerWorkHold::Updating),
            "another drain still under way keeps it"
        );
        drop(second);
        assert_eq!(
            state.peer_work_hold_now(),
            None,
            "no restart came: the node takes work again"
        );
    }

    #[test]
    fn drain_timeout_is_long_enough_for_a_real_request() {
        // Prefill on a modest CPU node has been measured at 285-320s for a
        // ~600-1300 token prompt (gotcha #181). A drain window shorter than
        // that would routinely cut off a healthy request to install an update.
        assert!(
            DRAIN_TIMEOUT >= Duration::from_secs(320),
            "drain window must outlast a legitimate long prefill"
        );
    }
}
