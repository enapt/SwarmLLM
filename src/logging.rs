//! The node's log in a file as well as its window: on by default, in
//! `<data dir>/logs/swarmllm.log`, rotated by size so it can never fill a disk.
//!
//! **Why.** The log went only to the window the node ran in, and the advice was
//! `swarmllm run -vv 2>&1 | tee file.log` — easy to forget, and a problem that
//! shows up now and then (a memory refusal at 3 a.m.) was gone with the window.
//! A tester asked for a `logging.file` setting (2026-10-08); the key had been
//! accepted and documented as "not applied yet" since July. Ollama keeps
//! `server.log` in its data directory by default for the same reason, and
//! llama.cpp's server takes `--log-file`.
//!
//! **One writer.** The model processes (`swarmllm model-worker`) wrote to the
//! window they inherited. With a file, their output is piped to the daemon
//! ([`forward_worker_output`]), which writes each line to its own window and
//! the file — so their logs and their panics land in the same file, and only
//! one process ever writes it: rotating a file another process holds open is
//! refused on Windows and silently splits the log on Linux.
//!
//! **Bounded.** [`MAX_FILE_BYTES`] per file, [`OLDER_FILES_KEPT`] older ones
//! (`swarmllm.log.1` … `.3`): 200 MB at most. A rotation the filesystem refuses
//! (a viewer holding `.1` open on Windows) starts the current file over rather
//! than letting it grow.
//!
//! **Written by threads of their own** (#619). In the daemon every line — a
//! `tracing` event or a model process's — is handed to a writer thread
//! ([`start_writer_thread`]): one for the window (`log-to-window`), one for the
//! file (`log-to-file`), so a window that cannot keep up never holds back the
//! file a tester sends. The thread that logged it carries on. A line was written
//! where it was logged, so a runtime thread that logs (the network loop above
//! all) waited whenever stdout's reader fell behind (journald under the packaged
//! unit, a container's log pipe, a slow console) or the kernel held writers
//! back behind dirty pages. Each queue is bounded in bytes: past
//! [`ROUTINE_QUEUE_BYTES`] information and debug lines are left out, warnings
//! and errors are kept up to [`KEPT_QUEUE_BYTES`], and the count left out is
//! written once the queue is back under half the first bound. A process about
//! to end or exec writes what is queued first ([`flush_before_exit`]). A/B:
//! `SWARMLLM_LOG_WRITE=inline` writes each line where it is logged, as before.
//!
//! Prior art: `tracing-appender`'s `non_blocking` writer (a worker thread fed
//! by a bounded channel, lossy by default, flushed by a guard on drop); Logback's
//! `AsyncAppender`, which once its queue is 80% full drops TRACE/DEBUG/INFO and
//! never WARN/ERROR — the detail kept here, as the loop's own stall report is a
//! warning; slog-async's `DropAndReport`, which says how many it dropped.

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// The file is rotated once a write would take it past this.
pub const MAX_FILE_BYTES: u64 = 50 * 1024 * 1024;

/// Rotated files kept beside the current one: `<name>.1` (newest) … `<name>.3`.
pub const OLDER_FILES_KEPT: usize = 3;

/// Where the log goes when nothing says otherwise: this file in this folder of
/// the data directory, joined as two parts so the path a Windows user is shown
/// has one kind of separator.
pub const DEFAULT_DIR: &str = "logs";
pub const DEFAULT_FILE: &str = "swarmllm.log";

/// The log file `setting` names — the `--log-file` flag, else `logging.file`.
/// Unset or empty: the default under `data_dir`. `off` / `false` / `none`: no
/// file. A relative path is under `data_dir`; an absolute one is taken as is.
pub fn log_file_path(setting: Option<&str>, data_dir: &Path) -> Option<PathBuf> {
    match setting.map(str::trim) {
        None | Some("") => Some(data_dir.join(DEFAULT_DIR).join(DEFAULT_FILE)),
        Some(s) if matches!(s.to_ascii_lowercase().as_str(), "off" | "false" | "none") => None,
        Some(s) => {
            let p = PathBuf::from(s);
            Some(if p.is_absolute() { p } else { data_dir.join(p) })
        }
    }
}

/// A log file that starts over in a new file at [`MAX_FILE_BYTES`], keeping
/// [`OLDER_FILES_KEPT`] older ones.
pub struct RotatingFile {
    path: PathBuf,
    file: Option<File>,
    written: u64,
    max_bytes: u64,
    keep: usize,
    /// Set when a rotation could not start the file over: try again only once
    /// it has grown past this, not on every line.
    retry_at: Option<u64>,
}

impl RotatingFile {
    /// Open `path` for appending — a restarted node continues its file —
    /// creating its directory.
    pub fn open(path: &Path, max_bytes: u64, keep: usize) -> std::io::Result<Self> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let file = OpenOptions::new().create(true).append(true).open(path)?;
        let written = file.metadata().map(|m| m.len()).unwrap_or(0);
        Ok(Self {
            path: path.to_path_buf(),
            file: Some(file),
            written,
            max_bytes,
            keep,
            retry_at: None,
        })
    }

    /// Write one whole line (or event), rotating first if it would not fit.
    /// Errors are swallowed: a log that cannot be written must not take the
    /// node down with it.
    pub fn write_line(&mut self, bytes: &[u8]) {
        let limit = self.retry_at.unwrap_or(self.max_bytes);
        if self.written > 0 && self.written + bytes.len() as u64 > limit {
            self.rotate();
        }
        if let Some(file) = self.file.as_mut() {
            if file.write_all(bytes).is_ok() {
                self.written += bytes.len() as u64;
            }
        }
    }

    fn rotated(&self, n: usize) -> PathBuf {
        let mut name = self.path.as_os_str().to_owned();
        name.push(format!(".{n}"));
        PathBuf::from(name)
    }

    fn rotate(&mut self) {
        // Closed first: Windows refuses to rename a file this process holds.
        self.file = None;
        let _ = std::fs::remove_file(self.rotated(self.keep));
        for n in (1..self.keep).rev() {
            let _ = std::fs::rename(self.rotated(n), self.rotated(n + 1));
        }
        let renamed = self.keep > 0 && std::fs::rename(&self.path, self.rotated(1)).is_ok();
        let mut options = OpenOptions::new();
        options.create(true);
        if renamed {
            options.append(true);
        } else {
            // Kept within bounds when the rename is refused — a viewer holding
            // the file without sharing deletion (PowerShell's `Get-Content
            // -Wait` on Windows): start the file over instead.
            options.write(true).truncate(true);
        }
        // A viewer refusing even that must not stop the log: keep appending,
        // and try again once it has grown by a quarter of the bound.
        self.file = options
            .open(&self.path)
            .or_else(|_| {
                OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&self.path)
            })
            .ok();
        self.written = self
            .file
            .as_ref()
            .and_then(|f| f.metadata().ok())
            .map_or(0, |m| m.len());
        self.retry_at = (self.written >= self.max_bytes).then(|| self.written + self.max_bytes / 4);
    }
}

static SINK: OnceLock<(PathBuf, Mutex<RotatingFile>)> = OnceLock::new();

/// Start writing the log to `path` as well, once per process. Only the daemon
/// does: a model process's output reaches the file through the daemon.
pub fn install(path: &Path) -> std::io::Result<()> {
    let file = RotatingFile::open(path, MAX_FILE_BYTES, OLDER_FILES_KEPT)?;
    let _ = SINK.set((path.to_path_buf(), Mutex::new(file)));
    Ok(())
}

/// The file the log is being written to, if any.
pub fn file_path() -> Option<&'static Path> {
    SINK.get().map(|(p, _)| p.as_path())
}

fn write_to_file(bytes: &[u8]) {
    if let Some((_, file)) = SINK.get() {
        if let Ok(mut f) = file.lock() {
            f.write_line(bytes);
        }
    }
}

/// Where a log line goes: the window the node runs in (stdout), the file, or
/// both (a model process's line, the same bytes for each).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Dest {
    Window,
    File,
    Both,
}

/// Whether a line may be left out when the disk holds the log back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Weight {
    /// Information, debug and trace: left out past [`ROUTINE_QUEUE_BYTES`].
    Routine,
    /// Warnings and errors: kept up to [`KEPT_QUEUE_BYTES`].
    Kept,
}

impl Weight {
    fn of(level: &tracing::Level) -> Self {
        // `tracing` orders by verbosity: ERROR < WARN < INFO < DEBUG < TRACE.
        if *level <= tracing::Level::WARN {
            Weight::Kept
        } else {
            Weight::Routine
        }
    }

    /// A model process's line, read as text: its own level is in it.
    fn of_forwarded(line: &[u8]) -> Self {
        let has = |word: &[u8]| line.windows(word.len()).any(|w| w == word);
        if has(b" WARN ") || has(b" ERROR ") || has(b"panicked") {
            Weight::Kept
        } else {
            Weight::Routine
        }
    }
}

/// Bytes queued past which information and debug lines are left out: at a
/// busy `-v` node's few hundred KB a second, tens of seconds of a disk that
/// takes nothing — the stalls seen were 0.1-1.6 s.
pub const ROUTINE_QUEUE_BYTES: usize = 8 * 1024 * 1024;

/// Bytes queued past which even warnings are left out, so a disk that never
/// comes back cannot take the node's memory with it.
pub const KEPT_QUEUE_BYTES: usize = 32 * 1024 * 1024;

/// A single write that waited this long is reported — the wait a thread that
/// logged would have had before the queue (the network loop's stall report
/// starts at 100 ms).
const SLOW_WRITE: Duration = Duration::from_millis(100);

/// At most one slow-write report a queue in this long.
const SLOW_WRITE_REPORT_EVERY: Duration = Duration::from_secs(600);

enum Queued {
    Line(Vec<u8>),
    Flush(mpsc::SyncSender<()>),
}

/// Where a writer thread's own reports go besides its sink: the other writer.
pub(crate) type HandOver = Box<dyn Fn(Vec<u8>) + Send>;

/// What a writer thread is called and what it waits on, as its reports say.
pub(crate) struct QueueSpec {
    /// The thread's name, as a thread list shows it (Linux keeps 15 bytes).
    pub thread: &'static str,
    /// What a slow write waited for: "the disk", "the window".
    pub waits_for: &'static str,
    pub routine_cap: usize,
    pub kept_cap: usize,
}

/// The queue in front of one writer thread: a line is handed over and the
/// thread that logged it carries on.
pub(crate) struct LogQueue {
    tx: mpsc::Sender<Queued>,
    queued_bytes: Arc<AtomicUsize>,
    left_out: Arc<AtomicU64>,
    routine_cap: usize,
    kept_cap: usize,
}

impl LogQueue {
    /// Start the writer thread, which hands each line to `sink` in order. Its
    /// own reports go to `sink` and to `also` (the other writer's queue, so a
    /// slow window is on record in the file).
    pub(crate) fn start<S>(spec: QueueSpec, mut sink: S, also: HandOver) -> std::io::Result<Self>
    where
        S: FnMut(&[u8]) + Send + 'static,
    {
        let (tx, rx) = mpsc::channel::<Queued>();
        let queued_bytes = Arc::new(AtomicUsize::new(0));
        let left_out = Arc::new(AtomicU64::new(0));
        let (queued, dropped) = (queued_bytes.clone(), left_out.clone());
        let QueueSpec {
            thread,
            waits_for,
            routine_cap,
            kept_cap,
        } = spec;
        std::thread::Builder::new()
            .name(thread.into())
            .spawn(move || {
                // Its own sink AND the other writer (a slow window is on record in the file).
                let report = |sink: &mut S, message: String| {
                    let line = report_line(&message);
                    sink(&line);
                    also(line);
                };
                let mut longest_wait = Duration::ZERO;
                let mut reported_slow_at: Option<Instant> = None;
                for item in rx {
                    let bytes = match item {
                        Queued::Line(bytes) => bytes,
                        Queued::Flush(done) => {
                            let _ = done.send(());
                            continue;
                        }
                    };
                    let started = Instant::now();
                    sink(&bytes);
                    let took = started.elapsed();
                    longest_wait = longest_wait.max(took);
                    let left = queued
                        .fetch_sub(bytes.len(), Ordering::Relaxed)
                        .saturating_sub(bytes.len());
                    // Said once lines are kept again, not at every one left out.
                    if left < routine_cap / 2 {
                        let n = dropped.swap(0, Ordering::Relaxed);
                        if n > 0 {
                            report(
                                &mut sink,
                                format!(
                                    "DIAG: {n} log lines were left out while {waits_for} held the \
                                 log back — warnings and errors were kept; the longest single \
                                 write waited {} ms (#619)",
                                    longest_wait.as_millis()
                                ),
                            );
                            longest_wait = Duration::ZERO;
                        }
                    }
                    if took >= SLOW_WRITE
                        && reported_slow_at.is_none_or(|at| at.elapsed() >= SLOW_WRITE_REPORT_EVERY)
                    {
                        reported_slow_at = Some(Instant::now());
                        report(
                            &mut sink,
                            format!(
                                "DIAG: a log line waited {} ms for {waits_for} — on the log's own \
                             thread ({thread}), so no other thread waited (#619; said at most \
                             once in 10 min)",
                                took.as_millis()
                            ),
                        );
                    }
                }
            })?;
        Ok(Self {
            tx,
            queued_bytes,
            left_out,
            routine_cap,
            kept_cap,
        })
    }

    /// Hand a line to the writer thread; never waits for it to be written. A
    /// line past its weight's bound is left out and counted. `Err` gives the
    /// line back when the thread is gone, to be written where it was logged.
    pub(crate) fn push(&self, weight: Weight, bytes: Vec<u8>) -> Result<(), Vec<u8>> {
        let len = bytes.len();
        let cap = match weight {
            Weight::Routine => self.routine_cap,
            Weight::Kept => self.kept_cap,
        };
        let before = self.queued_bytes.fetch_add(len, Ordering::Relaxed);
        // A line longer than the bound still goes into an empty queue.
        if before > 0 && before + len > cap {
            self.queued_bytes.fetch_sub(len, Ordering::Relaxed);
            self.left_out.fetch_add(1, Ordering::Relaxed);
            return Ok(());
        }
        self.tx.send(Queued::Line(bytes)).map_err(|e| {
            self.queued_bytes.fetch_sub(len, Ordering::Relaxed);
            match e.0 {
                Queued::Line(bytes) => bytes,
                Queued::Flush(_) => Vec::new(),
            }
        })
    }

    /// Wait, up to `within`, until every line queued before this call is
    /// written. False when the time ran out first.
    pub(crate) fn flush(&self, within: Duration) -> bool {
        let (done_tx, done_rx) = mpsc::sync_channel(1);
        if self.tx.send(Queued::Flush(done_tx)).is_err() {
            return true;
        }
        done_rx.recv_timeout(within).is_ok()
    }
}

/// One line in the format the node's other lines have.
fn report_line(message: &str) -> Vec<u8> {
    format!(
        "{}  WARN swarmllm::logging: {message}\n",
        chrono::Utc::now().format("%Y-%m-%dT%H:%M:%S%.6fZ")
    )
    .into_bytes()
}

/// The window's writer and the file's: one thread each, so a window that
/// cannot keep up (a slow console, journald, a container's log pipe) never
/// holds back the file a tester sends, and the reverse.
static WINDOW: OnceLock<LogQueue> = OnceLock::new();
static FILE: OnceLock<LogQueue> = OnceLock::new();

fn write_window(bytes: &[u8]) {
    let _ = std::io::stdout().lock().write_all(bytes);
}

/// Hand a line to `queue`'s thread where there is one, else write it here.
fn hand_to(queue: &OnceLock<LogQueue>, write: fn(&[u8]), weight: Weight, bytes: Vec<u8>) {
    match queue.get() {
        Some(q) => {
            if let Err(bytes) = q.push(weight, bytes) {
                write(&bytes);
            }
        }
        None => write(&bytes),
    }
}

fn emit(dest: Dest, weight: Weight, bytes: Vec<u8>) {
    match dest {
        Dest::Window => hand_to(&WINDOW, write_window, weight, bytes),
        Dest::File => hand_to(&FILE, write_to_file, weight, bytes),
        Dest::Both => {
            hand_to(&WINDOW, write_window, weight, bytes.clone());
            hand_to(&FILE, write_to_file, weight, bytes);
        }
    }
}

/// Write the daemon's log from threads of its own from now on, unless
/// `SWARMLLM_LOG_WRITE=inline`. Once per process; only the daemon calls it — a
/// client command ends with `exit` in places and writes where it logs. False
/// when the lines stay where they are logged.
pub fn start_writer_thread() -> bool {
    if std::env::var("SWARMLLM_LOG_WRITE").is_ok_and(|v| v.trim() == "inline") {
        return false;
    }
    if WINDOW.get().is_some() {
        return true;
    }
    let spec = |thread, waits_for| QueueSpec {
        thread,
        waits_for,
        routine_cap: ROUTINE_QUEUE_BYTES,
        kept_cap: KEPT_QUEUE_BYTES,
    };
    let window = LogQueue::start(
        spec("log-to-window", "the window"),
        write_window,
        Box::new(|line| hand_to(&FILE, write_to_file, Weight::Kept, line)),
    );
    let file = LogQueue::start(
        spec("log-to-file", "the disk"),
        write_to_file,
        Box::new(|line| hand_to(&WINDOW, write_window, Weight::Kept, line)),
    );
    let (Ok(window), Ok(file)) = (window, file) else {
        return false;
    };
    if WINDOW.set(window).is_err() || FILE.set(file).is_err() {
        return true;
    }
    // A panic on the main thread ends the process: write what is queued first
    // (a runtime thread's panic does not end it, and the queues drain).
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        if std::thread::current().name() == Some("main") {
            flush_before_exit();
        }
        previous(info);
    }));
    true
}

/// Write every queued line before this process ends or execs into another
/// binary, waiting at most 3 s in all for a disk or window that holds them
/// back — the file first, it is the record. Every `exit` and `exec` the daemon
/// makes calls it first.
pub fn flush_before_exit() {
    let deadline = Instant::now() + Duration::from_secs(3);
    for queue in [FILE.get(), WINDOW.get()].into_iter().flatten() {
        queue.flush(deadline.saturating_duration_since(Instant::now()));
    }
}

/// The `tracing` writer for the file: each event is formatted into a buffer and
/// handed over in ONE piece when the event ends, so a rotation never cuts one.
#[derive(Clone, Copy, Default)]
pub struct FileWriter;

/// The `tracing` writer for the window (stdout), handed over like the file's.
#[derive(Clone, Copy, Default)]
pub struct WindowWriter;

/// One event's text on its way to the window or the file.
pub struct EventBuffer {
    bytes: Vec<u8>,
    dest: Dest,
    weight: Weight,
}

impl EventBuffer {
    fn new(dest: Dest, weight: Weight) -> Self {
        Self {
            bytes: Vec::with_capacity(256),
            dest,
            weight,
        }
    }
}

impl Write for EventBuffer {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.bytes.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Drop for EventBuffer {
    fn drop(&mut self) {
        if !self.bytes.is_empty() {
            emit(self.dest, self.weight, std::mem::take(&mut self.bytes));
        }
    }
}

impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for FileWriter {
    type Writer = EventBuffer;

    fn make_writer(&'a self) -> Self::Writer {
        EventBuffer::new(Dest::File, Weight::Routine)
    }

    fn make_writer_for(&'a self, meta: &tracing::Metadata<'_>) -> Self::Writer {
        EventBuffer::new(Dest::File, Weight::of(meta.level()))
    }
}

impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for WindowWriter {
    type Writer = EventBuffer;

    fn make_writer(&'a self) -> Self::Writer {
        EventBuffer::new(Dest::Window, Weight::Routine)
    }

    fn make_writer_for(&'a self, meta: &tracing::Metadata<'_>) -> Self::Writer {
        EventBuffer::new(Dest::Window, Weight::of(meta.level()))
    }
}

/// Whether a spawned model process's output should be piped through this
/// process ([`forward_worker_output`]) — only while the log has a file.
pub fn pipes_worker_output() -> bool {
    SINK.get().is_some()
}

/// Copy a model process's piped output, line by line, to this process's window
/// and the log file. Ends when the process closes the pipe.
pub fn forward_worker_output<R>(reader: R)
where
    R: tokio::io::AsyncRead + Unpin + Send + 'static,
{
    use tokio::io::AsyncBufReadExt;
    tokio::spawn(async move {
        let mut reader = tokio::io::BufReader::new(reader);
        let mut line = Vec::with_capacity(256);
        loop {
            line.clear();
            match reader.read_until(b'\n', &mut line).await {
                Ok(0) | Err(_) => break,
                Ok(_) => forward_line(&line),
            }
        }
    });
}

fn forward_line(line: &[u8]) {
    let mut whole = line.to_vec();
    if !whole.ends_with(b"\n") {
        whole.push(b'\n');
    }
    emit(Dest::Both, Weight::of_forwarded(line), whole);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_setting_names_the_file_or_turns_it_off() {
        let data = Path::new("/data");
        assert_eq!(
            log_file_path(None, data),
            Some(PathBuf::from("/data/logs/swarmllm.log")),
            "on by default, under the data directory"
        );
        assert_eq!(log_file_path(Some(" "), data), log_file_path(None, data));
        for off in ["off", "OFF", "false", "none"] {
            assert_eq!(log_file_path(Some(off), data), None, "{off}");
        }
        assert_eq!(
            log_file_path(Some("node.log"), data),
            Some(PathBuf::from("/data/node.log")),
            "a relative path is under the data directory"
        );
        let absolute = std::env::temp_dir().join("x.log");
        assert_eq!(
            log_file_path(absolute.to_str(), data),
            Some(absolute.clone())
        );
    }

    /// The file never grows past its bound: a write that would cross it moves
    /// the file to `.1` (and `.1` to `.2` …) and starts a new one, keeping
    /// `keep` older files; no line is split, and a restart continues the file.
    #[test]
    fn the_log_file_rotates_at_its_size_and_keeps_a_few_older_ones() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("logs").join("swarmllm.log");
        let line = |n: usize| format!("line {n:04} {}\n", "x".repeat(40));
        let mut log = RotatingFile::open(&path, 200, 2).unwrap();
        for n in 0..20 {
            log.write_line(line(n).as_bytes());
        }
        drop(log);

        let read = |p: &Path| std::fs::read_to_string(p).unwrap_or_default();
        let current = read(&path);
        let one = read(&path.with_extension("log.1"));
        let two = read(&path.with_extension("log.2"));
        assert!(current.len() as u64 <= 200, "{}", current.len());
        assert!(!one.is_empty() && !two.is_empty());
        assert!(
            !path.with_extension("log.3").exists(),
            "only `keep` older files are kept"
        );
        assert!(
            current.contains("line 0019"),
            "the newest line is in the current file"
        );
        for text in [&current, &one, &two] {
            assert!(text
                .lines()
                .all(|l| l.starts_with("line ") && l.len() == 50));
        }
        let newest_in_one: usize = one.lines().last().unwrap()[5..9].parse().unwrap();
        let oldest_in_current: usize = current.lines().next().unwrap()[5..9].parse().unwrap();
        assert_eq!(
            newest_in_one + 1,
            oldest_in_current,
            "nothing lost between files"
        );

        // A restart appends to what is there.
        let before = current.len();
        let mut log = RotatingFile::open(&path, 200, 2).unwrap();
        log.write_line(b"after restart\n");
        drop(log);
        let after = read(&path);
        assert!(
            after.len() > before && after.ends_with("after restart\n")
                || after == "after restart\n"
        );
    }

    type Written = Arc<Mutex<Vec<Vec<u8>>>>;
    type Gate = Arc<Mutex<()>>;
    type Sink = Box<dyn FnMut(&[u8]) + Send>;

    /// A sink the test can hold shut, as a disk that takes no write.
    fn held_sink() -> (Gate, Written, Sink) {
        let gate = Arc::new(Mutex::new(()));
        let written: Written = Arc::new(Mutex::new(Vec::new()));
        let (g, w) = (gate.clone(), written.clone());
        let sink = move |bytes: &[u8]| {
            let _open = g.lock().unwrap();
            w.lock().unwrap().push(bytes.to_vec());
        };
        (gate, written, Box::new(sink))
    }

    /// What a queue hands the other writer: its reports.
    fn handed_over() -> (Written, HandOver) {
        let other: Written = Arc::new(Mutex::new(Vec::new()));
        let o = other.clone();
        (other, Box::new(move |line| o.lock().unwrap().push(line)))
    }

    fn spec(routine_cap: usize, kept_cap: usize) -> QueueSpec {
        QueueSpec {
            thread: "log-test",
            waits_for: "the disk",
            routine_cap,
            kept_cap,
        }
    }

    fn is_report(bytes: &[u8]) -> bool {
        String::from_utf8_lossy(bytes).contains("WARN swarmllm::logging: DIAG:")
    }

    /// #619: a thread that logs while the disk holds writes back carries on —
    /// the line waits in the queue, the thread does not. Written where they
    /// were logged (the old way), these lines would each wait out the hold;
    /// the writer thread then says how long its line waited, in its own sink
    /// and to the other writer.
    #[test]
    fn a_log_line_never_waits_for_a_disk_that_holds_writes_back() {
        let (gate, written, sink) = held_sink();
        let (other, also) = handed_over();
        let queue = LogQueue::start(spec(1 << 20, 4 << 20), sink, also).unwrap();
        let (held_tx, held_rx) = mpsc::channel();
        let holder = std::thread::spawn(move || {
            let _held = gate.lock().unwrap();
            held_tx.send(()).unwrap();
            std::thread::sleep(Duration::from_millis(1000));
        });
        held_rx.recv().unwrap();

        let started = Instant::now();
        for n in 0..50 {
            queue
                .push(Weight::Routine, format!("line {n:02}\n").into_bytes())
                .unwrap();
        }
        let took = started.elapsed();
        assert!(
            took < Duration::from_millis(500),
            "the logging thread waited {took:?} for the disk"
        );
        assert!(
            written.lock().unwrap().is_empty(),
            "nothing written while held"
        );

        holder.join().unwrap();
        assert!(
            queue.flush(Duration::from_secs(5)),
            "every queued line written"
        );
        let written = written.lock().unwrap();
        let lines: Vec<&Vec<u8>> = written.iter().filter(|b| !is_report(b)).collect();
        assert_eq!(lines.len(), 50, "no line lost under the bound");
        for (n, line) in lines.iter().enumerate() {
            assert_eq!(
                *line,
                &format!("line {n:02}\n").into_bytes(),
                "in the order logged"
            );
        }
        let reports: Vec<String> = written
            .iter()
            .filter(|b| is_report(b))
            .map(|b| String::from_utf8_lossy(b).into_owned())
            .collect();
        assert_eq!(reports.len(), 1, "one slow write, said once: {reports:?}");
        assert!(
            reports[0].contains("for the disk") && reports[0].contains("(log-test)"),
            "{}",
            reports[0]
        );
        assert_eq!(
            *other.lock().unwrap(),
            vec![reports[0].clone().into_bytes()],
            "the other writer is handed the same report"
        );
    }

    /// Past its bound the queue leaves out information lines first and keeps
    /// warnings (the stall report itself is one), up to their own bound, then
    /// says how many it left out once lines are kept again.
    #[test]
    fn past_its_bound_the_log_leaves_out_routine_lines_keeps_warnings_and_says_how_many() {
        let (gate, written, sink) = held_sink();
        let (other, also) = handed_over();
        let queue = LogQueue::start(spec(100, 300), sink, also).unwrap();
        // 40 bytes each.
        let line = |tag: &str, n: usize| format!("{tag} {n:02} {}\n", "x".repeat(31)).into_bytes();
        let held = gate.lock().unwrap();
        for n in 0..5 {
            queue.push(Weight::Routine, line("info", n)).unwrap();
        }
        for n in 0..6 {
            queue.push(Weight::Kept, line("warn", n)).unwrap();
        }
        drop(held);
        assert!(queue.flush(Duration::from_secs(5)));

        let written = written.lock().unwrap();
        let kept: Vec<Vec<u8>> = written.iter().filter(|b| !is_report(b)).cloned().collect();
        let mut expected = vec![line("info", 0), line("info", 1)];
        expected.extend((0..5).map(|n| line("warn", n)));
        assert_eq!(
            kept, expected,
            "two information lines fit 100 bytes, five warnings 300"
        );
        let says = |b: &Vec<u8>| String::from_utf8_lossy(b).contains("were left out");
        let left_out: Vec<&Vec<u8>> = written.iter().filter(|b| says(b)).collect();
        assert_eq!(left_out.len(), 1);
        assert!(
            String::from_utf8_lossy(left_out[0]).contains("DIAG: 4 log lines were left out"),
            "three information lines and the sixth warning"
        );
        assert!(
            other.lock().unwrap().iter().any(says),
            "and handed to the other writer"
        );
        let at = written.iter().position(says);
        let first_kept = written.iter().position(|b| !is_report(b));
        assert!(
            at > first_kept,
            "said once the disk takes lines again, not when they were left out"
        );
    }

    #[test]
    fn a_line_keeps_its_level_and_a_model_process_line_is_read_for_its_own() {
        assert_eq!(Weight::of(&tracing::Level::ERROR), Weight::Kept);
        assert_eq!(Weight::of(&tracing::Level::WARN), Weight::Kept);
        assert_eq!(Weight::of(&tracing::Level::INFO), Weight::Routine);
        assert_eq!(Weight::of(&tracing::Level::DEBUG), Weight::Routine);
        let fwd = |s: &str| Weight::of_forwarded(s.as_bytes());
        assert_eq!(
            fwd("2026-12-18T03:04:03.1Z  WARN swarmllm::inference: card refused"),
            Weight::Kept
        );
        assert_eq!(
            fwd("2026-12-18T03:04:03.1Z ERROR swarmllm::inference: failed"),
            Weight::Kept
        );
        assert_eq!(fwd("thread 'main' panicked at src/x.rs:1:1:"), Weight::Kept);
        assert_eq!(
            fwd("2026-12-18T03:04:03.1Z  INFO swarmllm::inference: loaded"),
            Weight::Routine
        );
    }

    /// On Windows a reader that shares reading and writing but not deletion —
    /// PowerShell's `Get-Content -Wait` — makes renaming the file fail. The log
    /// then starts the file over in place, stays within its bound, and never
    /// stops being written.
    #[cfg(windows)]
    #[test]
    fn a_viewer_holding_the_log_open_on_windows_neither_stops_it_nor_unbounds_it() {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_SHARE_READ: u32 = 1;
        const FILE_SHARE_WRITE: u32 = 2;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("swarmllm.log");
        let mut log = RotatingFile::open(&path, 200, 2).unwrap();
        let viewer = OpenOptions::new()
            .read(true)
            .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE)
            .open(&path)
            .unwrap();
        for n in 0..20 {
            log.write_line(format!("line {n:04} {}\n", "x".repeat(40)).as_bytes());
        }
        let current = std::fs::read_to_string(&path).unwrap();
        assert!(
            !path.with_extension("log.1").exists(),
            "the rename was refused, so the file started over in place"
        );
        assert!(current.contains("line 0019"), "the log kept being written");
        assert!(
            current.len() as u64 <= 200,
            "and within its bound: {}",
            current.len()
        );
        drop(viewer);
        drop(log);
    }
}
