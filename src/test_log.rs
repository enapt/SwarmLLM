//! Capturing a test's log lines without losing them to another test's thread.
//!
//! `tracing` caches whether anyone listens at a log line in a PROCESS-WIDE
//! value, and the test binary has no global subscriber. tracing-core 0.1.37
//! (`callsite.rs`, `Dispatchers::register_dispatch`) marks the process as
//! having "just one" dispatcher whenever one registers alone; a log line first
//! reached on another test's thread is then asked of THAT thread's default
//! only — none — and cached as "never", after the capturing test's subscriber
//! was installed. The capture is then empty of that line: 1 run in 3 of the
//! scheduler's tests lost a census line this way (gotcha #270's shape, which
//! lost a warning in CI). Asking again inside the capture did not help — the
//! cache is written after it.
//!
//! [`capture`] installs, once, a global subscriber that answers "sometimes"
//! for every line and records nothing, so no line is ever cached "never" and
//! each event asks the thread's own subscriber. Prior art: the `tracing-test`
//! crate (`#[traced_test]`) installs one process-wide subscriber for the same
//! reason; each test here keeps its own scoped writer instead of a shared
//! buffer, so a capture sees only its own thread's lines.

use tracing::subscriber::Interest;
use tracing::{span, Event, Metadata, Subscriber};

/// Listens everywhere, records nothing: see the module documentation.
struct AlwaysAsk;

impl Subscriber for AlwaysAsk {
    fn register_callsite(&self, _: &'static Metadata<'static>) -> Interest {
        Interest::sometimes()
    }
    fn enabled(&self, _: &Metadata<'_>) -> bool {
        false
    }
    fn max_level_hint(&self) -> Option<tracing::level_filters::LevelFilter> {
        // Unknown: a scoped subscriber at any level is still asked.
        None
    }
    fn new_span(&self, _: &span::Attributes<'_>) -> span::Id {
        span::Id::from_u64(1)
    }
    fn record(&self, _: &span::Id, _: &span::Record<'_>) {}
    fn record_follows_from(&self, _: &span::Id, _: &span::Id) {}
    fn event(&self, _: &Event<'_>) {}
    fn enter(&self, _: &span::Id) {}
    fn exit(&self, _: &span::Id) {}
}

/// Run `f` with `subscriber` as this thread's subscriber — every test that
/// asserts on what was logged goes through here, never a bare
/// `with_default` (guarded by
/// `no_test_captures_logs_without_the_global_listener`).
pub(crate) fn capture<S, T>(subscriber: S, f: impl FnOnce() -> T) -> T
where
    S: Subscriber + Send + Sync + 'static,
{
    static INSTALLED: std::sync::Once = std::sync::Once::new();
    INSTALLED.call_once(|| {
        // Another global (an env-gated debugging test's `try_init`) answers
        // for its own lines; the race this closes needs SOME global.
        let _ = tracing::subscriber::set_global_default(AlwaysAsk);
    });
    tracing::subscriber::with_default(subscriber, f)
}

#[cfg(test)]
mod tests {
    /// Every capture goes through [`super::capture`]: a bare `with_default`
    /// loses a line to another thread's cached "never" about 1 run in 3.
    #[test]
    fn no_test_captures_logs_without_the_global_listener() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let needle = ["subscriber", "::with_default("].concat();
        let mut bare = Vec::new();
        let mut stack = vec![root];
        while let Some(dir) = stack.pop() {
            for entry in std::fs::read_dir(&dir).expect("read src") {
                let path = entry.expect("entry").path();
                if path.is_dir() {
                    stack.push(path);
                } else if path.extension().is_some_and(|e| e == "rs")
                    && !path.ends_with("test_log.rs")
                {
                    let text = std::fs::read_to_string(&path).expect("read file");
                    if text.contains(&needle) {
                        bare.push(path.display().to_string());
                    }
                }
            }
        }
        assert!(
            bare.is_empty(),
            "capture logs with crate::test_log::capture, not a bare with_default: {bare:?}"
        );
    }
}
