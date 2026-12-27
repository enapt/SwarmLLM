//! HuggingFace download progress tracking.
//!
//! Background task that reads DownloadProgress events from the HF downloader
//! and updates the shared AcquisitionStatus — also warns the dashboard of a
//! slow one. It never ends a download: a silent line is ended by the client's
//! own read timeout (`HF_DOWNLOAD_STALL_SECS`), after which the part goes on
//! where it stopped, and other silences are work — a large part read back and
//! compared, a kept partial read again, a wait HuggingFace asked for.

/// Slow-download detection threshold: 100 KB/s.
const SLOW_DOWNLOAD_SPEED_THRESHOLD: u64 = 102400;
/// Duration in seconds before emitting a slow-download warning.
const SLOW_DOWNLOAD_WARN_SECS: f64 = 30.0;

/// Spawn a background task that reads download progress events and updates acquisition_progress.
pub(super) fn spawn_progress_updater(
    shared: std::sync::Arc<crate::daemon::state::SharedState>,
    mid: crate::types::ModelId,
    mut prx: tokio::sync::mpsc::Receiver<crate::model::huggingface::DownloadProgress>,
) {
    let mut shutdown_rx = shared.shutdown_rx();
    tokio::spawn(async move {
        let mut last_bytes = 0u64;
        let mut last_time = std::time::Instant::now();
        let mut slow_since: Option<std::time::Instant> = None;
        let mut throttle_warned = false;
        loop {
            tokio::select! {
                prog = prx.recv() => {
                    let Some(prog) = prog else { break };
                    if let Some(mut entry) = shared.models.acquisition_progress.get_mut(&mid) {
                        entry.downloaded_bytes = prog.downloaded_bytes;
                        entry.total_bytes = prog.total_bytes;
                        let now = std::time::Instant::now();
                        let dt = now.duration_since(last_time).as_secs_f64();
                        if dt > 0.5 {
                            let speed =
                                (prog.downloaded_bytes.saturating_sub(last_bytes) as f64 / dt) as u64;
                            entry.speed_bytes_per_sec = speed;
                            last_bytes = prog.downloaded_bytes;
                            last_time = now;

                            // Slow-download detection: warn once after sustained slow speed
                            if speed > 0 && speed < SLOW_DOWNLOAD_SPEED_THRESHOLD {
                                let since = *slow_since.get_or_insert(now);
                                if !throttle_warned && now.duration_since(since).as_secs_f64() > SLOW_DOWNLOAD_WARN_SECS {
                                    throttle_warned = true;
                                    let speed_str = format!("{:.1} KB/s", speed as f64 / 1024.0);
                                    shared.emit_activity(
                                        crate::daemon::state::ActivityEvent::new(
                                            "model", "download_slow",
                                            format!("Download is slow ({speed_str}) — this can happen with popular models. It will keep going."),
                                        )
                                        .with_model(mid.0.clone())
                                        .with_detail_str(speed_str)
                                        .with_toast("warning", 10000),
                                    );
                                }
                            } else {
                                slow_since = None;
                            }
                        }
                    }
                }
                _ = shutdown_rx.changed() => break,
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::huggingface::DownloadProgress;

    /// A download that says nothing for an hour is not cancelled for it. After
    /// a part's last byte its file is read back and compared, and that took two
    /// minutes for the 12.5 GB part a Qwen4 file opens with: a watchdog here
    /// read it as a stalled line, dropped the 40 parts behind it and wrote
    /// "Cancelled by user" (2026-12-27).
    #[tokio::test(start_paused = true)]
    async fn a_download_that_checks_a_large_part_is_not_cancelled_for_its_silence() {
        let temp = tempfile::tempdir().unwrap();
        let mut config = crate::config::Config::default();
        config.node.data_dir = temp.path().join("data");
        let db = crate::storage::db::Database::open(temp.path()).unwrap();
        let executor = std::sync::Arc::new(tokio::sync::Mutex::new(
            crate::inference::executor::ModelExecutor::new(),
        ));
        let (state, _, _) = crate::daemon::SharedState::new(
            config,
            crate::identity::Identity::generate(),
            db,
            executor,
            None,
        );
        let mid = crate::types::ModelId("two-parts".into());
        let status = crate::model::acquisition::AcquisitionStatus::new_downloading(
            mid.clone(),
            2,
            200,
            "huggingface",
            "user",
            "Downloading",
        );
        let (flag, _) = state.models.begin_download(mid.clone(), status);
        let (tx, rx) = tokio::sync::mpsc::channel(4);
        spawn_progress_updater(state.clone(), mid.clone(), rx);

        for downloaded_bytes in [100, 200] {
            let total_bytes = 200;
            tx.send(DownloadProgress {
                downloaded_bytes,
                total_bytes,
            })
            .await
            .unwrap();
            tokio::time::sleep(std::time::Duration::from_secs(3600)).await;
            assert!(!flag.load(std::sync::atomic::Ordering::Acquire));
            let shown = state.models.acquisition_progress.get(&mid).unwrap();
            assert_eq!(shown.downloaded_bytes, downloaded_bytes);
        }
    }
}
