use std::time::SystemTime;

use super::landing::Landing;
use super::{hf_headers, DownloadProgress, BYTE_RANGE_COALESCE_GAP, HF_DOWNLOAD_CLIENT};

pub fn parse_retry_after(value: &str) -> Option<u64> {
    // Try delta-seconds first (most common for APIs)
    if let Ok(secs) = value.trim().parse::<u64>() {
        return Some(secs);
    }

    // Try HTTP-date format: "Day, DD Mon YYYY HH:MM:SS GMT"
    parse_http_date(value.trim()).and_then(|target| {
        let now = SystemTime::now();
        target.duration_since(now).ok().map(|d| d.as_secs().max(1))
    })
}

/// Parse an HTTP-date string into a SystemTime.
///
/// Supports the preferred format: "Day, DD Mon YYYY HH:MM:SS GMT"
pub(super) fn parse_http_date(s: &str) -> Option<SystemTime> {
    // Format: "Fri, 28 Feb 2026 04:00:00 GMT"
    let parts: Vec<&str> = s.split_whitespace().collect();
    if parts.len() != 6 || parts[5] != "GMT" {
        return None;
    }

    let day: i64 = parts[1].trim_end_matches(',').parse().ok()?;
    let month: i64 = match parts[2] {
        "Jan" => 1,
        "Feb" => 2,
        "Mar" => 3,
        "Apr" => 4,
        "May" => 5,
        "Jun" => 6,
        "Jul" => 7,
        "Aug" => 8,
        "Sep" => 9,
        "Oct" => 10,
        "Nov" => 11,
        "Dec" => 12,
        _ => return None,
    };
    let year: i64 = parts[3].parse().ok()?;
    let time_parts: Vec<&str> = parts[4].split(':').collect();
    if time_parts.len() != 3 {
        return None;
    }
    let hour: i64 = time_parts[0].parse().ok()?;
    let min: i64 = time_parts[1].parse().ok()?;
    let sec: i64 = time_parts[2].parse().ok()?;

    // Convert to Unix timestamp using Rata Die algorithm
    let y = if month <= 2 { year - 1 } else { year };
    let m = if month <= 2 { month + 9 } else { month - 3 };
    let days = 365 * y + y / 4 - y / 100 + y / 400 + (m * 306 + 5) / 10 + (day - 1) - 719468; // Unix epoch offset
    let timestamp = days * 86400 + hour * 3600 + min * 60 + sec;
    if timestamp < 0 {
        return None;
    }

    Some(SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(timestamp as u64))
}

/// Coalesce nearby byte ranges (within `max_gap` bytes) into fewer requests.
///
/// Input: sorted list of (offset, size) pairs.
/// Which parts of an incoming chunk are real tensor data?
///
/// A coalesced range merges nearby tensors and carries the gap bytes between
/// them; only the tensor bytes belong in the shard file. Given the tensor spans
/// that fall in this range (sorted by offset, non-overlapping) and the absolute
/// file offset the chunk starts at, this returns the `(start_in_chunk, len)`
/// slices to write, in order.
///
/// Exists so the download can write as bytes arrive instead of buffering the
/// whole range. The previous approach held an entire coalesced range in memory —
/// measured live at **159 MB for a single 353 MB shard** — and wrote it in one
/// go, which is both a memory risk on small nodes and the reason a download sat
/// at zero bytes for tens of seconds before anything appeared on disk.
///
/// Pure and separately tested: an off-by-one here would silently corrupt every
/// shard it touches, and the BLAKE3 manifest check would only catch it after a
/// full download.
pub(super) fn tensor_slices_in_chunk(
    tensors: &[(u64, u64)],
    chunk_start: u64,
    chunk_len: usize,
) -> Vec<(usize, usize)> {
    let chunk_end = chunk_start + chunk_len as u64;
    let mut out = Vec::new();
    for &(t_off, t_size) in tensors {
        let t_end = t_off + t_size;
        // Sorted by offset, so once a tensor starts past this chunk we are done.
        if t_off >= chunk_end {
            break;
        }
        if t_end <= chunk_start {
            continue;
        }
        let overlap_start = t_off.max(chunk_start);
        let overlap_end = t_end.min(chunk_end);
        if overlap_end > overlap_start {
            out.push((
                (overlap_start - chunk_start) as usize,
                (overlap_end - overlap_start) as usize,
            ));
        }
    }
    out
}

pub(super) fn coalesce_byte_ranges(ranges: &[(u64, u64)], max_gap: u64) -> Vec<(u64, u64)> {
    if ranges.is_empty() {
        return vec![];
    }
    let mut sorted: Vec<(u64, u64)> = ranges.iter().map(|&(off, sz)| (off, off + sz)).collect();
    sorted.sort_by_key(|r| r.0);

    let mut merged = vec![sorted[0]];
    for &(start, end) in &sorted[1..] {
        // Safety: merged always has at least one element (seeded above)
        let last = merged.last_mut().expect("merged is non-empty");
        if start <= last.1 + max_gap {
            last.1 = last.1.max(end);
        } else {
            merged.push((start, end));
        }
    }
    merged
}

/// A part as it landed on disk from HuggingFace, with the BLAKE3 of the bytes
/// HuggingFace sent for it.
///
/// Inside the swarm it is kept only through
/// `SharedState::accept_origin_part`, which asks whether anything corroborates
/// those bytes before this node vouches for them (FUTURE_WORK #217).
#[must_use = "a part fetched from the origin is kept only through SharedState::accept_origin_part"]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DownloadedPart {
    pub path: std::path::PathBuf,
    /// BLAKE3 of the bytes as they arrived — equal to the file's, checked
    /// after the file was synced to disk.
    pub hash: [u8; 32],
    /// The part's size in bytes, as it arrived — what a holder's vote on it is
    /// matched against (`ModelRegistry::checked_holder_tags`).
    pub size: u64,
    /// The file's stamp when that read-back began, if it was still the same
    /// file once renamed into place — what `accept_origin_part` records as
    /// checked (#477), so the next start does not read the part again.
    pub stamp: Option<crate::model::parts_checked::FileStamp>,
}

/// Download a layer-aligned shard from HuggingFace.
///
/// Takes a `LayerShardLayout` describing which tensors belong to this shard.
/// Coalesces nearby byte ranges into fewer HTTP Range requests, then packs
/// the tensor data sequentially into `shard_{idx:03}.bin`.
///
/// **A connection that ends is gone on with where it ended**, however often:
/// only three tries in a row that bring nothing give the download up, and what
/// came is kept for the next one, over a restart too ([`Landing`]). Until
/// 2026-12-27 a line that broke in the middle of a request — most parts are one
/// — threw the part away, some 500 MB, and an unsteady line never finished it.
///
/// **The bytes on disk are the bytes received, or this fails.** The bytes are
/// hashed as they arrive; once written, the file is synced (`sync_all`) and
/// hashed again, and the two must agree before the part is renamed into place.
/// Without this a part could land different from what was sent and be
/// recorded under the hash of whatever the disk held: a node's parts came out
/// of two HuggingFace downloads in a row as two different wrong builds, and it
/// vouched for both (FUTURE_WORK #217). The sync is where a failed write-back
/// is reported — and reported once: PostgreSQL's "fsyncgate" (2018) is that
/// Linux marks the pages clean after the error, so unchecked, the data is
/// simply gone (<https://lwn.net/Articles/752063/>).
pub async fn download_shard(
    repo_id: &str,
    filename: &str,
    dest_dir: &std::path::Path,
    layout: &crate::inference::split::LayerShardLayout,
    progress_tx: Option<tokio::sync::mpsc::Sender<DownloadProgress>>,
    cancel_flag: Option<&std::sync::atomic::AtomicBool>,
) -> Result<DownloadedPart, String> {
    // An upload in several files is read as one (`several_files`): each request
    // goes to the file that holds its bytes.
    let files =
        super::probe::files_of(repo_id, filename, super::probe::Credentials::IfConfigured).await?;
    let delays = &crate::config::NETWORK_RETRY_DELAYS;
    download_from(&files, dest_dir, layout, progress_tx, cancel_flag, delays).await
}

/// Why a connection brought no more of a part.
enum Stopped {
    /// The line, or the server for now: what came stays and the rest is asked
    /// for again, after `wait` seconds where the server named them.
    Broke {
        why: String,
        wait: Option<u64>,
    },
    /// The file now offered is not the one the bytes here came from
    /// (`Landing::comes_from`).
    Replaced,
    /// Asked again it would be the same, or the disk refused.
    ForGood(String),
    Cancelled,
}

/// The byte of the upload a part goes on at, `written` bytes of its `tensors`
/// (offset and size, ascending) being here; `None` once all are.
pub(super) fn goes_on_at(tensors: &[(u64, u64)], mut written: u64) -> Option<u64> {
    for &(offset, size) in tensors {
        if written < size {
            return Some(offset + written);
        }
        written -= size;
    }
    None
}

/// Fetch `request` from byte `at` of the upload to its end, writing the bytes of
/// `tensors` as they arrive and leaving out the gaps between them. `seen` is
/// told how far into the request the download has come.
async fn fetch_from(
    landing: &mut Landing,
    request: &super::several_files::Request<'_>,
    at: u64,
    tensors: &[(u64, u64)],
    cancelled: &(dyn Fn() -> bool + Sync),
    seen: &(dyn Fn(u64) + Sync),
) -> Result<(), Stopped> {
    use futures::StreamExt;
    let broke = |why: String| Stopped::Broke { why, wait: None };
    let in_file = |at: u64| request.place.at + (at - request.start);
    let asked = format!("bytes={}-{}", in_file(at), in_file(request.end) - 1);
    let resp = hf_headers(HF_DOWNLOAD_CLIENT.get(request.place.url))
        .header("Range", asked)
        .send()
        .await
        .map_err(|e| {
            broke(format!(
                "the request failed: {}",
                crate::http::why_it_failed(&e)
            ))
        })?;
    let status = resp.status();
    if status.is_server_error() || status.as_u16() == 429 {
        let wait = (resp.headers().get("retry-after"))
            .and_then(|v| v.to_str().ok())
            .and_then(parse_retry_after);
        return Err(Stopped::Broke {
            why: format!("HuggingFace answered {status}"),
            wait,
        });
    }
    // 200 is the whole file from its first byte: not the bytes asked for.
    if status.as_u16() != 206 {
        return Err(Stopped::ForGood(format!(
            "Shard download returned {status}"
        )));
    }
    let etag = (resp.headers().get(reqwest::header::ETAG)).and_then(|v| v.to_str().ok());
    if !landing.comes_from(request.place.url, etag) {
        return Err(Stopped::Replaced);
    }
    let mut pos = at;
    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        if cancelled() {
            return Err(Stopped::Cancelled);
        }
        let data = chunk.map_err(|e| broke(format!("the line broke: {e}")))?;
        // Never past what was asked for, whatever was sent.
        let len = (data.len() as u64).min(request.end - pos) as usize;
        for (s, l) in tensor_slices_in_chunk(tensors, pos, len) {
            landing
                .write(&data[s..s + l])
                .await
                .map_err(Stopped::ForGood)?;
        }
        pos += len as u64;
        seen(pos - request.start);
        if len < data.len() {
            break;
        }
    }
    if pos < request.end {
        return Err(broke(format!(
            "the line ended {} bytes early",
            request.end - pos
        )));
    }
    Ok(())
}

/// [`download_shard`] of an upload whose files are known. `delays`: the seconds
/// waited before each try after one that brought nothing.
async fn download_from(
    files: &super::several_files::UploadFiles,
    dest_dir: &std::path::Path,
    layout: &crate::inference::split::LayerShardLayout,
    progress_tx: Option<tokio::sync::mpsc::Sender<DownloadProgress>>,
    cancel_flag: Option<&std::sync::atomic::AtomicBool>,
    delays: &[u64],
) -> Result<DownloadedPart, String> {
    let shard_index = layout.index;
    let cancelled = || cancel_flag.is_some_and(|f| f.load(std::sync::atomic::Ordering::Acquire));

    std::fs::create_dir_all(dest_dir).map_err(|e| format!("Failed to create dir: {e}"))?;
    let dest_path = dest_dir.join(crate::model::shard::shard_filename(shard_index));
    let tmp_path = dest_dir.join(format!(
        "{}.tmp",
        crate::model::shard::shard_filename(shard_index)
    ));

    // The part is its tensors' bytes, one after another in file order.
    let mut tensors: Vec<(u64, u64)> = layout
        .tensors
        .iter()
        .map(|(_, offset, size)| (*offset, *size))
        .collect();
    tensors.sort_by_key(|(offset, _)| *offset);
    let expected_size: u64 = tensors.iter().map(|(_, size)| size).sum();
    // What the bytes of a partial file depend on, and so what it is kept for.
    // Not the tensors' names: a revision that renamed one and moved none gives
    // the same bytes.
    let layout_hash: [u8; 32] = {
        let mut hasher = blake3::Hasher::new();
        for (offset, size) in &tensors {
            hasher.update(&offset.to_le_bytes());
            hasher.update(&size.to_le_bytes());
        }
        hasher.finalize().into()
    };

    // Coalesce nearby ranges (4MB gap tolerance) to reduce HTTP requests
    let requests = files.requests(&tensors, BYTE_RANGE_COALESCE_GAP)?;
    let total_download_bytes: u64 = requests.iter().map(|r| r.end - r.start).sum();

    let mut landing = Landing::open(tmp_path.clone(), layout_hash).await?;
    let missing = layout.size_bytes.saturating_sub(landing.written());
    crate::model::check_disk_space(dest_dir, missing).map_err(|e| e.to_string())?;
    tracing::info!(
        shard = shard_index,
        tensors = tensors.len(),
        requests = requests.len(),
        download_bytes = total_download_bytes,
        tensor_bytes = expected_size,
        already_here = landing.written(),
        "Starting shard download"
    );

    // A connection that brought something is followed by another a second later,
    // with a fresh count; only tries in a row that bring nothing end the download.
    let mut in_vain = 0;
    let mut replaced = false;
    while let Some(at) = goes_on_at(&tensors, landing.written()) {
        let i = requests.partition_point(|r| r.end <= at);
        let request = (requests.get(i))
            .filter(|r| r.start <= at)
            .ok_or_else(|| format!("Part {shard_index}: no request covers byte {at}"))?;
        let before: u64 = requests[..i].iter().map(|r| r.end - r.start).sum();
        let seen = |into_the_request: u64| {
            if let Some(tx) = &progress_tx {
                let _ = tx.try_send(DownloadProgress {
                    downloaded_bytes: before + into_the_request,
                    total_bytes: total_download_bytes,
                });
            }
        };
        let had = landing.written();
        let stopped = if cancelled() {
            Err(Stopped::Cancelled)
        } else {
            fetch_from(&mut landing, request, at, &tensors, &cancelled, &seen).await
        };
        match stopped {
            Ok(()) => in_vain = 0,
            Err(Stopped::Cancelled) => {
                landing.discard().await;
                return Err("Download cancelled".to_string());
            }
            Err(Stopped::Replaced) => {
                tracing::info!(
                    shard = shard_index,
                    dropped = landing.written(),
                    "The file on HuggingFace was replaced since this part's download began — \
                     beginning the part again"
                );
                if std::mem::replace(&mut replaced, true) {
                    landing.discard().await;
                    return Err(format!(
                        "Part {shard_index}: the file on HuggingFace was replaced twice while it \
                         was fetched"
                    ));
                }
                landing.begin_again().await?;
            }
            Err(Stopped::ForGood(why)) => {
                let _ = landing.note().await;
                return Err(why);
            }
            Err(Stopped::Broke { why, wait }) => {
                landing.note().await?;
                let delay = if landing.written() > had {
                    in_vain = 0;
                    delays.first().map_or(0, |&first| first.min(1))
                } else {
                    let Some(&delay) = delays.get(in_vain) else {
                        return Err(format!(
                            "Part {shard_index} stopped at {} of {expected_size} bytes, which \
                             are kept for the next try: {why}",
                            landing.written()
                        ));
                    };
                    in_vain += 1;
                    delay
                };
                let wait = wait.unwrap_or(delay).min(600);
                tracing::warn!(
                    shard = shard_index,
                    here = landing.written(),
                    of = expected_size,
                    brought = landing.written() - had,
                    why,
                    wait_secs = wait,
                    "A part's download stopped — going on from where it is"
                );
                for _ in 0..wait {
                    if cancelled() {
                        break;
                    }
                    tokio::time::sleep(std::time::Duration::from_secs(1)).await;
                }
            }
        }
    }

    let sent = (landing.finish().await)
        .map_err(|e| format!("Part {shard_index} could not be saved: {e}"))?;

    // Verify file size matches expected tensor data total
    let actual_size = tokio::fs::metadata(&tmp_path)
        .await
        .map(|m| m.len())
        .unwrap_or(0);
    if actual_size != expected_size {
        super::landing::discard(&tmp_path).await;
        return Err(format!(
            "Shard {} size mismatch: expected {} bytes (from {} tensors) but wrote {} bytes",
            shard_index,
            expected_size,
            layout.tensors.len(),
            actual_size
        ));
    }

    // The file must hold exactly the bytes that arrived.
    let stamp_before = crate::model::parts_checked::FileStamp::of(&tmp_path);
    let on_disk = {
        let path = tmp_path.clone();
        tokio::task::spawn_blocking(move || crate::model::shard::hash_file_blake3(&path))
            .await
            .map_err(|e| format!("Hashing the downloaded part failed: {e}"))?
            .map_err(|e| format!("Could not read the downloaded part back: {e}"))?
    };
    if on_disk != sent {
        super::landing::discard(&tmp_path).await;
        tracing::warn!(
            shard = shard_index,
            received = %hex::encode(&sent[..8]),
            on_disk = %hex::encode(&on_disk[..8]),
            "DIAG: a part downloaded from HuggingFace reads back different from the bytes that arrived — discarded"
        );
        return Err(format!(
            "Part {shard_index} was not saved as it arrived: the file on disk differs from the bytes HuggingFace sent"
        ));
    }

    // Atomic rename .tmp → .bin
    tokio::fs::rename(&tmp_path, &dest_path)
        .await
        .map_err(|e| format!("Failed to rename tmp to final shard file: {e}"))?;
    super::landing::forget_the_note(&tmp_path).await;
    // A rename keeps the file — its inode and modification time — so the
    // stamp read before the hash still describes the bytes now in place.
    let stamp = crate::model::parts_checked::FileStamp::unchanged(
        stamp_before,
        crate::model::parts_checked::FileStamp::of(&dest_path),
    );

    tracing::info!(
        shard = shard_index,
        size = actual_size,
        path = %dest_path.display(),
        "Downloaded layer-aligned shard from HuggingFace"
    );

    Ok(DownloadedPart {
        path: dest_path,
        hash: sent,
        size: actual_size,
        stamp,
    })
}

/// A part fetched over lines that end where they like (#404's 12 GB part; any
/// part on an unsteady line).
#[cfg(test)]
mod going_on {
    use super::super::several_files::UploadFiles;
    use super::*;
    use std::sync::{Arc, Mutex};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    /// What the server does with one request.
    #[derive(Clone, Copy)]
    enum Answer {
        /// All that was asked, and this many bytes more.
        AllAnd(usize),
        /// The headers of a whole answer, this many bytes, and the line ends.
        Cut(usize),
        Status(u16),
        /// The upload is replaced by another of the same layout, and that one's
        /// bytes are all sent.
        Another,
    }

    /// A server of `body` that does `answers` in turn, then answers whole.
    /// Returns its address and the ranges asked for, last byte included.
    async fn serve(body: Vec<u8>, answers: Vec<Answer>) -> (String, Arc<Mutex<Vec<(u64, u64)>>>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/m.gguf", listener.local_addr().unwrap());
        let asked = Arc::new(Mutex::new(Vec::new()));
        let log = asked.clone();
        tokio::spawn(async move {
            let mut answers = answers.into_iter();
            let mut body = body;
            while let Ok((mut line, _)) = listener.accept().await {
                let mut head = Vec::new();
                while !head.ends_with(b"\r\n\r\n") {
                    head.push(line.read_u8().await.unwrap());
                }
                let head = String::from_utf8(head).unwrap().to_ascii_lowercase();
                let range = head.split("range: bytes=").nth(1).unwrap();
                let (first, last) = range.lines().next().unwrap().split_once('-').unwrap();
                let (first, last): (u64, u64) = (first.parse().unwrap(), last.parse().unwrap());
                log.lock().unwrap().push((first, last));
                let answer = answers.next().unwrap_or(Answer::AllAnd(0));
                if matches!(answer, Answer::Another) {
                    body = another(body);
                }
                let whole = &body[first as usize..=last as usize];
                let (status, len, sent) = match answer {
                    Answer::Another => (206, whole.len(), whole),
                    Answer::AllAnd(more) => {
                        let sent = &body[first as usize..=last as usize + more];
                        (206, sent.len(), sent)
                    }
                    Answer::Cut(at) => (206, whole.len(), &whole[..at]),
                    Answer::Status(status) => (status, 0, &whole[..0]),
                };
                let etag = blake3::hash(&body);
                let head = format!(
                    "HTTP/1.1 {status} X\r\ncontent-length: {len}\r\netag: \"{etag}\"\r\n\
                     connection: close\r\n\r\n"
                );
                line.write_all(head.as_bytes()).await.unwrap();
                line.write_all(sent).await.unwrap();
                line.shutdown().await.unwrap();
            }
        });
        (url, asked)
    }

    /// Another upload of the same layout: every byte is a different one.
    fn another(upload: Vec<u8>) -> Vec<u8> {
        upload.into_iter().map(|byte| !byte).collect()
    }

    fn upload() -> Vec<u8> {
        (0..100_000u32).map(|i| (i * 7 % 251) as u8).collect()
    }

    /// Two tensors with a gap between them, not in the order of the file.
    fn part() -> crate::inference::split::LayerShardLayout {
        crate::inference::split::LayerShardLayout {
            tensors: vec![("b".into(), 40_000, 30_000), ("a".into(), 1_000, 30_000)],
            size_bytes: 60_000,
            index: 0,
            layer_start: 0,
            layer_end: 1,
        }
    }

    fn part_bytes() -> Vec<u8> {
        let body = upload();
        [&body[1_000..31_000], &body[40_000..70_000]].concat()
    }

    async fn fetch(url: &str, dir: &std::path::Path) -> Result<DownloadedPart, String> {
        let files = UploadFiles::whole(url.into());
        download_from(&files, dir, &part(), None, None, &[0, 0, 0]).await
    }

    fn partial(dir: &std::path::Path) -> std::path::PathBuf {
        dir.join("shard_000.bin.tmp")
    }

    /// However often the line ends, what came is not asked for again — five
    /// times here, more than the three tries that may bring nothing — and the
    /// part is the upload's bytes, its gaps left out.
    #[tokio::test]
    async fn a_broken_line_goes_on_where_it_stopped() {
        let cut = Answer::Cut;
        let answers = vec![cut(10_000), cut(1), cut(19_999), cut(12_000), cut(5_000)];
        let (url, asked) = serve(upload(), answers).await;
        let dir = tempfile::tempdir().unwrap();
        let landed = fetch(&url, dir.path()).await.unwrap();
        assert_eq!(std::fs::read(&landed.path).unwrap(), part_bytes());
        assert_eq!(landed.hash, *blake3::hash(&part_bytes()).as_bytes());
        // The third line ended on the first tensor's last byte, so the fourth
        // begins behind the gap.
        let firsts: Vec<u64> = asked.lock().unwrap().iter().map(|r| r.0).collect();
        assert_eq!(firsts, [1_000, 11_000, 11_001, 40_000, 52_000, 57_000]);
        assert!(asked.lock().unwrap().iter().all(|r| r.1 == 69_999));
        let left: Vec<_> = std::fs::read_dir(dir.path()).unwrap().flatten().collect();
        assert_eq!(left.len(), 1, "neither the partial file nor its note stays");
    }

    /// Four tries in a row that bring nothing end the download; what came before
    /// them is kept, and the next download goes on behind it.
    #[tokio::test]
    async fn a_download_given_up_is_gone_on_with() {
        let down = Answer::Status(503);
        let answers = vec![Answer::Cut(10_000), down, down, down, down];
        let (url, asked) = serve(upload(), answers).await;
        let dir = tempfile::tempdir().unwrap();
        let why = fetch(&url, dir.path()).await.unwrap_err();
        assert!(
            why.contains("10000 of 60000") && why.contains("503"),
            "{why}"
        );
        assert_eq!(asked.lock().unwrap().len(), 5);
        // A process that ended in the middle left more than its note says.
        let mut longer = std::fs::OpenOptions::new()
            .append(true)
            .open(partial(dir.path()))
            .unwrap();
        std::io::Write::write_all(&mut longer, &[9; 500]).unwrap();
        let landed = fetch(&url, dir.path()).await.unwrap();
        assert_eq!(asked.lock().unwrap()[5].0, 11_000);
        assert_eq!(std::fs::read(&landed.path).unwrap(), part_bytes());
        assert_eq!(landed.hash, *blake3::hash(&part_bytes()).as_bytes());
    }

    /// A partial file is gone on with only where it holds the very bytes that
    /// arrived, for this layout. Anything else begins again: a power cut's
    /// zeroes, a peer's bytes under the same name, a note of an older release.
    #[tokio::test]
    async fn a_partial_file_is_worth_what_its_note_says() {
        type Spoil = fn(&std::path::Path);
        let cases: [(&str, Spoil, u64); 6] = [
            ("untouched", |_| {}, 11_000),
            (
                "one byte changed",
                |p| {
                    let mut bytes = std::fs::read(p).unwrap();
                    bytes[77] ^= 1;
                    std::fs::write(p, bytes).unwrap();
                },
                1_000,
            ),
            (
                "shorter than noted",
                |p| std::fs::write(p, &std::fs::read(p).unwrap()[..9_999]).unwrap(),
                1_000,
            ),
            (
                "no note",
                |p| std::fs::remove_file(p.with_extension("tmp.layout")).unwrap(),
                1_000,
            ),
            (
                "an older release's note: the layout alone",
                |p| {
                    let note = p.with_extension("tmp.layout");
                    std::fs::write(&note, &std::fs::read(&note).unwrap()[..32]).unwrap();
                },
                1_000,
            ),
            (
                "another layout",
                |p| {
                    let note = p.with_extension("tmp.layout");
                    let mut bytes = std::fs::read(&note).unwrap();
                    bytes[0] ^= 1;
                    std::fs::write(note, bytes).unwrap();
                },
                1_000,
            ),
        ];
        for (what, spoil, goes_on) in cases {
            let gone = Answer::Status(404);
            let (url, asked) = serve(upload(), vec![Answer::Cut(10_000), gone]).await;
            let dir = tempfile::tempdir().unwrap();
            // A refusal ends it at once: asked again it would be the same.
            assert!(fetch(&url, dir.path()).await.unwrap_err().contains("404"));
            assert_eq!(asked.lock().unwrap().len(), 2);
            spoil(&partial(dir.path()));
            let landed = fetch(&url, dir.path()).await.unwrap();
            assert_eq!(asked.lock().unwrap()[2].0, goes_on, "{what}");
            assert_eq!(std::fs::read(&landed.path).unwrap(), part_bytes(), "{what}");
        }
    }

    /// A part is of ONE upload: where the file was replaced since the download
    /// began — between two lines, or between two tries days apart — the part
    /// begins again and holds the new one's bytes alone. Its layout does not say
    /// so: the same model quantised again is laid out to the byte as before.
    #[tokio::test]
    async fn a_part_is_never_made_of_two_uploads() {
        let cut = Answer::Cut(10_000);
        let gone = Answer::Status(404);
        for (answers, tries) in [
            (vec![cut, Answer::Another], 1),
            (vec![cut, gone, Answer::Another], 2),
        ] {
            let (url, asked) = serve(upload(), answers).await;
            let dir = tempfile::tempdir().unwrap();
            for _ in 1..tries {
                fetch(&url, dir.path()).await.unwrap_err();
            }
            let landed = fetch(&url, dir.path()).await.unwrap();
            let bytes = another(part_bytes());
            assert_eq!(std::fs::read(&landed.path).unwrap(), bytes);
            assert_eq!(landed.hash, *blake3::hash(&bytes).as_bytes());
            assert_eq!(asked.lock().unwrap().last().unwrap().0, 1_000);
        }
        // Replaced under every try, it ends instead of beginning for ever.
        let answers = vec![cut, Answer::Another, cut, Answer::Another];
        let (url, _) = serve(upload(), answers).await;
        let dir = tempfile::tempdir().unwrap();
        let why = fetch(&url, dir.path()).await.unwrap_err();
        assert!(why.contains("replaced twice"), "{why}");
        assert!(!partial(dir.path()).exists());
    }

    /// Bytes nobody asked for are not written, and a server that sends the file
    /// from its beginning is refused.
    #[tokio::test]
    async fn only_the_bytes_asked_for_are_taken() {
        let (url, _) = serve(upload(), vec![Answer::AllAnd(20_000)]).await;
        let dir = tempfile::tempdir().unwrap();
        let landed = fetch(&url, dir.path()).await.unwrap();
        assert_eq!(std::fs::read(&landed.path).unwrap(), part_bytes());

        let (url, asked) = serve(upload(), vec![Answer::Status(200)]).await;
        let dir = tempfile::tempdir().unwrap();
        assert!(fetch(&url, dir.path()).await.unwrap_err().contains("200"));
        assert_eq!(asked.lock().unwrap().len(), 1);
    }

    /// Told to stop, a download takes its files with it.
    #[tokio::test]
    async fn a_cancelled_download_leaves_nothing() {
        let (url, _) = serve(upload(), vec![Answer::Cut(10_000), Answer::Status(404)]).await;
        let dir = tempfile::tempdir().unwrap();
        fetch(&url, dir.path()).await.unwrap_err();
        assert!(partial(dir.path()).exists());
        let stop = std::sync::atomic::AtomicBool::new(true);
        let files = UploadFiles::whole(url);
        let why = download_from(&files, dir.path(), &part(), None, Some(&stop), &[0])
            .await
            .unwrap_err();
        assert_eq!(why, "Download cancelled");
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
    }
}
