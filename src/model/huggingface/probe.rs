use std::io::Cursor;

use super::several_files::{self, UploadFiles};
use super::{
    download_url, hf_headers, GgufFileInfo, GGUF_HEADER_PROBE_SIZE, HF_DOWNLOAD_CLIENT,
    HF_META_CLIENT,
};

/// Run a fallible HTTP probe with the standard 3-attempt exponential backoff
/// (`NETWORK_RETRY_DELAYS = [5, 30, 120] s`). Permanent 4xx errors do not
/// retry; transient connection / 5xx / 429 errors do.
async fn retry_hf<T, F, Fut>(label: &str, mut op: F) -> Result<T, String>
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = Result<T, (String, bool /* transient */)>>,
{
    let delays = crate::config::NETWORK_RETRY_DELAYS;
    let mut last_err: Option<String> = None;
    for attempt in 0..=delays.len() {
        match op().await {
            Ok(v) => return Ok(v),
            Err((e, transient)) => {
                if !transient {
                    return Err(e);
                }
                last_err = Some(e);
                if attempt < delays.len() {
                    let delay = delays[attempt];
                    tracing::debug!(
                        label,
                        attempt = attempt + 1,
                        delay_secs = delay,
                        "HF probe transient error — retrying"
                    );
                    tokio::time::sleep(std::time::Duration::from_secs(delay)).await;
                }
            }
        }
    }
    Err(last_err.unwrap_or_else(|| "exhausted retries".into()))
}

/// What a failed probe says about the file asked for — the one reading of this
/// client's errors, which are strings all the way down.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProbeFailure {
    /// No such repo or file, or a private one needing a token: the name asked
    /// for is wrong.
    NoSuchFile,
    /// The file is there and this build cannot read it: a tensor in a
    /// quantization candle does not implement (the TQ formats), whatever the
    /// file's NAME says — unsloth's `Qwen3-Coder-Next-Q4_K_M.gguf` kept two
    /// tensors a layer as MXFP4, which builds before 2026-11-02 could not read.
    /// Another build of the model is the fix; asking again never is. Found as HuggingFace's own GGUF viewer finds it,
    /// by reading the header. Or an upload whose several files make no model
    /// ([`several_files::join`]).
    UnreadableFile,
    /// HuggingFace or the network: a rate limit, an outage, a broken link.
    Upstream,
}

/// Classify a probe failure (`probe_gguf_file`'s error).
pub fn probe_failure(message: &str) -> ProbeFailure {
    if message.contains("could not be read. Either the name is wrong")
        || message.contains("has no file named")
    {
        ProbeFailure::NoSuchFile
    } else if message.contains(crate::inference::split::UNREADABLE_QUANTIZATION)
        || message.contains(several_files::NO_ONE_MODEL)
    {
        ProbeFailure::UnreadableFile
    } else {
        ProbeFailure::Upstream
    }
}

/// True when a probe failure is something the person asking can correct — a
/// wrong repo name, a wrong filename, a private repo needing a token, a build
/// in a quantization this engine cannot read — rather than HuggingFace being
/// unavailable ([`probe_failure`]).
///
/// Used to choose the HTTP status and whether to ask again. Reporting a
/// mistyped model name as `502 Bad Gateway` tells someone the server is broken
/// when the thing to fix is their spelling.
pub fn probe_failure_is_user_fixable(message: &str) -> bool {
    probe_failure(message) != ProbeFailure::Upstream
}

/// How loudly a HuggingFace failure should be recorded in THIS node's log.
///
/// The same principle as `crate::error::failure_log_level`, for a surface that
/// cannot use it: this client returns `Result<_, String>`, so there is no
/// variant to classify and [`probe_failure_is_user_fixable`] is the only thing
/// that knows whose mistake it was. A mistyped repo name is the user's, and
/// `ERROR` means "this node is broken" — so every download of a name with a
/// typo in it was reporting the typist's error as our fault.
///
/// Pair it with `crate::log_at_level!` so the call site reports and does not
/// decide.
pub fn hf_failure_log_level(message: &str) -> crate::error::FailureLevel {
    if probe_failure_is_user_fixable(message) {
        // Nothing is wrong here; someone asked for a repo that is not there.
        crate::error::FailureLevel::Info
    } else {
        // A rate limit, an outage, a broken link: real, and not ours either.
        crate::error::FailureLevel::Warn
    }
}

pub async fn probe_gguf_file(
    repo_id: &str,
    filename: &str,
    shard_size: u64,
) -> Result<GgufFileInfo, String> {
    probe(repo_id, filename, shard_size, Credentials::IfConfigured)
        .await
        .map(|(info, _)| info)
}

/// A probe of an upload whose parts this node fetches, with the digest of the
/// header it read — what each part's fetch needs before the part itself.
#[derive(Debug)]
pub struct PartsProbe {
    pub info: GgufFileInfo,
    /// BLAKE3 of the header's bytes, when the probe's read covered them.
    pub header_digest: Option<[u8; 32]>,
}

/// A probe kept for the parts still to come, and the upload it read.
struct KeptProbe {
    etag: String,
    /// The bytes of the upload's files together, as its HEADs gave them.
    total_size: u64,
    probe: std::sync::Arc<PartsProbe>,
    kept_at: std::time::Instant,
}

/// Uploads whose probes are kept: the few models being fetched at once.
const PARTS_PROBES_KEPT: usize = 16;

static PARTS_PROBES: std::sync::LazyLock<dashmap::DashMap<ProbeKey, KeptProbe>> =
    std::sync::LazyLock::new(dashmap::DashMap::new);

/// `SWARMLLM_PARTS_PROBE_KEPT=0` probes afresh and fetches the header for every
/// part, as before (the A/B arm). Read each time: a test flips it.
fn parts_probes_kept() -> bool {
    std::env::var("SWARMLLM_PARTS_PROBE_KEPT").map_or(true, |v| v != "0")
}

/// The probe a part's fetch from HuggingFace is cut by. Every part used to
/// probe afresh — a HEAD and a 16 MB read of the header — and then fetch the
/// header again (7.8 MB for a 3B Llama): 1.4 s of a 6.6 s part on a fast
/// connection, and two more requests to HuggingFace for every part. Now the
/// HEAD stays, and while it names the upload a kept probe read (same ETag and
/// size), that probe is used again; any other answer, or none, probes afresh.
///
/// Prior art: llama.cpp's `common_download_file_single_online` keeps the HEAD,
/// compares its ETag with the one stored beside the cached file and fetches
/// again only on a mismatch; huggingface_hub's `hf_hub_download` also HEADs a
/// cached file on `main` (its `local_dir` copy is matched by ETag).
pub async fn probe_for_parts(
    repo_id: &str,
    filename: &str,
    shard_size: u64,
) -> Result<std::sync::Arc<PartsProbe>, String> {
    let credentials = Credentials::IfConfigured;
    let head = head_of_upload(repo_id, filename, credentials).await?;
    let (etag, bytes_there) = (head.etag(), head.bytes());
    let key = (repo_id.to_string(), filename.to_string(), shard_size);
    let keep = parts_probes_kept();
    if keep {
        if let Some(etag) = etag.as_deref() {
            if let Some(probe) = kept_probe_in(&PARTS_PROBES, &key, etag, bytes_there) {
                tracing::debug!(
                    repo = %repo_id,
                    file = %filename,
                    "The upload is the one already probed — its probe is used again"
                );
                return Ok(probe);
            }
        }
    }
    let (info, bytes) = probe_after_head(repo_id, filename, shard_size, credentials, head).await?;
    let header_digest = header_within(&info, &bytes).map(|h| *blake3::hash(h).as_bytes());
    let probe = std::sync::Arc::new(PartsProbe {
        info,
        header_digest,
    });
    if let (true, Some(etag)) = (keep, etag) {
        keep_probe_in(
            &PARTS_PROBES,
            key,
            KeptProbe {
                etag,
                total_size: bytes_there,
                probe: probe.clone(),
                kept_at: std::time::Instant::now(),
            },
        );
    }
    Ok(probe)
}

type ProbeKey = (String, String, u64);

/// The probe kept for `key`, only when it read the upload this HEAD names.
fn kept_probe_in(
    probes: &dashmap::DashMap<ProbeKey, KeptProbe>,
    key: &ProbeKey,
    etag: &str,
    total_size: u64,
) -> Option<std::sync::Arc<PartsProbe>> {
    probes
        .get(key)
        .filter(|k| k.etag == etag && k.total_size == total_size)
        .map(|k| k.probe.clone())
}

/// Keep a probe, letting the oldest go past `PARTS_PROBES_KEPT` uploads.
fn keep_probe_in(probes: &dashmap::DashMap<ProbeKey, KeptProbe>, key: ProbeKey, kept: KeptProbe) {
    if probes.len() >= PARTS_PROBES_KEPT && !probes.contains_key(&key) {
        let oldest = probes
            .iter()
            .min_by_key(|e| e.kept_at)
            .map(|e| e.key().clone());
        if let Some(oldest) = oldest {
            probes.remove(&oldest);
        }
    }
    probes.insert(key, kept);
}

/// Whether the file at `path` hashes (BLAKE3) to `expected`. Reads the whole
/// file: call it off the async runtime.
pub fn file_hashes_to(path: &std::path::Path, expected: &[u8; 32]) -> bool {
    std::fs::read(path).is_ok_and(|b| blake3::hash(&b) == blake3::Hash::from_bytes(*expected))
}

/// Put the upload's header beside its parts unless the one there is already
/// it (`header_digest`, from the probe) — fetched once per model, not once per
/// part. With no digest it is fetched, as before.
pub async fn ensure_gguf_header(
    repo_id: &str,
    filename: &str,
    dest_dir: &std::path::Path,
    header_size: u64,
    header_digest: Option<[u8; 32]>,
) -> Result<(), String> {
    if let (true, Some(digest)) = (parts_probes_kept(), header_digest) {
        let path = dest_dir.join(crate::model::shard::HEADER_FILENAME);
        let here = tokio::task::spawn_blocking(move || file_hashes_to(&path, &digest))
            .await
            .unwrap_or(false);
        if here {
            tracing::debug!(repo = %repo_id, file = %filename, "The header here is this upload's — not fetched again");
            return Ok(());
        }
    }
    download_gguf_header(repo_id, filename, dest_dir, header_size)
        .await
        .map(|_| ())
}

/// Whether a request may carry this node's HuggingFace token.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Credentials {
    IfConfigured,
    /// Never: the question is what EVERY node can read.
    Anonymous,
}

fn with_credentials(
    builder: reqwest::RequestBuilder,
    credentials: Credentials,
) -> reqwest::RequestBuilder {
    match credentials {
        Credentials::IfConfigured => hf_headers(builder),
        Credentials::Anonymous => builder.header("User-Agent", "SwarmLLM/0.1"),
    }
}

/// Probe an upload as ANY node would see it — no token — and hand back the
/// header bytes the probe already fetched, when they cover the whole header.
///
/// For choosing the swarm's upload of a model (`model::canonical`): a node with
/// a token can read private and gated repositories that the rest of the swarm
/// cannot, and an upload chosen on its word would be one nobody else could
/// fetch. Asked anonymously, every node gets the same answer.
pub async fn probe_public_upload(
    repo_id: &str,
    filename: &str,
    shard_size: u64,
) -> Result<(GgufFileInfo, Option<Vec<u8>>), String> {
    let (info, bytes) = probe(repo_id, filename, shard_size, Credentials::Anonymous).await?;
    let header = header_within(&info, &bytes).map(<[u8]>::to_vec);
    Ok((info, header))
}

/// The header's bytes, when the probe's read covered all of them.
fn header_within<'a>(info: &GgufFileInfo, probe_bytes: &'a [u8]) -> Option<&'a [u8]> {
    (info.header_size > 0 && (info.header_size as usize) <= probe_bytes.len())
        .then(|| &probe_bytes[..info.header_size as usize])
}

/// Read `len` bytes of an upload from `offset`, anonymously. Enough to tell
/// whether a part on disk came from this upload without downloading the part.
pub async fn read_public_range(
    repo_id: &str,
    filename: &str,
    offset: u64,
    len: u64,
) -> Result<Vec<u8>, String> {
    if len == 0 {
        return Ok(Vec::new());
    }
    let client = &*HF_META_CLIENT;
    let files = files_of(repo_id, filename, Credentials::Anonymous).await?;
    let place = files.place(offset, len)?;
    let (url, offset) = (place.url, place.at);
    let end = offset + len - 1;
    retry_hf("Range-read", || async {
        let resp = with_credentials(client.get(url), Credentials::Anonymous)
            .header("Range", format!("bytes={offset}-{end}"))
            .send()
            .await
            .map_err(|e| {
                (
                    format!("Range read failed: {}", crate::http::why_it_failed(&e)),
                    true,
                )
            })?;
        let status = resp.status();
        if status.as_u16() != 206 {
            let transient = status.is_server_error() || status.as_u16() == 429;
            return Err((format!("Range read returned {status}"), transient));
        }
        let bytes = resp
            .bytes()
            .await
            .map_err(|e| (format!("Failed to read range bytes: {e}"), true))?;
        if bytes.len() as u64 != len {
            return Err((
                format!("Range read returned {} bytes, asked for {len}", bytes.len()),
                true,
            ));
        }
        Ok(bytes.to_vec())
    })
    .await
}

/// The projector type a vision encoder file declares, read off its header by
/// range (#422) — asked before the file is fetched, so a type this build cannot
/// load is never downloaded. Only a ranged answer (206) is read: a server that
/// ignored the range would be sending the whole file.
pub(super) async fn read_projector_type(repo_id: &str, filename: &str) -> Result<String, String> {
    let client = &*HF_META_CLIENT;
    let url = download_url(repo_id, filename)?;
    let end = GGUF_HEADER_PROBE_SIZE - 1;
    let bytes = retry_hf("Range-probe", || async {
        let resp = with_credentials(client.get(&url), Credentials::IfConfigured)
            .header("Range", format!("bytes=0-{end}"))
            .send()
            .await
            .map_err(|e| {
                (
                    format!(
                        "Range probe request failed: {}",
                        crate::http::why_it_failed(&e)
                    ),
                    true,
                )
            })?;
        let status = resp.status();
        if status.as_u16() != 206 {
            let transient = status.is_server_error() || status.as_u16() == 429;
            return Err((format!("Range probe returned {status}"), transient));
        }
        resp.bytes()
            .await
            .map_err(|e| (format!("Failed to read probe bytes: {e}"), true))
    })
    .await?;
    let ct = candle_core::quantized::gguf_file::Content::read(&mut Cursor::new(&bytes[..]))
        .map_err(|e| {
            format!(
                "Failed to parse the image reader's header: {}",
                crate::inference::split::explain_gguf_parse_error(&e)
            )
        })?;
    Ok(crate::inference::vision::projector_type_named(&ct.metadata))
}

async fn probe(
    repo_id: &str,
    filename: &str,
    shard_size: u64,
    credentials: Credentials,
) -> Result<(GgufFileInfo, bytes::Bytes), String> {
    let head = head_of_upload(repo_id, filename, credentials).await?;
    probe_after_head(repo_id, filename, shard_size, credentials, head).await
}

/// What a HEAD of a file says: its size, and the ETag of the bytes served
/// at the end of the redirect — HuggingFace's CDN names the file's CONTENT
/// there (the same value on every HEAD of one upload, another for any other),
/// so a matching ETag is the upload a probe already read.
struct FileHead {
    url: String,
    bytes: u64,
    etag: Option<String>,
}

/// The HEADs of every file of an upload, in order: one, but for an upload in
/// several files ([`several_files`]).
struct UploadHead(Vec<FileHead>);

impl UploadHead {
    fn bytes(&self) -> u64 {
        self.0.iter().map(|file| file.bytes).sum()
    }

    /// What names the upload's content: every file's own. `None` where one
    /// named none.
    fn etag(&self) -> Option<String> {
        let each: Option<Vec<&str>> = self.0.iter().map(|file| file.etag.as_deref()).collect();
        Some(each?.join(" "))
    }
}

/// Requests made at once for the files of one upload.
const FILES_AT_ONCE: usize = 4;

async fn head_of_upload(
    repo_id: &str,
    filename: &str,
    credentials: Credentials,
) -> Result<UploadHead, String> {
    use futures::StreamExt;
    let names = several_files::file_names(filename)?;
    let mut heads: Vec<Result<FileHead, String>> = futures::stream::iter(names)
        .map(|name| async move { head_of_file(repo_id, &name, credentials).await })
        .buffered(FILES_AT_ONCE)
        .collect()
        .await;
    // A build whose second file its repository keeps once for all of them.
    if let [Ok(_), Err(missing)] = &heads[..] {
        if probe_failure(missing) == ProbeFailure::NoSuchFile {
            if let Some(shared) = super::search::shared_second_file_of(repo_id).await? {
                heads[1] = head_of_file(repo_id, &shared, credentials).await;
            }
        }
    }
    heads.into_iter().collect::<Result<_, _>>().map(UploadHead)
}

async fn head_of_file(
    repo_id: &str,
    filename: &str,
    credentials: Credentials,
) -> Result<FileHead, String> {
    let client = &*HF_META_CLIENT;
    let url = download_url(repo_id, filename)?;
    // HEAD request to get total file size — retry on transient errors.
    retry_hf("HEAD", || async {
        let head_resp = with_credentials(client.head(&url), credentials)
            .send()
            .await
            .map_err(|e| (format!("HEAD request failed: {}", crate::http::why_it_failed(&e)), true))?;
        let status = head_resp.status();
        if !status.is_success() {
            // 5xx / 429 are transient; 4xx (other than 429) are permanent.
            let transient = status.is_server_error() || status.as_u16() == 429;
            // Say what actually happened, in the words of someone adding a
            // model rather than the words of the HTTP layer.
            //
            // HuggingFace answers 401 for a repo that does not exist as well as
            // for one that is private — deliberately, so a probe cannot be used
            // to discover which private repos exist. Passing "401 Unauthorized"
            // straight through therefore tells someone who simply mistyped a
            // name that they need credentials, which is the wrong thing to go
            // and fix. Name both possibilities instead.
            let msg = match status.as_u16() {
                401 | 403 => format!(
                    "{repo_id} could not be read. Either the name is wrong, or the repository is private and needs an access token — HuggingFace answers the same way for both, so check the name first."
                ),
                404 => format!("{repo_id} has no file named {filename}."),
                429 => "HuggingFace is rate-limiting this node; it will retry shortly."
                    .to_string(),
                _ if status.is_server_error() => {
                    format!("HuggingFace returned an error ({status}); it will retry shortly.")
                }
                _ => format!("HuggingFace refused the request for {filename} ({status})."),
            };
            return Err((msg, transient));
        }
        let bytes = head_resp
            .headers()
            .get("content-length")
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.parse::<u64>().ok())
            .ok_or_else(|| ("Server did not return Content-Length".to_string(), false))?;
        let etag = head_resp
            .headers()
            .get(reqwest::header::ETAG)
            .and_then(|v| v.to_str().ok())
            .map(str::to_owned);
        Ok((bytes, etag))
    })
    .await
    .map(|(bytes, etag)| FileHead { url, bytes, etag })
}

/// The first `len` bytes of the file at `url`, or all of a shorter one.
async fn read_start(url: &str, credentials: Credentials, len: u64) -> Result<bytes::Bytes, String> {
    let client = &*HF_META_CLIENT;
    retry_hf("Range-probe", || async {
        let probe_resp = with_credentials(client.get(url), credentials)
            .header("Range", format!("bytes=0-{}", len.saturating_sub(1)))
            .send()
            .await
            .map_err(|e| {
                (
                    format!(
                        "Range probe request failed: {}",
                        crate::http::why_it_failed(&e)
                    ),
                    true,
                )
            })?;
        // 206 Partial Content means Range requests are supported
        let status = probe_resp.status();
        if status.as_u16() != 206 && !status.is_success() {
            let transient = status.is_server_error() || status.as_u16() == 429;
            return Err((
                format!("Range probe returned {status} (server may not support Range requests)"),
                transient,
            ));
        }
        probe_resp
            .bytes()
            .await
            .map_err(|e| (format!("Failed to read probe bytes: {e}"), true))
    })
    .await
}

/// What is read of a later file of an upload in several. The first says
/// everything about the model; the others list their tensors, some 70 bytes
/// each, and no model has 15,000.
const LATER_PIECE_READ: u64 = 1024 * 1024;

/// The size of the upload `head` names and the bytes it begins with — for one
/// in several files, those of the file they are read as
/// ([`several_files::join`]), whose places are kept for the ranges to come.
async fn read_header(
    repo_id: &str,
    filename: &str,
    credentials: Credentials,
    head: UploadHead,
) -> Result<(u64, bytes::Bytes), String> {
    use futures::{StreamExt, TryStreamExt};
    use several_files::{ReadPiece, Unjoined};
    if head.0.iter().any(|file| file.bytes == 0) {
        return Err("Server returned Content-Length: 0 (empty file)".to_string());
    }
    if let [file] = &head.0[..] {
        let len = GGUF_HEADER_PROBE_SIZE.min(file.bytes);
        return Ok((file.bytes, read_start(&file.url, credentials, len).await?));
    }
    let pieces: Vec<ReadPiece> = futures::stream::iter(head.0.into_iter().enumerate())
        .map(|(i, file)| async move {
            let most = if i == 0 {
                GGUF_HEADER_PROBE_SIZE
            } else {
                LATER_PIECE_READ
            };
            let start = read_start(&file.url, credentials, most.min(file.bytes)).await?;
            Ok::<_, String>(ReadPiece {
                url: file.url,
                bytes: file.bytes,
                start,
            })
        })
        .buffered(FILES_AT_ONCE)
        .try_collect()
        .await?;
    match several_files::join(&pieces) {
        Ok(joined) => {
            several_files::remember(repo_id, filename, joined.files);
            Ok((joined.total, joined.header.into()))
        }
        Err(Unjoined::CutShort(i)) => Err(format!(
            "{}: the header of file {} is longer than any model's",
            several_files::NO_ONE_MODEL,
            i + 1
        )),
        Err(Unjoined::Never(why)) => Err(why),
    }
}

/// Where the bytes of an upload are fetched: known at once for one file, and
/// for one in several from the last probe of it here, or from one made now.
pub(super) async fn files_of(
    repo_id: &str,
    filename: &str,
    credentials: Credentials,
) -> Result<std::sync::Arc<UploadFiles>, String> {
    if let Some(files) = several_files::known_files(repo_id, filename)? {
        return Ok(files);
    }
    let head = head_of_upload(repo_id, filename, credentials).await?;
    read_header(repo_id, filename, credentials, head).await?;
    several_files::known_files(repo_id, filename)?
        .ok_or_else(|| format!("The files of {filename} could not be placed"))
}

/// The probe's read and parse of the header, once the HEADs gave the sizes.
async fn probe_after_head(
    repo_id: &str,
    filename: &str,
    shard_size: u64,
    credentials: Credentials,
    head: UploadHead,
) -> Result<(GgufFileInfo, bytes::Bytes), String> {
    let (total_size, probe_bytes) = read_header(repo_id, filename, credentials, head).await?;

    // Parse the GGUF header to get tensor_data_offset and tensor metadata
    let mut cursor = Cursor::new(&probe_bytes[..]);
    let ct = candle_core::quantized::gguf_file::Content::read(&mut cursor).map_err(|e| {
        format!(
            "Failed to parse GGUF header from probe: {}",
            crate::inference::split::explain_gguf_parse_error(&e)
        )
    })?;

    let header_size = ct.tensor_data_offset;

    // Build GgufTensorMeta from the parsed GGUF content
    let tensor_meta = build_tensor_meta_from_content(&ct)
        .map_err(|e| format!("Failed to extract tensor metadata from probe: {e}"))?;

    let shard_count = total_size.div_ceil(shard_size).max(1) as u32;
    let layouts = crate::inference::split::compute_layer_shard_layouts(&tensor_meta, shard_count);

    tracing::info!(
        repo = %repo_id,
        file = %filename,
        total_size,
        header_size,
        shard_count = layouts.len(),
        shard_size_mb = shard_size / (1024 * 1024),
        "Probed remote GGUF file"
    );

    Ok((
        GgufFileInfo {
            total_size,
            header_size,
            tensor_meta,
            layouts,
        },
        probe_bytes,
    ))
}

/// Build `GgufTensorMeta` from a pre-parsed candle `Content`.
/// Thin adapter over `GgufTensorMeta::from_content` (`inference::split::gguf_meta`) that maps `SwarmError`
/// to `String` for the HF-download error channel.
fn build_tensor_meta_from_content(
    ct: &candle_core::quantized::gguf_file::Content,
) -> Result<crate::inference::split::GgufTensorMeta, String> {
    crate::inference::split::GgufTensorMeta::from_content(ct).map_err(|e| e.to_string())
}

/// Download the GGUF header (metadata + tensor info table) from a remote GGUF file.
///
/// Returns the path to the saved `gguf_header.bin` file.
/// Write `data` atomically to `dest_dir/filename` by staging to a `.tmp`
/// sibling and renaming into place. Runs the blocking I/O on a dedicated
/// tokio worker thread so the async runtime isn't stalled.
async fn atomic_write_blocking(
    dest_dir: std::path::PathBuf,
    filename: &'static str,
    data: Vec<u8>,
) -> Result<std::path::PathBuf, String> {
    let filename = filename.to_string();
    tokio::task::spawn_blocking(move || -> Result<std::path::PathBuf, String> {
        std::fs::create_dir_all(&dest_dir).map_err(|e| format!("Failed to create dir: {e}"))?;
        let dest_path = dest_dir.join(&filename);
        let tmp_path = dest_dir.join(format!("{filename}.tmp"));
        std::fs::write(&tmp_path, &data)
            .map_err(|e| format!("Failed to write {filename}.tmp: {e}"))?;
        std::fs::rename(&tmp_path, &dest_path)
            .map_err(|e| format!("Failed to rename {filename}: {e}"))?;
        Ok(dest_path)
    })
    .await
    .map_err(|e| format!("spawn_blocking: {e}"))?
}

pub async fn download_gguf_header(
    repo_id: &str,
    filename: &str,
    dest_dir: &std::path::Path,
    header_size: u64,
) -> Result<std::path::PathBuf, String> {
    if header_size == 0 {
        return Err("header_size is 0 — invalid GGUF metadata".to_string());
    }
    let header_bytes = if several_files::file_names(filename)?.len() > 1 {
        let credentials = Credentials::IfConfigured;
        let head = head_of_upload(repo_id, filename, credentials).await?;
        let (_, header) = read_header(repo_id, filename, credentials, head).await?;
        if header.len() as u64 != header_size {
            return Err("The files of this upload changed while it was fetched".to_string());
        }
        header
    } else {
        header_of_one_file(repo_id, filename, header_size).await?
    };

    let dest_path = atomic_write_blocking(
        dest_dir.to_path_buf(),
        crate::model::shard::HEADER_FILENAME,
        header_bytes.to_vec(),
    )
    .await?;

    tracing::info!(
        size = header_bytes.len(),
        path = %dest_path.display(),
        "Downloaded GGUF header from HuggingFace"
    );

    Ok(dest_path)
}

async fn header_of_one_file(
    repo_id: &str,
    filename: &str,
    header_size: u64,
) -> Result<bytes::Bytes, String> {
    let url = download_url(repo_id, filename)?;
    let resp = hf_headers(HF_DOWNLOAD_CLIENT.get(&url))
        .header("Range", format!("bytes=0-{}", header_size - 1))
        .send()
        .await
        .map_err(|e| format!("Header download failed: {}", crate::http::why_it_failed(&e)))?;
    if resp.status().as_u16() != 206 && !resp.status().is_success() {
        return Err(format!("Header download returned {}", resp.status()));
    }
    resp.bytes()
        .await
        .map_err(|e| format!("Failed to read header bytes: {e}"))
}

/// Stream `body` into `dest_dir/filename` through a `.tmp` sibling, refusing a
/// body longer or shorter than `expected`. Nothing is buffered whole: a Gemma's
/// tied head (0.8-1.2 GB) was held in memory TWICE here until 2026-12-14 (the
/// reply, then a copy for the write). Synced before the rename (#217), and the
/// staging file goes on every failure (`StagingFile`) — the same shape as
/// `download::download_vision_encoder`'s loop.
async fn stream_to_file_atomically<S, B, E>(
    mut body: S,
    dest_dir: &std::path::Path,
    filename: &str,
    expected: u64,
) -> Result<std::path::PathBuf, String>
where
    S: futures::Stream<Item = Result<B, E>> + Unpin,
    B: AsRef<[u8]>,
    E: std::fmt::Display,
{
    use futures::StreamExt;
    use tokio::io::AsyncWriteExt;
    tokio::fs::create_dir_all(dest_dir)
        .await
        .map_err(|e| format!("Failed to create dir: {e}"))?;
    let dest = dest_dir.join(filename);
    let tmp = dest_dir.join(format!("{filename}.tmp"));
    // Declared before the file, so it drops after it.
    let staging = super::download::StagingFile::new(tmp.clone());
    let mut file = tokio::fs::File::create(&tmp)
        .await
        .map_err(|e| format!("cannot create {filename}.tmp: {e}"))?;
    let mut received: u64 = 0;
    while let Some(chunk) = body.next().await {
        let chunk = chunk.map_err(|e| format!("cannot read bytes: {e}"))?;
        let chunk = chunk.as_ref();
        received = received.saturating_add(chunk.len() as u64);
        if received > expected {
            return Err(format!("longer than the {expected} bytes asked for"));
        }
        file.write_all(chunk)
            .await
            .map_err(|e| format!("cannot write {filename}.tmp: {e}"))?;
    }
    if received != expected {
        return Err(format!("got {received} bytes, expected {expected}"));
    }
    file.sync_all()
        .await
        .map_err(|e| format!("cannot sync {filename}.tmp: {e}"))?;
    drop(file);
    tokio::fs::rename(&tmp, &dest)
        .await
        .map_err(|e| format!("cannot rename {filename}: {e}"))?;
    staging.landed();
    Ok(dest)
}

/// Fetch the side files the parts `held` of this model read
/// (`GgufTensorMeta::side_files_for`: the tied output head, the RoPE frequency
/// factors) by byte range, so a node that holds no part 0 can still load its
/// layers. Each is its own ranged GET into its own file, written atomically;
/// one already on disk is skipped. `upload_bytes` is the size of the file the
/// tensor table describes.
///
/// `held` is REQUIRED, the parts about to land with it: a caller that did not
/// say fetched an 826 MB output head beside every middle part (#673).
///
/// One failure does not stop the others; every failure is in the `Err`.
pub async fn download_sidecar_tensors(
    repo_id: &str,
    filename: &str,
    dest_dir: &std::path::Path,
    tensor_meta: &crate::inference::split::GgufTensorMeta,
    held: crate::inference::split::HeldParts,
    upload_bytes: u64,
) -> Result<(), String> {
    let mut failures = Vec::new();
    for spec in tensor_meta.side_files_for(held) {
        // Already here: the tied head can be hundreds of MB, and a restart
        // must not fetch it again because the OTHER sidecar was missing.
        if dest_dir.join(spec.filename).exists() {
            continue;
        }
        let at = (
            tensor_meta
                .tensor_data_offset
                .checked_add(spec.location.offset),
            spec.location.size,
        );
        let fetched = match at {
            (Some(offset), size) if size > 0 => {
                let source = (repo_id, filename, upload_bytes);
                download_side_file(source, dest_dir, spec.filename, (offset, size)).await
            }
            _ => Err("its place in the file makes no sense".to_string()),
        };
        if let Err(e) = fetched {
            failures.push(format!("{}: {e}", spec.what));
        }
    }
    if failures.is_empty() {
        Ok(())
    } else {
        Err(failures.join("; "))
    }
}

/// One side file: the `size` bytes at `offset` of `source` — the repository,
/// its file and that file's size — into `dest_dir/name`.
///
/// A source of ANOTHER size is another upload, whose bytes there are other
/// weights, and is refused before a byte is kept: the size is read off the
/// ranged answer itself (`Content-Range`), so no probe comes first.
pub(crate) async fn download_side_file(
    (repo_id, filename, upload_bytes): (&str, &str, u64),
    dest_dir: &std::path::Path,
    name: &str,
    (offset, size): (u64, u64),
) -> Result<(), String> {
    let another = |bytes: u64| {
        format!("it is another upload than the parts here ({bytes} bytes, not {upload_bytes})")
    };
    let files = files_of(repo_id, filename, Credentials::IfConfigured).await?;
    if let Some(total) = files.total().filter(|&total| total != upload_bytes) {
        return Err(another(total));
    }
    let place = files.place(offset, size)?;
    let offset = place.at;
    let end = size
        .checked_sub(1)
        .and_then(|last| offset.checked_add(last))
        .ok_or("it lies past any file")?;
    tracing::info!(
        repo = %repo_id,
        file = name,
        size_kb = size / 1024,
        "Downloading a sidecar tensor by byte range"
    );
    let resp = hf_headers(HF_DOWNLOAD_CLIENT.get(place.url))
        .header("Range", format!("bytes={offset}-{end}"))
        .send()
        .await
        .map_err(|e| format!("download failed: {}", crate::http::why_it_failed(&e)))?;
    if resp.status().as_u16() != 206 {
        return Err(format!("download returned {}", resp.status()));
    }
    let of = resp
        .headers()
        .get(reqwest::header::CONTENT_RANGE)
        .and_then(|v| v.to_str().ok())
        .and_then(content_range_total);
    let file_bytes = place.file_bytes.unwrap_or(upload_bytes);
    if let Some(bytes) = of.filter(|&bytes| bytes != file_bytes) {
        return Err(another(bytes));
    }
    let path = stream_to_file_atomically(resp.bytes_stream(), dest_dir, name, size).await?;
    tracing::info!(path = %path.display(), "Downloaded a sidecar tensor from HuggingFace");
    Ok(())
}

/// The whole file's size, off a ranged answer's `bytes 0-99/1234`. `None`
/// where the server does not say (`*`).
fn content_range_total(value: &str) -> Option<u64> {
    value.rsplit_once('/')?.1.trim().parse().ok()
}

#[cfg(test)]
mod parts_probe_tests {
    use super::*;
    use std::sync::Arc;

    /// The size of the whole file is read off the ranged answer, so a side file
    /// of another upload is refused before a byte of it is kept (#673).
    #[test]
    fn the_whole_files_size_is_read_off_a_ranged_answer() {
        assert_eq!(content_range_total("bytes 0-99/1234"), Some(1234));
        assert_eq!(content_range_total("bytes 0-99/*"), None);
        assert_eq!(content_range_total("bytes"), None);
    }

    fn probe_of(total_size: u64) -> Arc<PartsProbe> {
        let tensor_meta = serde_json::from_value(serde_json::json!({
            "tensors": {}, "tensor_data_offset": 8, "head_count": 1, "head_count_kv": 1,
            "block_count": 1, "embedding_length": 8, "head_dim": 8, "rope_dim": 8,
            "rope_freq_base": 10000.0, "rms_norm_eps": 1e-5, "expert_count": 0,
            "expert_used_count": 0, "architecture": "llama", "context_length": 2048,
            "pooling_type": 0, "shared_kv_layers": 0
        }))
        .expect("a tensor table");
        Arc::new(PartsProbe {
            info: GgufFileInfo {
                total_size,
                header_size: 8,
                tensor_meta,
                layouts: Vec::new(),
            },
            header_digest: None,
        })
    }

    fn kept(etag: &str, total_size: u64, probe: &Arc<PartsProbe>) -> KeptProbe {
        KeptProbe {
            etag: etag.to_string(),
            total_size,
            probe: probe.clone(),
            kept_at: std::time::Instant::now(),
        }
    }

    fn key(n: u64) -> ProbeKey {
        (
            "someone/model-GGUF".to_string(),
            "model.gguf".to_string(),
            n,
        )
    }

    /// A part is cut by a kept probe only while the HEAD names the upload that
    /// probe read: another ETag or size is another upload, probed afresh.
    #[test]
    fn a_kept_probe_answers_only_the_upload_it_read() {
        let probes = dashmap::DashMap::new();
        let read = probe_of(1_000);
        keep_probe_in(&probes, key(1), kept("\"a\"", 1_000, &read));
        let again = kept_probe_in(&probes, &key(1), "\"a\"", 1_000);
        assert!(again.is_some_and(|p| Arc::ptr_eq(&p, &read)));
        assert!(kept_probe_in(&probes, &key(1), "\"b\"", 1_000).is_none());
        assert!(kept_probe_in(&probes, &key(1), "\"a\"", 1_001).is_none());
        assert!(kept_probe_in(&probes, &key(2), "\"a\"", 1_000).is_none());
    }

    /// The store keeps the latest uploads, the oldest let go first.
    #[test]
    fn the_oldest_kept_probe_goes_first() {
        let probes = dashmap::DashMap::new();
        let read = probe_of(1);
        for n in 0..=PARTS_PROBES_KEPT as u64 {
            keep_probe_in(&probes, key(n), kept("\"e\"", 1, &read));
        }
        assert_eq!(probes.len(), PARTS_PROBES_KEPT);
        assert!(!probes.contains_key(&key(0)));
        assert!(probes.contains_key(&key(PARTS_PROBES_KEPT as u64)));
    }

    /// A header already here as this upload's is not fetched again; any other
    /// is (an unfetchable name fails before a request, so `Err` = it tried).
    #[tokio::test]
    async fn a_header_already_here_is_not_fetched_again() {
        let dir = tempfile::tempdir().expect("a directory");
        let header = b"GGUF and the rest of this upload's header";
        std::fs::write(
            dir.path().join(crate::model::shard::HEADER_FILENAME),
            header,
        )
        .expect("a header");
        let this_upload = *blake3::hash(header).as_bytes();
        let another = *blake3::hash(b"another upload's header").as_bytes();
        let fetch = |digest| ensure_gguf_header("not a repo", "x.gguf", dir.path(), 41, digest);
        assert_eq!(fetch(Some(this_upload)).await, Ok(()));
        assert!(fetch(Some(another)).await.is_err());
        assert!(fetch(None).await.is_err());
    }
}

#[cfg(test)]
mod hf_failure_level_tests {
    use super::{hf_failure_log_level, probe_failure_is_user_fixable};
    use crate::error::FailureLevel;

    /// `ERROR` in this log means "this node is broken". A repo name with a typo
    /// in it is not that, and every HuggingFace download failure was logged at
    /// that level regardless of cause — the same mistake `failure_log_level`
    /// exists to prevent on the typed surfaces (gotcha #316).
    #[test]
    fn a_typo_in_a_repo_name_is_not_this_node_malfunctioning() {
        let typo = "repo 'meta-llama/Llama-9' could not be read. Either the name is wrong \
                    or it is gated";
        assert!(probe_failure_is_user_fixable(typo));
        assert_eq!(hf_failure_log_level(typo), FailureLevel::Info);

        let missing_file = "repo has no file named model-q4.gguf";
        assert_eq!(hf_failure_log_level(missing_file), FailureLevel::Info);
    }

    /// An outage or a rate limit is real and worth seeing, but it is not this
    /// node's fault either — so it is a warning, never an error.
    #[test]
    fn an_upstream_failure_is_a_warning_not_an_error() {
        for msg in [
            "HTTP 429 Too Many Requests",
            "connection timed out after 30s",
            "HTTP 503 from huggingface.co",
        ] {
            assert!(!probe_failure_is_user_fixable(msg));
            assert_eq!(hf_failure_log_level(msg), FailureLevel::Warn, "{msg}");
        }
    }

    /// A file whose header names a quantization this engine cannot read —
    /// worded by the parser's own explanation, as the probe reports it — is
    /// the file's fault: asking again can never work, so the dashboard
    /// answers 400 and the popular list moves to another upload. Read as
    /// HuggingFace's trouble, it was a 502 and a daily retry.
    #[test]
    fn a_file_in_an_unreadable_quantization_is_the_files_fault() {
        use super::{probe_failure, ProbeFailure};
        let parse = candle_core::Error::Msg("unknown dtype for tensor 34".into());
        let as_probed = format!(
            "Failed to parse GGUF header from probe: {}",
            crate::inference::split::explain_gguf_parse_error(&parse)
        );
        assert_eq!(probe_failure(&as_probed), ProbeFailure::UnreadableFile);
        assert!(probe_failure_is_user_fixable(&as_probed));
        assert_eq!(
            probe_failure("repo has no file named model-q4.gguf"),
            ProbeFailure::NoSuchFile
        );
        assert_eq!(
            probe_failure("HTTP 429 Too Many Requests"),
            ProbeFailure::Upstream
        );
    }
}

#[cfg(test)]
mod sidecar_stream_tests {
    use super::stream_to_file_atomically;

    fn body(chunks: &[&[u8]]) -> impl futures::Stream<Item = Result<Vec<u8>, String>> + Unpin {
        futures::stream::iter(chunks.iter().map(|c| Ok(c.to_vec())).collect::<Vec<_>>())
    }

    /// The bytes land whole, chunk by chunk, and the staging file is renamed away.
    #[tokio::test]
    async fn a_streamed_sidecar_lands_whole_through_its_staging_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = stream_to_file_atomically(body(&[b"abc", b"defg"]), dir.path(), "s.bin", 7)
            .await
            .unwrap();
        assert_eq!(std::fs::read(path).unwrap(), b"abcdefg");
        assert!(!dir.path().join("s.bin.tmp").exists());
    }

    /// A reply longer than asked for is refused at the first byte past it, and
    /// a short one at its end; neither leaves a file the `exists()` skip would
    /// then keep for good.
    #[tokio::test]
    async fn a_streamed_sidecar_of_the_wrong_length_leaves_nothing() {
        for (chunks, want) in [
            (&[&b"abcd"[..], &b"efgh"[..]][..], "longer than"),
            (&[&b"abc"[..]][..], "got 3 bytes"),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let err = stream_to_file_atomically(body(chunks), dir.path(), "s.bin", 7)
                .await
                .unwrap_err();
            assert!(err.contains(want), "{err}");
            assert!(!dir.path().join("s.bin").exists());
            assert!(!dir.path().join("s.bin.tmp").exists());
        }
    }
}
