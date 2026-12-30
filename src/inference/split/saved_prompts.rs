//! The prompt cache's disk tier (FUTURE_WORK #605): the owner's saved prompt,
//! written to this computer's disk when the conversation PAUSES, and read back
//! when a later turn finds no copy in memory — after the worker that held it
//! was retired (the idle unload, `auto_manage.idle_unload_secs`, 300 s, retires
//! card AND processor workers alike), memory needed its room (#470), or the
//! node restarted into an update. Without it the next turn re-reads its whole
//! prompt: an OpenClaw turn of 7,614 tokens took 63 s on a 1B processor model,
//! and 0.75 s from a saved prompt (2026-12-14, `~/swarmllm-gate/n1214/claw_default`).
//!
//! Prior art (FUTURE_WORK #470 read vLLM's OffloadingConnector, LMCache, SGLang's
//! HiCache and llama.cpp on 2026-11-17; the rest 2026-12-14): llama.cpp's server
//! writes a slot to a file only when asked (`--slot-save-path`,
//! `POST /slots/{id}?action=save`) and keeps its automatic prompt cache in host
//! RAM (`--cache-ram`, 8 GiB), lost with the process; a disk tier for it
//! (ggml-org/llama.cpp#20697) was closed unbuilt, and Ollama's
//! (ollama/ollama#17247) is open. Unsloth (unslothai/unsloth#7204) saves the
//! slot before an idle unload and restores it at the reload, keyed by the GGUF's
//! path and mtime, capped at 10 GB, refusing a model changed since; LMCache and
//! HiCache key stored chunks by model and a prefix hash; erllama checks each slab
//! with a trailing checksum. Taken: a strict key (the model's header bytes, its
//! layer range, each layer's element type, the format version), a file written
//! under a temporary name, synced and renamed, checked whole by a blake3
//! trailer, a byte cap, an age limit and a minimum length, and every failure
//! read as a miss (the prompt is read as it would have been). Not taken: a write
//! at the worker's retirement — this daemon ends a worker without waiting
//! (`kill_on_drop`), and a crash or an update gives no notice at all — so the
//! write is at the conversation's pause, off the serving path (a message
//! arriving stops it between layers).
//!
//! Only the owner's own conversations are written (`KvCacheStore::serves_the_owner`
//! at the save) and only the owner's requests read them back: a prompt this
//! node read for someone else never reaches its disk. Off with
//! `inference.prefix_cache_on_disk = false` or `inference.privacy_mode = true`
//! (`InferenceConfig::writes_saved_prompts_to_disk`; the worker then deletes
//! what is there) or `SWARMLLM_SAVED_PROMPTS=0` (the A/B, which leaves it).

use std::collections::HashMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};

use candle_core::{DType, Device, Tensor};

use super::prefix_cache::{narrow_snapshot, narrow_snapshot_as, KvSnapshot, SnapshotSegment};

/// How long a conversation pauses before its saved prompt is written: longer
/// than an agent's tool call between two turns usually takes, well inside the
/// idle unload that retires the worker holding it. A message arriving while it
/// writes stops the write (each layer asks), and the next pause starts again.
pub(crate) const PAUSE_BEFORE_WRITING: Duration = Duration::from_secs(30);

/// How long a written prompt is kept: a conversation picked up the next day is
/// usually a new one. Older files are deleted at a worker's start and after
/// each write.
pub(crate) const KEPT_FOR: Duration = Duration::from_secs(24 * 60 * 60);

/// The shortest prompt written: below it a processor reads the prompt again in
/// seconds, and a card in a fraction of one.
pub(crate) const DISK_MIN_TOKENS: usize = 512;

/// The most saved prompts kept per model: one for each conversation the owner
/// runs side by side. The byte cap ([`DiskTier::new`]) binds first for
/// long ones.
const MOST_PER_MODEL: usize = 8;

/// Free disk a write leaves behind, at least.
const FREE_SPACE_LEFT: u64 = 4 << 30;

/// A temporary file older than this is a write that never finished (a worker
/// killed mid-write); a younger one may be another worker's, writing now.
const UNFINISHED_AFTER: Duration = Duration::from_secs(600);

const MAGIC: &[u8; 4] = b"SKVD";
const VERSION: u32 = 1;
const SUFFIX: &str = "kvp";
const TRAILER: u64 = 32;

/// The A/B inside one binary: `SWARMLLM_SAVED_PROMPTS=0` writes and reads
/// nothing, and deletes nothing.
pub(crate) fn switched_on_here() -> bool {
    std::env::var("SWARMLLM_SAVED_PROMPTS").as_deref() != Ok("0")
}

/// Where every model's saved prompts live, under the node's data directory.
pub(crate) fn root_in(data_dir: &Path) -> PathBuf {
    data_dir.join("saved_prompts")
}

#[derive(serde::Serialize, serde::Deserialize)]
struct Header {
    model_id: String,
    model_key: String,
    /// blake3 of the model's `gguf_header.bin`: the upload these caches were
    /// computed from. A model fetched again as another upload reads as a miss.
    upload: String,
    /// The position axis of every K and V (`KvSnapshot::dim`).
    dim: usize,
    max_seq_len: usize,
    tokens: Vec<u32>,
    layers: Vec<Option<LayerShapes>>,
    /// Its caller asked to keep it on this computer (#251 (2b)): so is what the
    /// request restored from it saves. A file that does not say was written
    /// before 2026-12-31, and counts as kept.
    #[serde(default = "not_said_is_kept")]
    kept_here: bool,
}

fn not_said_is_kept() -> bool {
    true
}

#[derive(serde::Serialize, serde::Deserialize, PartialEq, Debug)]
struct LayerShapes {
    dtype: String,
    k: Vec<usize>,
    v: Vec<usize>,
}

/// The prompt cache's copy of a save (`PrefixCache::snapshot_of_tokens`):
/// the snapshot, how many of the save's tokens it covers, and whether it is to
/// be kept on this computer.
pub(crate) type SnapshotOf<'a> = &'a dyn Fn(&str, &[u32]) -> Option<(Arc<KvSnapshot>, usize, bool)>;

struct Pending {
    model_id: String,
    model_key: String,
    tokens: Vec<u32>,
}

#[derive(Default)]
struct TierState {
    /// Saves not yet written, oldest first.
    pending: Vec<Pending>,
    /// When the last save was noted, or a write gave way to a message.
    paused_since: Option<Instant>,
    /// Each model's upload (`Header::upload`), as read from the header file
    /// of the length and modified time it records; read again when either
    /// changes. A model with no header file here has no entry — it is then
    /// never written or read, and a header fetched later is seen at once.
    uploads: HashMap<String, KnownUpload>,
}

/// One model's upload and the header file it was read from (`upload_of`).
struct KnownUpload {
    len: u64,
    modified: Option<SystemTime>,
    upload: String,
}

/// What one write came to.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Wrote {
    Written {
        bytes: u64,
    },
    /// A message came: the file was not finished, and nothing was left behind.
    GaveWay,
    Skipped(&'static str),
}

/// The disk tier of one worker's prompt cache.
pub(crate) struct DiskTier {
    root: PathBuf,
    data_dir: PathBuf,
    max_bytes: u64,
    min_tokens: usize,
    state: Mutex<TierState>,
}

impl DiskTier {
    /// The tier under `data_dir`, keeping at most `max_bytes` of saved
    /// prompts per model (0: no byte cap; a longer one keeps its opening) and
    /// none shorter than `min_tokens`.
    /// Deletes what has expired, across every model, before it is used.
    pub(crate) fn new(data_dir: &Path, max_bytes: u64, min_tokens: usize) -> Self {
        let tier = Self {
            root: root_in(data_dir),
            data_dir: data_dir.to_path_buf(),
            max_bytes,
            min_tokens: min_tokens.max(1),
            state: Mutex::default(),
        };
        tier.delete_expired(SystemTime::now());
        tier
    }

    /// Delete every saved prompt of every model: the setting is off.
    pub(crate) fn delete_all(data_dir: &Path) {
        let root = root_in(data_dir);
        if root.exists() {
            if let Err(e) = std::fs::remove_dir_all(&root) {
                tracing::warn!(error = %e, path = %root.display(), "saved prompts: could not delete");
            }
        }
    }

    /// Note that the owner's conversation saved `tokens` to the prompt cache;
    /// it is written once the conversation pauses ([`PAUSE_BEFORE_WRITING`]).
    /// A save that continues an earlier one replaces it.
    pub(crate) fn note_owner_save(&self, model_id: &str, model_key: &str, tokens: &[u32]) {
        if tokens.len() < self.min_tokens {
            return;
        }
        let Ok(mut s) = self.state.lock() else {
            return;
        };
        s.paused_since = Some(Instant::now());
        let same = |p: &Pending| p.model_id == model_id && p.model_key == model_key;
        if s.pending
            .iter()
            .any(|p| same(p) && p.tokens.starts_with(tokens))
        {
            return;
        }
        s.pending
            .retain(|p| !(same(p) && tokens.starts_with(&p.tokens)));
        s.pending.push(Pending {
            model_id: model_id.to_string(),
            model_key: model_key.to_string(),
            tokens: tokens.to_vec(),
        });
        if s.pending.len() > MOST_PER_MODEL {
            s.pending.remove(0);
        }
    }

    /// How long until the pending saves are written; `None` with nothing to
    /// write. Zero once the pause is long enough.
    pub(crate) fn write_due_in(&self) -> Option<Duration> {
        let s = self.state.lock().ok()?;
        if s.pending.is_empty() {
            return None;
        }
        let since = s.paused_since.map_or(PAUSE_BEFORE_WRITING, |t| t.elapsed());
        Some(PAUSE_BEFORE_WRITING.saturating_sub(since))
    }

    /// Write the pending saves, oldest first, while `still_idle` holds.
    /// `snapshot_of` is the prompt cache's copy of a save
    /// (`PrefixCache::snapshot_of_tokens`): the snapshot and how many of the
    /// save's tokens it covers, or `None` once it was let go.
    pub(crate) fn write_pending(&self, snapshot_of: SnapshotOf<'_>, still_idle: &dyn Fn() -> bool) {
        loop {
            let next = {
                let Ok(s) = self.state.lock() else {
                    return;
                };
                s.pending.first().map(|p| Pending {
                    model_id: p.model_id.clone(),
                    model_key: p.model_key.clone(),
                    tokens: p.tokens.clone(),
                })
            };
            let Some(p) = next else {
                return;
            };
            let wrote = self.write_one(&p, snapshot_of, still_idle);
            let Ok(mut s) = self.state.lock() else {
                return;
            };
            if wrote == Wrote::GaveWay {
                s.paused_since = Some(Instant::now());
                return;
            }
            if let Wrote::Skipped(why) = wrote {
                tracing::debug!(tokens = p.tokens.len(), why, "saved prompts: not written");
            }
            if let Some(i) = s
                .pending
                .iter()
                .position(|q| q.model_key == p.model_key && q.tokens == p.tokens)
            {
                s.pending.remove(i);
            }
        }
    }

    fn write_one(
        &self,
        p: &Pending,
        snapshot_of: SnapshotOf<'_>,
        still_idle: &dyn Fn() -> bool,
    ) -> Wrote {
        let Some(upload) = self.upload_of(&p.model_id) else {
            return Wrote::Skipped("the model has no header file here");
        };
        let Some((snap, covered, kept_here)) = snapshot_of(&p.model_key, &p.tokens) else {
            return Wrote::Skipped("the prompt cache no longer holds it");
        };
        // The format holds every position from 0 and attention layers only,
        // as the peer format does (`serialize_snapshot_with_block_size`).
        if !snap.holds_every_position() || snap.carries_recurrent_state() {
            return Wrote::Skipped("a sliding-window or recurrent snapshot");
        }
        let mut tokens = &p.tokens[..covered.min(p.tokens.len())];
        if tokens.len() < self.min_tokens || snap.token_count != tokens.len() {
            return Wrote::Skipped("too short, or not the length saved");
        }
        let sized = |snap: &KvSnapshot| {
            let layers = layer_shapes(snap)?;
            let body = layers
                .iter()
                .flatten()
                .map(|l| layer_bytes(l).unwrap_or(u64::MAX))
                .fold(0u64, u64::saturating_add);
            Some((layers, body))
        };
        let Some((mut layers, mut body)) = sized(&snap) else {
            return Wrote::Skipped("a layer of a type the file does not keep");
        };
        // Memory may hold more of one conversation than the disk does
        // (`InferenceConfig::saved_prompts_mb`): its opening is written.
        let mut snap = snap;
        if self.max_bytes > 0 && body > self.max_bytes {
            let fits = (tokens.len() as u128 * self.max_bytes as u128 / body as u128) as usize;
            if fits < self.min_tokens {
                return Wrote::Skipped("not even its opening fits");
            }
            // A view: `write_tensor` compacts one layer at a time, and the
            // machine may have no room for the whole of it twice (#830).
            let cut = narrow_snapshot_as(&snap, fits, true).ok();
            let Some((cut, sizes)) = cut.and_then(|c| sized(&c).map(|s| (c, s))) else {
                return Wrote::Skipped("it could not be cut to what the disk keeps");
            };
            (layers, body) = sizes;
            tokens = &tokens[..fits];
            snap = std::sync::Arc::new(cut);
        }
        let dir = self.model_dir(&p.model_id, &p.model_key);
        if let Err(e) = make_private_dir(&self.root, &dir) {
            tracing::warn!(error = %e, path = %dir.display(), "saved prompts: no folder");
            return Wrote::Skipped("no folder");
        }
        if crate::model::auto_manage::disk_space_for(&dir)
            .is_some_and(|d| d.free_bytes < body.saturating_add(FREE_SPACE_LEFT))
        {
            return Wrote::Skipped("too little free disk");
        }
        let path = dir.join(format!("{}.{SUFFIX}", tokens_name(tokens)));
        if read_header(&path).is_ok_and(|(h, _)| h.tokens == tokens && (h.kept_here || !kept_here))
        {
            touch(&path);
            return Wrote::Skipped("already written");
        }
        let header = Header {
            model_id: p.model_id.clone(),
            model_key: p.model_key.clone(),
            upload,
            dim: snap.dim,
            max_seq_len: snap.max_seq_len,
            tokens: tokens.to_vec(),
            layers,
            kept_here,
        };
        let started = Instant::now();
        match write_file(&path, &header, &snap, still_idle) {
            Ok(Some(bytes)) => {
                tracing::info!(
                    tokens = tokens.len(),
                    bytes,
                    ms = started.elapsed().as_millis() as u64,
                    "DIAG: saved prompt written to disk"
                );
                self.keep_within_bounds(&dir, &path, tokens);
                Wrote::Written { bytes }
            }
            Ok(None) => Wrote::GaveWay,
            Err(e) => {
                tracing::warn!(error = %e, path = %path.display(), "saved prompts: write failed");
                Wrote::Skipped("the write failed")
            }
        }
    }

    /// The saved prompt sharing the longest opening with `prompt` for this
    /// model and layer range, read back as a snapshot on the processor whose
    /// layers each go back to `layer_devices[i]` at the restore
    /// (`KvSnapshot::restore_to`), narrowed to the shared opening (at most
    /// `prompt.len() - 1`, so the forward has a token to read), with the
    /// file's size and whether it is to be kept on this computer. `None` for a
    /// miss, and for a file that fails a check — which is then deleted.
    pub(crate) fn restore(
        &self,
        model_id: &str,
        model_key: &str,
        prompt: &[u32],
        layer_devices: &[Device],
    ) -> Option<(Arc<KvSnapshot>, u64, bool)> {
        let usable = prompt.len().checked_sub(1)?;
        if usable < self.min_tokens {
            return None;
        }
        let dir = self.model_dir(model_id, model_key);
        let entries = std::fs::read_dir(&dir).ok()?;
        let upload = self.upload_of(model_id)?;
        let mut best: Option<(usize, PathBuf)> = None;
        for path in entries.flatten().map(|e| e.path()) {
            if path.extension().and_then(|e| e.to_str()) != Some(SUFFIX) {
                continue;
            }
            let Ok((h, _)) = read_header(&path) else {
                continue;
            };
            if h.model_id != model_id || h.model_key != model_key || h.upload != upload {
                continue;
            }
            let shared = common_opening(&h.tokens, prompt).min(usable);
            if shared >= self.min_tokens && best.as_ref().is_none_or(|(n, _)| shared > *n) {
                best = Some((shared, path));
            }
        }
        let (shared, path) = best?;
        let read = read_file(&path).and_then(|(h, layers, bytes)| {
            let snap = snapshot_from(&h, layers, layer_devices)?;
            let snap = if shared < snap.token_count {
                narrow_snapshot(&snap, shared).map_err(|e| e.to_string())?
            } else {
                snap
            };
            Ok((snap, bytes, h.kept_here))
        });
        match read {
            Ok((snap, bytes, kept_here)) => {
                touch(&path);
                Some((Arc::new(snap), bytes, kept_here))
            }
            Err(why) => {
                tracing::warn!(
                    path = %path.display(), %why,
                    "saved prompts: a saved prompt failed its check — deleted, the prompt is \
                     read in full"
                );
                let _ = std::fs::remove_file(&path);
                None
            }
        }
    }

    fn model_dir(&self, model_id: &str, model_key: &str) -> PathBuf {
        let key = blake3::hash(format!("{model_id}\0{model_key}").as_bytes());
        self.root.join(hex_of(&key.as_bytes()[..16]))
    }

    /// The upload this node holds of `model_id`, by its header file. Checked
    /// against the file on every call: a header replaced while the node runs —
    /// the model moved to another upload (`model::canonical`, #776) — must not
    /// let a prompt saved under the old one be restored onto the new weights,
    /// and a header that arrives after the first question must be seen.
    fn upload_of(&self, model_id: &str) -> Option<String> {
        let header = crate::model::shard::model_dir(&self.data_dir, model_id)
            .join(crate::model::shard::HEADER_FILENAME);
        let meta = std::fs::metadata(&header).ok()?;
        let (len, modified) = (meta.len(), meta.modified().ok());
        let mut s = self.state.lock().ok()?;
        if let Some(known) = s
            .uploads
            .get(model_id)
            .filter(|k| k.len == len && k.modified == modified)
        {
            return Some(known.upload.clone());
        }
        let upload = blake3::hash(&std::fs::read(&header).ok()?)
            .to_hex()
            .to_string();
        s.uploads.insert(
            model_id.to_string(),
            KnownUpload {
                len,
                modified,
                upload: upload.clone(),
            },
        );
        Some(upload)
    }

    /// After writing `kept` (`tokens`): delete the files it continues, then
    /// the oldest past [`MOST_PER_MODEL`] or the byte cap — never `kept`.
    fn keep_within_bounds(&self, dir: &Path, kept: &Path, tokens: &[u32]) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        let mut others: Vec<(SystemTime, u64, PathBuf)> = Vec::new();
        for path in entries.flatten().map(|e| e.path()) {
            if path == kept || path.extension().and_then(|e| e.to_str()) != Some(SUFFIX) {
                continue;
            }
            match read_header(&path) {
                Ok((h, _)) if tokens.starts_with(&h.tokens) => {
                    let _ = std::fs::remove_file(&path);
                }
                Ok(_) => {
                    let meta = std::fs::metadata(&path).ok();
                    let at = meta.as_ref().and_then(|m| m.modified().ok());
                    let len = meta.map_or(0, |m| m.len());
                    others.push((at.unwrap_or(SystemTime::UNIX_EPOCH), len, path));
                }
                Err(_) => {
                    let _ = std::fs::remove_file(&path);
                }
            }
        }
        others.sort_by_key(|o| std::cmp::Reverse(o.0));
        let mut bytes = std::fs::metadata(kept).map_or(0, |m| m.len());
        let mut count = 1usize;
        for (_, len, path) in others {
            bytes = bytes.saturating_add(len);
            count += 1;
            if count > MOST_PER_MODEL || (self.max_bytes > 0 && bytes > self.max_bytes) {
                let _ = std::fs::remove_file(&path);
            }
        }
        self.delete_expired(SystemTime::now());
    }

    /// Delete, across every model, saved prompts unused for [`KEPT_FOR`] and
    /// temporary files a killed worker left. A time in the future reads as
    /// age 0 — kept (gotcha #192: `duration_since` fails on one).
    fn delete_expired(&self, now: SystemTime) {
        let Ok(models) = std::fs::read_dir(&self.root) else {
            return;
        };
        for dir in models.flatten().map(|e| e.path()).filter(|p| p.is_dir()) {
            let Ok(files) = std::fs::read_dir(&dir) else {
                continue;
            };
            for path in files.flatten().map(|e| e.path()) {
                let age = std::fs::metadata(&path)
                    .and_then(|m| m.modified())
                    .ok()
                    .and_then(|t| now.duration_since(t).ok())
                    .unwrap_or_default();
                let unfinished = path.to_string_lossy().ends_with(".tmp");
                if (unfinished && age > UNFINISHED_AFTER) || (!unfinished && age > KEPT_FOR) {
                    let _ = std::fs::remove_file(&path);
                }
            }
            // Only an empty folder goes, and only one left alone a while: a
            // save makes its model's folder before its file, so a folder just
            // made is empty until then, and another worker's pass removing it
            // dropped that save (the .346 review).
            let left_alone = std::fs::metadata(&dir)
                .and_then(|m| m.modified())
                .ok()
                .and_then(|t| now.duration_since(t).ok())
                .unwrap_or_default();
            if left_alone > UNFINISHED_AFTER {
                let _ = std::fs::remove_dir(&dir);
            }
        }
    }
}

fn hex_of(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn tokens_name(tokens: &[u32]) -> String {
    let mut h = blake3::Hasher::new();
    for t in tokens {
        h.update(&t.to_le_bytes());
    }
    hex_of(&h.finalize().as_bytes()[..16])
}

fn common_opening(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

fn touch(path: &Path) {
    if let Ok(f) = std::fs::File::options().append(true).open(path) {
        let _ = f.set_modified(SystemTime::now());
    }
}

/// The folder, readable by this account only: what it holds is computed from
/// the owner's conversations.
fn make_private_dir(root: &Path, dir: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        for d in [root, dir] {
            std::fs::set_permissions(d, std::fs::Permissions::from_mode(0o700))?;
        }
    }
    #[cfg(not(unix))]
    let _ = root;
    Ok(())
}

fn dtype_name(dtype: DType) -> Option<&'static str> {
    match dtype {
        DType::F16 => Some("f16"),
        DType::BF16 => Some("bf16"),
        DType::F32 => Some("f32"),
        // The 8-bit cache's rows (#606), kept byte for byte.
        DType::U8 => Some("q8"),
        _ => None,
    }
}

fn dtype_of(name: &str) -> Option<DType> {
    match name {
        "f16" => Some(DType::F16),
        "bf16" => Some(DType::BF16),
        "f32" => Some(DType::F32),
        "q8" => Some(DType::U8),
        _ => None,
    }
}

/// Each layer's joined K and V shapes and element type, as the file records
/// them; `None` when a layer keeps a type the file does not.
fn layer_shapes(snap: &KvSnapshot) -> Option<Vec<Option<LayerShapes>>> {
    let mut out = Vec::with_capacity(snap.layer_count());
    for i in 0..snap.layer_count() {
        let Some(parts) = snap.layer_parts(i) else {
            out.push(None);
            continue;
        };
        let (k0, v0) = parts.first()?;
        let dtype = dtype_name(k0.dtype()).filter(|_| v0.dtype() == k0.dtype())?;
        let held = parts
            .iter()
            .try_fold(0usize, |n, (k, _)| Some(n + k.dim(snap.dim).ok()?))?;
        let mut k = k0.dims().to_vec();
        let mut v = v0.dims().to_vec();
        *k.get_mut(snap.dim)? = held;
        *v.get_mut(snap.dim)? = held;
        out.push(Some(LayerShapes {
            dtype: dtype.to_string(),
            k,
            v,
        }));
    }
    Some(out)
}

/// One layer's bytes (K then V) in the file, checked.
fn layer_bytes(l: &LayerShapes) -> Option<u64> {
    let size = dtype_of(&l.dtype)?.size_in_bytes() as u64;
    let count = |dims: &[usize]| {
        dims.iter()
            .try_fold(1u64, |n, &d| n.checked_mul(u64::try_from(d).ok()?))
    };
    count(&l.k)?
        .checked_mul(size)?
        .checked_add(count(&l.v)?.checked_mul(size)?)
}

/// Everything written or read passes through the hash that ends the file.
struct Hashing<T> {
    inner: T,
    hasher: blake3::Hasher,
}

impl<W: Write> Write for Hashing<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.hasher.update(&buf[..n]);
        Ok(n)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

impl<R: Read> Read for Hashing<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.hasher.update(&buf[..n]);
        Ok(n)
    }
}

fn io_error(e: impl std::fmt::Display) -> std::io::Error {
    std::io::Error::other(e.to_string())
}

/// Write `snap` to `path` under a temporary name, synced, then renamed. Asks
/// `still_idle` before each layer: `Ok(None)` when it said no, with the
/// temporary file removed. `Ok(Some(bytes))` once the file is in place.
fn write_file(
    path: &Path,
    header: &Header,
    snap: &KvSnapshot,
    still_idle: &dyn Fn() -> bool,
) -> std::io::Result<Option<u64>> {
    let tmp = path.with_extension(format!("{SUFFIX}.tmp"));
    let written = (|| -> std::io::Result<Option<u64>> {
        let file = std::fs::File::create(&tmp)?;
        let mut out = Hashing {
            inner: std::io::BufWriter::with_capacity(8 << 20, file),
            hasher: blake3::Hasher::new(),
        };
        let head = serde_json::to_vec(header).map_err(io_error)?;
        out.write_all(MAGIC)?;
        out.write_all(&VERSION.to_le_bytes())?;
        out.write_all(&(head.len() as u64).to_le_bytes())?;
        out.write_all(&head)?;
        for (i, shapes) in header.layers.iter().enumerate() {
            if !still_idle() {
                return Ok(None);
            }
            let Some(shapes) = shapes else {
                continue;
            };
            let Some((k, v)) = snap.joined_layer(i).map_err(io_error)? else {
                return Err(io_error(format!("layer {i} has no cache")));
            };
            if k.dims() != shapes.k.as_slice() || v.dims() != shapes.v.as_slice() {
                return Err(io_error(format!("layer {i} is not the shape recorded")));
            }
            write_tensor(&mut out, &k)?;
            write_tensor(&mut out, &v)?;
        }
        let digest = out.hasher.finalize();
        let mut file = out.inner.into_inner().map_err(|e| e.into_error())?;
        file.write_all(digest.as_bytes())?;
        file.sync_all()?;
        Ok(Some(file.metadata()?.len()))
    })();
    match written {
        Ok(Some(bytes)) => {
            std::fs::rename(&tmp, path)?;
            Ok(Some(bytes))
        }
        other => {
            let _ = std::fs::remove_file(&tmp);
            other
        }
    }
}

/// A tensor's values, little-endian, a million at a time (one copy to the
/// processor for a card's tensor, then bounded buffers).
fn write_tensor(out: &mut impl Write, t: &Tensor) -> std::io::Result<()> {
    const AT_ONCE: usize = 1 << 20;
    let flat = t
        .contiguous()
        .and_then(|t| t.flatten_all())
        .map_err(io_error)?;
    let mut buf: Vec<u8> = Vec::with_capacity(AT_ONCE * 4);
    macro_rules! values {
        ($ty:ty) => {{
            let all = flat.to_vec1::<$ty>().map_err(io_error)?;
            for chunk in all.chunks(AT_ONCE) {
                buf.clear();
                for x in chunk {
                    buf.extend_from_slice(&x.to_le_bytes());
                }
                out.write_all(&buf)?;
            }
        }};
    }
    match flat.dtype() {
        DType::F16 => values!(half::f16),
        DType::BF16 => values!(half::bf16),
        DType::F32 => values!(f32),
        DType::U8 => values!(u8),
        other => return Err(io_error(format!("a {other:?} cache is not kept"))),
    }
    Ok(())
}

/// The file's header, and where its body starts; checks its frame against the
/// file's length.
fn read_header(path: &Path) -> Result<(Header, u64), String> {
    let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let len = file.metadata().map_err(|e| e.to_string())?.len();
    let mut frame = [0u8; 16];
    file.read_exact(&mut frame).map_err(|e| e.to_string())?;
    let head_len = frame_check(&frame, len)?;
    let mut head = vec![0u8; head_len as usize];
    file.read_exact(&mut head).map_err(|e| e.to_string())?;
    let header: Header = serde_json::from_slice(&head).map_err(|e| e.to_string())?;
    Ok((header, 16 + head_len))
}

/// The header's length, once the frame is ours, this version, and the header
/// and trailer fit in the file.
fn frame_check(frame: &[u8; 16], file_len: u64) -> Result<u64, String> {
    if &frame[..4] != MAGIC {
        return Err("not a saved prompt".into());
    }
    let version = u32::from_le_bytes([frame[4], frame[5], frame[6], frame[7]]);
    if version != VERSION {
        return Err(format!("format {version}, this build reads {VERSION}"));
    }
    let head_len = u64::from_le_bytes([
        frame[8], frame[9], frame[10], frame[11], frame[12], frame[13], frame[14], frame[15],
    ]);
    head_len
        .checked_add(16 + TRAILER)
        .filter(|&end| end <= file_len)
        .map(|_| head_len)
        .ok_or_else(|| "a header longer than the file".into())
}

/// Read the whole file, checking every size against the file and everything
/// against the hash that ends it: the header, each layer's K and V (on the
/// processor), and the file's length.
#[allow(clippy::type_complexity)]
fn read_file(path: &Path) -> Result<(Header, Vec<Option<(Tensor, Tensor)>>, u64), String> {
    let file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let len = file.metadata().map_err(|e| e.to_string())?.len();
    let mut input = Hashing {
        inner: std::io::BufReader::with_capacity(8 << 20, file),
        hasher: blake3::Hasher::new(),
    };
    let mut frame = [0u8; 16];
    input.read_exact(&mut frame).map_err(|e| e.to_string())?;
    let head_len = frame_check(&frame, len)?;
    let mut head = vec![0u8; head_len as usize];
    input.read_exact(&mut head).map_err(|e| e.to_string())?;
    let header: Header = serde_json::from_slice(&head).map_err(|e| e.to_string())?;
    let body = len - 16 - head_len - TRAILER;
    let mut read = 0u64;
    let mut layers = Vec::with_capacity(header.layers.len());
    for (i, shapes) in header.layers.iter().enumerate() {
        let Some(shapes) = shapes else {
            layers.push(None);
            continue;
        };
        let dtype = dtype_of(&shapes.dtype).ok_or("an element type this build does not read")?;
        let bytes = layer_bytes(shapes).ok_or("a layer's size overflows")?;
        read = read
            .checked_add(bytes)
            .filter(|&n| n <= body)
            .ok_or_else(|| format!("layer {i} runs past the file"))?;
        // Both products were checked inside `bytes`, which fits in the file.
        let mut tensor = |dims: &[usize]| -> Result<Tensor, String> {
            let count = dims.iter().product::<usize>() * dtype.size_in_bytes();
            let mut buf = vec![0u8; count];
            input.read_exact(&mut buf).map_err(|e| e.to_string())?;
            Tensor::from_raw_buffer(&buf, dtype, dims, &Device::Cpu).map_err(|e| e.to_string())
        };
        let k = tensor(&shapes.k)?;
        let v = tensor(&shapes.v)?;
        layers.push(Some((k, v)));
    }
    if read != body {
        return Err("bytes past the last layer".into());
    }
    let digest = input.hasher.finalize();
    let mut trailer = [0u8; TRAILER as usize];
    input
        .inner
        .read_exact(&mut trailer)
        .map_err(|e| e.to_string())?;
    if digest.as_bytes() != &trailer {
        return Err("the file does not match its hash".into());
    }
    Ok((header, layers, len))
}

/// A snapshot of what the file holds, each layer going back to its device.
fn snapshot_from(
    header: &Header,
    layers: Vec<Option<(Tensor, Tensor)>>,
    layer_devices: &[Device],
) -> Result<KvSnapshot, String> {
    let token_count = header.tokens.len();
    if layers.len() != layer_devices.len() {
        return Err(format!(
            "{} layers saved, {} held",
            layers.len(),
            layer_devices.len()
        ));
    }
    for (k, v) in layers.iter().flatten() {
        if k.dim(header.dim).ok() != Some(token_count)
            || v.dim(header.dim).ok() != Some(token_count)
        {
            return Err("a layer's length is not the prompt's".into());
        }
    }
    Ok(KvSnapshot {
        token_count,
        segments: SnapshotSegment::whole(layers, token_count),
        dim: header.dim,
        max_seq_len: header.max_seq_len,
        restore_to: layer_devices
            .iter()
            .map(|d| (!d.is_cpu()).then(|| d.clone()))
            .collect(),
        held_from: Vec::new(),
        serves_from: 0,
        ssm: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const MODEL: &str = "test-model";
    const KEY: &str = "0-2-2";

    /// A data dir holding `MODEL`'s header, and its tier.
    fn tier_with_header(header: &[u8]) -> (tempfile::TempDir, DiskTier) {
        let dir = tempfile::tempdir().unwrap();
        let model = crate::model::shard::model_dir(dir.path(), MODEL);
        std::fs::create_dir_all(&model).unwrap();
        std::fs::write(model.join(crate::model::shard::HEADER_FILENAME), header).unwrap();
        let tier = DiskTier::new(dir.path(), 1 << 30, 4);
        (dir, tier)
    }

    /// Two layers of `[1, 2, n, 4]`, f16 then f32, values from `seed`.
    fn snapshot(n: usize, seed: f32) -> KvSnapshot {
        let plane = |off: f32, dtype: DType| {
            let v: Vec<f32> = (0..2 * n * 4)
                .map(|i| seed + off + i as f32 * 0.25)
                .collect();
            Tensor::from_vec(v, (1, 2, n, 4), &Device::Cpu)
                .unwrap()
                .to_dtype(dtype)
                .unwrap()
        };
        let layers = vec![
            Some((plane(0.0, DType::F16), plane(1.0, DType::F16))),
            Some((plane(2.0, DType::F32), plane(3.0, DType::F32))),
        ];
        KvSnapshot {
            token_count: n,
            segments: SnapshotSegment::whole(layers, n),
            dim: 2,
            max_seq_len: 4096,
            restore_to: Vec::new(),
            held_from: Vec::new(),
            serves_from: 0,
            ssm: Vec::new(),
        }
    }

    fn of(snap: KvSnapshot) -> impl Fn(&str, &[u32]) -> Option<(Arc<KvSnapshot>, usize, bool)> {
        let snap = Arc::new(snap);
        move |_: &str, t: &[u32]| Some((snap.clone(), t.len(), false))
    }

    fn files(dir: &Path) -> Vec<PathBuf> {
        let mut out = Vec::new();
        for d in std::fs::read_dir(root_in(dir))
            .into_iter()
            .flatten()
            .flatten()
        {
            for f in std::fs::read_dir(d.path()).into_iter().flatten().flatten() {
                out.push(f.path());
            }
        }
        out
    }

    fn values(t: &Tensor) -> Vec<f32> {
        t.to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap()
    }

    const TWO: [Device; 2] = [Device::Cpu, Device::Cpu];

    /// Privacy mode turned on while a worker runs (FUTURE_WORK #612): its tier
    /// answers no more, so nothing more is noted, written or read.
    #[test]
    fn a_withdrawn_tier_is_no_tier() {
        let (_dir, tier) = tier_with_header(b"header");
        let cache = crate::inference::split::prefix_cache::PrefixCache::new(true, 8, 0, 4, 8192, 0);
        cache.attach_disk_tier(tier);
        assert!(cache.disk_tier().is_some(), "attached, the tier answers");
        cache.withdraw_disk_tier();
        assert!(
            cache.disk_tier().is_none(),
            "withdrawn, nothing more reaches the disk"
        );
    }
    #[test]
    fn a_saved_prompt_comes_back_value_for_value_narrowed_to_what_the_next_prompt_shares() {
        let (dir, tier) = tier_with_header(b"header-a");
        let tokens: Vec<u32> = (100..110).collect();
        tier.note_owner_save(MODEL, KEY, &tokens);
        tier.write_pending(&of(snapshot(10, 0.5)), &|| true);
        assert_eq!(files(dir.path()).len(), 1, "one file, no temporary left");

        // The next turn repeats the first 8 tokens, then differs.
        let mut prompt: Vec<u32> = tokens[..8].to_vec();
        prompt.extend([1, 2, 3]);
        let (snap, ..) = tier.restore(MODEL, KEY, &prompt, &TWO).expect("a hit");
        assert_eq!(snap.token_count, 8);
        let want = snapshot(10, 0.5);
        for i in 0..2 {
            let (k, v) = snap.joined_layer(i).unwrap().unwrap();
            let (wk, wv) = want.joined_layer(i).unwrap().unwrap();
            assert_eq!(k.dtype(), wk.dtype(), "layer {i} keeps its element type");
            assert_eq!(values(&k), values(&wk.narrow(2, 0, 8).unwrap()));
            assert_eq!(values(&v), values(&wv.narrow(2, 0, 8).unwrap()));
        }
    }

    /// "Keep on this computer" outlives the worker with the prompt it was said
    /// of; and a file written before the mark was kept there counts as kept.
    #[test]
    fn a_saved_prompt_comes_back_with_its_keep() {
        let (dir, tier) = tier_with_header(b"h");
        let tokens: Vec<u32> = (0..10).collect();
        let snap = Arc::new(snapshot(10, 0.0));
        let kept_on_disk = |asked: bool| {
            tier.note_owner_save(MODEL, KEY, &tokens);
            let of_it = |_: &str, t: &[u32]| Some((snap.clone(), t.len(), asked));
            tier.write_pending(&of_it, &|| true);
            tier.restore(MODEL, KEY, &tokens, &TWO).expect("a hit").2
        };
        assert!(!kept_on_disk(false), "nobody asked");
        assert!(kept_on_disk(true), "asked since: the file says so now");
        assert!(kept_on_disk(false), "and is not written over by less");
        let (header, _) = read_header(&files(dir.path())[0]).unwrap();
        let mut said = serde_json::to_value(&header).unwrap();
        said["kept_here"] = false.into();
        let read = |v: &serde_json::Value| serde_json::from_value::<Header>(v.clone()).unwrap();
        assert!(!read(&said).kept_here);
        said.as_object_mut().unwrap().remove("kept_here");
        assert!(read(&said).kept_here, "a file that does not say");
    }

    /// The 8-bit cache's rows (#606) are kept byte for byte: what a
    /// restore hands back is the rows saved, never values cast.
    #[test]
    fn an_8bit_cache_is_saved_and_restored_byte_for_byte() {
        let (_dir, tier) = tier_with_header(b"h");
        let tokens: Vec<u32> = (0..10).collect();
        let rows = |seed: f32| {
            let v: Vec<f32> = (0..2 * 10 * 32)
                .map(|i| seed + (i as f32 * 0.37).sin())
                .collect();
            let t = Tensor::from_vec(v, (1, 2, 10, 32), &Device::Cpu).unwrap();
            crate::inference::decode_attn::q8_cache_of(&t)
                .unwrap()
                .unwrap()
        };
        let mut snap = snapshot(10, 0.0);
        snap.segments = SnapshotSegment::whole(vec![Some((rows(0.0), rows(1.0))), None], 10);
        tier.note_owner_save(MODEL, KEY, &tokens);
        tier.write_pending(&of(snap), &|| true);
        let (back, ..) = tier.restore(MODEL, KEY, &tokens, &TWO).expect("a hit");
        let (k, v) = back.joined_layer(0).unwrap().unwrap();
        let bytes = |t: &Tensor| t.flatten_all().unwrap().to_vec1::<u8>().unwrap();
        assert_eq!(k.dtype(), DType::U8);
        assert_eq!(bytes(&k), bytes(&rows(0.0).narrow(2, 0, 9).unwrap()));
        assert_eq!(bytes(&v), bytes(&rows(1.0).narrow(2, 0, 9).unwrap()));
    }

    #[test]
    fn a_whole_saved_prompt_is_restored_short_of_the_prompts_last_token() {
        let (_dir, tier) = tier_with_header(b"h");
        let tokens: Vec<u32> = (0..10).collect();
        tier.note_owner_save(MODEL, KEY, &tokens);
        tier.write_pending(&of(snapshot(10, 0.0)), &|| true);
        let (snap, ..) = tier.restore(MODEL, KEY, &tokens, &TWO).expect("a hit");
        assert_eq!(snap.token_count, 9, "the forward keeps a token to read");
    }

    #[test]
    fn a_damaged_file_is_a_miss_and_is_deleted() {
        let (dir, tier) = tier_with_header(b"h");
        let tokens: Vec<u32> = (0..10).collect();
        tier.note_owner_save(MODEL, KEY, &tokens);
        tier.write_pending(&of(snapshot(10, 0.0)), &|| true);
        let path = files(dir.path()).pop().unwrap();
        let mut bytes = std::fs::read(&path).unwrap();
        let at = bytes.len() - 40;
        bytes[at] ^= 0x10;
        std::fs::write(&path, bytes).unwrap();
        let mut prompt = tokens.clone();
        prompt.push(7);
        assert!(tier.restore(MODEL, KEY, &prompt, &TWO).is_none());
        assert!(!path.exists(), "a file that fails its hash is deleted");
    }

    #[test]
    fn another_upload_or_layer_range_reads_none_of_its_saved_prompts() {
        let (dir, tier) = tier_with_header(b"first upload");
        let tokens: Vec<u32> = (0..10).collect();
        tier.note_owner_save(MODEL, KEY, &tokens);
        tier.write_pending(&of(snapshot(10, 0.0)), &|| true);
        let mut prompt = tokens.clone();
        prompt.push(7);
        assert!(tier
            .restore(MODEL, "0-1-2", &prompt, &[Device::Cpu])
            .is_none());
        assert!(
            tier.restore(MODEL, KEY, &prompt, &TWO).is_some(),
            "the control: the same upload"
        );
        let model = crate::model::shard::model_dir(dir.path(), MODEL);
        std::fs::write(model.join(crate::model::shard::HEADER_FILENAME), b"second").unwrap();
        let fresh = DiskTier::new(dir.path(), 1 << 30, 4);
        assert!(fresh.restore(MODEL, KEY, &prompt, &TWO).is_none());
        // The same tier, which read the first header: the model moved to
        // another upload while the node ran (#776).
        assert!(
            tier.restore(MODEL, KEY, &prompt, &TWO).is_none(),
            "a header replaced under a running node is seen"
        );
    }

    /// A model whose header arrives after the tier first asked about it is
    /// saved and restored from then on — no header is never remembered.
    #[test]
    fn a_header_that_arrives_later_is_seen() {
        let dir = tempfile::tempdir().unwrap();
        let tier = DiskTier::new(dir.path(), 1 << 30, 4);
        assert_eq!(tier.upload_of(MODEL), None);
        let model = crate::model::shard::model_dir(dir.path(), MODEL);
        std::fs::create_dir_all(&model).unwrap();
        std::fs::write(model.join(crate::model::shard::HEADER_FILENAME), b"late").unwrap();
        assert!(tier.upload_of(MODEL).is_some());
    }

    #[test]
    fn a_write_a_message_interrupts_leaves_nothing_and_is_written_at_the_next_pause() {
        let (dir, tier) = tier_with_header(b"h");
        let tokens: Vec<u32> = (0..10).collect();
        tier.note_owner_save(MODEL, KEY, &tokens);
        let asked = std::cell::Cell::new(0);
        tier.write_pending(&of(snapshot(10, 0.0)), &|| {
            asked.set(asked.get() + 1);
            asked.get() < 2
        });
        assert!(files(dir.path()).is_empty(), "no file, no temporary");
        let due = tier.write_due_in().expect("still pending");
        assert!(
            due > Duration::from_secs(20),
            "waits a whole pause again: {due:?}"
        );
        tier.write_pending(&of(snapshot(10, 0.0)), &|| true);
        assert_eq!(files(dir.path()).len(), 1);
        assert_eq!(tier.write_due_in(), None);
    }

    #[test]
    fn a_conversations_next_turn_replaces_its_last_on_disk_and_leaves_the_others() {
        let (dir, tier) = tier_with_header(b"h");
        let first: Vec<u32> = (0..8).collect();
        tier.note_owner_save(MODEL, KEY, &first);
        tier.write_pending(&of(snapshot(8, 0.0)), &|| true);
        let other: Vec<u32> = (50..58).collect();
        tier.note_owner_save(MODEL, KEY, &other);
        tier.write_pending(&of(snapshot(8, 9.0)), &|| true);
        let next: Vec<u32> = (0..12).collect();
        tier.note_owner_save(MODEL, KEY, &next);
        tier.write_pending(&of(snapshot(12, 0.0)), &|| true);
        let kept: Vec<Vec<u32>> = files(dir.path())
            .iter()
            .map(|p| read_header(p).unwrap().0.tokens)
            .collect();
        assert_eq!(kept.len(), 2, "{kept:?}");
        assert!(kept.contains(&next) && kept.contains(&other), "{kept:?}");
    }

    /// Memory keeps more of one conversation than the disk does: the file holds
    /// the opening that fits, and the next turn, whose opening is the same,
    /// writes nothing more.
    #[test]
    fn a_conversation_past_the_disks_share_keeps_its_opening_there() {
        let (dir, mut tier) = tier_with_header(b"h");
        // 96 bytes a position: 2 x 4 values, keys and values, f16 then f32.
        tier.max_bytes = 96 * 10;
        let long: Vec<u32> = (0..16).collect();
        tier.note_owner_save(MODEL, KEY, &long);
        tier.write_pending(&of(snapshot(16, 0.0)), &|| true);
        let written = files(dir.path());
        assert_eq!(written.len(), 1);
        assert_eq!(read_header(&written[0]).unwrap().0.tokens, long[..10]);
        let (back, ..) = tier.restore(MODEL, KEY, &long, &TWO).unwrap();
        assert_eq!(back.token_count, 10);
        let at = std::fs::metadata(&written[0]).unwrap().len();
        let longer: Vec<u32> = (0..20).collect();
        tier.note_owner_save(MODEL, KEY, &longer);
        tier.write_pending(&of(snapshot(20, 0.0)), &|| true);
        assert_eq!(files(dir.path()), written);
        assert_eq!(std::fs::metadata(&written[0]).unwrap().len(), at);
    }

    #[test]
    fn a_save_the_conversation_continued_before_the_pause_is_written_once() {
        let (dir, tier) = tier_with_header(b"h");
        tier.note_owner_save(MODEL, KEY, &(0..8).collect::<Vec<u32>>());
        tier.note_owner_save(MODEL, KEY, &(0..12).collect::<Vec<u32>>());
        tier.write_pending(&of(snapshot(12, 0.0)), &|| true);
        let written = files(dir.path());
        assert_eq!(written.len(), 1);
        assert_eq!(read_header(&written[0]).unwrap().0.tokens.len(), 12);
    }

    #[test]
    fn a_prompt_shorter_than_the_minimum_is_never_written() {
        let (dir, tier) = tier_with_header(b"h");
        tier.note_owner_save(MODEL, KEY, &[1, 2, 3]);
        assert_eq!(tier.write_due_in(), None);
        tier.write_pending(&of(snapshot(3, 0.0)), &|| true);
        assert!(files(dir.path()).is_empty());
    }

    #[test]
    fn saved_prompts_past_their_age_and_unfinished_writes_are_deleted_at_the_start() {
        let (dir, tier) = tier_with_header(b"h");
        let tokens: Vec<u32> = (0..10).collect();
        tier.note_owner_save(MODEL, KEY, &tokens);
        tier.write_pending(&of(snapshot(10, 0.0)), &|| true);
        let path = files(dir.path()).pop().unwrap();
        let stale = path.with_extension("kvp.tmp");
        std::fs::write(&stale, b"half").unwrap();
        let young = DiskTier::new(dir.path(), 1 << 30, 4);
        assert_eq!(
            files(dir.path()).len(),
            2,
            "a young file and a young write stay"
        );
        drop(young);
        let old = SystemTime::now() - KEPT_FOR - Duration::from_secs(60);
        for p in [&path, &stale] {
            std::fs::File::options()
                .append(true)
                .open(p)
                .unwrap()
                .set_modified(old)
                .unwrap();
        }
        let _fresh = DiskTier::new(dir.path(), 1 << 30, 4);
        assert!(files(dir.path()).is_empty());
    }

    #[test]
    fn a_file_whose_sizes_overrun_it_is_refused_not_read() {
        let (dir, tier) = tier_with_header(b"h");
        let tokens: Vec<u32> = (0..10).collect();
        tier.note_owner_save(MODEL, KEY, &tokens);
        tier.write_pending(&of(snapshot(10, 0.0)), &|| true);
        let path = files(dir.path()).pop().unwrap();
        let bytes = std::fs::read(&path).unwrap();
        // A header claiming more bytes than the file has.
        let mut forged = bytes.clone();
        forged[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
        std::fs::write(&path, &forged).unwrap();
        assert!(read_header(&path).is_err());
        assert!(read_file(&path).is_err());
        // A file cut short of its last layer.
        std::fs::write(&path, &bytes[..bytes.len() - 64]).unwrap();
        assert!(read_file(&path).is_err());
    }

    #[test]
    fn a_layer_kept_on_a_card_is_sent_back_to_it_at_the_restore() {
        let (k, v) = (
            Tensor::zeros((1, 1, 3, 2), DType::F16, &Device::Cpu).unwrap(),
            Tensor::zeros((1, 1, 3, 2), DType::F16, &Device::Cpu).unwrap(),
        );
        let header = Header {
            model_id: MODEL.into(),
            model_key: KEY.into(),
            upload: String::new(),
            dim: 2,
            max_seq_len: 8,
            tokens: vec![1, 2, 3],
            layers: Vec::new(),
            kept_here: false,
        };
        let snap = snapshot_from(&header, vec![Some((k, v))], &[Device::Cpu]).unwrap();
        assert_eq!(snap.restore_to.len(), 1);
        assert!(snap.restore_to[0].is_none(), "a processor layer stays put");
        let wrong = snapshot_from(&header, vec![None, None], &[Device::Cpu]);
        assert!(
            wrong.is_err(),
            "a layer count that is not the model's is refused"
        );
    }
}
