use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use crate::error::SwarmError;
use crate::model::manifest::ModelManifestExt;
use crate::types::{ModelId, ShardInfo};

/// Compute BLAKE3 hash of a file using streaming 64KB reads.
///
/// Used for shard integrity verification, manifest hash computation,
/// and download verification.
pub fn hash_file_blake3(path: &Path) -> Result<[u8; 32], SwarmError> {
    let mut file = std::fs::File::open(path).map_err(SwarmError::Io)?;
    let mut hasher = blake3::Hasher::new();
    let mut buf = [0u8; 65536];
    loop {
        let n = file.read(&mut buf).map_err(SwarmError::Io)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(*hasher.finalize().as_bytes())
}

/// The hash a failed [`ShardStore::verify_shard`] computed for the bytes on
/// disk, when it got that far (`ShardIntegrity` carries it, hex-encoded);
/// `None` for a check that failed before hashing (wrong size, missing file).
pub fn bytes_hash_in_verdict(verdict: &SwarmError) -> Option<[u8; 32]> {
    match verdict {
        SwarmError::ShardIntegrity { actual, .. } => hex::decode(actual)
            .ok()
            .and_then(|b| <[u8; 32]>::try_from(b.as_slice()).ok()),
        _ => None,
    }
}

/// Sanitize a path component to prevent path traversal attacks.
/// Blocks null bytes, control characters, and directory separators (`/`, `\`).
/// Consecutive dots (`..`) are collapsed to prevent traversal.
pub fn sanitize_path_component(s: &str) -> String {
    let replaced: String = s
        .chars()
        .map(|c| {
            if c == '/' || c == '\\' || c == '\0' || c.is_ascii_control() {
                '_'
            } else {
                c
            }
        })
        .collect();
    let sanitized = replaced.replace("..", "_");
    // Reject single "." which resolves to parent directory and causes path collisions
    if sanitized == "." {
        return "_".to_string();
    }
    // Reject empty string after sanitization
    if sanitized.is_empty() {
        return "_".to_string();
    }
    sanitized
}

// Well-known filenames within a model directory.
pub const HEADER_FILENAME: &str = "gguf_header.bin";
/// The longest header a node takes from or serves to a peer (#589). Its
/// vocabulary is most of a header: the largest on the live node (2026-12-13, a
/// Gemma 4 with a 262K-token vocabulary) is 15.8 MB; this is four times it.
pub const MOST_HEADER_BYTES: u64 = 64 * 1024 * 1024;
pub const MANIFEST_FILENAME: &str = "manifest.json";
pub const MMPROJ_FILENAME: &str = "mmproj.gguf";
pub const HF_SOURCE_FILENAME: &str = "hf_source.json";

/// Shard filename for a given index (e.g. `shard_000.bin`).
pub fn shard_filename(index: u32) -> String {
    format!("shard_{index:03}.bin")
}

/// Does `model_dir` hold a part file ([`shard_filename`]'s `shard_` prefix)?
/// An unreadable folder answers yes, so it is still reported.
fn holds_part_files(model_dir: &Path) -> bool {
    match std::fs::read_dir(model_dir) {
        Ok(entries) => entries.flatten().any(|e| {
            e.file_name()
                .to_str()
                .is_some_and(|n| n.starts_with("shard_"))
        }),
        Err(_) => true,
    }
}

/// Determine whether a layer range covers the first/last segments of a model,
/// given the set of locally available shard indices.
///
/// `is_first` = layer_start is 0 AND shard 0 is present.
/// `is_last` = layer_end covers all layers AND the final shard is present.
pub fn compute_first_last(
    local_shard_indices: &[u32],
    shard_count: u32,
    layer_start: usize,
    layer_end: usize,
    total_layers: usize,
) -> (bool, bool) {
    let has_shard_0 = local_shard_indices.contains(&0);
    // The head's part. Paired with `layer_end >= total_layers` below, which
    // needs the last layer's part too — they may be two (#408).
    let has_last_shard =
        local_shard_indices.contains(&crate::inference::split::head_part(shard_count));
    let is_first = layer_start == 0 && has_shard_0;
    let is_last = layer_end >= total_layers && has_last_shard;
    (is_first, is_last)
}

/// This node's models directory under `data_dir` — the one place its name is
/// spelled: where every model's directory ([`model_dir`]) lives, where
/// `auto_manage::held_disk_bytes` counts what is held and `models_disk` reads
/// the room left, so all of them always describe one directory on one disk.
pub fn models_root(data_dir: &std::path::Path) -> std::path::PathBuf {
    data_dir.join("models")
}

/// Get the directory path for a specific model under data_dir, with sanitization.
/// Use this instead of manually joining `data_dir.join("models").join(id)`.
pub fn model_dir(data_dir: &std::path::Path, model_id: &str) -> std::path::PathBuf {
    models_root(data_dir).join(sanitize_path_component(model_id))
}

/// Manages shard files on disk — loading, verification, and storage.
///
/// `Clone` because it is only a path: the network loop hands a copy to a
/// blocking task to hash a downloaded shard off the loop (FUTURE_WORK #108).
#[derive(Clone)]
pub struct ShardStore {
    data_dir: PathBuf,
}

/// Move a shard file aside when its size contradicts the manifest.
///
/// A shard whose size disagrees with the manifest is unusable — every load path
/// rejects it — but leaving it on disk is worse than useless. The model reports
/// a missing shard on every scan, nothing says why, and because the name is
/// taken the situation never repairs itself. An external report on 2026-07-27
/// found exactly this surviving 16 releases: a shard 39% larger than the
/// manifest expected, `missing_shards=1` forever, and no explanation anywhere
/// except a silent internal skip.
///
/// Renaming frees the name so the ordinary acquisition path re-downloads it,
/// while keeping the evidence rather than deleting a user's file.
///
/// Returns `Some((actual, expected))` when a mismatch was found and quarantined.
/// `expected == 0` means the manifest carries no size, which is the documented
/// "unknown" escape hatch and is never treated as a mismatch.
/// Why a shard this node claimed is no longer at its expected path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MissingShard {
    /// Renamed aside by `verify_shard` after its bytes failed a hash check.
    QuarantinedHashMismatch,
    /// Renamed aside by `quarantine_shard_if_size_mismatch`.
    QuarantinedSizeMismatch,
    /// Not on disk under any name — a storage problem, not a verdict.
    Absent,
}

impl MissingShard {
    /// What to tell an operator. A quarantine is a DECISION this node made and
    /// can be re-examined; an absence is data loss.
    pub fn explanation(self) -> &'static str {
        match self {
            Self::QuarantinedHashMismatch => {
                "its bytes did not match the hash this node expected, so it was moved aside as \
                 <name>.bin.quarantine — the file is still there. If the expected hash came from \
                 the swarm rather than from the model's origin, the copy may have been the good one"
            }
            Self::QuarantinedSizeMismatch => {
                "its size did not match the manifest, so it was moved aside as \
                 <name>.bin.mismatched — the file is still there, most likely a truncated transfer"
            }
            Self::Absent => "the file is not on disk under any name",
        }
    }
}

/// Is the part file at `path` whole — exactly the `expected_size` its
/// manifest names? **The one size verdict** (#334 (1)) for the scans, the
/// download pass's skip check and `SharedState::parts_servable_here` — the
/// accept gate's rule too ([`quarantine_shard_if_size_mismatch`], which moves
/// any other length aside and, with no size to judge by, nothing).
///
/// Exact, never "close": a part's size is the sum of its tensors
/// (`inference::shard_layout`), every download writes exactly that to a `.tmp`
/// and renames only once it checks, so a file of any other length is cut
/// short or not this part — and the hash check would refuse it anyway. A
/// ±10% rule, left from when a check meant "looks mostly downloaded", passed a
/// file 9% short in every place that does not hash. An `expected_size` of 0
/// says nothing, so no file is whole against it.
pub fn shard_file_is_whole(path: &std::path::Path, expected_size: u64) -> bool {
    expected_size > 0
        && std::fs::metadata(path)
            .map(|m| m.len() == expected_size)
            .unwrap_or(false)
}

pub fn quarantine_shard_if_size_mismatch(
    shard_path: &std::path::Path,
    expected_size: u64,
) -> Option<(u64, u64)> {
    if expected_size == 0 {
        return None;
    }
    let actual = std::fs::metadata(shard_path).ok()?.len();
    if actual == expected_size {
        return None;
    }
    let quarantined = shard_path.with_extension("bin.mismatched");
    match std::fs::rename(shard_path, &quarantined) {
        Ok(()) => {
            tracing::warn!(
                path = %shard_path.display(),
                actual_bytes = actual,
                expected_bytes = expected_size,
                moved_to = %quarantined.display(),
                "Shard size does not match the manifest — moved aside so it can be re-downloaded"
            );
            Some((actual, expected_size))
        }
        Err(e) => {
            // Report it even if we cannot move it; silence is what made the
            // original report take two days to surface.
            tracing::warn!(
                path = %shard_path.display(),
                actual_bytes = actual,
                expected_bytes = expected_size,
                error = %e,
                "Shard size does not match the manifest and it could not be moved aside"
            );
            None
        }
    }
}

/// What to do with bytes that do not match the hash they were checked against.
///
/// A required parameter rather than a default, because the two situations look
/// identical at the call site and want opposite handling — and the wrong one is
/// silently destructive. `verify_shard` used to quarantine unconditionally, so
/// every caller inherited the accept-gate's behaviour, including the three that
/// re-check bytes this node ALREADY HOLDS and the one that only asks whether a
/// shard still needs downloading.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OnMismatch {
    /// Move the file aside. Correct for bytes just accepted from a peer or an
    /// origin: if they are not what was asked for they are worth nothing, and
    /// no other copy is lost by discarding them.
    Quarantine,
    /// Leave the bytes alone and only report the mismatch.
    ///
    /// Correct whenever the expected hash is not ORIGIN-BACKED. A hash that
    /// reached us by gossip is a claim about the claimant's build, not evidence
    /// about our file, and `slugify_model_name` collapses every independent
    /// build of a model into one id — so a peer holding a different Q4_K_M of
    /// the same model contradicts us as a matter of course. Destroying a shard
    /// on that is how a node loses a copy the swarm may have no other of.
    KeepBytes,
}

/// Whether a check reads the bytes again where a record says they were
/// checked (FUTURE_WORK #477, `model::parts_checked`). A required parameter:
/// the accept gate for bytes that just arrived and a re-check of bytes held
/// for weeks want different answers, and either default is wrong for one.
#[derive(Clone, Copy)]
pub enum Reread<'a> {
    /// Hash the bytes whatever a record says — they have just arrived.
    Always,
    /// Take a record of a check of these very bytes against this very hash
    /// (`PartsChecked::vouches_for`); otherwise hash them now, flat out —
    /// someone is waiting on the answer.
    IfChanged,
    /// The same, but a hash runs at the background pace — the periodic check
    /// of what this node holds, which nobody waits on.
    IfChangedPaced(&'a crate::model::read_pace::ReadPace),
}

/// How a passing [`ShardStore::verify_shard`] knew.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Checked {
    /// The bytes were read and hashed now.
    Read,
    /// A record of an earlier check of these same, unchanged bytes.
    Recorded,
}

/// Whether a [`ShardStore::verify_shard`] error judged NOTHING about the bytes:
/// the background read was stopped, or the part changed while it was read.
/// Never grounds to quarantine, dispute or re-fetch — the part is checked again
/// at the next pass.
pub fn judged_nothing(e: &SwarmError) -> bool {
    matches!(e, SwarmError::Io(io) if io.kind() == std::io::ErrorKind::Interrupted)
}

impl ShardStore {
    pub fn new(data_dir: &Path) -> Self {
        Self {
            data_dir: data_dir.to_path_buf(),
        }
    }

    /// Get the path to a specific shard file.
    ///
    /// The image reader is held as a part under the sentinel index
    /// `MMPROJ_SHARD_INDEX`, and its file is `mmproj.gguf`, so this is the one
    /// place that says so. Every question about a held part — is it on disk
    /// (the health monitor's reconcile), delete it, serve it — asks here. It
    /// used to name `shard_4294967295.bin`, so the monitor found the reader
    /// missing on its next pass and withdrew this node's claim to it: every
    /// node that downloaded one stopped offering it within minutes, and its
    /// own pictures then found no reader (2026-10-19, gotcha #901).
    pub fn shard_path(&self, model_id: &ModelId, index: u32) -> PathBuf {
        if index == crate::types::MMPROJ_SHARD_INDEX {
            return self.model_dir(model_id).join(MMPROJ_FILENAME);
        }
        self.model_dir(model_id)
            .join(format!("shard_{index:03}.bin"))
    }

    /// Get the directory path for a specific model (sanitized).
    pub fn model_dir(&self, model_id: &ModelId) -> PathBuf {
        model_dir(&self.data_dir, &model_id.0)
    }

    /// Is this shard's file actually on disk right now?
    ///
    /// The shard registry is built at startup and updated by events; nothing
    /// watches the filesystem, so a shard deleted by hand stays "held" in memory
    /// until something asks this. The health monitor asks on each announce cycle
    /// so the node stops advertising shards it cannot serve.
    ///
    /// Existence only, deliberately: judging *contents* is the accept gate's
    /// job ([`ShardStore::verify_shard`]), and whether a part is whole the
    /// loader's (`SharedState::parts_servable_here`). Absent is the one signal
    /// that cannot be a transient. (A download writes beside the final path and
    /// renames a checked `.tmp` into it.)
    pub fn shard_file_present(&self, shard_id: &crate::types::ShardId) -> bool {
        self.shard_path(&shard_id.model_id, shard_id.index).exists()
    }

    /// Why a shard file is not where it should be: moved aside by a check, or
    /// genuinely gone.
    ///
    /// **"Gone from disk" and "quarantined" need opposite responses**, and the
    /// reconcile sweep reported both as the former. A shard that failed
    /// verification is renamed beside itself — `.bin.quarantine` for a hash
    /// mismatch, `.bin.mismatched` for a size one — so the bytes are still
    /// there and the question is which reference judged them. A shard that is
    /// genuinely absent is a storage problem. Telling an operator the file is
    /// "gone" when it is sitting next to where it was sends them looking for
    /// disk loss.
    ///
    /// Found 2026-08-26: a `qwen2.5-coder` shard whose bytes matched BOTH the
    /// hash this node took from the model's origin AND its own manifest was
    /// quarantined, and the only trace in the log was this sweep announcing the
    /// file was gone. It was not gone; it was one `mv` away, and correct. What
    /// renamed it is still undetermined — which is the point: the one line that
    /// did fire described the wrong thing, so there was nothing to trace.
    pub fn missing_shard_reason(&self, shard_id: &crate::types::ShardId) -> Option<MissingShard> {
        let path = self.shard_path(&shard_id.model_id, shard_id.index);
        if path.exists() {
            return None;
        }
        for (ext, why) in [
            ("bin.quarantine", MissingShard::QuarantinedHashMismatch),
            ("bin.mismatched", MissingShard::QuarantinedSizeMismatch),
        ] {
            if path.with_extension(ext).exists() {
                return Some(why);
            }
        }
        Some(MissingShard::Absent)
    }

    /// Scan disk for locally available shard files, returning (index, path) pairs.
    pub fn scan_local_shards(&self, model_id: &ModelId, shard_count: u32) -> Vec<(u32, PathBuf)> {
        let limit = shard_count.max(1);
        let mut shards = Vec::new();
        for i in 0..limit {
            let path = self.shard_path(model_id, i);
            if path.exists() {
                shards.push((i, path));
            }
        }
        shards
    }

    /// Get the models directory path.
    pub fn models_dir(&self) -> PathBuf {
        models_root(&self.data_dir)
    }

    /// Verify a shard's BLAKE3 hash matches the expected value.
    /// Network-received and on-disk shards must always have a real (non-zero) hash
    /// in the manifest; zero-hash manifests are rejected as placeholders.
    ///
    /// A pass is recorded in `checks` (when the file was the same file after
    /// the hash as before it), and `reread` says whether such a record of
    /// these very bytes answers instead of a read (#477).
    pub fn verify_shard(
        &self,
        model_id: &ModelId,
        info: &ShardInfo,
        on_mismatch: OnMismatch,
        checks: &crate::model::parts_checked::PartsChecked,
        reread: Reread<'_>,
    ) -> Result<Checked, SwarmError> {
        let path = self.shard_path(model_id, info.index);
        if !path.exists() {
            return Err(SwarmError::ShardNotFound(crate::types::ShardId {
                model_id: model_id.clone(),
                index: info.index,
            }));
        }

        if info.hash == [0u8; 32] {
            return Err(SwarmError::ShardIntegrity {
                expected: "non-zero hash required".to_string(),
                actual: "all-zero hash (placeholder)".to_string(),
            });
        }

        // Check the DECLARED SIZE before hashing, via the same helper the
        // startup and periodic scans already use.
        //
        // A hash mismatch alone cannot tell a truncated transfer apart from
        // genuinely bad bytes — both just produce "not the expected digest".
        // Observed 2026-07-29: one peer produced four failures whose computed
        // hash differed EVERY time for the same shard. Corrupt storage on the
        // sender would give the same wrong hash repeatedly; varying results
        // mean the bytes differed per attempt, i.e. the transfer was
        // incomplete — and that peer was simultaneously timing out constantly.
        //
        // This matters because the P2P caller lowers the sender's trust score
        // on failure, so attributing our own short read to the peer penalises
        // honest nodes on a flaky link. `quarantine_shard_if_size_mismatch`
        // already existed and was called from both scan paths but NOT from
        // here — the accept gate for untrusted bytes, where it matters most.
        // Size is also far cheaper than a BLAKE3 pass over a large file.
        if let Some((actual_bytes, expected_bytes)) =
            quarantine_shard_if_size_mismatch(&path, info.size_bytes)
        {
            tracing::info!(
                model = %model_id,
                shard = info.index,
                expected_bytes,
                actual_bytes,
                "DIAG: verify_shard FAILED — incomplete transfer (size mismatch), not corruption"
            );
            return Err(SwarmError::ShardIncomplete {
                expected_bytes,
                actual_bytes,
            });
        }

        let before = crate::model::parts_checked::FileStamp::of(&path);
        let pace = match reread {
            Reread::Always => None,
            Reread::IfChanged | Reread::IfChangedPaced(_) => {
                if before.is_some_and(|stamp| {
                    checks.vouches_for(model_id, info.index, &info.hash, &stamp)
                }) {
                    return Ok(Checked::Recorded);
                }
                match reread {
                    Reread::IfChangedPaced(pace) => Some(pace),
                    _ => None,
                }
            }
        };
        let actual = match pace {
            Some(pace) => crate::model::read_pace::hash_file_paced(&path, pace)?,
            None => hash_file_blake3(&path)?,
        };

        if actual != info.hash {
            // A hash of bytes that changed while they were read says nothing
            // of what stands there NOW — a repair's good replacement, or
            // nothing at all — and quarantining or disputing on it would act
            // on the wrong file. A paced read takes a minute at the busy pace
            // where a flat-out one took a second (#477). GNU tar's "file
            // changed as we read it" is the same check: a stat before, a stat
            // after. Judged at the next pass instead.
            if before.is_some()
                && crate::model::parts_checked::FileStamp::unchanged(
                    before,
                    crate::model::parts_checked::FileStamp::of(&path),
                )
                .is_none()
            {
                tracing::info!(
                    model = %model_id,
                    shard = info.index,
                    "DIAG: verify_shard — the part changed while it was read; not judged"
                );
                return Err(SwarmError::Io(std::io::Error::new(
                    std::io::ErrorKind::Interrupted,
                    "the part changed while it was read",
                )));
            }
            tracing::info!(
                model = %model_id,
                shard = info.index,
                "DIAG: verify_shard FAILED — hash mismatch"
            );
            match on_mismatch {
                OnMismatch::Quarantine => {
                    let quarantine_path = path.with_extension("bin.quarantine");
                    if let Err(e) = std::fs::rename(&path, &quarantine_path) {
                        tracing::warn!(
                            model = %model_id,
                            shard = info.index,
                            error = %e,
                            "Failed to quarantine shard, attempting deletion"
                        );
                        let _ = std::fs::remove_file(&path);
                    }
                    tracing::warn!(
                        model = %model_id,
                        shard = info.index,
                        "Shard failed verification, quarantined"
                    );
                }
                OnMismatch::KeepBytes => {
                    tracing::warn!(
                        model = %model_id,
                        shard = info.index,
                        "Our copy of this shard disagrees with the hash the swarm \
                         reports, and that hash has no origin backing — keeping our \
                         bytes and asking the model's origin to settle it"
                    );
                }
            }

            return Err(SwarmError::ShardIntegrity {
                expected: hex::encode(info.hash),
                actual: hex::encode(actual),
            });
        }

        let after = crate::model::parts_checked::FileStamp::of(&path);
        checks.note_checked(
            model_id,
            info.index,
            &actual,
            crate::model::parts_checked::FileStamp::unchanged(before, after),
        );
        Ok(Checked::Read)
    }

    /// Scan the models directory and return all locally available, verified shards.
    ///
    /// Security: Only loads shards that have a valid manifest with a verified
    /// BLAKE3 hash. Shards without a manifest are rejected — this prevents
    /// arbitrary files on disk from being absorbed into the network.
    /// Each shard's content hash is verified against the manifest before inclusion.
    pub fn load_all_local(&self) -> Result<Vec<(ModelId, ShardInfo)>, SwarmError> {
        let models_dir = self.models_dir();
        if !models_dir.exists() {
            return Ok(vec![]);
        }

        let mut shards = Vec::new();
        let mut rejected = 0u32;

        let entries = std::fs::read_dir(&models_dir).map_err(SwarmError::Io)?;
        for entry in entries {
            let entry = entry.map_err(SwarmError::Io)?;
            let model_dir = entry.path();
            if !model_dir.is_dir() {
                continue;
            }

            let model_id_str = model_dir
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("")
                .to_string();
            let model_id = ModelId(model_id_str);

            // SECURITY: Require a manifest — reject directories without one.
            // This prevents arbitrary shard files from being absorbed into the network.
            let manifest_path = model_dir.join("manifest.json");
            if !manifest_path.exists() {
                // Only a folder that holds parts has anything rejected. One a
                // model left behind once its parts and manifest went holds
                // none: eight such folders on a tester's restart each warned
                // "unverified shards rejected" with nothing in them
                // (Proxmox, 2026-12-17).
                if holds_part_files(&model_dir) {
                    tracing::warn!(
                        model = %model_id,
                        "Skipping model directory without manifest (unverified shards rejected)"
                    );
                    rejected += 1;
                } else {
                    tracing::debug!(
                        model = %model_id,
                        "A model folder with no manifest and no parts — nothing to load"
                    );
                }
                continue;
            }

            match crate::types::ModelManifest::load_from_dir(&model_dir) {
                Ok(mut manifest) => {
                    // Auto-compute hash for zero-hash manifests (e.g. manually placed
                    // shards). This ensures they pass the strict verification when
                    // gossiped to peers.
                    if manifest.manifest_hash == [0u8; 32] {
                        manifest.manifest_hash = manifest.compute_hash();
                        if let Err(e) = manifest.save_to_dir(&model_dir) {
                            tracing::warn!(
                                model = %model_id,
                                error = %e,
                                "Failed to save auto-computed manifest hash"
                            );
                        } else {
                            tracing::info!(
                                model = %model_id,
                                hash = %hex::encode(manifest.manifest_hash),
                                "Auto-computed and saved manifest hash"
                            );
                        }
                    }
                    // SECURITY: Verify the manifest's own integrity hash
                    if let Err(e) = manifest.verify_hash() {
                        tracing::warn!(
                            model = %model_id,
                            error = %e,
                            "Manifest hash verification failed — skipping (possible tampering)"
                        );
                        rejected += 1;
                        continue;
                    }

                    // Register shards immediately (size-check only) so the API server
                    // starts fast. Full BLAKE3 verification runs in background after startup.
                    for shard_info in &manifest.shards {
                        let shard_path = self.shard_path(&model_id, shard_info.index);
                        if !shard_path.exists() {
                            continue;
                        }

                        // Strict size check: shard files written by acquisition
                        // are the exact `size_bytes` from the manifest. Any
                        // deviation indicates either a partial download, a
                        // truncated file, or tampering. The previous ±10%
                        // window let an adversary deliver shards up to 9%
                        // truncated/padded that would still pass the startup
                        // gate before the background BLAKE3 verification ran.
                        // We keep `size_bytes == 0` as the "size unknown" escape
                        // hatch for legacy/incomplete manifests.
                        let size_ok = std::fs::metadata(&shard_path)
                            .map(|m| shard_info.size_bytes == 0 || m.len() == shard_info.size_bytes)
                            .unwrap_or(false);
                        if size_ok {
                            shards.push((model_id.clone(), shard_info.clone()));
                        } else {
                            // Says what is actually wrong. The old message
                            // claimed "too small", which is wrong half the time
                            // — the reported case was 39% too LARGE — and sent
                            // anyone reading it looking for a truncated download.
                            if let Some((actual, expected)) = quarantine_shard_if_size_mismatch(
                                &shard_path,
                                shard_info.size_bytes,
                            ) {
                                tracing::warn!(
                                    model = %model_id,
                                    shard = shard_info.index,
                                    actual_bytes = actual,
                                    expected_bytes = expected,
                                    "Shard rejected: size disagrees with the manifest"
                                );
                            } else {
                                tracing::warn!(
                                    model = %model_id,
                                    shard = shard_info.index,
                                    "Shard rejected: unreadable or size unknown"
                                );
                            }
                            rejected += 1;
                        }
                    }
                }
                Err(e) => {
                    tracing::warn!(
                        model = %model_id,
                        error = %e,
                        "Failed to load manifest, skipping"
                    );
                    rejected += 1;
                }
            }
        }

        let model_count = shards
            .iter()
            .map(|(m, _)| m)
            .collect::<std::collections::HashSet<_>>()
            .len();
        tracing::info!(
            model_count,
            total_shards = shards.len(),
            rejected_count = rejected,
            "DIAG: load_all_local complete"
        );
        Ok(shards)
    }

    /// Get the path to the temporary file used during shard download.
    pub fn shard_tmp_path(&self, model_id: &ModelId, index: u32) -> PathBuf {
        let mut p = self.shard_path(model_id, index);
        p.set_extension("bin.tmp");
        p
    }

    /// Size on disk of the partial `.tmp` file (0 if none). Used by callers
    /// to resume P2P shard downloads from where a prior run left off.
    pub fn tmp_size(&self, model_id: &ModelId, index: u32) -> u64 {
        std::fs::metadata(self.shard_tmp_path(model_id, index))
            .map(|m| m.len())
            .unwrap_or(0)
    }

    /// Write a chunk of shard data to disk (for progressive downloads).
    /// Writes to a .tmp file; call `finalize_shard` to atomically rename.
    pub fn write_chunk(
        &self,
        model_id: &ModelId,
        index: u32,
        offset: u64,
        data: &[u8],
    ) -> Result<(), SwarmError> {
        let tmp_path = self.shard_tmp_path(model_id, index);
        if let Some(parent) = tmp_path.parent() {
            std::fs::create_dir_all(parent).map_err(SwarmError::Io)?;
        }

        // Atomic truncate on first write (offset == 0) to clean up partial downloads
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(offset == 0)
            .open(&tmp_path)
            .map_err(SwarmError::Io)?;

        file.seek(SeekFrom::Start(offset)).map_err(SwarmError::Io)?;
        file.write_all(data).map_err(SwarmError::Io)?;

        Ok(())
    }

    /// Atomically finalize a shard download by renaming .tmp → .bin.
    /// Returns error if the .tmp file is missing (e.g., concurrent cleanup).
    pub fn finalize_shard(&self, model_id: &ModelId, index: u32) -> Result<(), SwarmError> {
        let tmp_path = self.shard_tmp_path(model_id, index);
        let final_path = self.shard_path(model_id, index);
        // No exists() check — let rename fail atomically to avoid TOCTOU race
        std::fs::rename(&tmp_path, &final_path).map_err(SwarmError::Io)?;
        Ok(())
    }

    /// Clean up leftover .tmp files from interrupted downloads on startup — but
    /// a partial download that can be gone on with ([`PARTIAL_KEPT_FOR`]).
    pub fn cleanup_tmp_files(&self) {
        let models_dir = self.models_dir();
        if !models_dir.exists() {
            return;
        }
        if let Ok(entries) = std::fs::read_dir(&models_dir) {
            for entry in entries.flatten() {
                if entry.path().is_dir() {
                    Self::cleanup_tmp_files_in_dir(&entry.path());
                }
            }
        }
    }

    /// Clean up leftover `.tmp` files in a specific directory.
    ///
    /// Takes the HuggingFace path's `<shard>.bin.tmp.layout` sidecar with the
    /// `.tmp` it describes. That sidecar pins a partial download to the tensor
    /// layout it was fetched against, so it means nothing once the partial is
    /// gone — aria2 calls this a "defunct control file" and removes it for the
    /// same reason. Leaving it behind littered the model directory with files
    /// nothing would ever read again, and made the pair of them look like a
    /// resumable download to anyone reading the directory.
    ///
    /// A pair written to within [`PARTIAL_KEPT_FOR`] stays: the sidecar vouches
    /// for what the partial holds, byte for byte (`huggingface::landing`), so
    /// the next download goes on behind it. Every restart, an update's too, threw
    /// such parts away until 2026-12-27.
    pub fn cleanup_tmp_files_in_dir(dir: &std::path::Path) {
        if !dir.exists() {
            return;
        }
        if let Ok(files) = std::fs::read_dir(dir) {
            for file in files.flatten() {
                let path = file.path();
                let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                    continue;
                };
                if can_be_gone_on_with(&path) {
                    tracing::info!(path = %path.display(), "Keeping a partial download to go on with");
                } else if name.ends_with(".tmp") {
                    tracing::info!(path = %path.display(), "Cleaning up leftover .tmp shard file");
                    let _ = std::fs::remove_file(&path);
                } else if name.ends_with(".tmp.layout") {
                    tracing::info!(
                        path = %path.display(),
                        "Cleaning up the layout sidecar of a leftover .tmp shard file"
                    );
                    let _ = std::fs::remove_file(&path);
                }
            }
        }
    }

    /// Delete a shard file from disk.
    pub fn delete_shard(&self, model_id: &ModelId, index: u32) -> Result<(), SwarmError> {
        let path = self.shard_path(model_id, index);
        if path.exists() {
            std::fs::remove_file(&path).map_err(SwarmError::Io)?;
        }
        Ok(())
    }
}

/// How long the startup sweep keeps a partial download nothing went on with: a
/// laptop shut over the weekend goes on where it was, and a model given up on
/// does not hold its bytes for good. Over its storage budget a node takes one
/// sooner (`daemon::background::reclaim_failed_downloads_in`).
pub const PARTIAL_KEPT_FOR: std::time::Duration = std::time::Duration::from_secs(7 * 24 * 60 * 60);

/// Is `path` half of a partial download worth keeping: the `.tmp` of a part, or
/// its `.tmp.layout`, with the other half beside it and written to lately?
fn can_be_gone_on_with(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    let partial = path.with_file_name(name.strip_suffix(".layout").unwrap_or(name));
    let note = path.with_file_name(format!("{}.layout", name.trim_end_matches(".layout")));
    let written = |p: &Path| std::fs::metadata(p).and_then(|m| m.modified()).ok();
    match (written(&partial), written(&note)) {
        (Some(_), Some(noted)) => noted.elapsed().is_ok_and(|since| since < PARTIAL_KEPT_FOR),
        _ => false,
    }
}

/// How long a model's derived files are left alone after one of them was
/// written, whatever the model holds — see [`cleanup_orphaned_model_files`].
/// An hour covers a writer that registers no download, between its header and
/// its first part; it delays giving back a cancelled download's files by no more
/// than that.
pub const DERIVED_FILES_KEPT_FOR: std::time::Duration = std::time::Duration::from_secs(60 * 60);

/// How long the header of a model held in no part is kept past its last use
/// (#659) — the one derived file a request reads before anything is held, and
/// the one a plan needs: given back an hour after its write, the first ask
/// after each restart waited 1-3 s to fetch it again. Prune measures the use
/// (`prune::header_kept_by_use`); it is charged to the node's storage
/// meanwhile, 1-25 MB a model.
pub const HEADER_KEPT_AFTER_USE: std::time::Duration = std::time::Duration::from_secs(24 * 60 * 60);

/// The most bytes of such headers kept while the storage given to SwarmLLM is
/// full (#721): those of the models used last, half of one part in all. Full is
/// how a node that shares its disk stands every day, and giving every header
/// back then made each return to a model held by others fetch it again: 69 in
/// one day on the live node, 1.7-3 s of the question's wait each, on a fast
/// line.
pub const HEADERS_KEPT_WHEN_FULL: u64 = 256 * 1024 * 1024;

/// Say on the file itself that `header` was used now, so that a restart does
/// not forget it. The ACCESS time: the write time tells a sweep that a download
/// is at work here ([`DERIVED_FILES_KEPT_FOR`]).
pub fn note_header_used(header: &std::path::Path) {
    let used = std::fs::FileTimes::new().set_accessed(std::time::SystemTime::now());
    if let Ok(file) = std::fs::File::options().write(true).open(header) {
        let _ = file.set_times(used);
    }
}

/// How long ago `header` was last used, and its size; `None` where there is no
/// such file or its time cannot be read. A time ahead of the clock is now.
pub fn header_last_used(
    header: &std::path::Path,
    now: std::time::SystemTime,
) -> Option<(std::time::Duration, u64)> {
    let file = std::fs::metadata(header).ok()?;
    let used = file.accessed().ok()?;
    Some((now.duration_since(used).unwrap_or_default(), file.len()))
}

/// Remove the derived files a model leaves behind once none of its parts are
/// held any more, and report the bytes reclaimed.
///
/// `gguf_header.bin`, `tied_output_weight.bin` and `mmproj.gguf` are not
/// shards, so prune never touched them and `held_shard_bytes` never saw them.
/// A cancelled download therefore left ~287 MB attached to a model counting as
/// zero shards and zero bytes, and repeated cancels accumulated disk nothing
/// swept. Now that `held_disk_bytes` CHARGES for them, they have to be
/// reclaimable: a figure that counts bytes prune cannot free makes a node near
/// its limit shed shards forever chasing a floor it can never reach.
///
/// Losing them is cheap where it is not free. `tied_output_weight.bin` — 95% of
/// the gap measured on the live node — is read only by a last part held without
/// part 0, whose load asks for it again (`SharedState::side_files_asked_for`);
/// the header is ~6 MB and fetched again by the next request that needs it
/// (`SharedState::model_header_here`). Until #580 nothing did: the geometry
/// stayed in memory, so the fetch before routing skipped it, and every prompt
/// on this computer was rendered from the model's name.
///
/// **Four conditions, all required, because this deletes files.** The registry
/// must record no held shard for the model (`held_shards == 0`, which includes
/// the `MMPROJ_SHARD_INDEX` sentinel, so a node holding only a vision encoder is
/// skipped); no `shard_NNN.bin` may remain on disk (a file present but
/// unregistered means the model is mid-adoption, not gone); no download of it
/// may be under way (`download_under_way`, from
/// `ModelMgmt::model_download_under_way` — a part being written, or a download
/// registered and not finished); and no derived file of it may have been written
/// within [`DERIVED_FILES_KEPT_FOR`]. `manifest.json` and `hf_source.json` are
/// kept — they are what the model IS, they are tiny, and deleting them unlists a
/// model the user may still want.
///
/// **The last two close the gap BEFORE a download's first part.** A download
/// fetches the header and the side files first, and claims a part only when its
/// fetch starts — so with nothing held and nothing claimed yet, a sweep in
/// between took the header it had just fetched (2026-11-17 07:33:03 → 07:33:06 on
/// the live node, a dashboard download of Qwen3.5-4B). The download ended
/// "Final manifest regeneration failed", and the model, all six parts landed,
/// would not load until a restart fetched the header again. The age is the
/// guard for a writer that registers nothing (the download pass learning a
/// header for its plans), as `git gc` runs `git prune --expire 2.weeks.ago` because
/// a writer creates objects before the refs that name them; Gitaly pruned with
/// `now` and lost objects that way ("housekeeping: Don't prune recent objects").
/// A file whose age cannot be read counts as new.
///
/// `keep_header`: the header is still in use (#659, [`HEADER_KEPT_AFTER_USE`])
/// and stays, while the other derived files go as before.
pub fn cleanup_orphaned_model_files(
    dir: &std::path::Path,
    model_id: &ModelId,
    held_shards: usize,
    download_under_way: bool,
    keep_header: bool,
    now: std::time::SystemTime,
) -> u64 {
    if held_shards > 0 || download_under_way || !dir.exists() {
        return 0;
    }
    let Ok(files) = std::fs::read_dir(dir) else {
        return 0;
    };
    let mut derived = Vec::new();
    for file in files.flatten() {
        let path = file.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        // A shard still on disk means this model is not orphaned, whatever the
        // registry currently says. Give up on the whole directory.
        if name.starts_with("shard_") && name.ends_with(".bin") {
            return 0;
        }
        if name == HEADER_FILENAME
            || name == MMPROJ_FILENAME
            || name == crate::inference::split::TIED_OUTPUT_FILENAME
            || name == crate::inference::split::ROPE_FREQS_FILENAME
        {
            // A derived file written just now means a writer is at work in this
            // directory: leave all of it, as a shard file does.
            if !file.metadata().is_ok_and(|m| written_long_ago(&m, now)) {
                return 0;
            }
            if keep_header && name == HEADER_FILENAME {
                continue;
            }
            derived.push(path);
        }
    }
    let mut reclaimed = 0u64;
    for path in derived {
        let size = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        if std::fs::remove_file(&path).is_ok() {
            reclaimed = reclaimed.saturating_add(size);
            tracing::info!(
                model = %model_id,
                path = %path.display(),
                bytes = size,
                "Reclaimed a derived file of a model this node no longer holds any part of"
            );
        }
    }
    reclaimed
}

/// Remove the side files `unread` of a model held in part — those no part here
/// is read with (`SharedState::side_files_no_part_reads`, #673) — and report
/// the bytes given back. One written within [`DERIVED_FILES_KEPT_FOR`] stays:
/// it may be there for a part about to land.
pub fn reclaim_unread_side_files(
    dir: &std::path::Path,
    model_id: &ModelId,
    unread: &[&str],
    now: std::time::SystemTime,
) -> u64 {
    let mut reclaimed = 0u64;
    for path in unread.iter().map(|name| dir.join(name)) {
        let Ok(file) = std::fs::metadata(&path) else {
            continue;
        };
        if !written_long_ago(&file, now) || std::fs::remove_file(&path).is_err() {
            continue;
        }
        reclaimed = reclaimed.saturating_add(file.len());
        tracing::info!(
            model = %model_id,
            path = %path.display(),
            bytes = file.len(),
            "Reclaimed a side file no part of this model here is read with"
        );
    }
    reclaimed
}

/// Was this derived file written longer than [`DERIVED_FILES_KEPT_FOR`] ago? An
/// age that cannot be read counts as new.
fn written_long_ago(file: &std::fs::Metadata, now: std::time::SystemTime) -> bool {
    file.modified()
        .ok()
        .and_then(|t| now.duration_since(t).ok())
        .is_some_and(|age| age >= DERIVED_FILES_KEPT_FOR)
}

/// Remove the leftover `.tmp` files of a model's shards that NOTHING is
/// currently writing, and report how many went.
///
/// The exclusion is the point. A directory sweep cannot tell a partial file
/// abandoned by a previous run from one a download is appending to right now,
/// and deleting the second kind is how two writers end up fighting over one
/// path: the live writer carries on into an unlinked inode, then stats a path
/// that holds somebody else's file, fails its size check, and deletes that one
/// too. A live download removes its own `.tmp` and layout sidecar together when
/// it is told to stop, which is the only place that pair can be moved as a unit.
///
/// `claims` is `ModelMgmt::shard_download_claims` — a shard with a claim has a
/// writer, and is left alone. A staging file it cannot tie to a part (a
/// header or side file being written, a whole-file download) is left to the
/// startup sweep: no claim says whether its writer is alive, and each such
/// writer removes its own file when it fails (#419).
pub fn cleanup_tmp_files_no_one_is_writing(
    dir: &std::path::Path,
    model_id: &ModelId,
    claims: &dashmap::DashSet<crate::types::ShardId>,
) -> usize {
    if !dir.exists() {
        return 0;
    }
    let Ok(files) = std::fs::read_dir(dir) else {
        return 0;
    };
    let mut removed = 0usize;
    for file in files.flatten() {
        let path = file.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if !name.ends_with(".tmp") && !name.ends_with(".tmp.layout") {
            continue;
        }
        // A manifest save stages under its own name and renames within
        // microseconds; it is not a download partial and nothing here can tell
        // a live one from a stale one. Deleting it mid-write turns an atomic
        // save into a failure — and the startup sweep, which runs when no
        // writer exists, is where a genuinely stale one is cleared.
        if name.starts_with(MANIFEST_FILENAME) {
            continue;
        }
        // `shard_007.bin.tmp` and `shard_007.bin.tmp.layout` both belong to
        // shard 7, and `mmproj.gguf.tmp` to the vision encoder's sentinel
        // shard, whose download holds a claim the same way. Since the sweep
        // runs every 10 minutes (`daemon::background::spawn_failed_download_reclaim`),
        // not only at startup, a live mmproj download must be found by its
        // claim too — it used to be swept as a name with no index. A staging
        // name no part owns has no claim to ask, so it is not this sweep's to
        // judge (#419): `gguf_header.bin.tmp` and the side files are written in
        // one go and renamed, a whole-file download streams for minutes, and
        // either was deleted from under its writer here.
        let Some(index) = claim_index_from_tmp_name(name) else {
            tracing::debug!(
                path = %path.display(),
                "Leaving a staging file no part owns to the startup sweep"
            );
            continue;
        };
        let sid = crate::types::ShardId {
            model_id: model_id.clone(),
            index,
        };
        if claims.contains(&sid) {
            tracing::debug!(
                path = %path.display(),
                "Leaving a partial shard alone — a download is writing it"
            );
            continue;
        }
        tracing::info!(path = %path.display(), "Cleaning up leftover .tmp shard file");
        if std::fs::remove_file(&path).is_ok() {
            removed += 1;
        }
    }
    removed
}

/// The shard index a download claims while it writes this staging file: the
/// NNN of `shard_NNN.bin.tmp` / `shard_NNN.bin.tmp.layout`, or the vision
/// encoder's sentinel for `mmproj.gguf.tmp`.
fn claim_index_from_tmp_name(name: &str) -> Option<u32> {
    if name
        .strip_prefix(MMPROJ_FILENAME)
        .is_some_and(|rest| rest.starts_with(".tmp"))
    {
        return Some(crate::types::MMPROJ_SHARD_INDEX);
    }
    let digits = name.strip_prefix("shard_")?;
    let end = digits.find(|c: char| !c.is_ascii_digit())?;
    digits[..end].parse().ok()
}

#[cfg(test)]
mod orphaned_model_file_tests {
    use super::{
        cleanup_orphaned_model_files, reclaim_unread_side_files, DERIVED_FILES_KEPT_FOR,
        HEADER_FILENAME, MANIFEST_FILENAME,
    };
    use crate::inference::split::TIED_OUTPUT_FILENAME;
    use crate::types::ModelId;
    use std::time::{Duration, SystemTime};

    fn model_id() -> ModelId {
        ModelId("llama-3.2-1b-instruct-q8-0".into())
    }

    /// A sweep run long enough after the fixture's files were written that
    /// their age protects nothing.
    fn later() -> SystemTime {
        SystemTime::now() + DERIVED_FILES_KEPT_FOR + Duration::from_secs(60)
    }

    /// Writes a directory in the shape a cancelled download leaves: the derived
    /// files, the manifest, and no shard at all.
    fn orphaned_dir() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join(HEADER_FILENAME), vec![7u8; 4096]).unwrap();
        std::fs::write(dir.path().join(TIED_OUTPUT_FILENAME), vec![7u8; 8192]).unwrap();
        std::fs::write(dir.path().join(MANIFEST_FILENAME), b"{}").unwrap();
        dir
    }

    /// **The leak this exists for.** A cancelled download leaves the header and
    /// the tied output weight behind — ~287 MB measured — attached to a model
    /// that now counts as zero shards and therefore zero bytes. Nothing swept
    /// them, so repeated cancels accumulated disk the budget could not see.
    #[test]
    fn a_model_with_no_parts_left_gives_its_derived_files_back() {
        let dir = orphaned_dir();

        let freed = cleanup_orphaned_model_files(dir.path(), &model_id(), 0, false, false, later());

        assert_eq!(freed, 4096 + 8192, "both derived files are reclaimed");
        assert!(!dir.path().join(HEADER_FILENAME).exists());
        assert!(!dir.path().join(TIED_OUTPUT_FILENAME).exists());
        assert!(
            dir.path().join(MANIFEST_FILENAME).exists(),
            "the manifest is what the model IS — deleting it unlists a model the user may still want"
        );
    }

    /// Guard one: the registry still records a held part. A node holding only a
    /// vision encoder lands here too, since mmproj registers under the
    /// `MMPROJ_SHARD_INDEX` sentinel.
    #[test]
    fn a_model_still_holding_a_part_keeps_everything() {
        let dir = orphaned_dir();

        let freed = cleanup_orphaned_model_files(dir.path(), &model_id(), 1, false, false, later());

        assert_eq!(freed, 0);
        assert!(dir.path().join(TIED_OUTPUT_FILENAME).exists());
    }

    /// Guard two: a shard file on disk means the model is mid-adoption, not
    /// gone, whatever the registry currently says. The header it would need is
    /// exactly what must not be deleted underneath it.
    #[test]
    fn a_shard_file_on_disk_stops_the_sweep_even_if_the_registry_says_zero() {
        let dir = orphaned_dir();
        std::fs::write(dir.path().join("shard_000.bin"), b"bytes").unwrap();

        let freed = cleanup_orphaned_model_files(dir.path(), &model_id(), 0, false, false, later());

        assert_eq!(freed, 0);
        assert!(dir.path().join(HEADER_FILENAME).exists());
        assert!(dir.path().join(TIED_OUTPUT_FILENAME).exists());
    }

    /// Guard three: a download is under way. Taking the header out from under a
    /// running acquisition is the same class of mistake as sweeping a `.tmp`
    /// somebody is appending to.
    #[test]
    fn a_download_under_way_stops_the_sweep() {
        let dir = orphaned_dir();

        let freed = cleanup_orphaned_model_files(dir.path(), &model_id(), 0, true, false, later());

        assert_eq!(freed, 0);
        assert!(dir.path().join(HEADER_FILENAME).exists());
    }

    /// Guard four (2026-11-17): a header written moments ago is kept though
    /// nothing is registered — the writer that fetched it may claim nothing
    /// before its first part, which is how the live node's sweep took a
    /// download's header three seconds after it landed.
    #[test]
    fn a_derived_file_written_just_now_is_kept_with_nothing_registered() {
        let dir = orphaned_dir();

        let freed = cleanup_orphaned_model_files(
            dir.path(),
            &model_id(),
            0,
            false,
            false,
            SystemTime::now(),
        );

        assert_eq!(freed, 0, "the files were written moments ago");
        assert!(dir.path().join(HEADER_FILENAME).exists());
        assert!(dir.path().join(TIED_OUTPUT_FILENAME).exists());
    }

    /// One new file holds the whole directory: an old tied weight beside a
    /// header fetched just now is a download starting over, not an orphan.
    #[test]
    fn one_new_derived_file_keeps_the_old_ones_too() {
        let dir = orphaned_dir();
        let old = SystemTime::now() - DERIVED_FILES_KEPT_FOR - Duration::from_secs(60);
        std::fs::File::options()
            .write(true)
            .open(dir.path().join(TIED_OUTPUT_FILENAME))
            .unwrap()
            .set_modified(old)
            .unwrap();

        let freed = cleanup_orphaned_model_files(
            dir.path(),
            &model_id(),
            0,
            false,
            false,
            SystemTime::now(),
        );

        assert_eq!(freed, 0);
        assert!(dir.path().join(TIED_OUTPUT_FILENAME).exists());
    }

    /// #673: of a model held in part, only the file named as read by no part
    /// goes, and not within the hour it may be waiting for its part to land.
    #[test]
    fn a_side_file_no_part_reads_goes_an_hour_after_it_was_written() {
        let dir = orphaned_dir();
        let sweep = |now| {
            let unread = [TIED_OUTPUT_FILENAME, "not_here.bin"];
            reclaim_unread_side_files(dir.path(), &model_id(), &unread, now)
        };
        assert_eq!(sweep(SystemTime::now()), 0, "written moments ago");
        assert!(dir.path().join(TIED_OUTPUT_FILENAME).exists());
        assert_eq!(sweep(later()), 8192);
        assert!(!dir.path().join(TIED_OUTPUT_FILENAME).exists());
        assert!(dir.path().join(HEADER_FILENAME).exists(), "never named");
    }
}

#[cfg(test)]
mod tests {
    // NOTE: `shard_file_present` tests live here rather than in the health
    // monitor because the monitor needs a whole daemon to construct. The
    // predicate is the part that can be wrong (path building, sanitisation);
    // the monitor's use of it is a two-line retain.

    /// A model folder with no manifest is reported as rejecting parts only
    /// where it holds a part file: an emptied folder — or one holding only a
    /// derived header — has nothing to reject (Proxmox, 2026-12-17: eight
    /// empty folders warned at every start).
    #[test]
    fn a_folder_without_parts_rejects_nothing() {
        let dir = tempfile::tempdir().unwrap();
        assert!(!super::holds_part_files(dir.path()), "an empty folder");
        std::fs::write(dir.path().join("gguf_header.bin"), b"h").unwrap();
        assert!(
            !super::holds_part_files(dir.path()),
            "a derived header is not a part"
        );
        std::fs::write(dir.path().join(super::shard_filename(3)), b"p").unwrap();
        assert!(super::holds_part_files(dir.path()), "a part file");
        assert!(
            super::holds_part_files(&dir.path().join("gone")),
            "an unreadable folder is still reported"
        );
    }

    #[test]
    fn a_deleted_shard_file_is_reported_absent() {
        // The reported failure: a user frees space with `rm -rf` (the only
        // method offered — there is no remove command), and the node keeps
        // announcing the shard to the swarm and telling `swarmllm privacy` it
        // is held, until a restart.
        let dir = tempfile::tempdir().unwrap();
        let store = super::ShardStore::new(dir.path());
        let shard = crate::types::ShardId {
            model_id: crate::types::ModelId("qwen2.5-0.5b-instruct-fp16".into()),
            index: 1,
        };

        assert!(!store.shard_file_present(&shard), "nothing written yet");

        let path = store.shard_path(&shard.model_id, shard.index);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, b"shard bytes").unwrap();
        assert!(store.shard_file_present(&shard));

        std::fs::remove_file(&path).unwrap();
        assert!(
            !store.shard_file_present(&shard),
            "deletion must be visible immediately, not at the next restart"
        );
    }

    #[test]
    fn an_incomplete_download_still_counts_as_present() {
        // A shard being downloaded occupies its final path while short of its
        // full size. Treating that as absent would make the node retract a
        // shard it is in the middle of acquiring; judging contents belongs to
        // `verify_shard`, not here.
        let dir = tempfile::tempdir().unwrap();
        let store = super::ShardStore::new(dir.path());
        let shard = crate::types::ShardId {
            model_id: crate::types::ModelId("m".into()),
            index: 0,
        };
        let path = store.shard_path(&shard.model_id, shard.index);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, b"").unwrap();

        assert!(store.shard_file_present(&shard));
    }

    #[test]
    fn a_held_image_reader_is_found_where_it_was_downloaded() {
        // The image reader is a part under a sentinel index, written by its
        // download as `mmproj.gguf`. The health monitor's reconcile asks
        // `missing_shard_reason` of every part this node claims; when the path
        // was `shard_4294967295.bin` it answered Absent, the claim was
        // withdrawn minutes after the download, and pictures sent here then
        // found no reader (2026-10-19, gotcha #901).
        let dir = tempfile::tempdir().unwrap();
        let store = super::ShardStore::new(dir.path());
        let reader = crate::types::ShardId {
            model_id: crate::types::ModelId("gemma-3-4b-it-q4-k-m".into()),
            index: crate::types::MMPROJ_SHARD_INDEX,
        };
        let downloaded =
            super::model_dir(dir.path(), &reader.model_id.0).join(super::MMPROJ_FILENAME);
        std::fs::create_dir_all(downloaded.parent().unwrap()).unwrap();
        std::fs::write(&downloaded, b"GGUF").unwrap();

        assert_eq!(store.shard_path(&reader.model_id, reader.index), downloaded);
        assert!(store.shard_file_present(&reader));
        assert_eq!(store.missing_shard_reason(&reader), None);

        store.delete_shard(&reader.model_id, reader.index).unwrap();
        assert!(!downloaded.exists(), "deleting the reader deletes its file");
        assert_eq!(
            store.missing_shard_reason(&reader),
            Some(super::MissingShard::Absent)
        );
    }

    use super::*;

    #[test]
    fn shard_path_format() {
        let store = ShardStore::new(Path::new("/data"));
        let path = store.shard_path(&ModelId("test-model".into()), 5);
        assert_eq!(
            path.to_string_lossy(),
            "/data/models/test-model/shard_005.bin"
        );
    }

    #[test]
    fn write_and_verify_shard() {
        let dir = tempfile::tempdir().unwrap();
        let store = ShardStore::new(dir.path());
        let model_id = ModelId("test".into());
        let data = b"test shard data for verification";

        // Write shard (goes to .tmp)
        store.write_chunk(&model_id, 0, 0, data).unwrap();
        // Finalize (.tmp → .bin)
        store.finalize_shard(&model_id, 0).unwrap();

        // Compute expected hash
        let expected_hash = *blake3::hash(data).as_bytes();

        let info = ShardInfo {
            index: 0,
            layer_range: (0, 1),
            size_bytes: data.len() as u64,
            hash: expected_hash,
            tensors: vec![],
        };

        // Verify should succeed
        assert!(store
            .verify_shard(
                &model_id,
                &info,
                OnMismatch::Quarantine,
                &checks(),
                Reread::Always
            )
            .is_ok());
    }

    #[test]
    fn verify_corrupt_shard_fails() {
        let dir = tempfile::tempdir().unwrap();
        let store = ShardStore::new(dir.path());
        let model_id = ModelId("test".into());
        let data = b"test shard data";

        store.write_chunk(&model_id, 0, 0, data).unwrap();
        store.finalize_shard(&model_id, 0).unwrap();

        let info = ShardInfo {
            index: 0,
            layer_range: (0, 1),
            size_bytes: data.len() as u64,
            hash: [0xFF; 32], // Wrong hash
            tensors: vec![],
        };

        assert!(store
            .verify_shard(
                &model_id,
                &info,
                OnMismatch::Quarantine,
                &checks(),
                Reread::Always
            )
            .is_err());

        // Verify file was quarantined
        let quarantine = store
            .shard_path(&model_id, 0)
            .with_extension("bin.quarantine");
        assert!(quarantine.exists());
    }

    /// The same mismatch, with the bytes KEPT: still an error, still reported,
    /// but the file is exactly where it was and nothing was moved aside.
    ///
    /// This is the half that was missing. A hash reaching us by gossip is a
    /// claim about the claimant's build — `slugify_model_name` collapses every
    /// independent build of a model into one id, so a peer holding a different
    /// quantisation contradicts us as a matter of course — and quarantining on
    /// it deleted 507 MB of good bytes on a live node, which the subsequent
    /// origin fetch then returned byte-identical.
    #[test]
    fn keeping_the_bytes_leaves_the_file_exactly_where_it_was() {
        let dir = tempfile::tempdir().unwrap();
        let store = ShardStore::new(dir.path());
        let model_id = ModelId("test".into());
        let data = b"test shard data";

        store.write_chunk(&model_id, 0, 0, data).unwrap();
        store.finalize_shard(&model_id, 0).unwrap();

        let info = ShardInfo {
            index: 0,
            layer_range: (0, 1),
            size_bytes: data.len() as u64,
            hash: [0xFF; 32], // a hash this node has no origin backing for
            tensors: vec![],
        };

        // The disagreement is still reported — keeping the bytes is not the
        // same as pretending they matched.
        assert!(matches!(
            store.verify_shard(
                &model_id,
                &info,
                OnMismatch::KeepBytes,
                &checks(),
                Reread::Always
            ),
            Err(SwarmError::ShardIntegrity { .. })
        ));

        let shard = store.shard_path(&model_id, 0);
        assert!(
            shard.exists(),
            "the bytes must survive a mismatch against an unbacked hash"
        );
        assert_eq!(
            std::fs::read(&shard).unwrap(),
            data,
            "and be untouched, not merely present"
        );
        assert!(
            !shard.with_extension("bin.quarantine").exists(),
            "nothing may be moved aside"
        );
    }

    #[test]
    fn load_all_local_empty() {
        let dir = tempfile::tempdir().unwrap();
        let store = ShardStore::new(dir.path());
        let shards = store.load_all_local().unwrap();
        assert!(shards.is_empty());
    }

    #[test]
    fn delete_shard_removes_file() {
        let dir = tempfile::tempdir().unwrap();
        let store = ShardStore::new(dir.path());
        let model_id = ModelId("test".into());

        store.write_chunk(&model_id, 0, 0, b"data").unwrap();
        store.finalize_shard(&model_id, 0).unwrap();
        assert!(store.shard_path(&model_id, 0).exists());

        store.delete_shard(&model_id, 0).unwrap();
        assert!(!store.shard_path(&model_id, 0).exists());
    }

    // --- sanitize_path_component tests ---

    #[test]
    fn sanitize_replaces_forward_slash() {
        assert_eq!(sanitize_path_component("a/b/c"), "a_b_c");
    }

    #[test]
    fn sanitize_replaces_backslash() {
        assert_eq!(sanitize_path_component("a\\b\\c"), "a_b_c");
    }

    #[test]
    fn sanitize_replaces_dot_dot() {
        assert_eq!(sanitize_path_component(".."), "_");
        // "/" replaced first → "a_.._b", then ".." replaced → "a___b"
        assert_eq!(sanitize_path_component("a/../b"), "a___b");
    }

    #[test]
    fn sanitize_combined_traversal_attack() {
        // "../../etc/passwd" → replace / → ".._.._etc_passwd" → replace .. → "____etc_passwd"
        let result = sanitize_path_component("../../etc/passwd");
        assert!(!result.contains(".."), "must not contain '..'");
        assert!(!result.contains('/'), "must not contain '/'");
        assert_eq!(result, "____etc_passwd");
    }

    #[test]
    fn sanitize_normal_strings_unchanged() {
        assert_eq!(sanitize_path_component("my-model-v1"), "my-model-v1");
        assert_eq!(
            sanitize_path_component("TinyLlama-1.1B-Q4_K_M"),
            "TinyLlama-1.1B-Q4_K_M"
        );
        assert_eq!(
            sanitize_path_component("meta-llama_Llama-3-8B"),
            "meta-llama_Llama-3-8B"
        );
    }

    #[test]
    fn sanitize_empty_string() {
        // Empty strings become "_" to prevent path issues
        assert_eq!(sanitize_path_component(""), "_");
    }

    #[test]
    fn sanitize_single_dot() {
        // A single dot is unsafe — resolves to parent dir causing collisions
        assert_eq!(sanitize_path_component("."), "_");
    }

    #[test]
    fn sanitize_triple_dots() {
        // "..." contains ".." so the first two dots become "_", leaving "_."
        assert_eq!(sanitize_path_component("..."), "_.");
    }

    #[test]
    fn sanitize_unicode() {
        // Unicode should pass through — only /, \, and .. are dangerous
        assert_eq!(sanitize_path_component("模型-v1"), "模型-v1");
        assert_eq!(sanitize_path_component("café-model"), "café-model");
    }

    #[test]
    fn sanitize_mixed_separators() {
        // "a/b\c/../d" → replace /,\ → "a_b_c_.._d" → replace .. → "a_b_c___d"
        assert_eq!(sanitize_path_component("a/b\\c/../d"), "a_b_c___d");
    }

    #[test]
    fn shard_path_sanitizes_model_id() {
        let store = ShardStore::new(Path::new("/data"));
        // Path traversal in model_id should be neutralized
        let path = store.shard_path(&ModelId("../../etc".into()), 0);
        assert!(
            !path.to_string_lossy().contains(".."),
            "Path should not contain '..' after sanitization: {}",
            path.display()
        );
        // "../../etc" → replace / → "_.._etc" wait no: ".._._etc" no.
        // "../../etc" → replace / → ".._.._etc" → replace .. → "____etc"
        assert_eq!(path.to_string_lossy(), "/data/models/____etc/shard_000.bin");
    }

    /// A shard that is the RIGHT size but the WRONG bytes is the sender's
    /// fault, and must be reported as an integrity failure so trust is docked.
    #[test]
    fn wrong_bytes_at_correct_size_is_an_integrity_failure() {
        let dir = tempfile::tempdir().unwrap();
        let store = ShardStore::new(dir.path());
        let model_id = ModelId("test".into());
        let data = b"exactly these bytes were expected";
        store.write_chunk(&model_id, 0, 0, data).unwrap();
        store.finalize_shard(&model_id, 0).unwrap();

        let mut wrong_hash = [0u8; 32];
        wrong_hash[0] = 0xAB;
        let info = ShardInfo {
            index: 0,
            layer_range: (0, 1),
            size_bytes: data.len() as u64,
            hash: wrong_hash,
            tensors: vec![],
        };
        match store.verify_shard(
            &model_id,
            &info,
            OnMismatch::Quarantine,
            &checks(),
            Reread::Always,
        ) {
            Err(SwarmError::ShardIntegrity { .. }) => {}
            other => panic!("expected ShardIntegrity, got {other:?}"),
        }
    }

    /// A short file is an INCOMPLETE transfer, not corruption. Reporting it as
    /// an integrity failure penalises the sender's trust for what is usually a
    /// dropped connection on our side.
    #[test]
    fn short_file_is_reported_as_incomplete_not_corrupt() {
        let dir = tempfile::tempdir().unwrap();
        let store = ShardStore::new(dir.path());
        let model_id = ModelId("test".into());
        let data = b"only part of it";
        store.write_chunk(&model_id, 0, 0, data).unwrap();
        store.finalize_shard(&model_id, 0).unwrap();

        let info = ShardInfo {
            index: 0,
            layer_range: (0, 1),
            // Manifest says the shard is much larger than what landed.
            size_bytes: (data.len() as u64) * 4,
            hash: blake3::hash(b"whatever the full content would be").into(),
            tensors: vec![],
        };
        match store.verify_shard(
            &model_id,
            &info,
            OnMismatch::Quarantine,
            &checks(),
            Reread::Always,
        ) {
            Err(SwarmError::ShardIncomplete {
                expected_bytes,
                actual_bytes,
            }) => {
                assert_eq!(expected_bytes, (data.len() as u64) * 4);
                assert_eq!(actual_bytes, data.len() as u64);
            }
            other => panic!("expected ShardIncomplete, got {other:?}"),
        }
    }

    /// A manifest with no declared size must not be treated as a mismatch —
    /// older manifests carry 0 and there is nothing to compare against.
    #[test]
    fn zero_declared_size_skips_the_length_gate() {
        let dir = tempfile::tempdir().unwrap();
        let store = ShardStore::new(dir.path());
        let model_id = ModelId("test".into());
        let data = b"content with no declared size";
        store.write_chunk(&model_id, 0, 0, data).unwrap();
        store.finalize_shard(&model_id, 0).unwrap();

        let info = ShardInfo {
            index: 0,
            layer_range: (0, 1),
            size_bytes: 0,
            hash: blake3::hash(data).into(),
            tensors: vec![],
        };
        assert!(
            store
                .verify_shard(
                    &model_id,
                    &info,
                    OnMismatch::Quarantine,
                    &checks(),
                    Reread::Always
                )
                .is_ok(),
            "a zero declared size must fall through to the hash check"
        );
    }

    fn checks() -> crate::model::parts_checked::PartsChecked {
        crate::model::parts_checked::PartsChecked::for_tests()
    }

    fn held_part(data: &[u8]) -> (tempfile::TempDir, ShardStore, ModelId, ShardInfo) {
        let dir = tempfile::tempdir().unwrap();
        let store = ShardStore::new(dir.path());
        let model_id = ModelId("test".into());
        store.write_chunk(&model_id, 0, 0, data).unwrap();
        store.finalize_shard(&model_id, 0).unwrap();
        let info = ShardInfo {
            index: 0,
            layer_range: (0, 1),
            size_bytes: data.len() as u64,
            hash: blake3::hash(data).into(),
            tensors: vec![],
        };
        (dir, store, model_id, info)
    }

    /// #477: a start used to hash every held part whole. A part checked once
    /// is taken on its record until it changes; the accept gate still reads.
    #[test]
    fn a_part_checked_once_is_not_read_again_until_it_changes() {
        let (_dir, store, model_id, info) = held_part(b"bytes of a held part");
        let checks = checks();
        let verify =
            |reread| store.verify_shard(&model_id, &info, OnMismatch::KeepBytes, &checks, reread);
        assert_eq!(verify(Reread::IfChanged).unwrap(), Checked::Read);
        assert_eq!(verify(Reread::IfChanged).unwrap(), Checked::Recorded);
        assert_eq!(verify(Reread::Always).unwrap(), Checked::Read);
        // Damaged in place, same size — the modification time moves (set a
        // second on, as a coarse clock could otherwise hide it).
        let path = store.shard_path(&model_id, 0);
        std::fs::write(&path, b"BYTES OF A HELD PART").unwrap();
        std::fs::File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(std::time::SystemTime::now() + std::time::Duration::from_secs(1))
            .unwrap();
        assert!(matches!(
            verify(Reread::IfChanged),
            Err(SwarmError::ShardIntegrity { .. })
        ));
    }

    #[test]
    fn a_part_that_fails_its_check_is_never_recorded() {
        let (_dir, store, model_id, mut info) = held_part(b"bytes of a held part");
        info.hash = [0xAB; 32];
        let checks = checks();
        for _ in 0..2 {
            assert!(matches!(
                store.verify_shard(
                    &model_id,
                    &info,
                    OnMismatch::KeepBytes,
                    &checks,
                    Reread::IfChanged
                ),
                Err(SwarmError::ShardIntegrity { .. })
            ));
        }
        assert!(checks.is_empty());
    }

    #[test]
    fn a_record_of_another_hash_does_not_answer_a_new_expectation() {
        // The bytes passed against one hash; the manifest now names another
        // (#224): the part is read again, and fails.
        let (_dir, store, model_id, info) = held_part(b"bytes of a held part");
        let checks = checks();
        store
            .verify_shard(
                &model_id,
                &info,
                OnMismatch::KeepBytes,
                &checks,
                Reread::IfChanged,
            )
            .unwrap();
        let mut renamed = info.clone();
        renamed.hash = [0xCD; 32];
        assert!(store
            .verify_shard(
                &model_id,
                &renamed,
                OnMismatch::KeepBytes,
                &checks,
                Reread::IfChanged
            )
            .is_err());
    }

    #[test]
    fn the_background_pace_reads_and_records_like_any_check() {
        let (_dir, store, model_id, info) = held_part(&vec![7u8; 3 * 1024 * 1024 + 5]);
        let checks = checks();
        let pace = crate::model::read_pace::ReadPace::with_rate(
            0,
            std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
        );
        let verify = || {
            store.verify_shard(
                &model_id,
                &info,
                OnMismatch::KeepBytes,
                &checks,
                Reread::IfChangedPaced(&pace),
            )
        };
        assert_eq!(verify().unwrap(), Checked::Read);
        assert_eq!(verify().unwrap(), Checked::Recorded);
    }

    /// A part replaced while the background pass read it — a repair's good
    /// copy renamed over a bad one — is judged on NOTHING: the hash is of the
    /// old file, and quarantining on it would throw the good copy away.
    #[cfg(unix)]
    #[test]
    fn a_part_replaced_while_it_is_read_is_not_judged_on_the_old_bytes() {
        let chunk = crate::model::read_pace::CHUNK_BYTES;
        let good = vec![1u8; 2 * chunk];
        let (_dir, store, model_id, mut info) = held_part(&vec![9u8; 2 * chunk]);
        info.hash = blake3::hash(&good).into();
        let path = store.shard_path(&model_id, 0);
        // A chunk a second: the read sits in its first sleep while the
        // replacement lands — once its first chunk is read, never by a timer
        // (a 300 ms timer lost the race on a loaded run: the read started
        // after the replacement and hashed the good copy whole).
        let pace = crate::model::read_pace::ReadPace::with_rate(
            chunk as u64,
            std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
        );
        let err = std::thread::scope(|scope| {
            scope.spawn(|| {
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
                while pace.bytes_read() == 0 {
                    assert!(std::time::Instant::now() < deadline, "the read never began");
                    std::thread::sleep(std::time::Duration::from_millis(2));
                }
                let tmp = path.with_extension("bin.tmp");
                std::fs::write(&tmp, &good).unwrap();
                std::fs::rename(&tmp, &path).unwrap();
            });
            store
                .verify_shard(
                    &model_id,
                    &info,
                    OnMismatch::Quarantine,
                    &checks(),
                    Reread::IfChangedPaced(&pace),
                )
                .unwrap_err()
        });
        assert!(judged_nothing(&err), "{err:?}");
        assert_eq!(
            hash_file_blake3(&path).unwrap(),
            info.hash,
            "the good copy stays"
        );
        assert!(!path.with_extension("bin.quarantine").exists());
    }
}

#[cfg(test)]
mod size_mismatch_tests {
    use super::quarantine_shard_if_size_mismatch;

    fn tmpdir(name: &str) -> std::path::PathBuf {
        let d =
            std::env::temp_dir().join(format!("swarmllm-mismatch-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn write(path: &std::path::Path, len: usize) {
        std::fs::write(path, vec![0u8; len]).unwrap();
    }

    /// Whole means exactly the manifest's size (#334 (1)): a part 4% short
    /// or long is not this part, which the ±10% rule let through wherever
    /// nothing hashed; a size of 0 and a missing file make nothing whole.
    #[test]
    fn a_part_is_whole_only_at_exactly_its_size() {
        use super::shard_file_is_whole;
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("shard_000.bin");
        assert!(!shard_file_is_whole(&p, 1000), "no file");
        write(&p, 1000);
        assert!(shard_file_is_whole(&p, 1000));
        assert!(!shard_file_is_whole(&p, 0), "a size of 0 says nothing");
        write(&p, 960);
        assert!(!shard_file_is_whole(&p, 1000), "cut short");
        write(&p, 1040);
        assert!(!shard_file_is_whole(&p, 1000), "too long");
    }

    /// The reported case: shard 5 of meta-llama-3.1-8b was 728,334,336 bytes
    /// where the manifest said 523,304,960. It survived 16 releases reporting
    /// `missing_shards=1` with no explanation and no recovery.
    #[test]
    fn the_reported_oversized_shard_is_moved_aside() {
        let d = tmpdir("oversize");
        let p = d.join("shard_005.bin");
        // Scaled down by 1000x to keep the test cheap; the ratio is what matters.
        write(&p, 728_334);
        let got = quarantine_shard_if_size_mismatch(&p, 523_304);
        assert_eq!(got, Some((728_334, 523_304)));
        assert!(
            !p.exists(),
            "the bad file must free its name for a re-download"
        );
        assert!(
            d.join("shard_005.bin.mismatched").exists(),
            "evidence must be kept, not deleted"
        );
        let _ = std::fs::remove_dir_all(&d);
    }

    /// Truncated downloads are the other direction and must behave the same.
    #[test]
    fn an_undersized_shard_is_also_moved_aside() {
        let d = tmpdir("undersize");
        let p = d.join("shard_000.bin");
        write(&p, 100);
        assert_eq!(quarantine_shard_if_size_mismatch(&p, 500), Some((100, 500)));
        assert!(!p.exists());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_correct_shard_is_left_alone() {
        let d = tmpdir("exact");
        let p = d.join("shard_000.bin");
        write(&p, 4096);
        assert_eq!(quarantine_shard_if_size_mismatch(&p, 4096), None);
        assert!(p.exists(), "a valid shard must never be touched");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// `size_bytes == 0` is the documented "manifest carries no size" escape
    /// hatch. Quarantining on it would delete every shard of a legacy manifest.
    #[test]
    fn unknown_expected_size_never_quarantines() {
        let d = tmpdir("unknown");
        let p = d.join("shard_000.bin");
        write(&p, 4096);
        assert_eq!(quarantine_shard_if_size_mismatch(&p, 0), None);
        assert!(p.exists());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_missing_file_is_not_an_error() {
        let d = tmpdir("absent");
        assert_eq!(
            quarantine_shard_if_size_mismatch(&d.join("nope.bin"), 123),
            None
        );
        let _ = std::fs::remove_dir_all(&d);
    }
}

#[cfg(test)]
mod missing_shard_tests {
    use super::*;
    use crate::types::{ModelId, ShardId};

    fn store_with(name: &str) -> (tempfile::TempDir, ShardStore, ShardId) {
        let dir = tempfile::tempdir().unwrap();
        let store = ShardStore::new(dir.path());
        let model_id = ModelId("m".into());
        let sid = ShardId {
            model_id: model_id.clone(),
            index: 0,
        };
        let base = store.shard_path(&model_id, 0);
        std::fs::create_dir_all(base.parent().unwrap()).unwrap();
        if !name.is_empty() {
            let p = if name == "bin" {
                base.clone()
            } else {
                base.with_extension(name)
            };
            std::fs::write(&p, b"bytes").unwrap();
        }
        (dir, store, sid)
    }

    /// A shard that is present is not missing, whatever else is lying around.
    #[test]
    fn a_present_shard_has_no_missing_reason() {
        let (_d, store, sid) = store_with("bin");
        assert_eq!(store.missing_shard_reason(&sid), None);
    }

    /// The case this exists for. A quarantined shard's bytes are STILL THERE,
    /// and saying "gone from disk" sent an operator hunting for storage loss
    /// while a correct copy sat one `mv` away.
    #[test]
    fn a_quarantined_shard_is_not_reported_as_lost() {
        let (_d, store, sid) = store_with("bin.quarantine");
        assert_eq!(
            store.missing_shard_reason(&sid),
            Some(MissingShard::QuarantinedHashMismatch)
        );
        let why = store.missing_shard_reason(&sid).unwrap();
        assert!(
            why.explanation().contains("still there"),
            "the message must say the bytes survive: {}",
            why.explanation()
        );
        assert!(
            !why.explanation().contains("not on disk"),
            "must not claim the file is absent"
        );
    }

    /// A size mismatch is a different verdict with a different likely cause
    /// (truncated transfer), and uses a different suffix.
    #[test]
    fn a_size_mismatch_quarantine_is_told_apart() {
        let (_d, store, sid) = store_with("bin.mismatched");
        assert_eq!(
            store.missing_shard_reason(&sid),
            Some(MissingShard::QuarantinedSizeMismatch)
        );
    }

    /// Genuine loss must still be reported as loss — this must not turn every
    /// absence into a reassuring "it's probably quarantined".
    #[test]
    fn a_genuinely_absent_shard_is_still_reported_as_absent() {
        let (_d, store, sid) = store_with("");
        assert_eq!(store.missing_shard_reason(&sid), Some(MissingShard::Absent));
        assert!(store
            .missing_shard_reason(&sid)
            .unwrap()
            .explanation()
            .contains("not on disk"));
    }
}

#[cfg(test)]
mod cancel_cleanup_tests {
    use super::*;
    use crate::types::{ModelId, ShardId};

    fn touch(dir: &std::path::Path, name: &str) {
        std::fs::write(dir.join(name), b"partial").unwrap();
    }

    #[test]
    fn a_claim_index_is_read_from_every_download_staging_name() {
        assert_eq!(claim_index_from_tmp_name("shard_007.bin.tmp"), Some(7));
        assert_eq!(
            claim_index_from_tmp_name("shard_007.bin.tmp.layout"),
            Some(7)
        );
        assert_eq!(claim_index_from_tmp_name("shard_012.bin.tmp"), Some(12));
        assert_eq!(
            claim_index_from_tmp_name("mmproj.gguf.tmp"),
            Some(crate::types::MMPROJ_SHARD_INDEX)
        );
        // No download claims these: nothing to check, so they are swept.
        assert_eq!(claim_index_from_tmp_name("gguf_header.bin.tmp"), None);
        assert_eq!(claim_index_from_tmp_name("mmproj.gguf"), None);
    }

    /// The sweep runs every 10 minutes while the node is over its storage
    /// limit, so it meets LIVE downloads — the vision encoder's included, which
    /// writes `mmproj.gguf.tmp` under its sentinel shard's claim. Swept, its
    /// finished download fails the rename and starts again from nothing.
    #[test]
    fn the_sweep_leaves_alone_a_vision_encoder_being_downloaded() {
        let dir = tempfile::tempdir().unwrap();
        let mid = ModelId("llava-v1.5-7b".to_string());
        let claims: dashmap::DashSet<ShardId> = dashmap::DashSet::new();
        touch(dir.path(), "mmproj.gguf.tmp");
        claims.insert(ShardId {
            model_id: mid.clone(),
            index: crate::types::MMPROJ_SHARD_INDEX,
        });
        assert_eq!(
            cleanup_tmp_files_no_one_is_writing(dir.path(), &mid, &claims),
            0
        );
        assert!(dir.path().join("mmproj.gguf.tmp").exists());
        // With no download claiming it, it is a leftover and goes.
        claims.clear();
        assert_eq!(
            cleanup_tmp_files_no_one_is_writing(dir.path(), &mid, &claims),
            1
        );
    }

    /// Cancelling a download must not delete the partial file of a download
    /// that is still writing it. The writer removes its own `.tmp` and layout
    /// sidecar together when it notices the flag; a directory sweep cannot move
    /// that pair as a unit, and taking the file from under a live writer is how
    /// two writers end up fighting over one path.
    #[test]
    fn cancel_leaves_alone_the_partial_a_download_is_still_writing() {
        let dir = tempfile::tempdir().unwrap();
        let mid = ModelId("glm-4-9b".to_string());
        let claims: dashmap::DashSet<ShardId> = dashmap::DashSet::new();

        touch(dir.path(), "shard_003.bin.tmp");
        touch(dir.path(), "shard_003.bin.tmp.layout");
        touch(dir.path(), "shard_007.bin.tmp");
        touch(dir.path(), "shard_007.bin.tmp.layout");
        touch(dir.path(), "shard_001.bin"); // finished: never swept

        // Shard 7 has a live writer; shard 3 is left over from a previous run.
        claims.insert(ShardId {
            model_id: mid.clone(),
            index: 7,
        });

        let removed = cleanup_tmp_files_no_one_is_writing(dir.path(), &mid, &claims);

        assert_eq!(removed, 2, "only shard 3's pair should have gone");
        assert!(!dir.path().join("shard_003.bin.tmp").exists());
        assert!(!dir.path().join("shard_003.bin.tmp.layout").exists());
        assert!(
            dir.path().join("shard_007.bin.tmp").exists(),
            "a download is writing this — removing it puts two writers on one path"
        );
        assert!(
            dir.path().join("shard_007.bin.tmp.layout").exists(),
            "and its sidecar goes with it, not separately"
        );
        assert!(dir.path().join("shard_001.bin").exists());
    }

    /// A claim on ANOTHER model's shard 7 says nothing about this model's.
    /// A manifest save stages under its own name and renames in microseconds.
    /// The cancel sweep cannot tell a live one from a stale one, and deleting
    /// it mid-write turns an atomic save into a failure.
    #[test]
    fn cancel_does_not_delete_a_manifest_being_saved() {
        let dir = tempfile::tempdir().unwrap();
        let mid = ModelId("glm-4-9b".to_string());
        let claims: dashmap::DashSet<ShardId> = dashmap::DashSet::new();

        touch(dir.path(), "manifest.json.4242.7.tmp");
        touch(dir.path(), "shard_003.bin.tmp");

        let removed = cleanup_tmp_files_no_one_is_writing(dir.path(), &mid, &claims);
        assert_eq!(removed, 1, "only the shard partial should have gone");
        assert!(dir.path().join("manifest.json.4242.7.tmp").exists());
    }

    /// A restart keeps a partial download that its note vouches for, and clears
    /// what nothing can go on with: either half alone, a pair nobody touched for
    /// a week, any other staging file.
    #[test]
    fn a_restart_keeps_the_download_it_interrupted() {
        let dir = tempfile::tempdir().unwrap();
        for name in [
            "shard_001.bin.tmp",
            "shard_001.bin.tmp.layout",
            "shard_002.bin.tmp",
            "shard_003.bin.tmp.layout",
            "shard_004.bin.tmp",
            "shard_004.bin.tmp.layout",
            "gguf_header.bin.tmp",
            "shard_005.bin",
        ] {
            touch(dir.path(), name);
        }
        let old = std::time::SystemTime::now() - PARTIAL_KEPT_FOR;
        for name in ["shard_004.bin.tmp", "shard_004.bin.tmp.layout"] {
            let file = std::fs::File::options()
                .write(true)
                .open(dir.path().join(name))
                .unwrap();
            file.set_modified(old).unwrap();
        }
        ShardStore::cleanup_tmp_files_in_dir(dir.path());
        let mut left: Vec<String> = std::fs::read_dir(dir.path())
            .unwrap()
            .flatten()
            .map(|e| e.file_name().into_string().unwrap())
            .collect();
        left.sort();
        assert_eq!(
            left,
            [
                "shard_001.bin.tmp",
                "shard_001.bin.tmp.layout",
                "shard_005.bin"
            ]
        );
    }

    /// #419: a staging file no part owns has no claim to ask, so the sweep
    /// that meets live writers leaves it — a header written and renamed, or a
    /// whole-file download streaming for minutes, was deleted under its writer.
    #[test]
    fn a_staging_file_no_part_owns_is_left_to_the_startup_sweep() {
        let dir = tempfile::tempdir().unwrap();
        let mid = ModelId("llava-v1.5-7b".to_string());
        let claims: dashmap::DashSet<ShardId> = dashmap::DashSet::new();
        touch(dir.path(), "gguf_header.bin.tmp");
        touch(dir.path(), "tied_output_weight.bin.tmp");
        touch(dir.path(), "llava-v1.5-7b-Q4_K_M.gguf.tmp");
        touch(dir.path(), "mmproj-model-f16.gguf.tmp");
        touch(dir.path(), "shard_004.bin.tmp"); // the control: a part's, unclaimed

        let removed = cleanup_tmp_files_no_one_is_writing(dir.path(), &mid, &claims);

        assert_eq!(removed, 1, "only the unclaimed part's partial goes");
        assert!(!dir.path().join("shard_004.bin.tmp").exists());
        for kept in [
            "gguf_header.bin.tmp",
            "tied_output_weight.bin.tmp",
            "llava-v1.5-7b-Q4_K_M.gguf.tmp",
            "mmproj-model-f16.gguf.tmp",
        ] {
            assert!(
                dir.path().join(kept).exists(),
                "{kept} has a writer this sweep cannot see"
            );
        }
    }

    #[test]
    fn a_claim_on_another_models_shard_does_not_protect_this_one() {
        let dir = tempfile::tempdir().unwrap();
        let mid = ModelId("glm-4-9b".to_string());
        let claims: dashmap::DashSet<ShardId> = dashmap::DashSet::new();
        claims.insert(ShardId {
            model_id: ModelId("qwen3-1.7b".to_string()),
            index: 7,
        });

        touch(dir.path(), "shard_007.bin.tmp");
        let removed = cleanup_tmp_files_no_one_is_writing(dir.path(), &mid, &claims);
        assert_eq!(removed, 1);
    }
}
