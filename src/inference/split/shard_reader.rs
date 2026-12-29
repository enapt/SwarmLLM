// ── ShardReader: virtual GGUF file from header + shard files ──

use std::io::{Read as IoRead, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use crate::error::SwarmError;

/// One tensor's mapping from virtual GGUF position to a shard file.
struct TensorMapEntry {
    /// Absolute byte offset in the virtual GGUF file.
    gguf_offset: u64,
    /// Index into the `shards` vec.
    shard_idx: usize,
    /// Byte offset within the shard file where this tensor's data starts.
    shard_local_offset: u64,
    /// Size of this tensor's data in bytes.
    size: u64,
}

/// Metadata for one shard file.
struct ShardFile {
    path: PathBuf,
    file_len: u64,
}

/// A sidecar file mapped into the virtual GGUF: one shard-0 tensor a node
/// without shard 0 still needs (`GgufTensorMeta::sidecar_tensors` lists them).
///
/// On a weight-tied model the LM head *is* `token_embd.weight`, which lives in
/// shard 0; a node serving the last segment needs it but frequently does not
/// hold shard 0, so without this the output head is unreachable and the whole
/// pipeline fails. Llama 3's `rope_freqs.weight` is the same shape of problem
/// for EVERY layer (#124). Backing the tensor's gguf byte range with the sidecar
/// makes `ct.tensor(&mut reader, name, …)` resolve with no change at the call
/// site.
pub struct SidecarTensor {
    /// Path to the sidecar. Holds the raw tensor bytes at offset 0, nothing else.
    pub path: PathBuf,
    /// Absolute offset of the tensor in the virtual GGUF
    /// (`tensor_data_offset + location.offset`).
    pub gguf_offset: u64,
    /// Tensor size in bytes, from the GGUF header — never the file length, so a
    /// truncated sidecar is caught rather than silently mapped short.
    pub size: u64,
    /// What it carries, for logs and errors.
    pub what: &'static str,
}

/// A reader that presents a GGUF header + layer-aligned shard files as a
/// single contiguous seekable file.  This allows candle's `Content::read()`
/// and `ct.tensor()` to work transparently over shard files.
///
/// Shards contain packed tensor data (not byte-range slices of the GGUF).
/// The `tensor_map` translates virtual GGUF offsets → (shard_idx, shard_local_offset)
/// via binary search.
pub struct ShardReader {
    /// Raw GGUF header bytes (metadata + tensor info table), padded to tensor_data_offset.
    header: Vec<u8>,
    /// Shard files in order by index.
    shards: Vec<ShardFile>,
    /// Sorted by `gguf_offset` for binary search.
    tensor_map: Vec<TensorMapEntry>,
    /// Total size of the virtual GGUF file (header + all tensor data).
    total_size: u64,
    /// Current seek position in the virtual file.
    position: u64,
    /// The open shard file (cached to avoid repeated opens): a handle for each
    /// thread that has read it at once, the first always there.
    current_shard: Option<(usize, Vec<std::fs::File>)>,
    /// Whether the next large read is shared among threads.
    sharing: Sharing,
    /// Time spent in the shard files' `read` calls, and the bytes they gave:
    /// what a load spends reading, page faults on the buffer read into
    /// included, beside what it spends placing the weights (#424 step 3).
    read_time: std::time::Duration,
    read_bytes: u64,
}

/// The sidecars on disk for a model directory — every entry of
/// `GgufTensorMeta::sidecar_tensors` whose file is present.
///
/// A model with no such tensor (a real `output.weight`, no `rope_freqs`)
/// contributes nothing. One whose sidecar is missing contributes nothing either:
/// if this node holds shard 0 the load still reads the shard, and if it does not,
/// the read fails with the missing-region error naming the offset — which the
/// tied head treats as fatal and the RoPE factors as "serve plain RoPE and warn".
pub fn resolve_sidecars(
    model_dir: &Path,
    meta: &crate::inference::split::GgufTensorMeta,
) -> Vec<SidecarTensor> {
    meta.sidecar_tensors()
        .into_iter()
        .filter_map(|spec| {
            let path = model_dir.join(spec.filename);
            path.exists().then(|| SidecarTensor {
                path,
                gguf_offset: meta.tensor_data_offset + spec.location.offset,
                size: spec.location.size,
                what: spec.what,
            })
        })
        .collect()
}

/// The least one thread reads of a part's piece: under it a thread costs more to
/// start than it reads.
const A_SHARE: usize = 4 << 20;

/// The most threads one read is shared among: past four the memory, not the
/// thread, is what is waited for.
const MOST_SHARES: usize = 4;

/// Bytes a second under which the disk is what a read waits for, and it is read
/// by one thread, in order: a hard disk gives a tenth of this, a SATA solid
/// state one three quarters.
const PAST_THE_DISK: f64 = 0.7e9;

/// The threads a large read may be shared among here: no more than this process
/// computes with, which its owner may have limited. `SWARMLLM_READ_THREADS=1`
/// is the A/B: one, as before.
fn most_shares() -> usize {
    static HERE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *HERE.get_or_init(|| {
        std::env::var("SWARMLLM_READ_THREADS")
            .ok()
            .and_then(|n| n.parse().ok())
            .filter(|n| (1..=64).contains(n))
            .unwrap_or_else(|| rayon::current_num_threads().min(MOST_SHARES))
    })
}

/// How a load's large reads go (#823). A part the computer has in its memory
/// already, or on a fast disk, is read as fast as ONE processor core copies it,
/// 1.5-2.5 GB a second into fresh memory: two thirds of a loaded model's wait. So
/// a large read is shared among a few threads while the last one was that fast.
///
/// Prior art: Run:ai Model Streamer (vLLM's `--load-format runai_streamer`) and
/// SGLang's multithread load read a file's pieces with several threads.
#[derive(Debug)]
struct Sharing {
    most: usize,
    /// Bytes a second of the last large read; none yet, and the first is one
    /// thread's.
    last: Option<f64>,
    /// Bytes read by several threads.
    shared: u64,
}

impl Sharing {
    fn new(most: usize) -> Self {
        Self {
            most,
            last: None,
            shared: 0,
        }
    }

    /// The threads a read of `len` bytes is shared among.
    fn shares(&self, len: usize) -> usize {
        if self.last.is_some_and(|rate| rate >= PAST_THE_DISK) {
            (len / A_SHARE).clamp(1, self.most)
        } else {
            1
        }
    }

    /// `len` bytes read by `shares` threads took `took`.
    fn note(&mut self, len: usize, shares: usize, took: std::time::Duration) {
        if len < A_SHARE {
            return;
        }
        self.last = Some(len as f64 / took.as_secs_f64().max(1e-9));
        if shares > 1 {
            self.shared += len as u64;
        }
    }
}

/// `buf` filled from byte `at` on by as many threads as there are `files`, each
/// its own handle of the one part: a handle has one position, and the system
/// reads ahead by it.
fn read_shared(files: &mut [std::fs::File], buf: &mut [u8], at: u64) -> std::io::Result<()> {
    let share = buf.len().div_ceil(files.len()).max(1);
    let read = |file: &mut std::fs::File, piece: &mut [u8], from: u64| {
        file.seek(SeekFrom::Start(from))?;
        file.read_exact(piece)
    };
    let mut pieces = files
        .iter_mut()
        .zip(buf.chunks_mut(share))
        .enumerate()
        .map(|(i, (file, piece))| (file, piece, at + (i * share) as u64));
    let first = pieces.next();
    std::thread::scope(|s| {
        let others: Vec<_> = pieces
            .map(|(file, piece, from)| s.spawn(move || read(file, piece, from)))
            .collect();
        let mine = first.map_or(Ok(()), |(file, piece, from)| read(file, piece, from));
        others.into_iter().fold(mine, |so_far, other| {
            let other = other
                .join()
                .unwrap_or_else(|_| Err(std::io::Error::other("a thread reading a part panicked")));
            so_far.and(other)
        })
    })
}

impl ShardReader {
    /// Create a ShardReader from a GGUF header's bytes and shard files with
    /// tensor maps.
    ///
    /// `shard_files` must be ordered by shard index.  Each shard's tensor entries
    /// describe which virtual-GGUF-offset ranges map to which shard-local offsets.
    ///
    /// `sidecars` is REQUIRED rather than defaulted behind a convenience
    /// wrapper: a caller that silently passes nothing is exactly how a
    /// weight-tied model becomes unservable on any node lacking shard 0. Resolve
    /// them with [`resolve_sidecars`] rather than assembling them by hand.
    pub fn new(
        header: Vec<u8>,
        shard_files: Vec<(u32, PathBuf)>,
        tensor_entries: &[Vec<crate::types::ShardTensorEntry>],
        total_gguf_size: u64,
        tensor_data_offset: u64,
        sidecars: Vec<SidecarTensor>,
    ) -> Result<Self, SwarmError> {
        // SEC: Cap padding to prevent OOM from malicious tensor_data_offset
        const MAX_GGUF_HEADER_SIZE: usize = 64 * 1024 * 1024; // 64 MB
        let header = if (header.len() as u64) < tensor_data_offset {
            if (tensor_data_offset as usize) > MAX_GGUF_HEADER_SIZE {
                return Err(SwarmError::Internal(format!(
                    "GGUF header offset too large: {} bytes (max {})",
                    tensor_data_offset, MAX_GGUF_HEADER_SIZE
                )));
            }
            let mut padded = header;
            padded.resize(tensor_data_offset as usize, 0);
            padded
        } else {
            header
        };

        let mut shards = Vec::with_capacity(shard_files.len());
        let mut tensor_map = Vec::new();

        for (i, (_idx, path)) in shard_files.iter().enumerate() {
            let file_len = std::fs::metadata(path).map_err(SwarmError::Io)?.len();
            shards.push(ShardFile {
                path: path.clone(),
                file_len,
            });

            // Build tensor map entries from the corresponding tensor_entries
            if let Some(entries) = tensor_entries.get(i) {
                for te in entries {
                    tensor_map.push(TensorMapEntry {
                        gguf_offset: te.gguf_offset,
                        shard_idx: i,
                        shard_local_offset: te.shard_offset,
                        size: te.size,
                    });
                }
            }
        }

        // Map each sidecar, but ONLY where the shards present don't already
        // cover it. A node holding shard 0 reads the tensor from the shard as
        // before; adding a second entry at the same gguf_offset would make the
        // binary search in `find_shard` ambiguous.
        for sidecar in sidecars {
            let already_covered = tensor_map.iter().any(|e| {
                sidecar.gguf_offset >= e.gguf_offset && sidecar.gguf_offset < e.gguf_offset + e.size
            });
            if already_covered {
                tracing::debug!(
                    gguf_offset = sidecar.gguf_offset,
                    what = sidecar.what,
                    "Sidecar tensor already covered by a local shard — using the shard"
                );
                continue;
            }
            let file_len = std::fs::metadata(&sidecar.path)
                .map_err(SwarmError::Io)?
                .len();
            if file_len < sidecar.size {
                return Err(SwarmError::Internal(format!(
                    "{} is short: {} bytes on disk, header says the tensor ({}) is {} bytes. \
                     Delete it so it can be re-fetched.",
                    sidecar.path.display(),
                    file_len,
                    sidecar.what,
                    sidecar.size,
                )));
            }
            shards.push(ShardFile {
                path: sidecar.path.clone(),
                file_len,
            });
            tensor_map.push(TensorMapEntry {
                gguf_offset: sidecar.gguf_offset,
                shard_idx: shards.len() - 1,
                // The sidecar holds this tensor and nothing else.
                shard_local_offset: 0,
                size: sidecar.size,
            });
            tracing::info!(
                path = %sidecar.path.display(),
                gguf_offset = sidecar.gguf_offset,
                size = sidecar.size,
                what = sidecar.what,
                "Mapped a shard-0 tensor from its sidecar — shard 0 is not held locally"
            );
        }

        // Sort by gguf_offset for binary search
        tensor_map.sort_by_key(|e| e.gguf_offset);

        Ok(Self {
            header,
            shards,
            tensor_map,
            total_size: total_gguf_size,
            position: 0,
            current_shard: None,
            sharing: Sharing::new(most_shares()),
            read_time: std::time::Duration::ZERO,
            read_bytes: 0,
        })
    }

    /// The time spent reading the shard files so far, and the bytes read.
    pub(crate) fn read_so_far(&self) -> (std::time::Duration, u64) {
        (self.read_time, self.read_bytes)
    }

    /// Of the bytes read so far, those several threads read ([`Sharing`]).
    pub(crate) fn read_by_several(&self) -> u64 {
        self.sharing.shared
    }

    /// The file, and the byte in it, where the `size` bytes at virtual position `pos` lie whole.
    pub(crate) fn whole_on_disk(&self, pos: u64, size: u64) -> Option<(PathBuf, u64)> {
        let (file, at, held) = self.find_shard(pos)?;
        (held >= size).then(|| (self.shards[file].path.clone(), at))
    }

    /// Find which shard (if any) contains the given virtual file position,
    /// returning (shard_vec_index, offset_within_shard_file, remaining_bytes_in_tensor).
    pub(crate) fn find_shard(&self, pos: u64) -> Option<(usize, u64, u64)> {
        // Binary search: find the last entry where gguf_offset <= pos
        let idx = match self
            .tensor_map
            .binary_search_by_key(&pos, |e| e.gguf_offset)
        {
            Ok(i) => i,
            Err(0) => return None,
            Err(i) => i - 1,
        };

        let entry = &self.tensor_map[idx];
        if pos < entry.gguf_offset + entry.size {
            let delta = pos - entry.gguf_offset;
            let remaining_in_tensor = entry.size - delta;
            Some((
                entry.shard_idx,
                entry.shard_local_offset + delta,
                remaining_in_tensor,
            ))
        } else {
            None
        }
    }
}

impl IoRead for ShardReader {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.position >= self.total_size {
            return Ok(0);
        }

        let header_len = self.header.len() as u64;

        // Reading from header region
        if self.position < header_len {
            let start = self.position as usize;
            let available = (header_len - self.position) as usize;
            let to_read = buf.len().min(available);
            buf[..to_read].copy_from_slice(&self.header[start..start + to_read]);
            self.position += to_read as u64;
            return Ok(to_read);
        }

        // Reading from shard region via tensor map
        if let Some((shard_idx, offset_in_shard, remaining_in_tensor)) =
            self.find_shard(self.position)
        {
            if tracing::enabled!(tracing::Level::TRACE) {
                tracing::trace!(
                    pos = self.position,
                    shard_idx,
                    offset_in_shard,
                    remaining_in_tensor,
                    buf_len = buf.len(),
                    "ShardReader::read"
                );
            }
            // Open the shard file if not already open
            let need_open = match &self.current_shard {
                Some((idx, _)) => *idx != shard_idx,
                None => true,
            };
            if need_open {
                let file = std::fs::File::open(&self.shards[shard_idx].path)
                    .map_err(std::io::Error::other)?;
                self.current_shard = Some((shard_idx, vec![file]));
            }

            let shard_file_len = self.shards[shard_idx].file_len;
            let (_, ref mut files) = self.current_shard.as_mut().expect("shard opened above");
            let available_in_shard = shard_file_len.saturating_sub(offset_in_shard) as usize;
            // Cap read to tensor boundary — never bleed into adjacent tensor data
            let available = available_in_shard.min(remaining_in_tensor as usize);
            let to_read = buf.len().min(available);
            if to_read == 0 {
                tracing::error!(
                    pos = self.position,
                    shard_idx,
                    offset_in_shard,
                    shard_file_len,
                    buf_len = buf.len(),
                    "ShardReader: 0 bytes available at offset in shard"
                );
                return Ok(0);
            }
            let started = std::time::Instant::now();
            let shares = self.sharing.shares(to_read);
            let n = if shares > 1 {
                while files.len() < shares {
                    files.push(std::fs::File::open(&self.shards[shard_idx].path)?);
                }
                read_shared(&mut files[..shares], &mut buf[..to_read], offset_in_shard)?;
                to_read
            } else {
                files[0].seek(SeekFrom::Start(offset_in_shard))?;
                files[0].read(&mut buf[..to_read])?
            };
            let took = started.elapsed();
            self.sharing.note(n, shares, took);
            self.read_time += took;
            self.read_bytes += n as u64;
            self.position += n as u64;
            Ok(n)
        } else {
            // Position is in a gap (missing tensor / missing shard)
            let map_info: Vec<String> = self
                .tensor_map
                .iter()
                .take(5)
                .map(|e| {
                    format!(
                        "shard[{}]@gguf[{}..{})",
                        e.shard_idx,
                        e.gguf_offset,
                        e.gguf_offset + e.size
                    )
                })
                .collect();
            // DEBUG, not ERROR. A node is never expected to hold every shard —
            // "No full model download required" is a design decision, not a
            // degraded state — so reading outside what this node holds is the
            // ordinary case, and the CALLER decides whether it matters. A
            // loader that needed the tensor fails and says so with its own
            // message; a diagnostic probe that can miss ignores the `Err`.
            // Logging it at ERROR asserted this node was broken while it went
            // on to load and serve the segment correctly, which is exactly what
            // `failure_log_level` exists to stop (gotcha #316).
            tracing::debug!(
                pos = self.position,
                total_size = self.total_size,
                header_len = self.header.len(),
                buf_len = buf.len(),
                tensor_map_sample = ?map_info,
                "ShardReader: position is in a region this node does not hold"
            );
            Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                format!(
                    "ShardReader: position {} is in a missing region (total_size={})",
                    self.position, self.total_size
                ),
            ))
        }
    }
}

impl Seek for ShardReader {
    fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
        let new_pos = match pos {
            SeekFrom::Start(p) => p as i64,
            SeekFrom::End(p) => self.total_size as i64 + p,
            SeekFrom::Current(p) => self.position as i64 + p,
        };
        if new_pos < 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "Seek before start",
            ));
        }
        self.position = new_pos as u64;
        Ok(self.position)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::split::{GgufTensorMeta, TIED_OUTPUT_FILENAME};
    use std::io::Read;

    /// A read shared among threads gives the bytes one thread's does, from any
    /// place in the part and of any length; a part shorter than its record says
    /// is an error, never bytes nobody read.
    #[test]
    fn a_read_shared_among_threads_gives_the_same_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("part");
        let bytes: Vec<u8> = (0..100_003u32).map(|i| (i * 7 + i / 251) as u8).collect();
        std::fs::write(&path, &bytes).unwrap();
        for threads in [1usize, 2, 3, 4, 7] {
            for (at, len) in [
                (0usize, 100_003usize),
                (1, 99_999),
                (50_000, 4),
                (99_990, 13),
                (0, 3),
            ] {
                let mut files: Vec<_> = (0..threads)
                    .map(|_| std::fs::File::open(&path).unwrap())
                    .collect();
                let mut got = vec![0u8; len];
                read_shared(&mut files, &mut got, at as u64).unwrap();
                assert!(
                    got == bytes[at..at + len],
                    "{threads} threads, {len} from {at}"
                );
                let past = read_shared(&mut files, &mut [0u8; 100], 99_950).unwrap_err();
                assert_eq!(past.kind(), std::io::ErrorKind::UnexpectedEof);
            }
        }
    }

    /// Only a large read, and only once one came faster than a disk gives it.
    #[test]
    fn a_read_is_shared_only_while_the_disk_is_not_what_it_waits_for() {
        use std::time::Duration;
        let mut s = Sharing::new(4);
        let big = 64 << 20;
        assert_eq!(s.shares(big), 1, "nothing is known of the disk yet");
        s.note(big, 1, Duration::from_millis(40)); // 1.7 GB/s
        assert_eq!(s.shares(big), 4);
        assert_eq!(s.shares(2 * A_SHARE), 2);
        assert_eq!(s.shares(A_SHARE + 1), 1);
        assert_eq!(s.shared, 0);
        s.note(big, 4, Duration::from_millis(15));
        assert_eq!(s.shared, big as u64);
        // A small read says nothing of the disk: what it took is mostly the call.
        s.note(4096, 1, Duration::from_millis(1));
        assert_eq!(s.shares(big), 4);
        // A solid state disk on SATA: one thread, in order.
        s.note(big, 4, Duration::from_millis(125)); // 0.54 GB/s
        assert_eq!(s.shares(big), 1);
        // The switch, or a processor with one thread to give.
        let mut one = Sharing::new(1);
        one.note(big, 1, Duration::from_millis(10));
        assert_eq!(one.shares(big), 1);
    }

    /// Through the reader itself: the second large tensor of a part is read by
    /// several threads and is the file's, and the one after it is where it was.
    #[test]
    fn a_large_tensor_is_read_by_several_threads_once_the_first_came_fast() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("shard_000.bin");
        let (big, small) = (3 * A_SHARE + 17, 1000usize);
        let bytes: Vec<u8> = (0..2 * big + small)
            .map(|i| (i / 3 + i / 997) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let entry = |name: &str, at: usize, size: usize| crate::types::ShardTensorEntry {
            name: name.into(),
            shard_offset: at as u64,
            size: size as u64,
            gguf_offset: HEADER_LEN + at as u64,
        };
        let entries = vec![
            entry("a", 0, big),
            entry("b", big, big),
            entry("c", 2 * big, small),
        ];
        let mut reader = ShardReader::new(
            vec![0u8; HEADER_LEN as usize],
            vec![(0, path)],
            &[entries],
            HEADER_LEN + bytes.len() as u64,
            HEADER_LEN,
            Vec::new(),
        )
        .unwrap();
        reader.sharing = Sharing::new(3);
        let read = |reader: &mut ShardReader, at: usize, len: usize| {
            let mut got = vec![0u8; len];
            reader
                .seek(SeekFrom::Start(HEADER_LEN + at as u64))
                .unwrap();
            reader.read_exact(&mut got).unwrap();
            assert!(got == bytes[at..at + len], "{len} bytes from {at}");
        };
        read(&mut reader, 0, big);
        reader.sharing.last = Some(2.0e9); // whatever this machine's disk is
        read(&mut reader, big, big);
        assert_eq!(reader.read_by_several(), big as u64);
        read(&mut reader, 2 * big, small);
        assert_eq!(reader.read_so_far().1, bytes.len() as u64);
    }

    const HEADER_LEN: u64 = 64;
    const EMBD_SIZE: u64 = 32;
    /// Where `token_embd.weight` sits in the virtual GGUF. Matches the real
    /// layout: the embedding is the first sizeable tensor after the header.
    const EMBD_GGUF_OFFSET: u64 = HEADER_LEN;

    /// A model dir holding a header and a `tied_output_weight.bin` full of `0xAA`.
    fn model_dir_with_sidecar(sidecar_len: u64) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("gguf_header.bin"),
            vec![0u8; HEADER_LEN as usize],
        )
        .unwrap();
        std::fs::write(
            dir.path().join(TIED_OUTPUT_FILENAME),
            vec![0xAAu8; sidecar_len as usize],
        )
        .unwrap();
        dir
    }

    fn tied_source(dir: &tempfile::TempDir, size: u64) -> SidecarTensor {
        SidecarTensor {
            path: dir.path().join(TIED_OUTPUT_FILENAME),
            gguf_offset: EMBD_GGUF_OFFSET,
            size,
            what: "tied output head",
        }
    }

    fn meta(tied: bool) -> GgufTensorMeta {
        let mut tensors = serde_json::json!({
            "token_embd.weight": { "offset": 0, "size": EMBD_SIZE },
        });
        if !tied {
            tensors["output.weight"] = serde_json::json!({ "offset": 512, "size": EMBD_SIZE });
        }
        serde_json::from_value(serde_json::json!({
            "tensors": tensors,
            "tensor_data_offset": HEADER_LEN,
            "model_name": null,
            "head_count": 8,
            "head_count_kv": 8,
            "block_count": 4,
            "embedding_length": 64,
            "rope_dim": 8,
            "rope_freq_base": 10000.0,
            "rms_norm_eps": 1e-5,
        }))
        .unwrap()
    }

    fn read_at(reader: &mut ShardReader, pos: u64, len: usize) -> std::io::Result<Vec<u8>> {
        reader.seek(SeekFrom::Start(pos))?;
        let mut buf = vec![0u8; len];
        reader.read_exact(&mut buf)?;
        Ok(buf)
    }

    /// The regression this whole change exists for: a node holding only the LAST
    /// shard must still be able to read the tied output head.
    #[test]
    fn tied_output_readable_when_shard_zero_is_absent() {
        let dir = model_dir_with_sidecar(EMBD_SIZE);
        // This node holds only a late shard, which covers a *different* range.
        let late_shard = dir.path().join("shard_002.bin");
        std::fs::write(&late_shard, vec![0x11u8; 16]).unwrap();
        let entries = vec![vec![crate::types::ShardTensorEntry {
            name: "blk.3.attn_norm.weight".to_string(),
            gguf_offset: 4096,
            shard_offset: 0,
            size: 16,
        }]];

        let mut reader = ShardReader::new(
            std::fs::read(dir.path().join("gguf_header.bin")).unwrap(),
            vec![(2, late_shard)],
            &entries,
            8192,
            HEADER_LEN,
            vec![tied_source(&dir, EMBD_SIZE)],
        )
        .unwrap();

        let got = read_at(&mut reader, EMBD_GGUF_OFFSET, EMBD_SIZE as usize)
            .expect("tied output head must be readable without shard 0");
        assert_eq!(got, vec![0xAAu8; EMBD_SIZE as usize]);
    }

    /// Without the sidecar the read still fails — proving the test above passes
    /// because of the mapping and not because the range was reachable anyway.
    #[test]
    fn tied_output_unreadable_without_sidecar() {
        let dir = model_dir_with_sidecar(EMBD_SIZE);
        let late_shard = dir.path().join("shard_002.bin");
        std::fs::write(&late_shard, vec![0x11u8; 16]).unwrap();
        let entries = vec![vec![crate::types::ShardTensorEntry {
            name: "blk.3.attn_norm.weight".to_string(),
            gguf_offset: 4096,
            shard_offset: 0,
            size: 16,
        }]];

        let mut reader = ShardReader::new(
            std::fs::read(dir.path().join("gguf_header.bin")).unwrap(),
            vec![(2, late_shard)],
            &entries,
            8192,
            HEADER_LEN,
            vec![],
        )
        .unwrap();

        assert!(read_at(&mut reader, EMBD_GGUF_OFFSET, EMBD_SIZE as usize).is_err());
    }

    /// A node that DOES hold shard 0 keeps reading from the shard. The sidecar
    /// must not shadow it, or a duplicate gguf_offset would make the binary
    /// search in `find_shard` ambiguous.
    #[test]
    fn local_shard_wins_over_sidecar() {
        let dir = model_dir_with_sidecar(EMBD_SIZE);
        let shard0 = dir.path().join("shard_000.bin");
        std::fs::write(&shard0, vec![0x77u8; EMBD_SIZE as usize]).unwrap();
        let entries = vec![vec![crate::types::ShardTensorEntry {
            name: "token_embd.weight".to_string(),
            gguf_offset: EMBD_GGUF_OFFSET,
            shard_offset: 0,
            size: EMBD_SIZE,
        }]];

        let mut reader = ShardReader::new(
            std::fs::read(dir.path().join("gguf_header.bin")).unwrap(),
            vec![(0, shard0)],
            &entries,
            8192,
            HEADER_LEN,
            vec![tied_source(&dir, EMBD_SIZE)],
        )
        .unwrap();

        let got = read_at(&mut reader, EMBD_GGUF_OFFSET, EMBD_SIZE as usize).unwrap();
        assert_eq!(
            got,
            vec![0x77u8; EMBD_SIZE as usize],
            "shard bytes, not sidecar"
        );
    }

    /// A short sidecar is a corrupt download. Fail loudly at construction rather
    /// than mapping a truncated range and producing garbage logits.
    #[test]
    fn truncated_sidecar_is_rejected() {
        let dir = model_dir_with_sidecar(EMBD_SIZE - 8);
        let result = ShardReader::new(
            std::fs::read(dir.path().join("gguf_header.bin")).unwrap(),
            vec![],
            &[],
            8192,
            HEADER_LEN,
            vec![tied_source(&dir, EMBD_SIZE)],
        );
        let err = match result {
            Ok(_) => panic!("a short sidecar must not be accepted"),
            Err(e) => e,
        };
        assert!(err.to_string().contains("short"), "got: {err}");
    }

    #[test]
    fn resolve_skips_models_with_a_real_output_weight() {
        let dir = model_dir_with_sidecar(EMBD_SIZE);
        assert!(resolve_sidecars(dir.path(), &meta(false)).is_empty());
    }

    #[test]
    fn resolve_finds_offset_and_size_for_a_tied_model() {
        let dir = model_dir_with_sidecar(EMBD_SIZE);
        let got = resolve_sidecars(dir.path(), &meta(true));
        assert_eq!(got.len(), 1, "a tied model with its sidecar");
        assert_eq!(got[0].gguf_offset, EMBD_GGUF_OFFSET);
        assert_eq!(got[0].size, EMBD_SIZE);
    }

    #[test]
    fn resolve_returns_none_when_sidecar_is_missing() {
        let dir = tempfile::tempdir().unwrap();
        assert!(resolve_sidecars(dir.path(), &meta(true)).is_empty());
    }

    /// #124: Llama 3's RoPE factors sit in shard 0 and every layer needs them.
    /// A node holding only a late shard reads them from `rope_freqs.bin` — and
    /// cannot without it, so the mapping is what makes the read succeed.
    #[test]
    fn rope_factors_readable_without_shard_zero_only_through_their_sidecar() {
        const ROPE_OFFSET: u64 = 2048; // relative to the tensor data
        const ROPE_SIZE: u64 = 256;
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("gguf_header.bin"),
            vec![0u8; HEADER_LEN as usize],
        )
        .unwrap();
        let late_shard = dir.path().join("shard_002.bin");
        std::fs::write(&late_shard, vec![0x11u8; 16]).unwrap();
        let entries = vec![vec![crate::types::ShardTensorEntry {
            name: "blk.3.attn_norm.weight".to_string(),
            gguf_offset: 4096,
            shard_offset: 0,
            size: 16,
        }]];
        let mut m = meta(false);
        m.tensors.insert(
            crate::inference::split::gguf_meta::ROPE_FREQS_TENSOR.to_string(),
            crate::inference::split::TensorLocation {
                offset: ROPE_OFFSET,
                size: ROPE_SIZE,
            },
        );
        let reader = |sidecars| {
            ShardReader::new(
                std::fs::read(dir.path().join("gguf_header.bin")).unwrap(),
                vec![(2, late_shard.clone())],
                &entries,
                8192,
                HEADER_LEN,
                sidecars,
            )
            .unwrap()
        };
        let at = HEADER_LEN + ROPE_OFFSET;

        assert!(
            resolve_sidecars(dir.path(), &m).is_empty(),
            "no sidecar on disk yet"
        );
        assert!(read_at(
            &mut reader(resolve_sidecars(dir.path(), &m)),
            at,
            ROPE_SIZE as usize
        )
        .is_err());

        std::fs::write(
            dir.path()
                .join(crate::inference::split::gguf_meta::ROPE_FREQS_FILENAME),
            vec![0x3Fu8; ROPE_SIZE as usize],
        )
        .unwrap();
        let found = resolve_sidecars(dir.path(), &m);
        assert_eq!(found.len(), 1);
        let got =
            read_at(&mut reader(found), at, ROPE_SIZE as usize).expect("factors via the sidecar");
        assert_eq!(got, vec![0x3Fu8; ROPE_SIZE as usize]);
    }
}
