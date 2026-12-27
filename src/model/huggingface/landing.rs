//! A part on its way from HuggingFace: the partial file it lands in, and the
//! note beside it that says how much of that file is what HuggingFace sent.
//!
//! A download may end anywhere — the line, the computer, an update's restart —
//! and what came is worth keeping: a part is some 500 MB, and one of Qwen4's
//! 12 GB, 11.5 of them a single tensor. But a partial file is no proof of what
//! it holds. A power cut leaves its length and loses its bytes, a transfer from
//! a peer writes to the same name, and what HuggingFace offers under it may
//! have changed. So the note holds the length AND the hash of the bytes as they
//! arrived, with the layout they were fetched for and what HuggingFace called
//! the file they came from: a later download goes on behind exactly those bytes,
//! or begins again.
//!
//! Prior art: `huggingface_hub` (`http_get`) goes on from the bytes it has with
//! a Range request and gives a fresh count of retries to every connection that
//! brought something; llama.cpp keeps the server's ETag beside the partial file
//! and drops the file when it changed (`common/download.cpp`); aria2's control
//! file; HTTP's own `If-Range` (RFC 9110 § 13.1.5). None checks the bytes themselves — each has the whole file's hash to
//! hold them to in the end. A part fetched for the first time has none here, and
//! this computer would vouch for whatever the file held.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use tokio::io::{AsyncSeekExt, AsyncWriteExt};

/// The note is written again after this much more has arrived: what a computer
/// switched off in the middle fetches a second time.
const NOTE_EVERY: u64 = 64 * 1024 * 1024;

/// The files the bytes came from: the hash of each one's address, and of the
/// ETag its bytes were sent under. HuggingFace's names the file's CONTENT
/// (`probe::FileHead`), so another one under the same address is another upload:
/// its layout may be the same to the byte, and its weights are not.
type Sources = BTreeMap<[u8; 32], [u8; 32]>;

/// What a partial file was vouched for: the layout, the length, the hash, and
/// where the bytes came from.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Note {
    layout: [u8; 32],
    len: u64,
    hash: [u8; 32],
    sources: Sources,
}

impl Note {
    fn to_bytes(&self) -> Vec<u8> {
        let mut bytes = [&self.layout[..], &self.len.to_le_bytes(), &self.hash].concat();
        for (address, etag) in &self.sources {
            bytes.extend_from_slice(address);
            bytes.extend_from_slice(etag);
        }
        bytes
    }

    fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let (layout, rest) = bytes.split_first_chunk::<32>()?;
        let (len, rest) = rest.split_first_chunk::<8>()?;
        let (hash, mut rest) = rest.split_first_chunk::<32>()?;
        let mut sources = Sources::new();
        while !rest.is_empty() {
            let (address, behind) = rest.split_first_chunk::<32>()?;
            let (etag, behind) = behind.split_first_chunk::<32>()?;
            sources.insert(*address, *etag);
            rest = behind;
        }
        Some(Note {
            layout: *layout,
            len: u64::from_le_bytes(*len),
            hash: *hash,
            sources,
        })
    }
}

/// The note beside the partial file `partial`.
fn note_of(partial: &Path) -> PathBuf {
    let mut name = partial.as_os_str().to_owned();
    name.push(".layout");
    name.into()
}

/// A part as it lands.
pub(super) struct Landing {
    partial: PathBuf,
    layout: [u8; 32],
    file: tokio::fs::File,
    /// Over every byte in the file, as it arrived.
    arrived: blake3::Hasher,
    written: u64,
    noted: u64,
    sources: Sources,
    /// A write failed: how much of what was handed over the file holds is not
    /// known, and the note it has stands.
    unsure: bool,
}

impl Landing {
    /// The part's partial file, open behind what an earlier download of the same
    /// `layout` left there and its note vouches for, or empty.
    pub async fn open(partial: PathBuf, layout: [u8; 32]) -> Result<Self, String> {
        let kept = {
            let partial = partial.clone();
            tokio::task::spawn_blocking(move || what_was_kept(&partial, layout))
                .await
                .map_err(|e| format!("Reading the partial download failed: {e}"))?
        };
        let (arrived, written, sources) = match kept {
            Ok(kept) => kept,
            Err(why) => {
                if tokio::fs::metadata(&partial).await.is_ok() {
                    tracing::info!(
                        partial = %partial.display(),
                        why = &*why,
                        "Not going on with this partial download — beginning again"
                    );
                }
                // The note first: alone it vouches for nothing.
                let _ = tokio::fs::remove_file(note_of(&partial)).await;
                (blake3::Hasher::new(), 0, Sources::new())
            }
        };
        let could_not = |e: std::io::Error| format!("Failed to open the partial file: {e}");
        let mut file = tokio::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(&partial)
            .await
            .map_err(could_not)?;
        file.set_len(written).await.map_err(could_not)?;
        file.seek(std::io::SeekFrom::End(0))
            .await
            .map_err(could_not)?;
        Ok(Landing {
            partial,
            layout,
            file,
            arrived,
            written,
            noted: written,
            sources,
            unsure: false,
        })
    }

    /// The bytes that follow come from the file at `url`, sent under `etag`.
    /// `false` where bytes already here came from the same address under
    /// another one: the file was replaced, and one part would be made of two.
    /// A server that names none is taken at its layout, as before.
    pub fn comes_from(&mut self, url: &str, etag: Option<&str>) -> bool {
        let Some(etag) = etag else { return true };
        let etag = *blake3::hash(etag.as_bytes()).as_bytes();
        let address = *blake3::hash(url.as_bytes()).as_bytes();
        *self.sources.entry(address).or_insert(etag) == etag
    }

    /// Empty the partial file: what it holds is of an upload that is gone.
    pub async fn begin_again(&mut self) -> Result<(), String> {
        let could_not = |e: std::io::Error| format!("Failed to begin the part again: {e}");
        // The note first: alone it vouches for nothing.
        let _ = tokio::fs::remove_file(note_of(&self.partial)).await;
        self.file.set_len(0).await.map_err(could_not)?;
        self.file.rewind().await.map_err(could_not)?;
        self.arrived = blake3::Hasher::new();
        self.written = 0;
        self.noted = 0;
        self.sources.clear();
        Ok(())
    }

    /// The bytes of the part that are here.
    pub fn written(&self) -> u64 {
        self.written
    }

    pub async fn write(&mut self, data: &[u8]) -> Result<(), String> {
        // `tokio::fs::File` writes behind its caller and reports a failure to
        // the NEXT call: by then the bytes that never landed are counted below.
        if let Err(e) = self.file.write_all(data).await {
            self.unsure = true;
            return Err(format!("Write error: {e}"));
        }
        self.arrived.update(data);
        self.written += data.len() as u64;
        if self.written - self.noted >= NOTE_EVERY {
            self.note().await?;
        }
        Ok(())
    }

    /// Vouch for everything written so far — nothing new once a write failed.
    pub async fn note(&mut self) -> Result<(), String> {
        if self.unsure || self.noted == self.written {
            return Ok(());
        }
        let could_not = |e: std::io::Error| format!("Failed to note the partial download: {e}");
        // `tokio::fs::File` still holds what it was last handed.
        if let Err(e) = self.file.flush().await {
            self.unsure = true;
            return Err(could_not(e));
        }
        let note = Note {
            layout: self.layout,
            len: self.written,
            hash: *self.arrived.finalize().as_bytes(),
            sources: self.sources.clone(),
        };
        tokio::fs::write(note_of(&self.partial), note.to_bytes())
            .await
            .map_err(could_not)?;
        self.noted = self.written;
        Ok(())
    }

    /// Take the file and its note away.
    pub async fn discard(self) {
        drop(self.file);
        discard(&self.partial).await;
    }

    /// The whole part is written: the disk's word that it holds it, and the hash
    /// of what arrived. An error of the sync is the only report a failed
    /// write-back gets (`download_shard`), so the file goes with it.
    pub async fn finish(mut self) -> Result<[u8; 32], String> {
        self.file
            .flush()
            .await
            .map_err(|e| format!("Flush error: {e}"))?;
        if let Err(e) = self.file.sync_all().await {
            self.discard().await;
            return Err(format!("the disk did not confirm the write ({e})"));
        }
        Ok(*self.arrived.finalize().as_bytes())
    }
}

/// Take a partial file and its note away.
pub(super) async fn discard(partial: &Path) {
    let _ = tokio::fs::remove_file(note_of(partial)).await;
    let _ = tokio::fs::remove_file(partial).await;
}

/// The part is whole and in its place: its note vouches for nothing any more.
pub(super) async fn forget_the_note(partial: &Path) {
    let _ = tokio::fs::remove_file(note_of(partial)).await;
}

/// What the note beside `partial` vouches for, read back and compared: a hasher
/// over those bytes, how many they are and where they came from. `Err` says why
/// nothing is kept.
fn what_was_kept(
    partial: &Path,
    layout: [u8; 32],
) -> Result<(blake3::Hasher, u64, Sources), std::borrow::Cow<'static, str>> {
    use std::io::Read;
    let note = match std::fs::read(note_of(partial)) {
        Ok(bytes) => Note::from_bytes(&bytes).ok_or("its note is of an older release")?,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Err("it has no note".into()),
        Err(e) => return Err(format!("its note could not be read: {e}").into()),
    };
    if note.layout != layout {
        return Err("the part is laid out in another way now".into());
    }
    let unreadable = |e: std::io::Error| format!("it could not be read: {e}");
    let file = std::fs::File::open(partial).map_err(unreadable)?;
    let mut hasher = blake3::Hasher::new();
    let read = std::io::copy(&mut file.take(note.len), &mut hasher).map_err(unreadable)?;
    if read != note.len || hasher.finalize().as_bytes() != &note.hash {
        return Err("it does not hold the bytes that arrived".into());
    }
    Ok((hasher, note.len, note.sources))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A full disk is told to the write AFTER the one that failed, and the bytes
    /// counted by then are not in the file: the note from before them stands,
    /// and a later download goes on behind what it vouches for.
    #[tokio::test]
    async fn a_failed_write_leaves_the_last_good_note() {
        let dir = tempfile::tempdir().unwrap();
        let partial = dir.path().join("shard_000.bin.tmp");
        let mut landing = Landing::open(partial.clone(), [1; 32]).await.unwrap();
        landing.write(&[7; 100]).await.unwrap();
        landing.note().await.unwrap();
        // A handle that takes no writes stands in for a disk with no room.
        landing.file = std::fs::File::open(&partial).unwrap().into();
        landing.write(&[8; 50]).await.unwrap();
        landing.write(&[8; 50]).await.unwrap_err();
        let _ = landing.note().await;
        drop(landing);
        let again = Landing::open(partial, [1; 32]).await.unwrap();
        assert_eq!(again.written(), 100);
    }
}
