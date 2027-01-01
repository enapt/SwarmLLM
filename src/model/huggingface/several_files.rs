//! A model uploaded as several files (`…-00001-of-00003.gguf`), read as ONE
//! file (FUTURE_WORK #404 (2), #788).
//!
//! HuggingFace takes no file past 50 GB, and `llama-gguf-split` cuts a large
//! model into pieces. Each is a GGUF of its own: the first says everything
//! about the model, and every one lists the tensors it holds. They are never
//! put together on a disk. What every computer plans, cuts into parts, hashes
//! and announces is the file the pieces WOULD make: one header, then what
//! follows each piece's own header, in order ([`join`]).
//! [`UploadFiles::place`] says which piece holds a range of it, so everything
//! past this module goes on naming an upload by one repository, one file (the
//! first piece) and one run of byte offsets.
//!
//! **The joined header is an identity.** Every computer makes it for itself and
//! compares it with its peers' by hash (`types::HeaderDigest`,
//! `model::canonical`), so its bytes may never change between releases: the
//! first piece's own words about the model as they stand, then every piece's
//! list of tensors with nothing but the offsets rewritten. Held by
//! `the_joined_header_is_the_same_bytes_in_every_release`.
//!
//! Prior art: llama.cpp opens every piece and keeps a (file, offset) for each
//! tensor (`llama_model_loader`: `split.count`, `split.no` and
//! `split.tensors.count` checked, names by `llama_split_path`), and its
//! downloader fetches every piece and joins none (`common/download.cpp`,
//! `get_split_files`). Taken from it: the naming, the three checks, a place for
//! each tensor. Ours differ in one thing, because computers here hold PARTS of
//! a model and compare them: the pieces need one common numbering of bytes.

use std::sync::Arc;

use super::download_url;
use super::shards::coalesce_byte_ranges;

/// More pieces than any upload has (the largest seen have about sixty): each is
/// asked for by name, so the count is a number of requests.
const MOST_PIECES: u32 = 128;

/// More than any file asks for (32, and gguf-py's writer keeps it): the joined
/// header and the seams are padded to it, so it is a number of bytes made here.
const MOST_ALIGNMENT: u64 = 64 * 1024;

/// How a refusal of files that make no model begins; `probe_failure` reads it as
/// a file this build cannot read, since asking again never helps.
pub(super) const NO_ONE_MODEL: &str = "This upload's files cannot be read as one model";

/// A file's name read as one piece of an upload: `stem-00002-of-00003.gguf`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Piece<'a> {
    /// The name before the numbering, a folder included.
    pub stem: &'a str,
    /// From 1.
    pub number: u32,
    pub of: u32,
}

impl Piece<'_> {
    /// The name of piece `number` of the same upload.
    pub fn name_of(&self, number: u32) -> String {
        format!("{}-{number:05}-of-{:05}.gguf", self.stem, self.of)
    }
}

/// `filename` as a piece, by llama.cpp's own pattern
/// (`^(.+)-([0-9]{5})-of-([0-9]{5})$`): `None` for a whole file, and for the one
/// piece of an upload in one, which is whole as it stands.
pub(crate) fn piece_of(filename: &str) -> Option<Piece<'_>> {
    let five = |digits: &str| {
        (digits.len() == 5 && digits.bytes().all(|b| b.is_ascii_digit()))
            .then(|| digits.parse::<u32>().ok())
            .flatten()
    };
    let (rest, of) = filename.strip_suffix(".gguf")?.rsplit_once("-of-")?;
    let (stem, number) = rest.rsplit_once('-')?;
    let (number, of) = (five(number)?, five(of)?);
    let real = !stem.is_empty() && (1..=of).contains(&number) && (2..=MOST_PIECES).contains(&of);
    real.then_some(Piece { stem, number, of })
}

/// The files `filename`'s upload is made of, in order: itself for a whole
/// file, every piece where it names the first. Another piece names no upload.
pub(super) fn file_names(filename: &str) -> Result<Vec<String>, String> {
    match piece_of(filename) {
        None => Ok(vec![filename.to_string()]),
        Some(piece) if piece.number == 1 => Ok((1..=piece.of).map(|n| piece.name_of(n)).collect()),
        Some(piece) => Err(format!(
            "{filename} is one file of a model that comes in several: name the first, {}",
            piece.name_of(1)
        )),
    }
}

/// Is `filename` a file that repositories keep ONCE for all of their builds, in the
/// place of each build's second of two: Qwen4's table of word groups, 12 to 41 GB, the
/// same for every build of a model (`ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf`, in the most
/// downloaded repository of low-bit Qwen4 builds, 2027-01-01)? It numbers itself 2 of 2
/// inside, and its page tells people to link it under the missing name. No model by
/// itself (`super::is_the_model_file`).
pub(super) fn is_shared_by_builds(filename: &str) -> bool {
    let name = filename.rsplit('/').next().unwrap_or(filename);
    name.ends_with(".gguf") && name.to_ascii_lowercase().contains("-ngram-")
}

/// Which of a repository's `files` (name, size) stands for the second of two where a
/// build has none of its own: the lightest. Every computer must take the same one — the
/// joined header is the model's identity — and each row of the table is read from the
/// disk as asked, so a heavier copy costs a download and nothing else (the lightest seen,
/// IQ4_NL, is what the most downloaded full builds carry).
///
/// Prior art: llama.cpp takes such a file by `--ple` or by that link
/// (`llama_model_loader`, a file that holds the table alone).
pub(super) fn shared_second_file<'a>(
    files: impl IntoIterator<Item = (&'a str, Option<u64>)>,
) -> Option<(&'a str, u64)> {
    (files.into_iter())
        .filter(|(name, _)| is_shared_by_builds(name) && super::is_a_repo_file(name))
        .filter_map(|(name, size)| Some((name, size?)))
        .min_by_key(|&(name, size)| (size, name))
}

/// Where a range of an upload is on HuggingFace.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Place<'a> {
    pub url: &'a str,
    /// The range's first byte in THAT file.
    pub at: u64,
    /// The whole size of that file, where it was asked for.
    pub file_bytes: Option<u64>,
}

/// One request for bytes of an upload: `start` to `end` in the file the pieces
/// are read as, and where they are fetched.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Request<'a> {
    pub start: u64,
    pub end: u64,
    pub place: Place<'a>,
}

/// The files an upload is, and where the bytes of each are in the one file they
/// are read as.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct UploadFiles(Vec<OneFile>);

#[derive(Debug, Clone, PartialEq, Eq)]
struct OneFile {
    url: String,
    bytes: Option<u64>,
    /// Where the bytes that count begin in this file: past its own header for a
    /// piece, 0 for a whole file.
    from: u64,
    /// Where those bytes begin in the file the pieces are read as.
    begins: u64,
}

impl UploadFiles {
    /// An upload that is one file, read as it is.
    pub fn whole(url: String) -> Self {
        UploadFiles(vec![OneFile {
            url,
            bytes: None,
            from: 0,
            begins: 0,
        }])
    }

    /// The size of the file the pieces are read as; `None` for a whole file,
    /// which was not asked its size.
    pub fn total(&self) -> Option<u64> {
        let last = self.0.last()?;
        Some(last.begins + last.bytes?.saturating_sub(last.from))
    }

    /// The file that holds the `len` bytes at `offset`, by their number in the
    /// file the pieces are read as. A range no single file holds — one in the
    /// joined header, or over the seam between two — is nowhere to be fetched.
    pub fn place(&self, offset: u64, len: u64) -> Result<Place<'_>, String> {
        let nowhere = || format!("bytes {offset} to {offset}+{len} are in no file of this upload");
        let after = self.0.partition_point(|file| file.begins <= offset);
        let file = after
            .checked_sub(1)
            .map(|i| &self.0[i])
            .ok_or_else(nowhere)?;
        let at = file
            .from
            .checked_add(offset - file.begins)
            .ok_or_else(nowhere)?;
        let end = at.checked_add(len).ok_or_else(nowhere)?;
        if file.bytes.is_some_and(|bytes| end > bytes) {
            return Err(nowhere());
        }
        Ok(Place {
            url: &file.url,
            at,
            file_bytes: file.bytes,
        })
    }

    /// `ranges` (offset, size) as requests: neighbours up to `gap` apart are
    /// one, but never across two files. Ascending.
    pub fn requests(&self, ranges: &[(u64, u64)], gap: u64) -> Result<Vec<Request<'_>>, String> {
        let mut by_file: Vec<Vec<(u64, u64)>> = vec![Vec::new(); self.0.len()];
        for &(offset, size) in ranges {
            self.place(offset, size)?;
            let file = self.0.partition_point(|file| file.begins <= offset) - 1;
            by_file[file].push((offset, size));
        }
        by_file
            .iter()
            .flat_map(|ranges| coalesce_byte_ranges(ranges, gap))
            .map(|(start, end)| {
                Ok(Request {
                    start,
                    end,
                    place: self.place(start, end - start)?,
                })
            })
            .collect()
    }
}

/// The files of uploads in several, as the last probe of each read them. An
/// entry is a few addresses; past this many they are all read again when
/// wanted.
const KNOWN_AT_MOST: usize = 256;

static KNOWN: std::sync::LazyLock<dashmap::DashMap<(String, String), Arc<UploadFiles>>> =
    std::sync::LazyLock::new(dashmap::DashMap::new);

/// The files of `filename`'s upload: at once for a whole file, from the last
/// probe for one in several, `None` where none was made since this node
/// started ([`super::probe::files_of`] makes it).
pub(super) fn known_files(
    repo_id: &str,
    filename: &str,
) -> Result<Option<Arc<UploadFiles>>, String> {
    if file_names(filename)?.len() == 1 {
        return Ok(Some(Arc::new(UploadFiles::whole(download_url(
            repo_id, filename,
        )?))));
    }
    let key = (repo_id.to_string(), filename.to_string());
    Ok(KNOWN.get(&key).map(|files| files.clone()))
}

/// Keep what a probe read of an upload in several files.
pub(super) fn remember(repo_id: &str, filename: &str, files: UploadFiles) {
    if KNOWN.len() >= KNOWN_AT_MOST {
        KNOWN.clear();
    }
    KNOWN.insert((repo_id.to_string(), filename.to_string()), Arc::new(files));
}

/// One piece as it was read: its address, its size and the bytes it begins with.
pub(super) struct ReadPiece {
    pub url: String,
    pub bytes: u64,
    pub start: bytes::Bytes,
}

/// The pieces of one upload as the one file they are read as.
pub(super) struct Joined {
    /// The whole header, up to the first byte of a tensor.
    pub header: Vec<u8>,
    pub total: u64,
    pub files: UploadFiles,
}

/// Why pieces could not be joined.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Unjoined {
    /// The header of the piece at this index goes on past the bytes read of it.
    CutShort(usize),
    /// They make no model, whatever is read.
    Never(String),
}

/// Join `pieces`, in order, into the one file they are read as.
pub(super) fn join(pieces: &[ReadPiece]) -> Result<Joined, Unjoined> {
    let never = |why: &str| Unjoined::Never(format!("{NO_ONE_MODEL}: they {why}"));
    let too_large = || never("name bytes past any file");
    let mut heads = Vec::with_capacity(pieces.len());
    for (i, piece) in pieces.iter().enumerate() {
        heads.push(Head::read(&piece.start).map_err(|unread| match unread {
            Unread::CutShort => Unjoined::CutShort(i),
            Unread::Wrong(why) => Unjoined::Never(format!("{NO_ONE_MODEL}: file {} {why}", i + 1)),
        })?);
    }
    let first = heads.first().ok_or_else(|| never("are none at all"))?;
    for (i, head) in heads.iter().enumerate() {
        let of = head.split.count.or((i > 0).then_some(pieces.len() as u64));
        if of != Some(pieces.len() as u64) || head.split.no != Some(i as u64) {
            return Err(never("are not numbered as their names say"));
        }
        if head.version != first.version {
            return Err(never("are of different formats"));
        }
    }
    let tensors: usize = heads.iter().map(|h| h.tensors.len()).sum();
    if first
        .split
        .tensors
        .is_some_and(|said| said != tensors as u64)
    {
        return Err(never("do not hold all of the model"));
    }
    let mut names = std::collections::HashSet::with_capacity(tensors);
    if !(heads.iter().flat_map(|h| &h.tensors)).all(|t| names.insert(t.name)) {
        return Err(never("hold one of its tensors twice"));
    }

    let entries: usize = (heads.iter().flat_map(|h| &h.tensors))
        .map(|t| t.before_offset.len() + 8)
        .sum();
    let unpadded = (4 + 4 + 8 + 8 + first.said.len() + entries) as u64;
    let up = |at: u64| at.checked_next_multiple_of(first.alignment);
    let header_size = up(unpadded).ok_or_else(too_large)?;

    let mut header = Vec::with_capacity(header_size as usize);
    header.extend_from_slice(GGUF);
    header.extend_from_slice(&first.version.to_le_bytes());
    header.extend_from_slice(&(tensors as u64).to_le_bytes());
    header.extend_from_slice(&first.said_count.to_le_bytes());
    header.extend_from_slice(first.said);
    let mut files = Vec::with_capacity(pieces.len());
    let mut begins = header_size;
    for (head, piece) in heads.iter().zip(pieces) {
        for tensor in &head.tensors {
            let offset = (begins - header_size)
                .checked_add(tensor.offset)
                .ok_or_else(too_large)?;
            header.extend_from_slice(tensor.before_offset);
            header.extend_from_slice(&offset.to_le_bytes());
        }
        files.push(OneFile {
            url: piece.url.clone(),
            bytes: Some(piece.bytes),
            from: head.data_at,
            begins,
        });
        // A piece with no tensor may end before the bytes it would begin at.
        let held = piece.bytes.saturating_sub(head.data_at);
        begins = begins
            .checked_add(held)
            .and_then(up)
            .ok_or_else(too_large)?;
    }
    header.resize(header_size as usize, 0);
    let files = UploadFiles(files);
    let total = files.total().ok_or_else(too_large)?;
    Ok(Joined {
        header,
        total,
        files,
    })
}

const GGUF: &[u8; 4] = b"GGUF";

/// A piece's header, as the bytes it is made of.
struct Head<'a> {
    version: u32,
    said_count: u64,
    /// Everything it says of the model, key after key, as it stands.
    said: &'a [u8],
    split: SplitKeys,
    alignment: u64,
    tensors: Vec<TensorEntry<'a>>,
    /// Where its tensors' bytes begin in the piece.
    data_at: u64,
}

/// What a piece says of its place among the others (`llama-gguf-split`).
#[derive(Default)]
struct SplitKeys {
    /// From 0.
    no: Option<u64>,
    count: Option<u64>,
    /// The tensors of the whole model.
    tensors: Option<u64>,
}

struct TensorEntry<'a> {
    name: &'a [u8],
    /// The entry as it stands, up to its last field: the offset.
    before_offset: &'a [u8],
    offset: u64,
}

#[derive(Debug, PartialEq, Eq)]
enum Unread {
    CutShort,
    Wrong(String),
}

impl<'a> Head<'a> {
    fn read(bytes: &'a [u8]) -> Result<Self, Unread> {
        let mut walk = Walk { bytes, at: 0 };
        if walk.take(4)? != GGUF {
            return Err(Unread::Wrong("is no GGUF file".into()));
        }
        let version = walk.u32()?;
        // 1 counts in 32 bits and no split file was ever written in it; a
        // big-endian file reads as another number altogether.
        if !(2..=3).contains(&version) {
            return Err(Unread::Wrong(format!("is of GGUF version {version}")));
        }
        let tensor_count = walk.u64()?;
        let said_count = walk.u64()?;
        let said_at = walk.at;
        let mut split = SplitKeys::default();
        let mut alignment = 32;
        for _ in 0..said_count {
            let key = walk.string()?;
            let kind = walk.u32()?;
            let value = walk.value(kind, 0)?;
            match key {
                b"split.no" => split.no = whole_number(kind, value),
                b"split.count" => split.count = whole_number(kind, value),
                b"split.tensors.count" => split.tensors = whole_number(kind, value),
                b"general.alignment" => {
                    // Not in 64 bits: `Content::read` reads that as none named,
                    // and the two would place the tensors differently.
                    alignment = whole_number(kind, value)
                        .filter(|_| kind <= 5)
                        .filter(|a| a.is_power_of_two() && *a <= MOST_ALIGNMENT)
                        .ok_or_else(|| Unread::Wrong("names an impossible alignment".into()))?;
                }
                _ => {}
            }
        }
        let said = &bytes[said_at..walk.at];
        let mut tensors = Vec::new();
        for _ in 0..tensor_count {
            let entry_at = walk.at;
            let name = walk.string()?;
            let dimensions = walk.u32()?;
            if dimensions > 4 {
                return Err(Unread::Wrong(format!(
                    "lists a tensor of {dimensions} dimensions"
                )));
            }
            // The dimensions, then the type.
            walk.take(u64::from(dimensions) * 8 + 4)?;
            let before_offset = &bytes[entry_at..walk.at];
            tensors.push(TensorEntry {
                name,
                before_offset,
                offset: walk.u64()?,
            });
        }
        Ok(Head {
            version,
            said_count,
            said,
            split,
            alignment,
            tensors,
            data_at: (walk.at as u64).next_multiple_of(alignment),
        })
    }
}

/// A walk over a header's bytes. Every length in them is another computer's
/// word: checked against what is really there, and none sizes a buffer.
struct Walk<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Walk<'a> {
    fn take(&mut self, len: u64) -> Result<&'a [u8], Unread> {
        let end = usize::try_from(len)
            .ok()
            .and_then(|len| self.at.checked_add(len))
            .ok_or(Unread::CutShort)?;
        let taken = self.bytes.get(self.at..end).ok_or(Unread::CutShort)?;
        self.at = end;
        Ok(taken)
    }

    fn u32(&mut self) -> Result<u32, Unread> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u64(&mut self) -> Result<u64, Unread> {
        let (low, high) = (self.u32()?, self.u32()?);
        Ok(u64::from(low) | u64::from(high) << 32)
    }

    fn string(&mut self) -> Result<&'a [u8], Unread> {
        let len = self.u64()?;
        self.take(len)
    }

    /// One value of type `kind`; `inside` counts the arrays it is in.
    fn value(&mut self, kind: u32, inside: u32) -> Result<&'a [u8], Unread> {
        const STRING: u32 = 8;
        const ARRAY: u32 = 9;
        let at = self.at;
        match kind {
            STRING => {
                self.string()?;
            }
            ARRAY if inside < 4 => {
                let kind = self.u32()?;
                let count = self.u64()?;
                if let Some(width) = width_of(kind) {
                    self.take(count.checked_mul(width).ok_or(Unread::CutShort)?)?;
                } else {
                    // Each takes at least eight bytes, so the bytes end the
                    // loop long before a count that is not true does.
                    for _ in 0..count {
                        self.value(kind, inside + 1)?;
                    }
                }
            }
            _ => {
                let width = width_of(kind)
                    .ok_or_else(|| Unread::Wrong(format!("holds a value of type {kind}")))?;
                self.take(width)?;
            }
        }
        Ok(&self.bytes[at..self.at])
    }
}

/// The bytes of a value of GGUF type `kind`, where every value has as many.
fn width_of(kind: u32) -> Option<u64> {
    match kind {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

/// `value` as a whole number, where `kind` is one and it is not negative.
fn whole_number(kind: u32, value: &[u8]) -> Option<u64> {
    let mut wide = [0u8; 8];
    wide.get_mut(..value.len())?.copy_from_slice(value);
    let read = u64::from_le_bytes(wide);
    let signed = matches!(kind, 1 | 3 | 5 | 11);
    let negative = signed && value.last().is_some_and(|&top| top >= 0x80);
    (matches!(kind, 0..=5 | 10 | 11) && !negative).then_some(read)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::quantized::gguf_file::Content;

    #[test]
    fn a_piece_is_known_by_llama_cpps_naming_and_no_other() {
        let name = "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf";
        let piece = piece_of(name).unwrap();
        assert_eq!((piece.number, piece.of), (1, 2));
        assert_eq!(piece.name_of(1), name);
        assert_eq!(
            file_names(name).unwrap()[1],
            "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf"
        );
        for whole in [
            "m-Q4_K_M.gguf",
            "phi-of-thought-7b-Q4_K_M.gguf",
            "m-1-of-2.gguf",
            "m-00003-of-00002.gguf",
            "m-00000-of-00002.gguf",
            "m-00001-of-99999.gguf",
            "m-00001-of-00001.gguf",
            "-00001-of-00002.gguf",
            "m-00001-of-00002.bin",
        ] {
            assert_eq!(piece_of(whole), None, "{whole}");
        }
        // A later piece names no upload, and the refusal says which does.
        let refused = file_names("m-00002-of-00003.gguf").unwrap_err();
        assert!(refused.contains("m-00001-of-00003.gguf"), "{refused}");
    }

    fn text(out: &mut Vec<u8>, text: &str) {
        out.extend((text.len() as u64).to_le_bytes());
        out.extend(text.as_bytes());
    }

    /// What every piece says of its place, as `llama-gguf-split` writes it.
    fn numbering(no: u16, count: u16, tensors: i32) -> Vec<(&'static str, Vec<u8>)> {
        let value = |kind: u32, bytes: &[u8]| [&kind.to_le_bytes()[..], bytes].concat();
        vec![
            ("split.no", value(2, &no.to_le_bytes())),
            ("split.count", value(2, &count.to_le_bytes())),
            ("split.tensors.count", value(5, &tensors.to_le_bytes())),
        ]
    }

    /// Words about a model, one value of each shape a real header has.
    fn about_the_model() -> Vec<(&'static str, Vec<u8>)> {
        let value = |kind: u32, bytes: &[u8]| [&kind.to_le_bytes()[..], bytes].concat();
        let mut architecture = Vec::new();
        text(&mut architecture, "llama");
        let mut words = [8u32.to_le_bytes().as_slice(), &3u64.to_le_bytes()].concat();
        for word in ["<s>", "", "é"] {
            text(&mut words, word);
        }
        let mut scores = [6u32.to_le_bytes().as_slice(), &2u64.to_le_bytes()].concat();
        scores.extend([1.5f32, -2.0].iter().flat_map(|x| x.to_le_bytes()));
        vec![
            ("general.architecture", value(8, &architecture)),
            ("llama.block_count", value(4, &1u32.to_le_bytes())),
            ("tokenizer.ggml.tokens", value(9, &words)),
            ("tokenizer.ggml.scores", value(9, &scores)),
            ("tokenizer.ggml.add_bos_token", value(7, &[1])),
        ]
    }

    /// One piece: what it says, and its tensors of f32 values, 32 bytes apart.
    fn piece(said: &[(&str, Vec<u8>)], tensors: &[(&str, &[f32])]) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend(3u32.to_le_bytes());
        out.extend((tensors.len() as u64).to_le_bytes());
        out.extend((said.len() as u64).to_le_bytes());
        for (key, value) in said {
            text(&mut out, key);
            out.extend(value);
        }
        let mut data: Vec<u8> = Vec::new();
        for (name, values) in tensors {
            text(&mut out, name);
            out.extend(1u32.to_le_bytes());
            out.extend((values.len() as u64).to_le_bytes());
            out.extend(0u32.to_le_bytes());
            out.extend((data.len() as u64).to_le_bytes());
            data.extend(values.iter().flat_map(|x| x.to_le_bytes()));
            data.resize(data.len().next_multiple_of(32), 0);
        }
        if !tensors.is_empty() {
            out.resize(out.len().next_multiple_of(32), 0);
            out.extend(data);
        }
        out
    }

    const EMBEDDING: &[f32] = &[1.0, 2.0, 3.0];
    const LAYER: &[f32] = &[4.0; 17];
    const OUTPUT: &[f32] = &[5.0, 6.0];

    /// A model in three files: only words in the first, as
    /// `--no-tensor-first-split` leaves it.
    fn three() -> Vec<Vec<u8>> {
        let said = [about_the_model(), numbering(0, 3, 3)].concat();
        vec![
            piece(&said, &[]),
            piece(
                &numbering(1, 3, 3),
                &[("token_embd.weight", EMBEDDING), ("blk.0.x.weight", LAYER)],
            ),
            piece(&numbering(2, 3, 3), &[("output.weight", OUTPUT)]),
        ]
    }

    fn read(files: &[Vec<u8>]) -> Vec<ReadPiece> {
        (files.iter().enumerate())
            .map(|(i, file)| ReadPiece {
                url: format!("file {i}"),
                bytes: file.len() as u64,
                start: file.clone().into(),
            })
            .collect()
    }

    /// The joined header is read by the engine's own reader, says what the
    /// first piece says, and every tensor's place holds that tensor's values.
    #[test]
    fn a_model_in_several_files_reads_as_one() {
        let files = three();
        let joined = join(&read(&files)).unwrap();
        let ct = Content::read(&mut std::io::Cursor::new(&joined.header)).unwrap();
        assert_eq!(ct.tensor_data_offset, joined.header.len() as u64);
        assert_eq!(ct.metadata.len(), 8);
        assert_eq!(ct.metadata["llama.block_count"].to_u32().unwrap(), 1);
        assert_eq!(
            ct.metadata["tokenizer.ggml.tokens"].to_vec().unwrap().len(),
            3
        );
        let mut ends = 0;
        for (name, values, file) in [
            ("token_embd.weight", EMBEDDING, 1),
            ("blk.0.x.weight", LAYER, 1),
            ("output.weight", OUTPUT, 2),
        ] {
            let offset = ct.tensor_data_offset + ct.tensor_infos[name].offset;
            let len = values.len() as u64 * 4;
            let place = joined.files.place(offset, len).unwrap();
            assert_eq!(place.url, format!("file {file}"), "{name}");
            assert_eq!(place.file_bytes, Some(files[file].len() as u64));
            let bytes = &files[file][place.at as usize..][..len as usize];
            let want: Vec<u8> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
            assert_eq!(bytes, want, "{name}");
            ends = offset + len.next_multiple_of(32);
        }
        assert_eq!(joined.total, ends);
        assert_eq!(joined.files.total(), Some(ends));
    }

    /// Computers of different releases compare this header by its hash. A
    /// change here is a swarm that can no longer agree on any model in several
    /// files: change the code back, never this figure.
    #[test]
    fn the_joined_header_is_the_same_bytes_in_every_release() {
        let joined = join(&read(&three())).unwrap();
        assert_eq!(joined.header.len(), 512);
        assert_eq!(
            blake3::hash(&joined.header).to_hex().as_str(),
            "7cdfdfd73a8fbd4c401210ca36ab6d2eb61ce04510ef4cecf2a11efb5ef8b73c"
        );
    }

    /// One file joined alone is that file: nothing is added or moved.
    #[test]
    fn joining_changes_nothing_but_the_offsets() {
        let said = [about_the_model(), numbering(0, 1, 2)].concat();
        let file = piece(&said, &[("a", EMBEDDING), ("b", LAYER)]);
        let joined = join(&read(std::slice::from_ref(&file))).unwrap();
        assert_eq!(joined.header, file[..joined.header.len()]);
        assert_eq!(joined.total, file.len() as u64);
        assert_eq!(
            joined.files.place(joined.total - 1, 1).unwrap().at,
            joined.total - 1
        );
    }

    /// Requests are made of neighbours, but never of bytes in two files; bytes
    /// in the joined header, over a seam or past the end are nowhere.
    #[test]
    fn a_request_never_crosses_from_one_file_into_the_next() {
        let joined = join(&read(&three())).unwrap();
        let (header, files) = (joined.header.len() as u64, &joined.files);
        let output = joined.total - 32;
        let ranges = [(output, 8), (header, 12), (header + 32, 68)];
        let requests = files.requests(&ranges, 1 << 20).unwrap();
        let spans: Vec<(u64, u64)> = requests.iter().map(|r| (r.start, r.end)).collect();
        assert_eq!(spans, [(header, header + 100), (output, output + 8)]);
        assert_eq!(requests[0].place.url, "file 1");
        assert_eq!(requests[1].place.url, "file 2");
        for (offset, len) in [
            (0, 8),
            (header - 4, 8),
            (output - 4, 8),
            (joined.total, 1),
            (u64::MAX, 2),
            (header, u64::MAX),
        ] {
            assert!(files.place(offset, len).is_err(), "{offset}+{len}");
        }
        // A whole file is read at its own offsets, whatever its size.
        let whole = UploadFiles::whole("m".into());
        assert_eq!(whole.place(7, 9).unwrap().at, 7);
        assert_eq!(whole.total(), None);
    }

    #[test]
    fn files_that_make_no_model_are_refused() {
        let refused = |files: &[Vec<u8>]| match join(&read(files)) {
            Err(Unjoined::Never(why)) => why,
            Err(Unjoined::CutShort(i)) => panic!("file {i} was cut short"),
            Ok(_) => panic!("joined"),
        };
        let whole = three();
        let swapped = [whole[0].clone(), whole[2].clone(), whole[1].clone()];
        assert!(refused(&swapped).contains("not numbered"));
        assert!(refused(&whole[..2]).contains("not numbered"));

        let mut short = whole.clone();
        short[2] = piece(&numbering(2, 3, 3), &[]);
        assert!(refused(&short).contains("all of the model"));
        let mut twice = whole.clone();
        twice[2] = piece(&numbering(2, 3, 3), &[("blk.0.x.weight", LAYER)]);
        assert!(refused(&twice).contains("twice"));
        let mut no_gguf = whole.clone();
        no_gguf[1][0] = b'g';
        assert!(refused(&no_gguf).contains("no GGUF"));
        // An alignment is a number of bytes made here: one no file asks for is
        // refused, and one in 64 bits, which the engine reads as none named.
        for (kind, value) in [
            (4u32, (1u32 << 31).to_le_bytes().to_vec()),
            (4, 0u32.to_le_bytes().to_vec()),
            (4, 48u32.to_le_bytes().to_vec()),
            (10, (1u64 << 62).to_le_bytes().to_vec()),
            (10, 64u64.to_le_bytes().to_vec()),
        ] {
            let mut said = about_the_model();
            said.push((
                "general.alignment",
                [&kind.to_le_bytes()[..], &value].concat(),
            ));
            said.extend(numbering(0, 3, 3));
            let mut odd = whole.clone();
            odd[0] = piece(&said, &[]);
            assert!(refused(&odd).contains("alignment"), "{kind} {value:?}");
        }
        let mut older = whole.clone();
        older[1][4] = 2;
        assert!(refused(&older).contains("different formats"));
        older[1][4] = 1;
        let why = refused(&older);
        assert!(why.contains("version 1"));
        // Asked again, it would be refused again: never HuggingFace's trouble.
        assert!(crate::model::huggingface::probe_failure_is_user_fixable(
            &why
        ));
    }

    /// A header longer than what was read of its file is said to be THAT file's;
    /// so is a length no file could have, which sizes nothing and ends the walk.
    #[test]
    fn a_header_cut_short_is_named_and_a_false_length_sizes_nothing() {
        let files = three();
        let header_1 = Head::read(&files[1]).ok().unwrap().data_at as usize;
        for cut in [0, 3, 20, 40, header_1 - 40] {
            let mut pieces = read(&files);
            pieces[1].start = pieces[1].start.slice(..cut);
            assert_eq!(join(&pieces).err(), Some(Unjoined::CutShort(1)), "{cut}");
        }
        // Each eight-byte count of a piece in turn: tensors, keys, a key's length.
        for at in [8, 16, 24] {
            let mut files = files.clone();
            files[2][at..at + 8].fill(0xFF);
            let refused = join(&read(&files)).err();
            assert!(refused.is_some(), "a false count at {at}");
        }
        let nested = [9u32.to_le_bytes(); 64].concat();
        let mut walk = Walk {
            bytes: &nested,
            at: 0,
        };
        assert!(walk.value(9, 0).is_err());
    }

    /// llama.cpp's own test model, whole and as the three files it was cut
    /// into (`ggml-org/models`): the same tensors, byte for byte, in the parts
    /// each is cut into.
    #[tokio::test]
    #[ignore = "reads 50 MB from HuggingFace"]
    async fn a_real_upload_in_three_files_is_the_file_it_was_cut_from() {
        use crate::model::huggingface::{download_gguf_header, download_shard, probe_gguf_file};
        const REPO: &str = "ggml-org/models";
        let dir = tempfile::tempdir().unwrap();
        let mut held = Vec::new();
        for (name, file) in [
            ("whole", "tinyllamas/stories15M-q8_0.gguf"),
            (
                "three",
                "tinyllamas/split/stories15M-q8_0-00001-of-00003.gguf",
            ),
        ] {
            let dir = dir.path().join(name);
            let info = probe_gguf_file(REPO, file, 4 << 20).await.unwrap();
            assert!(info.shard_count() > 1, "{name}");
            let header = download_gguf_header(REPO, file, &dir, info.header_size)
                .await
                .unwrap();
            let meta = crate::inference::split::GgufTensorMeta::from_gguf_file(&header).unwrap();
            assert_eq!(meta.tensors.len(), 57);
            let mut tensors = std::collections::BTreeMap::new();
            for layout in &info.layouts {
                let part = download_shard(REPO, file, &dir, layout, None, None)
                    .await
                    .unwrap();
                let bytes = std::fs::read(&part.path).unwrap();
                for entry in layout.tensor_entries() {
                    let at = entry.shard_offset as usize;
                    tensors.insert(
                        entry.name,
                        blake3::hash(&bytes[at..at + entry.size as usize]),
                    );
                }
            }
            held.push(tensors);
        }
        assert_eq!(held[0].len(), 57);
        assert_eq!(held[0], held[1]);
    }
}
