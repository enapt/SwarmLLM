//! Qwen4's table of word groups: read by one early layer, a row at a time,
//! from the disk (FUTURE_WORK #788).
//!
//! `per_layer_token_embd` holds a short vector for every word PAIR and TRIPLE,
//! found by a hash: 160 million rows of 128, 11.5 GB at IQ4_NL. A position
//! reads 16 of them — picked by its own token and the two before it — and one
//! recurrent layer (`ple.layers`, layer 1 in the files so far) adds them to its
//! residual streams before either of its halves:
//!
//! ```text
//! e      = the position's rows, side by side
//! key    = rms_norm(ple_key · e) × w_key            (each stream by itself)
//! query  = rms_norm(the streams) × w_query          (the same)
//! s      = Σ key × query ÷ √width                   one number a stream
//! gated  = (ple_value · e) × sigmoid(sign(s) · √max(|s|, 1e-6))
//! x      = rms_norm(gated) × w_conv
//! streams += gated + silu(Σ_k w[k] × x[t − (K−1−k)·n])
//! ```
//!
//! Prior art: llama.cpp master `src/models/qwen4exp.cpp`
//! (`llm_graph_input_qwen4exp_ple::set_input` for the hash, `build_ple` for
//! the rest), taken as it is. There the table is mapped (`TENSOR_READ_LAZY`)
//! and its rows' pages asked for ahead (`llama_prefetch_rows`); here a forward
//! reads its rows by position, on every thread at once. The system's file cache
//! keeps what was read either way, and a plain read counts in no process's
//! memory, holds no part file mapped that the node may want to replace, and
//! answers a shortened file with an error rather than a signal.
//!
//! **The table is never loaded and never counted as memory**
//! (`gguf_meta::KeptOffTheCard::on_disk`): a computer runs these layers with
//! the room for the layers alone.
//!
//! **What a step leaves for the next** — the two tokens before it, and `x` of
//! the `(K − 1)·n` positions before it — rides in the layer's own recurrent
//! state, as channels after the convolution's own ([`WordGroups::join`]). A
//! rewind, a saved prompt and a move between devices carry them with no rule
//! of their own. That works because the state keeps `n` positions
//! (`ssm.conv_kernel − 1` = `ple.ngram_size`, checked by [`Described::read`]):
//! a row holds `x` at its own position and at 1, 2 … steps of `n` before it, so
//! `n` rows hold them all.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use candle_core::quantized::gguf_file::{Content, TensorInfo, Value};
use candle_core::quantized::GgmlDType;
use candle_core::{DType, Device, Result, Tensor, D};
use rayon::prelude::*;

use super::QMatMul;
use crate::inference::layers::SsmState;
use crate::inference::residual_streams::StreamNorm;

/// The layer whose tensors read a table of word groups, among a file's tensor
/// `names`, or `None`. The ONE answer to whether a file's
/// `per_layer_token_embd` is such a table, read from the disk, or Gemma 4's
/// ([`super::per_layer`]), kept in the machine's memory.
pub(crate) fn reading_layer<'a>(names: impl IntoIterator<Item = &'a str>) -> Option<usize> {
    names.into_iter().find_map(|name| {
        name.strip_prefix("blk.")?
            .strip_suffix(".ple_key.weight")?
            .parse()
            .ok()
    })
}

/// Which rows of the table a position reads.
#[derive(Debug, Clone, PartialEq, Eq)]
struct RowHash {
    /// One a word of the longest group: the position's own first.
    multipliers: Vec<u64>,
    /// `(first row, rows)` of each head: `per_group` heads for pairs, then as
    /// many for triples, …
    heads: Vec<(u64, u64)>,
    per_group: usize,
    /// The token that ends a text: nothing before it is read.
    end_of_text: u32,
}

impl RowHash {
    /// Tokens in the longest group.
    fn longest(&self) -> usize {
        self.multipliers.len()
    }

    /// Appends the rows of the last token of `words`, oldest first and
    /// [`Self::longest`] of them, `None` where the text had not begun. An end
    /// of text among the ones before it — or none there — reads as one, and so
    /// does everything before that; the token's own never cuts it off.
    fn push_rows(&self, words: &[Option<u32>], rows: &mut Vec<u64>) {
        let mut newest_first = words.iter().rev();
        let own = newest_first.next().copied().flatten();
        let mut mixed =
            u64::from(own.unwrap_or(self.end_of_text)).wrapping_mul(self.multipliers[0]);
        let mut cut = false;
        for (group, multiplier) in self.multipliers[1..].iter().enumerate() {
            let word = newest_first.next().copied().flatten();
            cut = cut || word.is_none_or(|w| w == self.end_of_text);
            let word = word.filter(|_| !cut).unwrap_or(self.end_of_text);
            mixed ^= u64::from(word).wrapping_mul(*multiplier);
            let heads = &self.heads[group * self.per_group..][..self.per_group];
            rows.extend(heads.iter().map(|(first, count)| first + mixed % count));
        }
    }
}

/// What a file's header says of its table of word groups.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Described {
    /// The layer that reads it.
    pub(crate) layer: usize,
    hash: RowHash,
    /// Values in a row.
    width: usize,
    /// Taps of the convolution over the rows' values.
    kernel: usize,
}

impl Described {
    /// `None` for a file with no such table, `Err` naming the part this build
    /// does not run: a table without its description or the other way round (a
    /// file that is one piece of several), or a shape llama.cpp refuses or no
    /// file met so far has.
    pub(crate) fn read(ct: &Content) -> std::result::Result<Option<Self>, &'static str> {
        const UNREAD: &str = "a table of word groups of another shape";
        const APART: &str = "a table of word groups that is not in this file";
        if super::gguf_arch_str(ct) != "qwen4exp" {
            return Ok(None);
        }
        let value = |key: &str| ct.metadata.get(&format!("qwen4exp.{key}"));
        let number = |key: &str| {
            value(key)
                .and_then(whole)
                .and_then(|v| usize::try_from(v).ok())
        };
        let list = |key: &str| -> Option<Vec<u64>> {
            value(key)?.to_vec().ok()?.iter().map(whole).collect()
        };
        let table = ct.tensor_infos.get(super::PER_LAYER_TOKEN_TABLE);
        let reads = reading_layer(ct.tensor_infos.keys().map(String::as_str));
        let layers = list("ple.layers").unwrap_or_default();
        let (table, layer) = match (table, reads, layers.as_slice()) {
            (None, None, []) => return Ok(None),
            (Some(table), Some(layer), [named]) if *named == layer as u64 => (table, layer),
            (Some(_), Some(_), _) => return Err(UNREAD),
            _ => return Err(APART),
        };
        // A table stored in 8-bit floats carries a scale; candle reads neither.
        if ct.tensor_infos.contains_key("per_layer_token_embd.scale") {
            return Err(UNREAD);
        }
        let described = (|| {
            let multipliers = list("ple.layer_multipliers")?;
            let per_group = number("ple.heads_per_ngram")?;
            let heads: Vec<(u64, u64)> = list("ple.head_offsets")?
                .into_iter()
                .zip(list("ple.head_vocab_sizes")?)
                .collect();
            let hash = RowHash {
                end_of_text: u32::try_from(number("ple.eos_token_id")?).ok()?,
                multipliers,
                heads,
                per_group,
            };
            let width = number("embedding_length_per_layer_input")?;
            let kernel = number("ple.conv_kernel")?;
            let (rows, row_width) = table.shape.dims2().ok()?;
            // llama.cpp's own bounds: groups of 2 to 4 words, at most 64 heads.
            let words = hash.longest();
            let fits = (2..=4).contains(&words)
                && number("ple.ngram_size")? == words
                && (1..=64).contains(&hash.heads.len())
                && hash.heads.len() == list("ple.head_vocab_sizes")?.len()
                && per_group.checked_mul(words - 1)? == hash.heads.len()
                && hash.heads.iter().all(|&(first, count)| {
                    count > 0 && first.checked_add(count).is_some_and(|end| end <= rows as u64)
                })
                && row_width == width
                && (2..=16).contains(&kernel)
                // The state's rows hold the convolution's history (module doc).
                && number("ssm.conv_kernel")? == words + 1
                && super::layer_is_recurrent(ct, layer);
            fits.then_some(Self {
                layer,
                hash,
                width,
                kernel,
            })
        })();
        described.map(Some).ok_or(UNREAD)
    }
}

/// A header's whole number, whichever type it was written as.
fn whole(value: &Value) -> Option<u64> {
    match value {
        Value::I32(v) => u64::try_from(*v).ok(),
        Value::I64(v) => u64::try_from(*v).ok(),
        other => other.to_u64().ok(),
    }
}

/// Where a file on this computer holds the table: the path, and the byte its
/// first row starts at.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TableOnDisk {
    pub(crate) path: PathBuf,
    pub(crate) at: u64,
}

impl TableOnDisk {
    /// The table of a file that is all here, at `path`.
    pub(crate) fn in_a_whole_file(ct: &Content, path: &Path) -> Option<Self> {
        Self::found(ct, |at, _| Some((path.to_path_buf(), at)))
    }

    /// The table as `whole_on_disk` finds it: asked for its place in the whole
    /// file and its size, answering with a file that holds all of it.
    pub(crate) fn found(
        ct: &Content,
        whole_on_disk: impl FnOnce(u64, u64) -> Option<(PathBuf, u64)>,
    ) -> Option<Self> {
        reading_layer(ct.tensor_infos.keys().map(String::as_str))?;
        let info = ct.tensor_infos.get(super::PER_LAYER_TOKEN_TABLE)?;
        let at = ct.tensor_data_offset.checked_add(info.offset)?;
        let (path, at) = whole_on_disk(at, super::tensor_byte_size(info))?;
        Some(Self { path, at })
    }
}

/// The table, open on the disk.
#[derive(Debug)]
struct WordTable {
    file: std::fs::File,
    at: u64,
    dtype: GgmlDType,
    rows: u64,
    width: usize,
    row_bytes: usize,
}

impl WordTable {
    fn open(on_disk: &TableOnDisk, info: &TensorInfo) -> Result<Self> {
        let (rows, width) = info.shape.dims2()?;
        let dtype = info.ggml_dtype;
        if width == 0 || !width.is_multiple_of(dtype.block_size()) {
            candle_core::bail!("a row of {width} is not whole {dtype:?} blocks");
        }
        let row_bytes = width / dtype.block_size() * dtype.type_size();
        let end = (rows as u64)
            .checked_mul(row_bytes as u64)
            .and_then(|bytes| bytes.checked_add(on_disk.at));
        let file = std::fs::File::open(&on_disk.path)?;
        let held = file.metadata()?.len();
        if end.is_none_or(|end| end > held) {
            candle_core::bail!(
                "{} ends before its table of word groups does",
                on_disk.path.display()
            );
        }
        Ok(Self {
            file,
            at: on_disk.at,
            dtype,
            rows: rows as u64,
            width,
            row_bytes,
        })
    }

    /// Rows `rows`, in that order: `[rows, width]` at f32 on the processor.
    /// Each is a read of its own — they lie anywhere in the table — and every
    /// thread waits on one, so a disk that answers many at once is asked so.
    fn read(&self, rows: &[u64]) -> Result<Tensor> {
        if let Some(row) = rows.iter().find(|&&row| row >= self.rows) {
            candle_core::bail!("row {row} of a table of {}", self.rows);
        }
        let mut bytes = vec![0u8; rows.len() * self.row_bytes];
        bytes
            .par_chunks_mut(self.row_bytes)
            .zip(rows)
            .try_for_each(|(out, row)| {
                read_exact_at(&self.file, out, self.at + row * self.row_bytes as u64)
            })?;
        candle_core::quantized::ggml_file::qtensor_from_ggml(
            self.dtype,
            &bytes,
            vec![rows.len(), self.width],
            &Device::Cpu,
        )?
        .dequantize(&Device::Cpu)?
        .to_dtype(DType::F32)
    }
}

/// Fills `out` from byte `at` of `file`, wherever another thread is reading it.
#[cfg(unix)]
fn read_exact_at(file: &std::fs::File, out: &mut [u8], at: u64) -> std::io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(file, out, at)
}

/// Fills `out` from byte `at` of `file`, wherever another thread is reading it:
/// each read names its own place, so the handle's position, which they all
/// move, is never read.
#[cfg(windows)]
fn read_exact_at(file: &std::fs::File, mut out: &mut [u8], mut at: u64) -> std::io::Result<()> {
    while !out.is_empty() {
        match std::os::windows::fs::FileExt::seek_read(file, out, at) {
            Ok(0) => return Err(std::io::ErrorKind::UnexpectedEof.into()),
            Ok(read) => {
                out = &mut out[read..];
                at += read as u64;
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// The weights of the layer that reads the table, on that layer's device.
pub(crate) struct Weights {
    pub(crate) key: QMatMul,
    pub(crate) value: QMatMul,
    pub(crate) norm_key: StreamNorm,
    pub(crate) norm_query: StreamNorm,
    pub(crate) norm_conv: StreamNorm,
    /// `ple_conv1d`: a row of taps for every value of every stream.
    pub(crate) conv: Tensor,
}

/// What the layer adds to its streams before its own halves (module doc).
#[derive(Debug, Clone)]
pub(crate) struct WordGroups {
    hash: RowHash,
    table: Arc<WordTable>,
    key: QMatMul,
    value: QMatMul,
    norm_key: StreamNorm,
    norm_query: StreamNorm,
    norm_conv: StreamNorm,
    /// `[1, streams × width, 1]` a tap, oldest first.
    taps: Vec<Tensor>,
}

impl WordGroups {
    pub(crate) fn new(
        described: Described,
        info: &TensorInfo,
        on_disk: &TableOnDisk,
        weights: Weights,
    ) -> Result<Self> {
        let Weights {
            key,
            value,
            norm_key,
            norm_query,
            norm_conv,
            conv,
        } = weights;
        let (streams, width) = norm_query.dims()?;
        for norm in [&norm_key, &norm_conv] {
            if norm.dims()? != (streams, width) {
                candle_core::bail!("the table's norms are {:?}, not all alike", norm.dims()?);
            }
        }
        let conv = conv.reshape((1, streams * width, described.kernel))?;
        let taps = (0..described.kernel)
            .map(|tap| conv.narrow(2, tap, 1)?.contiguous())
            .collect::<Result<_>>()?;
        Ok(Self {
            table: Arc::new(WordTable::open(on_disk, info)?),
            hash: described.hash,
            key,
            value,
            norm_key,
            norm_query,
            norm_conv,
            taps,
        })
    }

    pub(crate) fn projections_mut(&mut self) -> [&mut QMatMul; 2] {
        [&mut self.key, &mut self.value]
    }

    /// The streams `hidden` `[1, positions, streams × width]` of the positions
    /// from `index_pos`, whose tokens are `tokens`, once the table's rows have
    /// joined them — and what the layer's state is to keep of this step,
    /// `[1, rows, channels]`: every row a later step may be taken back into, or
    /// the last ones where there are more ([`SsmState::MOST_ROWS_KEPT`]).
    /// `state` is the layer's, as the step finds it.
    ///
    /// A kept row is `x` at its position and at each earlier tap's, oldest
    /// first, then the position's token plus one: a state begins at zeros, so
    /// 0 is "the text had not begun".
    pub(crate) fn join(
        &self,
        hidden: &Tensor,
        tokens: &[u32],
        state: Option<&SsmState>,
        index_pos: usize,
    ) -> Result<(Tensor, Tensor)> {
        let (batch, positions, all) = hidden.dims3()?;
        let (streams, width) = self.norm_query.dims()?;
        if batch != 1 || tokens.len() != positions || all != streams * width {
            candle_core::bail!(
                "a table of word groups: {} tokens for streams of {:?}",
                tokens.len(),
                hidden.dims()
            );
        }
        // f32 holds every whole number to 2^24, and a kept token is one more.
        if let Some(token) = tokens.iter().find(|&&t| t >= (1 << 24) - 1) {
            candle_core::bail!("token {token} is past what a kept row can hold");
        }
        let device = hidden.device();
        let step = self.hash.longest();
        let earlier = self.taps.len() - 1;
        let kept = match index_pos {
            0 => None,
            _ => Some(self.kept_before(state, index_pos, earlier * all + 1)?),
        };

        // `words` starts `step` positions before this step does.
        let mut words: Vec<Option<u32>> = match &kept {
            None => vec![None; step],
            Some(kept) => kept
                .narrow(1, earlier * all, 1)?
                .flatten_all()?
                .to_vec1::<f32>()?
                .into_iter()
                .map(|kept| (kept as u32).checked_sub(1))
                .collect(),
        };
        words.extend(tokens.iter().copied().map(Some));
        let mut rows = Vec::with_capacity(positions * self.hash.heads.len());
        for last in step..words.len() {
            self.hash
                .push_rows(&words[last + 1 - step..=last], &mut rows);
        }
        let rows = self
            .table
            .read(&rows)?
            .reshape((1, positions, self.hash.heads.len() * self.table.width))?
            .to_device(device)?;

        let key = self.norm_key.forward(&self.key.forward(&rows)?)?;
        let query = self.norm_query.forward(hidden)?;
        let score = (key * query)?
            .sum_keepdim(D::Minus1)?
            .affine(1.0 / (width as f64).sqrt(), 0.0)?;
        let size = score.abs()?.maximum(1e-6f64)?.sqrt()?;
        let gate = candle_nn::ops::sigmoid(&(score.sign()? * size)?)?;
        let gated = self
            .value
            .forward(&rows)?
            .unsqueeze(2)?
            .broadcast_mul(&gate)?
            .reshape((1, positions, all))?;
        let x = self
            .norm_conv
            .forward(&gated)?
            .reshape((1, positions, all))?
            .transpose(1, 2)?;

        // `x` from `earlier × step` positions before this step to its end.
        let history = match &kept {
            None => vec![Tensor::zeros((1, all, earlier * step), x.dtype(), device)?],
            Some(kept) => (0..earlier)
                .map(|tap| kept.narrow(1, tap * all, all))
                .collect::<Result<_>>()?,
        };
        let line = Tensor::cat(&[history, vec![x]].concat(), 2)?;
        let mut summed: Option<Tensor> = None;
        for (tap, weights) in self.taps.iter().enumerate() {
            let read = line
                .narrow(2, tap * step, positions)?
                .broadcast_mul(weights)?;
            summed = Some(match summed {
                None => read,
                Some(sum) => (sum + read)?,
            });
        }
        let Some(convolved) = summed else {
            candle_core::bail!("a convolution with no taps");
        };
        let joined = ((hidden + gated)? + candle_nn::ops::silu(&convolved.transpose(1, 2)?)?)?;

        let keep = positions.min(SsmState::MOST_ROWS_KEPT.max(step));
        let from = positions - keep;
        let mut channels = (1..=earlier)
            .map(|tap| line.narrow(2, tap * step + from, keep))
            .collect::<Result<Vec<_>>>()?;
        let tokens: Vec<f32> = tokens[from..].iter().map(|&t| (t + 1) as f32).collect();
        channels.push(Tensor::from_vec(tokens, (1, 1, keep), device)?);
        let keeps = Tensor::cat(&channels, 1)?.transpose(1, 2)?.contiguous()?;
        Ok((joined, keeps))
    }

    /// The channels this layer's state keeps for the table, `[1, channels,
    /// step]`, as they stand before position `index_pos`.
    fn kept_before(
        &self,
        state: Option<&SsmState>,
        index_pos: usize,
        channels: usize,
    ) -> Result<Tensor> {
        let Some(state) = state.filter(|s| s.positions() == index_pos && !s.is_branched()) else {
            candle_core::bail!(
                "a table of word groups reads the positions before {index_pos}, and its layer's \
                 state is not there"
            );
        };
        let window = &state.current().conv_state;
        let (_, all, step) = window.dims3()?;
        if all <= channels || step != self.hash.longest() {
            candle_core::bail!(
                "a state of {:?} keeps no {channels} channels for a table of word groups",
                window.dims()
            );
        }
        window
            .narrow(1, all - channels, channels)?
            .contiguous()?
            .to_device(self.taps[0].device())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const END: u32 = 2;

    fn hash() -> RowHash {
        RowHash {
            multipliers: vec![23703573157769, 20109073645365, 8052911324071],
            heads: vec![(0, 97), (97, 101), (198, 103), (301, 107)],
            per_group: 2,
            end_of_text: END,
        }
    }

    /// llama.cpp's loops (`llm_graph_input_qwen4exp_ple::set_input`), its
    /// words newest first and an end of text standing for one never there.
    fn by_hand(own: u64, one: u64, two: u64) -> Vec<u64> {
        let m = hash().multipliers;
        let pair = own.wrapping_mul(m[0]) ^ one.wrapping_mul(m[1]);
        let triple = pair ^ two.wrapping_mul(m[2]);
        vec![
            pair % 97,
            97 + pair % 101,
            198 + triple % 103,
            301 + triple % 107,
        ]
    }

    #[test]
    fn a_word_reads_its_own_pair_and_triple_and_nothing_before_an_end_of_text() {
        let rows = |words: [Option<u32>; 3]| {
            let mut rows = Vec::new();
            hash().push_rows(&words, &mut rows);
            rows
        };
        let end = u64::from(END);
        assert_eq!(rows([Some(7), Some(8), Some(9)]), by_hand(9, 8, 7));
        // The text began here, or one word ago.
        assert_eq!(rows([None, None, Some(9)]), by_hand(9, end, end));
        assert_eq!(rows([None, Some(8), Some(9)]), by_hand(9, 8, end));
        // An end of text hides what came before it, never what comes after.
        assert_eq!(rows([Some(7), Some(END), Some(9)]), by_hand(9, end, end));
        assert_eq!(rows([Some(END), Some(8), Some(9)]), by_hand(9, 8, end));
        // Its own row still sees the words it ended.
        assert_eq!(rows([Some(7), Some(8), Some(END)]), by_hand(end, 8, 7));
    }

    /// Rows come back in the order asked for, from the byte the table starts
    /// at; a table the file cannot hold is refused before a row is read.
    #[test]
    fn rows_are_read_from_where_the_table_lies() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("part.bin");
        let (rows, width, before) = (300usize, 4usize, 13usize);
        let value = |row: u64, column: usize| row as f32 + column as f32 / 8.0;
        let mut bytes = vec![0xABu8; before];
        for row in 0..rows as u64 {
            bytes.extend((0..width).flat_map(|column| value(row, column).to_le_bytes()));
        }
        std::fs::write(&path, &bytes).unwrap();
        let info = |rows: usize| TensorInfo {
            ggml_dtype: GgmlDType::F32,
            shape: (rows, width).into(),
            offset: 0,
            stored: Default::default(),
        };
        let on_disk = TableOnDisk {
            path,
            at: before as u64,
        };
        let table = WordTable::open(&on_disk, &info(rows)).unwrap();
        let asked: Vec<u64> = (0..200).map(|i| (i * 7919) % rows as u64).collect();
        let got = table.read(&asked).unwrap().to_vec2::<f32>().unwrap();
        for (row, got) in asked.iter().zip(got) {
            let want: Vec<f32> = (0..width).map(|column| value(*row, column)).collect();
            assert_eq!(got, want, "row {row}");
        }
        assert!(table.read(&[rows as u64]).is_err(), "a row past the end");
        assert!(WordTable::open(&on_disk, &info(rows + 1)).is_err());
    }
}
