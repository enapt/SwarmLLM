//! A model's block drafter beside the LAST segment of a split (FUTURE_WORK #772).
//!
//! Beside the first segment ([`super::block_drafter`], #428) a drafter needs room on the card of whoever asks, which a model cut over two cards
//! does not leave there, and the rows of the layers it reads cross the link every round. Where the split ENDS there is room, the output head it
//! reads its guesses with, and the answer it guesses after, before that answer has crossed anything: its guesses travel with it
//! (`inference::far_guesses`), so a round costs one trip whatever it guesses.
//!
//! What the end lacks is the near layers' rows and the model's token table.
//!
//! - **The near layers** are left out. The drafter's first weight has no bias, so what it makes of its layers is a sum of a share a layer
//!   ([`BlockDrafter::fused`]); a layer another computer runs adds nothing. Measured on gpt-oss-20b cut at layer 14 of 24, two of the drafter's
//!   five layers here: 3.11 words a check of code and 2.27 of chat, against 3.33 and 2.46 with every row (2026-12-26).
//! - **The token table** is a file beside the parts ([`TOKEN_TABLE_FILE`]), of which a draft reads two rows: the reply's newest word and the
//!   mask. Never held in memory.
//!
//! Prior art: vLLM drafts on the last pipeline stage too and relays every target layer's raw rows to it (#50514 for EAGLE-3, #66177 for DFlash);
//! SGLang's is open (#59043). No figure was found for a pretrained drafter short of its early layers, so ours is the probe's
//! (`model_worker::tests::a_far_drafters_guesses_by_what_reaches_it_of_the_near_layers`).

use super::block_drafter::BlockDrafter;
use super::SplitModel;
use crate::error::SwarmError;
use candle_core::quantized::{gguf_file, turn::Turn, GgmlDType, QStorage, QTensor};
use candle_core::{Device, Tensor};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

/// The block drafter for a model's END. A file of its own: under [`super::BLOCK_DRAFTER_FILE`] every whole load and every first segment here
/// would take it too, where a model may have a better guesser or none measured.
pub(crate) const END_DRAFTER_FILE: &str = "end_drafter.gguf";

/// The model's token table beside its last parts, where part 0 is not here: the bytes of `token_embd.weight` as the model's file has them. A
/// weight-tied model's is its output head's side file already ([`super::TIED_OUTPUT_FILENAME`]).
pub(crate) const TOKEN_TABLE_FILE: &str = "token_table.bin";

/// The table's tensor in every model file.
pub(crate) const TOKEN_TABLE_TENSOR: &str = "token_embd.weight";

/// Of the layers a drafter reads, how many a split's last segment must run for it to guess there.
const LEAST_LAYERS_READ: usize = 1;

/// `SWARMLLM_END_DRAFTER=0`: no block drafter beside a split's last segment, as before v0.3.363 (A/B in one binary; the ending computer's
/// switch).
pub(crate) fn end_drafter_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        super::block_drafter_on() && std::env::var("SWARMLLM_END_DRAFTER").as_deref() != Ok("0")
    })
}

/// Where the split ends on a processor too (`SWARMLLM_END_DRAFTER=card`: on a card only, for A/B in one binary). A draft takes 110 ms there
/// instead of 7, and still more than halves a reply between computers far apart: Qwen 3.5 4B in two, both halves on one processor, 80 words in
/// 8.1 / 7.1 s against 15.6 / 15.1 with 140 ms between them, 16.5 / 14.7 against 44.0 / 43.7 with 600 (2026-12-27). Where it does not pay the
/// asking computer asks for one guess, which the reply's own table of words answers (`pipeline::far_source::AskedFor`).
pub(crate) fn end_drafter_on_processors() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_END_DRAFTER").as_deref() != Ok("card"))
}

/// A model's token table on disk, read a row at a time.
pub(crate) struct TokenTable {
    file: parking_lot::Mutex<std::fs::File>,
    /// Where in the file the table begins: 0 in a file of its own, further on in a part of the model.
    begins: u64,
    dtype: GgmlDType,
    rows: usize,
    width: usize,
    row_bytes: usize,
    /// How its rows are stored turned, where the model's header says so.
    turn: Option<std::sync::Arc<Turn>>,
}

impl TokenTable {
    /// The table at `path`, as the model's header `ct` describes it: the whole of that file, or `inside` a part from the byte given. Refused
    /// where the file is not that tensor's size, or ends before it does, and where a row is not whole blocks of its type.
    fn open(path: &Path, inside: Option<u64>, ct: &gguf_file::Content) -> Result<Self, String> {
        let info = ct
            .tensor_infos
            .get(TOKEN_TABLE_TENSOR)
            .ok_or_else(|| format!("the model's header names no {TOKEN_TABLE_TENSOR}"))?;
        let (rows, width) = info.shape.dims2().map_err(|e| e.to_string())?;
        let dtype = info.ggml_dtype;
        let turn = info.turn().map_err(|e| e.to_string())?.cloned();
        let block = dtype.block_size();
        if rows == 0 || width == 0 || block == 0 || !width.is_multiple_of(block) {
            return Err(format!("{rows} rows of {width} {dtype:?} values"));
        }
        let row_bytes = width / block * dtype.type_size();
        let size = super::tensor_byte_size(info);
        let file = std::fs::File::open(path).map_err(|e| e.to_string())?;
        let held = file.metadata().map_err(|e| e.to_string())?.len();
        let whole = match inside {
            None => held == size,
            Some(at) => at.checked_add(size).is_some_and(|end| end <= held),
        };
        if !whole || (rows as u64).checked_mul(row_bytes as u64) != Some(size) {
            return Err(format!("{held} bytes, the table is {size}"));
        }
        Ok(Self {
            file: parking_lot::Mutex::new(file),
            begins: inside.unwrap_or(0),
            dtype,
            rows,
            width,
            row_bytes,
            turn,
        })
    }

    pub(super) fn rows(&self) -> usize {
        self.rows
    }

    /// The rows of `ids`, `[1, n, width]` in f32 on the processor.
    fn of(&self, ids: &[i64]) -> Result<Tensor, SwarmError> {
        let fail = |what: String| {
            SwarmError::Internal(format!("the token table beside a drafter: {what}"))
        };
        let mut bytes = Vec::with_capacity(ids.len().saturating_mul(self.row_bytes));
        let mut row = vec![0u8; self.row_bytes];
        let mut read: Option<i64> = None;
        {
            let mut file = self.file.lock();
            for &id in ids {
                // A block is one word and then the mask over and over.
                if read != Some(id) {
                    let at = usize::try_from(id)
                        .ok()
                        .filter(|&at| at < self.rows)
                        .ok_or_else(|| fail(format!("word {id} of {}", self.rows)))?;
                    file.seek(SeekFrom::Start(
                        self.begins + at as u64 * self.row_bytes as u64,
                    ))
                    .and_then(|_| file.read_exact(&mut row))
                    .map_err(|e| fail(e.to_string()))?;
                    read = Some(id);
                }
                bytes.extend_from_slice(&row);
            }
        }
        QStorage::from_data(std::borrow::Cow::Owned(bytes), &Device::Cpu, self.dtype)
            .and_then(|data| QTensor::new(data, (ids.len(), self.width)))
            .and_then(|rows| rows.turned_by(self.turn.as_ref()))
            .and_then(|rows| rows.dequantize(&Device::Cpu))
            .and_then(|rows| rows.unsqueeze(0))
            .map_err(|e| fail(e.to_string()))
    }
}

/// How many of the layers a drafter reads (`target_layers`) a run `start..end` holds.
fn layers_read_in(target_layers: &[usize], (start, end): (usize, usize)) -> usize {
    target_layers
        .iter()
        .filter(|l| (start..end).contains(l))
        .count()
}

impl SplitModel {
    /// Does this range end a split: the model's last layers and its output head, and not its first layer?
    pub(crate) fn ends_a_split(&self) -> bool {
        self.layer_start != 0 && self.output.is_some() && self.layer_end == self.total_layers
    }

    /// Is a block drafter guessing where this split ends?
    pub(crate) fn drafts_at_the_end(&self) -> bool {
        self.ends_a_split() && self.block_drafter.is_some()
    }

    /// Where a split ends at this range: whether something guesses there for whoever leads it, this drafter or Gemma 4's own helper, and
    /// if not why. `None` for any other range.
    pub(crate) fn guesser_at_the_end(&self) -> Option<swarmllm_types::BlockDrafterState> {
        use swarmllm_types::BlockDrafterState;
        // A view's guesser is the loaded copy's, which speaks for itself.
        if !self.ends_a_split() || self.viewed_from().is_some() {
            return None;
        }
        Some(match self.block_drafter_state {
            _ if self.has_shared_kv_head() => BlockDrafterState::Attached,
            // Nothing tried to read one.
            BlockDrafterState::Unknown => BlockDrafterState::NotHeld,
            said => said,
        })
    }

    /// What the drafter at a split's end takes of the machine's memory, weights and cache, where that end runs on the processor. 0 for a
    /// view, whose drafter is the loaded copy's, as [`SplitModel::guessers_card_bytes`] counts one.
    pub(crate) fn end_drafter_machine_bytes(&self) -> u64 {
        self.block_drafter
            .as_ref()
            .filter(|d| self.viewed_from().is_none() && self.ends_a_split() && d.device().is_cpu())
            .map_or(0, |d| d.bytes)
    }

    /// Of the layers the drafter at this split's end reads, those that run here, in order. None for any other range.
    pub(crate) fn end_drafter_layers(&self) -> Vec<usize> {
        self.block_drafter
            .as_ref()
            .filter(|_| self.ends_a_split())
            .map(|d| {
                d.target_layers()
                    .iter()
                    .copied()
                    .filter(|&l| self.keeps_the_rows_of(l))
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Would a view of this range from layer `start` to the model's end keep the drafter that guesses at that end?
    pub(super) fn an_end_the_drafter_reads(&self, start: usize) -> bool {
        start != 0
            && self.drafts_at_the_end()
            && self.block_drafter.as_ref().is_some_and(|d| {
                layers_read_in(d.target_layers(), (start, self.layer_end)) >= LEAST_LAYERS_READ
            })
    }

    /// The words a drafter beside this range can look up: the model's own table, or the one on disk beside its end.
    pub(super) fn words_a_drafter_looks_up(&self) -> Option<usize> {
        self.embedding_rows()
            .or_else(|| self.end_words.as_ref().map(|t| t.rows()))
    }

    /// The words this model can write, where a drafter can look them up: the table's rows short
    /// of those past the vocabulary, which are never a choice (Inkling 2's table holds 966).
    pub(super) fn words_a_drafter_may_guess(&self) -> Result<usize, SwarmError> {
        let rows = self.words_a_drafter_looks_up().unwrap_or(0);
        let Some(never) = &self.suppressed_logits else {
            return Ok(rows);
        };
        let never: Vec<f32> = never.to_vec1().map_err(SwarmError::internal)?;
        let written = never.iter().rposition(|&v| v == 0.0).map_or(0, |at| at + 1);
        Ok(rows.min(written))
    }

    /// `ids` as the family embeds a word ([`Self::one_row_a_word`]), or the table's `bare` rows, wherever the table is.
    pub(super) fn embedded_for_a_drafter(
        &self,
        ids: &[i64],
        bare: bool,
    ) -> Result<Tensor, SwarmError> {
        match self
            .end_words
            .as_ref()
            .filter(|_| self.tok_embeddings.is_none())
        {
            Some(table) if bare => table.of(ids),
            Some(table) => self.one_row_a_word(table.of(ids)?),
            None => self.rows_for_a_drafter(ids, bare),
        }
    }

    /// Attach the block drafter in `dir` beside a split's last segment, where its file and the model's token table are there, the segment runs
    /// layers it reads, and one conversation of the whole context still fits beside it (the rule of [`Self::attach_block_drafter`]). On a
    /// processor too ([`end_drafter_on_processors`]), beside the reply's own table of words (#763), which answers the rounds this one is not
    /// worth its time in. Gemma 4's own helper comes first.
    pub(crate) fn attach_end_drafter(&mut self, dir: &Path) {
        use swarmllm_types::BlockDrafterState;
        self.block_drafter = None;
        self.end_words = None;
        let path = dir.join(END_DRAFTER_FILE);
        let on_the_processor = self.device.is_cpu() && !end_drafter_on_processors();
        if !end_drafter_on()
            || !self.ends_a_split()
            || self.has_shared_kv_head()
            || on_the_processor
            || !path.is_file()
        {
            return;
        }
        self.block_drafter_state = match self.load_the_end_drafter(dir, &path) {
            Ok(state) => state,
            Err(e) => {
                tracing::warn!(error = %e, "no block drafter where this split ends");
                BlockDrafterState::FailedToLoad
            }
        };
        if self.block_drafter.is_none() {
            self.end_words = None;
        }
    }

    fn load_the_end_drafter(
        &mut self,
        dir: &Path,
        path: &Path,
    ) -> Result<swarmllm_types::BlockDrafterState, String> {
        use swarmllm_types::BlockDrafterState;
        let layers = super::block_drafter::plan_of(path)
            .ok_or("its header names no layers")?
            .target_layers;
        let here = layers_read_in(&layers, (self.layer_start, self.layer_end));
        if here < LEAST_LAYERS_READ {
            tracing::info!(
                ?layers,
                run = ?(self.layer_start, self.layer_end),
                "no block drafter where this split ends: too few of the layers it reads run here"
            );
            return Ok(BlockDrafterState::NotThisSegment);
        }
        let header = {
            let file = std::fs::File::open(dir.join(crate::model::shard::HEADER_FILENAME))
                .map_err(|e| format!("the model's header: {e}"))?;
            gguf_file::Content::read(&mut std::io::BufReader::new(file))
                .map_err(|e| format!("the model's header: {e}"))?
        };
        // In a part of the model held here, a tied model's head file among them, else in a file of its own.
        let table = self.table_on_disk.clone().or_else(|| {
            let own = dir.join(TOKEN_TABLE_FILE);
            own.is_file().then_some((own, None))
        });
        let Some((table, inside)) = table else {
            tracing::info!(
                "no block drafter where this split ends: the model's token table is not here yet"
            );
            return Ok(BlockDrafterState::NotHeld);
        };
        let takes = super::block_drafter::charged_in(path, self.device.is_cuda())
            .ok_or("its header does not read")?;
        let one_conversation = self.one_conversation_in(self.kv_home());
        if !super::block_drafter::fits_beside_one_conversation(
            self.kv_budget_bytes,
            takes,
            one_conversation,
        ) {
            tracing::info!(
                mb = takes >> 20,
                budget_mb = ?self.kv_budget_bytes.map(|b| b >> 20),
                one_conversation_mb = one_conversation >> 20,
                "no block drafter where this split ends: it does not fit beside one conversation"
            );
            return Ok(BlockDrafterState::NoRoom);
        }
        self.end_words = Some(std::sync::Arc::new(
            TokenTable::open(&table, inside, &header)
                .map_err(|e| format!("{}: {e}", table.display()))?,
        ));
        let device = self.device.clone();
        let drafter = BlockDrafter::load(path, self, &device).map_err(|e| e.to_string())?;
        if let Some(b) = self.kv_budget_bytes.as_mut() {
            *b = b.saturating_sub(drafter.bytes);
        }
        tracing::info!(
            mb = drafter.bytes >> 20,
            budget_left_mb = ?self.kv_budget_bytes.map(|b| b >> 20),
            one_conversation_mb = one_conversation >> 20,
            run = ?(self.layer_start, self.layer_end),
            ?layers,
            read_here = here,
            "a block drafter where this split ends (#772)"
        );
        self.block_drafter = Some(std::sync::Arc::new(drafter));
        Ok(BlockDrafterState::Attached)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table_file(
        dir: &Path,
        rows: usize,
        width: usize,
    ) -> (std::path::PathBuf, gguf_file::Content, Tensor) {
        let values: Vec<f32> = (0..rows * width)
            .map(|i| ((i * 37) % 101) as f32 / 50.0 - 1.0)
            .collect();
        let whole = Tensor::from_vec(values, (rows, width), &Device::Cpu).unwrap();
        let q = QTensor::quantize(&whole, GgmlDType::Q8_0).unwrap();
        let model = dir.join("model.gguf");
        let mut out = std::fs::File::create(&model).unwrap();
        gguf_file::write(&mut out, &[], &[(TOKEN_TABLE_TENSOR, &q)]).unwrap();
        let ct = crate::inference::split::read_gguf_header(&model).unwrap();
        let path = dir.join(TOKEN_TABLE_FILE);
        std::fs::write(&path, q.data().unwrap()).unwrap();
        (path, ct, q.dequantize(&Device::Cpu).unwrap())
    }

    /// A row read off the file is the table's own, whichever word and however often it is asked, and nothing past the table is read.
    #[test]
    fn a_word_is_read_off_the_table_as_the_model_would_look_it_up() {
        let dir = tempfile::tempdir().unwrap();
        let (path, ct, whole) = table_file(dir.path(), 10, 64);
        let table = TokenTable::open(&path, None, &ct).unwrap();
        assert_eq!(table.rows(), 10);
        let got = table.of(&[7, 3, 3, 9]).unwrap();
        assert_eq!(got.dims(), [1, 4, 64]);
        for (i, word) in [7usize, 3, 3, 9].into_iter().enumerate() {
            assert_eq!(
                got.get(0)
                    .unwrap()
                    .get(i)
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap(),
                whole.get(word).unwrap().to_vec1::<f32>().unwrap(),
                "word {word}"
            );
        }
        assert!(table.of(&[10]).is_err());
        assert!(table.of(&[-1]).is_err());
        // The same rows where the table lies inside a part of the model.
        let part = dir.path().join("shard_000.bin");
        let mut bytes = vec![9u8; 77];
        bytes.extend(std::fs::read(&path).unwrap());
        bytes.extend([5u8; 33]);
        std::fs::write(&part, bytes).unwrap();
        let inside = TokenTable::open(&part, Some(77), &ct).unwrap();
        assert_eq!(
            inside.of(&[7, 9]).unwrap().to_vec3::<f32>().unwrap(),
            table.of(&[7, 9]).unwrap().to_vec3::<f32>().unwrap()
        );
        assert!(
            TokenTable::open(&part, Some(111), &ct).is_err(),
            "it ends before the table does"
        );
    }

    /// A file of another size is another upload's table, or half a download.
    #[test]
    fn a_table_of_another_size_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let (path, ct, _) = table_file(dir.path(), 10, 64);
        let short = std::fs::read(&path).unwrap();
        std::fs::write(&path, &short[..short.len() - 1]).unwrap();
        assert!(TokenTable::open(&path, None, &ct).is_err());
    }

    #[test]
    fn the_layers_a_drafter_reads_are_counted_in_the_run_that_ends_the_split() {
        let gpt_oss = [1, 6, 11, 16, 21];
        assert_eq!(layers_read_in(&gpt_oss, (14, 24)), 2);
        assert_eq!(layers_read_in(&gpt_oss, (18, 24)), 1);
        assert_eq!(layers_read_in(&gpt_oss, (22, 24)), 0);
        assert_eq!(layers_read_in(&gpt_oss, (0, 24)), 5);
    }
}
