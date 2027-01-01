//! Shard-based loading paths for `SplitModel`.
//!
//! These three functions cover the case where a node loads weights from
//! shard files + a separate GGUF header (no full GGUF on disk), which is
//! the standard SwarmLLM deployment mode. They dispatch into the shared
//! [`super::SplitModel::load_model_from_content`] body once a `ShardReader`
//! (or mmap fallback for the single-shard, no-tensor-entries case) is
//! constructed.

use std::io::SeekFrom;
use std::path::{Path, PathBuf};

use candle_core::quantized::gguf_file;

use crate::error::SwarmError;

use super::super::model::SplitModel;
use super::super::shard_reader::ShardReader;

/// The last load from parts this model process finished: the bytes its reader
/// READ (`ShardReader::read_so_far`) and the time to read and place them —
/// the sample this node's load rate is kept from (`model_worker`'s
/// `ModelLoadTimed`, `process_pool::LoadRate`). Taken, and so cleared, by
/// [`take_last_shard_load`]; a model process loads one model at a time.
///
/// Why the loader's own measure (gotcha #1322, 2026-12-17): the worker timed
/// its whole load step against a basis of the model's size × the share of its
/// layers. A 27B's first layer read 1,216 MB in 997 ms here — the token table
/// with it — then a 2,270 MB block drafter attached inside the same span, and
/// the sample read 2,907 ms for 272 MB: 11 s a GiB for a load at 0.84. Three
/// restarts took the kept rate from 829 to 4,718 ms a GiB, priced this node's
/// cold loads 5.7× their cost (13 s → 67 s for the same plan), and advertised
/// the figure to every peer.
static LAST_SHARD_LOAD: std::sync::Mutex<Option<ShardLoad>> = std::sync::Mutex::new(None);

/// One load as its reader timed it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ShardLoad {
    pub(crate) bytes: u64,
    /// To read and place them.
    pub(crate) took: std::time::Duration,
    /// Of it, waiting for the files.
    pub(crate) reading: std::time::Duration,
}

fn note_shard_load(load: ShardLoad) {
    if let Ok(mut last) = LAST_SHARD_LOAD.lock() {
        *last = Some(load);
    }
}

/// [`LAST_SHARD_LOAD`], taken.
pub(crate) fn take_last_shard_load() -> Option<ShardLoad> {
    LAST_SHARD_LOAD.lock().ok().and_then(|mut last| last.take())
}

impl SplitModel {
    /// Load from shards, forcing CPU device (used as GPU OOM fallback).
    #[allow(clippy::too_many_arguments)]
    pub fn load_from_shards_cpu(
        model_dir: &Path,
        shard_files: Vec<(u32, PathBuf)>,
        tensor_entries: &[Vec<crate::types::ShardTensorEntry>],
        total_gguf_size: u64,
        layer_start: usize,
        layer_end: usize,
        is_first: bool,
        is_last: bool,
    ) -> Result<Self, SwarmError> {
        Self::load_from_shards_inner(
            model_dir,
            shard_files,
            tensor_entries,
            total_gguf_size,
            layer_start,
            layer_end,
            is_first,
            is_last,
            true,
            true,
        )
    }

    /// Load a partial model from local shard files + GGUF header.
    ///
    /// This is the shard-only alternative to `load_from_gguf`. Instead of needing
    /// the full GGUF file, it reads from:
    /// - `gguf_header.bin`: the raw GGUF header (metadata + tensor info table)
    /// - `shard_NNN.bin` files: layer-aligned shard files with packed tensor data
    ///
    /// The `ShardReader` uses the tensor entries to map virtual GGUF positions
    /// to shard-local offsets, so candle's GGUF parser works unchanged.
    #[allow(clippy::too_many_arguments)]
    pub fn load_from_shards(
        model_dir: &Path,
        shard_files: Vec<(u32, PathBuf)>,
        tensor_entries: &[Vec<crate::types::ShardTensorEntry>],
        total_gguf_size: u64,
        layer_start: usize,
        layer_end: usize,
        is_first: bool,
        is_last: bool,
    ) -> Result<Self, SwarmError> {
        Self::load_from_shards_inner(
            model_dir,
            shard_files,
            tensor_entries,
            total_gguf_size,
            layer_start,
            layer_end,
            is_first,
            is_last,
            false,
            true,
        )
    }

    /// `with_guessers`: `ShardLoadParams::with_guessers`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn load_from_shards_inner(
        model_dir: &Path,
        shard_files: Vec<(u32, PathBuf)>,
        tensor_entries: &[Vec<crate::types::ShardTensorEntry>],
        total_gguf_size: u64,
        layer_start: usize,
        layer_end: usize,
        is_first: bool,
        is_last: bool,
        force_cpu: bool,
        with_guessers: bool,
    ) -> Result<Self, SwarmError> {
        let header_path = model_dir.join(crate::model::shard::HEADER_FILENAME);
        if !header_path.exists() {
            return Err(SwarmError::Internal(format!(
                "GGUF header not found at {}. The originating node must generate this file.",
                header_path.display()
            )));
        }

        // Single shard with no tensor entries = full GGUF file as shard.
        // Load directly via mmap instead of ShardReader.
        let has_tensor_entries = tensor_entries.iter().any(|v| !v.is_empty());
        if shard_files.len() == 1 && !has_tensor_entries {
            let shard_path = &shard_files[0].1;
            tracing::info!(
                model_dir = %model_dir.display(),
                shard_path = %shard_path.display(),
                "Single-shard model with no tensor entries — loading as full GGUF via mmap"
            );
            // Respect force_cpu — don't delegate to load_from_gguf which always picks CUDA
            let file = std::fs::File::open(shard_path).map_err(SwarmError::Io)?;
            let mmap = unsafe { memmap2::Mmap::map(&file) }
                .map_err(|e| SwarmError::Internal(format!("Failed to mmap GGUF: {e}")))?;
            let mut cursor = std::io::Cursor::new(mmap.as_ref());
            let ct = gguf_file::Content::read(&mut cursor).map_err(|e| {
                SwarmError::Internal(format!(
                    "Failed to read GGUF: {}",
                    crate::inference::split::explain_gguf_parse_error(&e)
                ))
            })?;
            let device = super::load_device(force_cpu);
            // This range's own placement where the daemon sent one
            // (`split::placement_of`, #265), else the spawn's.
            let placement = crate::inference::split::placement_of(layer_start, layer_end);
            let word_table = crate::inference::split::TableOnDisk::in_a_whole_file(&ct, shard_path);
            return Self::load_model_from_content(
                ct,
                &mut cursor,
                device,
                super::SplitLoadOptions {
                    layer_start,
                    layer_end,
                    is_first,
                    is_last,
                    parallel_data: Some(mmap.as_ref()),
                    gpu_layers: placement.gpu_layers,
                    cpu_expert_layers: placement.cpu_expert_layers,
                    expert_slots: placement.expert_slots,
                    guess_head_beside_first: false,
                    block_drafter_charged: None,
                    word_table: word_table.as_ref(),
                },
            );
        }

        // Read header to get tensor_data_offset, and — for a weight-tied model —
        // where its output head lives, so the sidecar can stand in for shard 0.
        let header_bytes = std::fs::read(&header_path).map_err(SwarmError::Io)?;
        // Parsed once (#424): the reader below is handed these bytes, and the
        // load this content.
        let (ct, sidecars) = {
            let mut cursor = std::io::Cursor::new(&header_bytes);
            let ct = gguf_file::Content::read(&mut cursor).map_err(|e| {
                SwarmError::Internal(format!(
                    "Failed to parse GGUF header: {}",
                    crate::inference::split::explain_gguf_parse_error(&e)
                ))
            })?;
            // The header and the tensor table must describe ONE upload before
            // a single tensor is read (FUTURE_WORK #156). Every load from parts
            // passes through here — this node's own requests and every peer's
            // forward — so this is the one place to ask.
            if let Some(disagreement) = first_header_disagreement(
                |name| {
                    ct.tensor_infos.get(name).map(|info| {
                        (
                            ct.tensor_data_offset + info.offset,
                            crate::inference::split::tensor_byte_size(info),
                        )
                    })
                },
                tensor_entries,
            ) {
                tracing::warn!(
                    model_dir = %model_dir.display(),
                    %disagreement,
                    "Refusing to load: this model's header and its tensor table describe \
                     different uploads — every tensor would be read from the wrong place"
                );
                return Err(SwarmError::MixedModelCopy(disagreement));
            }
            // Resolution needs the arch metadata block. If that can't be parsed
            // the model won't load anyway, so don't fail *here* — a non-tied
            // model on a node holding shard 0 loads fine without any of this.
            let sidecars = match crate::inference::split::GgufTensorMeta::from_content(&ct) {
                Ok(meta) => crate::inference::split::resolve_sidecars(model_dir, &meta),
                Err(e) => {
                    tracing::debug!(error = %e, "Could not resolve sidecar tensors from header");
                    Vec::new()
                }
            };
            (ct, sidecars)
        };
        let tensor_data_offset = ct.tensor_data_offset;

        tracing::info!(
            model_dir = %model_dir.display(),
            header_bytes = header_bytes.len(),
            tensor_data_offset,
            shards = shard_files.len(),
            layers = format!("[{layer_start}..{layer_end})"),
            "Loading split model from shard files"
        );

        let mut reader = ShardReader::new(
            header_bytes,
            shard_files,
            tensor_entries,
            total_gguf_size,
            tensor_data_offset,
            sidecars,
        )?;

        // Diagnostic: log first few tensor offsets from Content vs tensor_map
        for (name, info) in ct.tensor_infos.iter().take(5) {
            let seek_pos = ct.tensor_data_offset + info.offset;
            let size_in_bytes = crate::inference::split::tensor_byte_size(info);
            let found = reader.find_shard(seek_pos);
            tracing::info!(
                tensor = %name,
                gguf_seek = seek_pos,
                size = size_in_bytes,
                shard_mapping = ?found,
                "DIAG: tensor mapping check"
            );
        }

        // DIAG: read the first 16 bytes of a tensor THIS SEGMENT holds, to
        // check the shard mapping resolves to real bytes.
        //
        // It used to probe `blk.0.attn_norm.weight` unconditionally. Layer 0
        // lives in the model's first shard, which a node serving a middle
        // segment has no reason to hold — so on every such node the probe
        // read into a gap, and although its failure is ignored here (the
        // `is_ok()`), `ShardReader` reported it at ERROR. A node that went on
        // to load and serve the segment perfectly well was announcing a fault
        // it did not have. Probing layer 0 also verified nothing about the
        // data this worker is about to use.
        let probe_tensor = probe_tensor_name(layer_start, |n| ct.tensor_infos.contains_key(n))
            .and_then(|n| ct.tensor_infos.get(&n).map(|i| (n, i)));
        if let Some((name, norm_info)) = probe_tensor {
            use std::io::{Read as IoReadTrait, Seek as SeekTrait};
            let seek_pos = ct.tensor_data_offset + norm_info.offset;
            reader.seek(SeekFrom::Start(seek_pos)).ok();
            let mut probe = [0u8; 16];
            if reader.read_exact(&mut probe).is_ok() {
                tracing::info!(
                    tensor = %name,
                    seek_pos,
                    first_bytes = ?&probe,
                    "DIAG: first 16 bytes of a held tensor via ShardReader"
                );
            }
        }

        let device = super::load_device(force_cpu);
        if device.is_cuda() {
            tracing::info!(layer_start, layer_end, "Split model using CUDA GPU");
        } else if force_cpu {
            // The worker is TOLD where to run; it does not know why, and there
            // are three possible whys (see `process_pool::CpuReason`). The old
            // wording — "requested: gpu_layers = 0, or GPU OOM fallback" — tried
            // to name them and instead asserted a config value that may never
            // have been set: a tester read it as proof their `gpu_layers = -1`
            // was ignored, when the daemon had honoured it and then refused the
            // model for VRAM (reported 2026-08-10).
            //
            // So state only what this process actually knows, and point at the
            // side that does know. The daemon logs the reason on every spawn.
            tracing::info!(
                layer_start,
                layer_end,
                "Split model using CPU (placement chosen by the daemon — see its \
                 'Model will run on the CPU' line for the reason)"
            );
        } else {
            tracing::info!(
                layer_start,
                layer_end,
                "Split model using CPU (no CUDA available)"
            );
        }

        // A block drafter beside a first segment reads its block through the
        // model's output head (#428), which only the model's end loads: read
        // here where the part holding it is too, whole, before the content
        // is handed to the load.
        // A guess head beside a first segment reads the trunk through the same
        // head (#425 (a)): where its parts are here too, the head is loaded
        // beside the segment and the output head read for it.
        // Neither where another computer leads the reply: only the one that
        // leads it asks a guesser beside its first segment (#782). Said on the
        // model, so a reply led from here later reads them.
        let first_that_guesses = is_first && !is_last && with_guessers;
        let guessers_left_out = is_first
            && !is_last
            && !with_guessers
            && (drafter_beside(model_dir)
                || (layer_start == 0 && guess_head_parts_held(&ct, &reader)));
        let guess_head_beside_first =
            first_that_guesses && layer_start == 0 && guess_head_parts_held(&ct, &reader);
        let drafter_head = first_that_guesses
            .then(|| drafter_head_info(model_dir, &ct, &reader, guess_head_beside_first))
            .flatten();
        // A weight-tied model's head IS its token table (every Gemma 4), which
        // a first segment holds already: the drafter reads its guesses through
        // that table (#428 stage 4).
        let table_in_a_part_here = ct
            .tensor_infos
            .get(super::super::TOKEN_TABLE_TENSOR)
            .and_then(|info| {
                reader.whole_on_disk(
                    ct.tensor_data_offset + info.offset,
                    super::super::tensor_byte_size(info),
                )
            })
            .map(|(path, at)| (path, Some(at)));
        let drafter_reads_the_table = first_that_guesses
            && drafter_beside(model_dir)
            && !ct.tensor_infos.contains_key("output.weight");
        // This range's own placement where the daemon sent one
        // (`split::placement_of`, #265), else the spawn's.
        let placement = crate::inference::split::placement_of(layer_start, layer_end);
        let word_table = crate::inference::split::TableOnDisk::found(&ct, |at, size| {
            reader.whole_on_disk(at, size)
        });
        let on_card = device.is_cuda();
        let started = std::time::Instant::now();
        let (read_before, _) = reader.read_so_far();
        // A weight bound for a card is read into one page-locked chunk while
        // the card copies the other (#424 (3b); Prior art: llama.cpp's
        // `load_all_data`, four pinned buffers with an event each). The chunks
        // are freed when the load returns. `SWARMLLM_LOAD_PINNED=0` = (3a).
        let model = candle_core::quantized::with_pinned_load_staging(|| {
            Self::load_model_from_content(
                ct,
                &mut reader,
                device,
                super::SplitLoadOptions {
                    layer_start,
                    layer_end,
                    is_first,
                    is_last,
                    // ShardReader can't be shared across threads for parallel loading
                    parallel_data: None,
                    gpu_layers: placement.gpu_layers,
                    cpu_expert_layers: placement.cpu_expert_layers,
                    expert_slots: placement.expert_slots,
                    guess_head_beside_first,
                    // A block drafter beside it that will be attached on the
                    // card reads the same output head there (#485): the load
                    // weighs whether it will (`mtp::drafter_takes_the_card`).
                    block_drafter_charged: (!guessers_left_out)
                        .then(|| drafter_charged_beside(model_dir, on_card))
                        .flatten(),
                    word_table: word_table.as_ref(),
                },
            )
        });
        // Where a load's time goes (#424 step 3): the part files' reads — the
        // page faults on the buffer read into count here — against the rest
        // (placing the weights: a copy to the card, a second copy in host memory).
        let (read_after, read_bytes) = reader.read_so_far();
        let reading = read_after.saturating_sub(read_before);
        let (large, small) = crate::inference::large_pages::filled();
        tracing::info!(
            layer_start,
            layer_end,
            on_card,
            load_ms = started.elapsed().as_millis() as u64,
            read_ms = reading.as_millis() as u64,
            read_mb = read_bytes / (1024 * 1024),
            // Of those, read by several threads at once (#823).
            by_several_mb = reader.read_by_several() >> 20,
            // This process's so far: what it filled where large pages lay free,
            // and where they did not (`inference::large_pages`).
            large_pages_mb = large >> 20,
            small_pages_mb = small >> 20,
            "DIAG: split load timed"
        );
        let mut model = model?;
        note_shard_load(ShardLoad {
            bytes: read_bytes,
            took: started.elapsed(),
            reading,
        });
        if model.ends_a_split() {
            model.table_on_disk = table_in_a_part_here;
        }
        model.guessers_left_out = guessers_left_out;
        // The head a range ending the model already holds here, where this
        // process loaded one first (#458): shared, it adds nothing to charge.
        let lent = drafter_head
            .as_ref()
            .and_then(|info| super::super::lent_output_head(info, &model.device));
        if let (Some(head), Some(info)) = (lent, drafter_head.as_ref()) {
            tracing::info!(
                layers = format!("[{layer_start}..{layer_end})"),
                head_mb = crate::inference::split::tensor_byte_size(info) >> 20,
                "The output head this model process already holds serves this first \
                 segment's guesses too — not read a second time (#458)"
            );
            model.drafter_head = Some(head);
            model.drafter_head_bytes = 0;
        } else if let Some(info) = drafter_head {
            let bytes = crate::inference::split::tensor_byte_size(&info);
            // Read where its guess head runs: the machine's memory beside a
            // block there, unless a block drafter that will be attached on
            // the card reads it there — the load's answer, never the file's
            // (#485; `SWARMLLM_SPLIT_GUESS_HEAD_IN_RAM=0` reads it onto the card).
            let head_device = if model.guess_head_in_system_memory()
                && !model.block_drafter_takes_the_card
                && crate::inference::split::mtp::split_guess_head_in_ram_on()
            {
                candle_core::Device::Cpu
            } else {
                model.device.clone()
            };
            match info
                .read(&mut reader, tensor_data_offset, &head_device)
                .map_err(SwarmError::internal)
                .and_then(|t| super::super::QMatMul::from_qtensor(t).map_err(SwarmError::internal))
            {
                Ok(head) => {
                    model.drafter_head = Some(head);
                    model.drafter_head_bytes = bytes;
                }
                Err(e) => {
                    tracing::warn!(error = %e, "block drafter: the output head could not be read")
                }
            }
        } else if drafter_reads_the_table {
            // The same tensor the segment looks its tokens up in — nothing
            // read or charged again — as the loader's own tied head shares it
            // with a range ending the model. A table dequantized at load (an
            // unquantized file, Metal) lends nothing, and the drafter is not
            // attached there.
            match model
                .tok_embeddings
                .as_ref()
                .and_then(|table| table.quantized_table())
                .map(super::super::QMatMul::from_arc)
            {
                Some(Ok(head)) => {
                    tracing::info!(
                        layers = format!("[{layer_start}..{layer_end})"),
                        "The model's head is its token table, which this first segment holds: \
                         the guesser reads through it (#428)"
                    );
                    model.drafter_head = Some(head);
                    model.drafter_head_bytes = 0;
                }
                Some(Err(e)) => {
                    tracing::warn!(error = %e, "block drafter: the token table could not serve as its head")
                }
                None => tracing::debug!(
                    "block drafter: the token table is not kept quantized, so it lends no head"
                ),
            }
        }
        Ok(model)
    }
}

/// What a block drafter wanted beside this model ([`drafter_beside`]) is
/// charged (`block_drafter::charged_in`), weighed at load against the card
/// it would sit on; `None` where no drafter is wanted, or where its header
/// cannot be read — such a drafter fails to load at attach and never takes
/// the card, so the guess head is placed as if it were not there.
fn drafter_charged_beside(model_dir: &Path, on_a_card: bool) -> Option<u64> {
    drafter_beside(model_dir)
        .then(|| {
            super::super::block_drafter::charged_in(
                &model_dir.join(super::super::block_drafter::BLOCK_DRAFTER_FILE),
                on_a_card,
            )
        })
        .flatten()
}

/// Is a block drafter wanted beside this model: its switch on and its file
/// in `model_dir` (#428)?
fn drafter_beside(model_dir: &Path) -> bool {
    super::super::block_drafter::block_drafter_on()
        && model_dir
            .join(super::super::block_drafter::BLOCK_DRAFTER_FILE)
            .is_file()
}

/// The output head's entry where a block drafter beside a first segment can
/// read it (#428) — the drafter's file is in `model_dir` and its switch is on
/// — or a guess head beside it will (`for_guess_head`, #425 (a)), and a part
/// held here covers the whole tensor.
fn drafter_head_info(
    model_dir: &Path,
    ct: &gguf_file::Content,
    reader: &ShardReader,
    for_guess_head: bool,
) -> Option<gguf_file::TensorInfo> {
    let for_drafter = drafter_beside(model_dir);
    if !for_drafter && !for_guess_head {
        return None;
    }
    let info = ct.tensor_infos.get("output.weight")?;
    tensor_held_whole(ct, reader, info).then(|| gguf_file::TensorInfo {
        ggml_dtype: info.ggml_dtype,
        shape: info.shape.clone(),
        offset: info.offset,
        stored: info.stored.clone(),
    })
}

/// Does a part held here cover the whole of `info`?
fn tensor_held_whole(
    ct: &gguf_file::Content,
    reader: &ShardReader,
    info: &gguf_file::TensorInfo,
) -> bool {
    let size = crate::inference::split::tensor_byte_size(info);
    reader
        .find_shard(ct.tensor_data_offset + info.offset)
        .is_some_and(|(_, _, held)| held >= size)
}

/// Does this load hold, whole, every tensor a guess head beside a split's
/// first segment reads (#425 (a)): the file's next-token-prediction block —
/// the block whose tensors carry `nextn.`, cut as a part past the last layer
/// (gotcha #1025) — the output norm, and an output head of its own (a tied
/// one is the token table, which this sketch does not borrow)? Whether the
/// block is in the shape the head runs is `mtp::block_to_load`'s question.
fn guess_head_parts_held(ct: &gguf_file::Content, reader: &ShardReader) -> bool {
    if !super::super::mtp::split_guess_head_on() || !super::super::mtp::mtp_on() {
        return false;
    }
    let Some(block) = ct
        .tensor_infos
        .keys()
        .find(|name| name.contains(".nextn."))
        .and_then(|name| name.split('.').nth(1))
        .map(str::to_owned)
    else {
        return false;
    };
    let prefix = format!("blk.{block}.");
    ct.tensor_infos.contains_key("output.weight")
        && ct
            .tensor_infos
            .iter()
            .filter(|(name, _)| {
                name.starts_with(&prefix)
                    || name.as_str() == "output_norm.weight"
                    || name.as_str() == "output.weight"
            })
            .all(|(_, info)| tensor_held_whole(ct, reader, info))
}

/// Which tensor should the load-time integrity probe read?
///
/// This segment's OWN first layer, falling back to layer 0 only if the model
/// has no such tensor. The probe used to name layer 0 unconditionally, which
/// is in the model's first shard — a node serving a middle segment has no
/// reason to hold it, so the read landed in a gap on exactly the nodes
/// partial holding is designed for, and verified nothing about the data the
/// worker was about to use either way.
///
/// `has` asks whether the model declares that tensor; `None` means there is
/// nothing sensible to probe and the caller skips it.
fn probe_tensor_name(layer_start: usize, has: impl Fn(&str) -> bool) -> Option<String> {
    let own = format!("blk.{layer_start}.attn_norm.weight");
    if has(&own) {
        return Some(own);
    }
    let first = "blk.0.attn_norm.weight".to_string();
    has(&first).then_some(first)
}

/// The first tensor the header places or sizes differently from the tensor
/// table the parts were cut by — `None` when every tensor the parts hold sits
/// exactly where the header says, at the size it says.
///
/// `header` answers, for a tensor name, where the header puts that tensor's
/// data (absolute offset in the upload) and how many bytes it is
/// (`tensor_byte_size`, the computation every table is cut by).
///
/// **Why this is the check.** A part file is a table's worth of tensor bytes;
/// the loader asks the HEADER where each tensor is and `ShardReader` maps that
/// position into whichever table entry covers it. Two descriptions of one file
/// meet there, and nothing compared them: a header from another upload of the
/// same model — measured 3,808 bytes longer at the .220 gate (gotcha #776) —
/// moves every position inside its entry, and the reader returns shifted bytes
/// rather than an error. That is FUTURE_WORK #156: splits through two peers
/// answering `0000…` and NaN while every part hash matched. llama.cpp draws the
/// same line on a whole file: `gguf_init_from_reader` refuses a header whose
/// tensor offsets disagree with the data layout ("tensor '%s' has offset %…,
/// expected %…") rather than read the wrong bytes.
///
/// Compared entry by entry, not by re-deriving the layout: a table written by
/// an older build of the layout code must still load, and the only question
/// that matters is whether header and table agree about the bytes the parts
/// actually hold.
pub(crate) fn first_header_disagreement(
    header: impl Fn(&str) -> Option<(u64, u64)>,
    tables: &[Vec<crate::types::ShardTensorEntry>],
) -> Option<String> {
    for entry in tables.iter().flatten() {
        match header(&entry.name) {
            None => {
                return Some(format!(
                    "the header has no tensor {} although a part holds it",
                    entry.name
                ))
            }
            Some((at, size)) if at != entry.gguf_offset || size != entry.size => {
                return Some(format!(
                    "{} is {size} bytes at byte {at} in the header, but {} bytes at byte {} \
                     in the table its part was cut by",
                    entry.name, entry.size, entry.gguf_offset
                ))
            }
            Some(_) => {}
        }
    }
    None
}

#[cfg(test)]
mod header_agreement_tests {
    use super::first_header_disagreement;
    use crate::types::ShardTensorEntry;

    fn entry(name: &str, gguf_offset: u64, size: u64) -> ShardTensorEntry {
        ShardTensorEntry {
            name: name.into(),
            gguf_offset,
            shard_offset: 0,
            size,
        }
    }

    /// One upload: a header starting its data at `data_at`, three tensors.
    fn header_at(data_at: u64) -> impl Fn(&str) -> Option<(u64, u64)> {
        move |name| match name {
            "blk.0.attn_q.weight" => Some((data_at, 4_608)),
            "blk.0.attn_k.weight" => Some((data_at + 4_608, 1_152)),
            "blk.1.attn_q.weight" => Some((data_at + 5_760, 4_608)),
            _ => None,
        }
    }

    fn parts_cut_at(data_at: u64) -> Vec<Vec<ShardTensorEntry>> {
        vec![
            vec![
                entry("blk.0.attn_q.weight", data_at, 4_608),
                entry("blk.0.attn_k.weight", data_at + 4_608, 1_152),
            ],
            vec![entry("blk.1.attn_q.weight", data_at + 5_760, 4_608)],
        ]
    }

    #[test]
    fn a_header_of_the_upload_the_parts_were_cut_from_loads() {
        assert_eq!(
            first_header_disagreement(header_at(7_000_000), &parts_cut_at(7_000_000)),
            None
        );
    }

    /// The measured shape: another upload's header, 3,808 bytes longer, so
    /// every tensor sits 3,808 bytes later than the table says — inside the
    /// right entry, which is why the reader never failed.
    #[test]
    fn another_uploads_header_is_refused_even_when_every_position_lands_in_a_part() {
        let found =
            first_header_disagreement(header_at(7_003_808), &parts_cut_at(7_000_000)).unwrap();
        assert!(found.contains("blk.0.attn_q.weight"), "{found}");
        assert!(
            found.contains("7003808") && found.contains("7000000"),
            "{found}"
        );
    }

    /// Two uploads of one quantisation can type a tensor differently (one
    /// keeps a layer at Q6_K); same offset, different size.
    #[test]
    fn a_tensor_the_header_types_differently_is_refused() {
        let mut tables = parts_cut_at(7_000_000);
        tables[0][1].size = 1_344;
        assert!(first_header_disagreement(header_at(7_000_000), &tables).is_some());
    }

    #[test]
    fn a_tensor_the_header_does_not_have_is_refused() {
        let mut tables = parts_cut_at(7_000_000);
        tables[1].push(entry("blk.1.attn_v.weight", 7_010_368, 1_152));
        let found = first_header_disagreement(header_at(7_000_000), &tables).unwrap();
        assert!(found.contains("blk.1.attn_v.weight"), "{found}");
    }

    /// The null control for the refusal, on real copies: every model directory
    /// on a node — header, manifest table, both as the node holds them — must
    /// pass. A check that refused a healthy copy would take every node holding
    /// it out of the swarm, so this runs over every table, held or not, and
    /// against tables written by every past build of the layout code.
    ///
    /// Ignored by default (`SWARMLLM_TEST_MODEL_DIR`, the convention of
    /// `a_derived_tensor_table_matches_the_published_one`):
    ///
    /// ```text
    /// SWARMLLM_TEST_MODEL_DIR=~/.local/share/swarmllm/models \
    ///   cargo dev-test --lib every_real_copy -- --ignored --nocapture
    /// ```
    #[test]
    #[ignore = "needs a populated model directory (SWARMLLM_TEST_MODEL_DIR)"]
    fn every_real_copy_agrees_with_its_own_header() {
        use crate::model::manifest::ModelManifestExt;
        let root = std::env::var("SWARMLLM_TEST_MODEL_DIR")
            .expect("set SWARMLLM_TEST_MODEL_DIR to a models directory");
        let root = match root.strip_prefix("~/") {
            Some(rest) => std::path::PathBuf::from(std::env::var("HOME").unwrap()).join(rest),
            None => std::path::PathBuf::from(root),
        };
        let mut checked = 0usize;
        for dir in std::fs::read_dir(&root).expect("models dir").flatten() {
            let dir = dir.path();
            let header = dir.join(crate::model::shard::HEADER_FILENAME);
            let Ok(manifest) = crate::types::ModelManifest::load_from_dir(&dir) else {
                continue;
            };
            let tables: Vec<Vec<ShardTensorEntry>> =
                manifest.shards.iter().map(|s| s.tensors.clone()).collect();
            if !header.exists() || tables.iter().all(|t| t.is_empty()) {
                continue;
            }
            let ct = crate::inference::split::read_gguf_header(&header)
                .unwrap_or_else(|e| panic!("{}: header does not parse: {e}", dir.display()));
            let found = first_header_disagreement(
                |name| {
                    ct.tensor_infos.get(name).map(|info| {
                        (
                            ct.tensor_data_offset + info.offset,
                            crate::inference::split::tensor_byte_size(info),
                        )
                    })
                },
                &tables,
            );
            assert_eq!(found, None, "{}: a healthy copy was refused", dir.display());
            checked += 1;
            println!("ok  {}", dir.display());
        }
        println!("checked {checked} models");
        assert!(
            checked > 0,
            "nothing in {} had a header and a table",
            root.display()
        );
    }

    /// A table-less load (a whole GGUF as its own part, or a table derived
    /// from this very header) has nothing to disagree with.
    #[test]
    fn no_table_means_nothing_to_compare() {
        assert_eq!(
            first_header_disagreement(header_at(7_000_000), &[Vec::new(), Vec::new()]),
            None
        );
    }
}

#[cfg(test)]
mod probe_tests {
    use super::probe_tensor_name;

    #[test]
    fn a_middle_segment_probes_its_own_first_layer() {
        let declared = |n: &str| n.starts_with("blk.") && n.ends_with(".attn_norm.weight");
        assert_eq!(
            probe_tensor_name(29, declared).as_deref(),
            Some("blk.29.attn_norm.weight"),
            "a node serving [29..32) must probe data it actually holds, not layer 0 \
             — layer 0 is in the first shard, which it has no reason to have"
        );
    }

    #[test]
    fn a_first_segment_probes_layer_zero_as_before() {
        let declared = |n: &str| n.starts_with("blk.") && n.ends_with(".attn_norm.weight");
        assert_eq!(
            probe_tensor_name(0, declared).as_deref(),
            Some("blk.0.attn_norm.weight")
        );
    }

    #[test]
    fn an_architecture_without_that_tensor_is_not_probed() {
        assert_eq!(probe_tensor_name(29, |_| false), None);
    }

    /// A model that declares layer 0 but not this segment's own layer still
    /// gets a probe rather than none — the fallback is a fallback.
    #[test]
    fn the_fallback_still_applies_when_the_segments_tensor_is_absent() {
        assert_eq!(
            probe_tensor_name(29, |n| n == "blk.0.attn_norm.weight").as_deref(),
            Some("blk.0.attn_norm.weight")
        );
    }
}
