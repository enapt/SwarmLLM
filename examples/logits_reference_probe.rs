//! Our logits for a fixed token sequence, for comparison against llama.cpp's.
//!
//! An architecture is only as right as its agreement with an independent
//! implementation, and replies alone are a weak witness: a random-weight test
//! model (the only kind small enough to keep for every family) has near-flat
//! distributions, so a correct implementation and a wrong one both produce
//! noise. The logit VALUES are not noise — llama.cpp computes the same numbers
//! or it does not. `examples/compare_logits_reference.py` does the comparing.
//!
//! Runs the model on the processor, as two segments when asked, so the hidden
//! state crosses a boundary exactly as it does between two nodes:
//!
//! * a prompt pass over the first `N - DECODE` tokens, logits at every position
//!   (`forward_verify_all_positions`);
//! * then `DECODE` single-token steps against the cache that pass wrote — the
//!   path every generated token takes, and the one a prefill-only check misses.
//!
//! ```bash
//! LOGITS_PROBE_GGUF=~/swarmllm-ref/qwen3moe/qwen3moe-test-q8_0.gguf \
//! LOGITS_PROBE_OUT=/tmp/q3moe LOGITS_PROBE_SPLIT=1 \
//!   cargo run --release --no-default-features --features dev \
//!   --example logits_reference_probe
//! python3 examples/compare_logits_reference.py <gguf> /tmp/q3moe
//! ```
//!
//! `LOGITS_PROBE_MODEL=<model directory>` instead of `LOGITS_PROBE_GGUF` loads a model
//! a node holds as shards, every shard present, as one segment — how a drafter's
//! rank of the target's choice is read (`examples/drafter_ranks.py`).
//! `LOGITS_PROBE_IDS=<file>` (a file holding a JSON array of token ids) instead of the synthetic sequence;
//! `LOGITS_PROBE_DEVICE=cuda` to run on the card instead of the processor, and
//! `LOGITS_PROBE_GPU_LAYERS=n` to keep only the first n layers there, and
//! `LOGITS_PROBE_CPU_MOE_LAYERS=m` to keep the routed experts of the first m of
//! those in the machine's memory (`test-split --cpu-moe-layers`);
//! `LOGITS_PROBE_N` (default 24) tokens, `LOGITS_PROBE_DECODE` (default 4) of
//! them as decode steps, `LOGITS_PROBE_SPLIT` the first layer of the second
//! segment (default: one segment). Writes `<OUT>.f32` (`[N, vocab]`, little
//! endian) and `<OUT>.json` (the token ids and the shape).
//!
//! A LONG prompt (FUTURE_WORK #147: f16 accumulation at 4-8K tokens):
//! `LOGITS_PROBE_CHUNK=512` reads the prompt in chunks of that many tokens, as
//! a card node does (`prefill_pacer::CARD_CHUNK_TOKENS`), and
//! `LOGITS_PROBE_KEEP_LAST=K` keeps logits for only the prompt's last K
//! positions (read as the last chunk, every position) plus the decode steps —
//! every position of a 4K prompt is 2.4 GB at a 152K vocabulary, on the card
//! as well as on disk. The JSON's `first_position` says where the rows start.
//! `LOGITS_PROBE_HIDDEN=1` (with `LOGITS_PROBE_SPLIT`) also writes the state
//! crossing the boundary at those kept positions, `<OUT>.hidden.f32`
//! (`[K, hidden]`) — what a split's requester holds for every row it sends.

use std::path::PathBuf;

use candle_core::{Device, Tensor};
use swarmllm::inference::split::{GgufTensorMeta, KvCacheStore, SplitModel};
use swarmllm_types::{ModelManifest, ShardTensorEntry};

fn env_usize(key: &str, default: usize) -> usize {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn expand(p: &str) -> PathBuf {
    match (p.strip_prefix("~/"), std::env::var("HOME")) {
        (Some(rest), Ok(home)) => PathBuf::from(home).join(rest),
        _ => PathBuf::from(p),
    }
}

/// Every layer of a model from its shard directory, as one segment, the way a
/// node holding the whole model loads it (`prefill_bench`'s loader).
fn load_from_model_dir(dir: &std::path::Path, force_cpu: bool) -> anyhow::Result<SplitModel> {
    swarmllm::inference::split::ensure_gguf_header(dir)
        .map_err(|e| anyhow::anyhow!("gguf header: {e}"))?;
    let manifest: ModelManifest =
        serde_json::from_slice(&std::fs::read(dir.join("manifest.json"))?)?;
    let mut shards: Vec<(u32, PathBuf, Vec<ShardTensorEntry>)> = Vec::new();
    for shard in &manifest.shards {
        let path = dir.join(format!("shard_{:03}.bin", shard.index));
        anyhow::ensure!(path.exists(), "missing {}", path.display());
        shards.push((shard.index, path, shard.tensors.clone()));
    }
    shards.sort_by_key(|(i, _, _)| *i);
    let entries: Vec<Vec<ShardTensorEntry>> = shards.iter().map(|s| s.2.clone()).collect();
    let files: Vec<(u32, PathBuf)> = shards.into_iter().map(|(i, p, _)| (i, p)).collect();
    let layers = manifest.num_layers as usize;
    let load = if force_cpu {
        SplitModel::load_from_shards_cpu
    } else {
        SplitModel::load_from_shards
    };
    load(
        dir,
        files,
        &entries,
        manifest.total_size_bytes,
        0,
        layers,
        true,
        true,
    )
    .map_err(|e| anyhow::anyhow!("load: {e}"))
}

fn main() -> anyhow::Result<()> {
    // The loader's own lines (`RUST_LOG=info`), so a run can show which of its
    // choices fired — a precision mark, a placement — beside the numbers.
    let _ = tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .with_writer(std::io::stderr)
        .try_init();
    // As a model worker does: a load on the processor repacks its k-quant weights
    // four rows at a time (#559), so the logits compared are the ones a node
    // computes — `SWARMLLM_CPU_REPACK=0` compares the file's layout instead.
    swarmllm::inference::split::repack_processor_weights_here();
    let model_dir = std::env::var("LOGITS_PROBE_MODEL").ok().map(|p| expand(&p));
    let gguf = match &model_dir {
        Some(dir) => dir.clone(),
        None => expand(&std::env::var("LOGITS_PROBE_GGUF").map_err(|_| {
            anyhow::anyhow!("set LOGITS_PROBE_GGUF to a whole .gguf file or LOGITS_PROBE_MODEL to a model directory")
        })?),
    };
    let out = expand(&std::env::var("LOGITS_PROBE_OUT").unwrap_or_else(|_| "logits_probe".into()));
    // `LOGITS_PROBE_IDS=<file>`: a JSON array of token ids to use instead of the
    // synthetic sequence — natural text, so a disagreement cannot be blamed on
    // the input being nonsense (#124).
    let given_ids: Option<Vec<i64>> = match std::env::var("LOGITS_PROBE_IDS") {
        Ok(path) => Some(serde_json::from_slice(&std::fs::read(expand(&path))?)?),
        Err(_) => None,
    };
    let n = given_ids
        .as_ref()
        .map(|v| v.len())
        .unwrap_or_else(|| env_usize("LOGITS_PROBE_N", 24));
    let decode = env_usize("LOGITS_PROBE_DECODE", 4).min(n.saturating_sub(1));
    let layers = match &model_dir {
        Some(dir) => {
            let manifest: ModelManifest =
                serde_json::from_slice(&std::fs::read(dir.join("manifest.json"))?)?;
            manifest.num_layers as usize
        }
        None => GgufTensorMeta::from_gguf_file(&gguf)?.block_count,
    };
    let split = std::env::var("LOGITS_PROBE_SPLIT")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&k| k > 0 && k < layers);
    // `LOGITS_PROBE_DEVICE=cuda` loads onto the card, as a card node would —
    // the kernels, the KV cache's layout and its precision are the card's, which
    // the processor run cannot speak for (the half KV cache, FUTURE_WORK #194).
    let force_cpu = std::env::var("LOGITS_PROBE_DEVICE").as_deref() != Ok("cuda");
    // `LOGITS_PROBE_GPU_LAYERS=<n>` with the card: the first n layers on the
    // card and the rest on the processor, as `test-split --gpu-layers` places
    // them — a model too big for the card is probed in the placement a node
    // gives it (llama.cpp's `dump_logits` takes `DUMP_GPU_LAYERS`).
    if let Some(n) = std::env::var("LOGITS_PROBE_GPU_LAYERS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
    {
        swarmllm::inference::split::GPU_LAYER_LIMIT.store(n, std::sync::atomic::Ordering::Relaxed);
    }
    // `LOGITS_PROBE_CPU_MOE_LAYERS=<m>`: the placement the pool gives a
    // mixture-of-experts model too big for the card (`process_pool::card_split`).
    if let Some(m) = std::env::var("LOGITS_PROBE_CPU_MOE_LAYERS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
    {
        swarmllm::inference::split::CPU_EXPERT_LAYERS
            .store(m, std::sync::atomic::Ordering::Relaxed);
    }

    // Arbitrary ids well inside any vocabulary and away from the specials,
    // unless a real sequence was given.
    let ids: Vec<i64> =
        given_ids.unwrap_or_else(|| (0..n).map(|i| ((i * 997) % 5000 + 100) as i64).collect());
    let prefill = n - decode;

    let mut segments: Vec<SplitModel> = match (split, &model_dir) {
        (Some(_), Some(_)) => anyhow::bail!("LOGITS_PROBE_SPLIT needs LOGITS_PROBE_GGUF"),
        (None, Some(dir)) => vec![load_from_model_dir(dir, force_cpu)?],
        (Some(k), None) => vec![
            SplitModel::load_from_gguf(&gguf, 0, k, true, false, force_cpu)?,
            SplitModel::load_from_gguf(&gguf, k, layers, false, true, force_cpu)?,
        ],
        (None, None) => vec![SplitModel::load_from_gguf(
            &gguf, 0, layers, true, true, force_cpu,
        )?],
    };
    println!(
        "{}: {layers} layers as {} segment(s), {n} tokens ({prefill} prefill + {decode} decode)",
        gguf.display(),
        segments.len()
    );
    let store = KvCacheStore::new(std::time::Duration::from_secs(600));
    let req = "logits-probe";
    // Held as a worker holds an admitted prompt: every layer's cache born at
    // its full size (`KvCacheStore::set_reserved_positions`, FUTURE_WORK #32),
    // not grown a quantum at a time — each growth is a fresh card allocation,
    // and on a host whose fresh allocations have slowed with uptime (#146,
    // #292) the growth is what a long prompt would measure.
    // `LOGITS_PROBE_RESERVE=0` measures the growth on purpose.
    if std::env::var("LOGITS_PROBE_RESERVE").as_deref() != Ok("0") {
        store.set_reserved_positions(req, n);
    }

    // Run `input` (token ids) through every segment; the LAST one answers with
    // logits at every position when `all_positions`, else at the last one. With
    // two segments it also answers the state that crossed the boundary — what
    // the requester of a split computes for every row it sends.
    let mut run = |input: Tensor,
                   pos: usize,
                   all_positions: bool|
     -> anyhow::Result<(Tensor, Option<Tensor>)> {
        let last = segments.len() - 1;
        let mut h = input;
        let mut boundary = None;
        for (i, seg) in segments.iter_mut().enumerate() {
            h = match (i == 0, i == last, all_positions) {
                (true, true, true) => seg.forward_verify_all_positions(&h, pos, &store, req)?,
                (false, true, true) => {
                    seg.forward_verify_all_positions_pre_embedded(&h, pos, &store, req)?
                }
                (true, _, _) => seg.forward(&h, pos, &store, req)?,
                (false, _, _) => seg.forward_pre_embedded(&h, pos, &store, req)?,
            };
            if i == 0 && i != last {
                boundary = Some(h.clone());
            }
        }
        Ok((h, boundary))
    };

    // The prompt before the positions kept is read for its cache only, in
    // chunks; the positions kept are one forward with logits at every one.
    let keep = env_usize("LOGITS_PROBE_KEEP_LAST", prefill).clamp(1, prefill);
    let first_position = prefill - keep;
    let chunk = env_usize("LOGITS_PROBE_CHUNK", prefill).max(1);
    let mut pos = 0;
    while pos < first_position {
        let end = (pos + chunk).min(first_position);
        let part = Tensor::from_vec(ids[pos..end].to_vec(), &[1, end - pos], &Device::Cpu)?;
        run(part, pos, false)?;
        pos = end;
    }
    let mut rows: Vec<Vec<f32>> = Vec::with_capacity(keep + decode);
    let kept = Tensor::from_vec(
        ids[first_position..prefill].to_vec(),
        &[1, keep],
        &Device::Cpu,
    )?;
    let (all, boundary) = run(kept, first_position, true)?;
    let all = all.squeeze(0)?; // [keep, vocab]
    for p in 0..keep {
        rows.push(all.get(p)?.to_dtype(candle_core::DType::F32)?.to_vec1()?);
    }
    // `LOGITS_PROBE_HIDDEN=1` with `LOGITS_PROBE_SPLIT`: the boundary state of
    // the kept positions as `<OUT>.hidden.f32` (`[keep, hidden]`) — whether the
    // requester's own half of the target can tell the drafter's candidates
    // apart (`docs/plans/faster_than_local.md` § 7).
    let mut hidden_width = None;
    if std::env::var("LOGITS_PROBE_HIDDEN").as_deref() == Ok("1") {
        let state = boundary
            .ok_or_else(|| anyhow::anyhow!("LOGITS_PROBE_HIDDEN needs LOGITS_PROBE_SPLIT"))?
            .squeeze(0)?
            .to_dtype(candle_core::DType::F32)?;
        let (positions, width) = state.dims2()?;
        anyhow::ensure!(
            positions == keep,
            "boundary state of {positions} positions, not {keep}"
        );
        let mut bytes = Vec::with_capacity(positions * width * 4);
        for v in state.flatten_all()?.to_vec1::<f32>()? {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(out.with_extension("hidden.f32"), bytes)?;
        hidden_width = Some(width);
    }
    for (step, &id) in ids[prefill..].iter().enumerate() {
        let pos = prefill + step;
        let t = Tensor::from_vec(vec![id], &[1, 1], &Device::Cpu)?;
        let logits = run(t, pos, false)?.0.flatten_all()?;
        rows.push(logits.to_dtype(candle_core::DType::F32)?.to_vec1()?);
    }

    let vocab = rows[0].len();
    let mut bytes = Vec::with_capacity(rows.len() * vocab * 4);
    for row in &rows {
        anyhow::ensure!(row.len() == vocab, "position logits differ in length");
        for v in row {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    std::fs::write(out.with_extension("f32"), bytes)?;
    std::fs::write(
        out.with_extension("json"),
        serde_json::to_vec(&serde_json::json!({
            "gguf": gguf, "tokens": ids, "positions": rows.len(), "vocab": vocab,
            "prefill": prefill, "decode": decode, "split": split,
            "first_position": first_position, "chunk": chunk, "hidden": hidden_width,
        }))?,
    )?;
    println!(
        "wrote {} ({} x {vocab}, from position {first_position})",
        out.with_extension("f32").display(),
        rows.len()
    );
    Ok(())
}
