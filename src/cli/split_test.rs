//! `swarmllm test-split` — local single-node split-inference diagnostic.

use std::path::PathBuf;

pub async fn test_split_inference(
    model_path: Option<PathBuf>,
    max_tokens: u32,
    prompt: &str,
    prompt_chunk: usize,
    gpu_layers: Option<i32>,
    cpu_moe_layers: usize,
    check_rows: usize,
) -> anyhow::Result<()> {
    use swarmllm::inference::split::{sample_token, SplitModel};

    let model_path = model_path.ok_or_else(|| {
        anyhow::anyhow!(
            "--model is required for test-split.\n  Pass a local GGUF file path, e.g.:\n    swarmllm test-split --model ~/models/tinyllama-q4.gguf"
        )
    })?;
    println!("Loading full model from: {}", model_path.display());

    // Load as a single split covering ALL layers (0..N, is_first=true, is_last=true).
    // `--gpu-layers` is read exactly as a model worker reads it: 0 means the
    // processor only, N > 0 the card/processor split through the same
    // `GPU_LAYER_LIMIT` the worker sets. It checks the whole-file (mmap) load
    // path's split placement on a card without a daemon — the path a worker
    // takes for an imported model (`model.gguf` / `source_path`).
    let force_cpu = gpu_layers == Some(0);
    if let Some(n) = gpu_layers.filter(|&n| n > 0) {
        let n = n as usize;
        swarmllm::inference::split::GPU_LAYER_LIMIT.store(n, std::sync::atomic::Ordering::Relaxed);
        // A whole model's processor-held run sits early in the middle
        // (`hybrid::processor_run`); the loader logs which layers it took.
        println!("Placing {n} layers on the graphics card, the rest on the processor");
    }
    // `--cpu-moe-layers`, read through the `CPU_EXPERT_LAYERS` the loader
    // obeys (#138 (3)).
    if cpu_moe_layers > 0 {
        swarmllm::inference::split::CPU_EXPERT_LAYERS
            .store(cpu_moe_layers, std::sync::atomic::Ordering::Relaxed);
        println!(
            "Keeping the routed experts of the first {cpu_moe_layers} card-held layers in RAM"
        );
    }
    // As a model worker does: a load on the processor repacks its Q4_K, Q5_K, Q6_K,
    // Q2_K, Q3_K and Q8_0 weights four rows at a time (#559) — `SWARMLLM_CPU_REPACK=0`
    // keeps the file's layout.
    swarmllm::inference::split::repack_processor_weights_here();
    #[cfg(target_os = "macos")]
    swarmllm::inference::apple_graphics::open_for_this_process(None);
    let mut model = SplitModel::load_from_gguf(&model_path, 0, 999, true, true, force_cpu)?;
    let total_layers = model.total_layers;
    println!(
        "Model loaded: {} layers, hidden_dim={}, processor weights repacked: {}",
        total_layers,
        model.hidden_dim,
        candle_core::quantized::repack::repacked_summary()
    );

    // Build chat prompt — use model's chat template if available, else fallback to ChatML
    let chat_prompt = if let Some(template) = model.chat_template() {
        let messages = vec![swarmllm::types::ChatMessage {
            role: swarmllm::types::Role::User,
            content: prompt.to_string(),
            images: vec![],
            tool: Default::default(),
        }];
        let bos = model.bos_token();
        let eos = model.eos_token_str();
        // A diagnostic's own prompt: no caller's template variables (#391).
        swarmllm::inference::chat_template::apply_chat_template(
            template, &messages, bos, eos, true, None, None,
        )
        .unwrap_or_else(|| {
            // Said out loud: a diagnostic that quietly substitutes ChatML for the
            // model's own template hid exactly that failure from the check meant
            // to catch it (Qwen 3.5, gotcha #798).
            println!("Chat template FAILED to apply — using a ChatML fallback, not the model's own format");
            format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n")
        })
    } else {
        format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n")
    };
    println!("Chat prompt: {:?}", chat_prompt);

    // Tokenize
    let token_ids: Vec<i64> = if let Some(tokenizer) = model.tokenizer() {
        tokenizer.encode(&chat_prompt)
    } else {
        chat_prompt.bytes().map(|b| b as i64).collect()
    };
    println!("Prompt tokens ({}): {:?}", token_ids.len(), token_ids);

    #[cfg(target_os = "macos")]
    if let Ok(rounds) = std::env::var("BENCH_PIECES") {
        return read_in_pieces(&mut model, &token_ids, &rounds);
    }

    // Prefill: run all tokens through
    let kv_store =
        swarmllm::inference::split::KvCacheStore::new(std::time::Duration::from_secs(600));
    // As an idle worker does before a reply: a card leaves each step shape's
    // first graph to this recording (#357 (d)), so without it every step here
    // ran uncaptured and the decode speed below read under the node's.
    let recorded =
        swarmllm::inference::model_worker::record_step_shapes_ahead(&mut model, &kv_store)?;
    if recorded > 0 {
        println!("Recorded {recorded} step shape(s) on the card ahead, as a node's worker does");
    }
    let test_request_id = "test-generate";

    // In one forward, or through the node's own chunking
    // (`forward_prompt_in_chunks`): `--prompt-chunk` tokens a forward, raised
    // as a node raises it — to 512 on the card, and on a split copying its
    // weights to the card to what the card has room for (#138 (1e)).
    if token_ids.is_empty() {
        anyhow::bail!("the prompt has no tokens");
    }
    let input = candle_core::Tensor::from_vec(
        token_ids.clone(),
        &[1, token_ids.len()],
        &candle_core::Device::Cpu,
    )?;
    let prompt_started = std::time::Instant::now();
    let logits = tokio::task::block_in_place(|| match prompt_chunk {
        0 => model.forward(&input, 0, &kv_store, test_request_id),
        n => model.forward_prompt_in_chunks(&input, 0, &kv_store, test_request_id, None, false, n),
    })
    .map_err(|e| anyhow::anyhow!("{e}"))?;
    let first_token = sample_token(&logits, 0.0, 1.0).map_err(|e| anyhow::anyhow!("{e}"))?;
    // A prompt read `--prompt-chunk` positions a forward is a run of forwards
    // shaped like a speculative check (a forward of 2-32 positions), so this
    // line prices a check's width too.
    let prompt_secs = prompt_started.elapsed().as_secs_f64();
    println!(
        "Prompt: {} tokens in {:.2} s ({:.1} tokens a second, {} a forward)",
        token_ids.len(),
        prompt_secs,
        token_ids.len() as f64 / prompt_secs,
        if prompt_chunk == 0 {
            "all".to_string()
        } else {
            prompt_chunk.to_string()
        }
    );

    let mut generated = vec![first_token];
    print!("Generated: ");

    // Decode and print first token
    if let Some(vocab) = model.vocab() {
        if let Some(t) = vocab.get(first_token as usize) {
            if let Some(tokenizer) = model.tokenizer() {
                let bytes = tokenizer.decode_token(t);
                print!("{}", String::from_utf8_lossy(&bytes));
            } else {
                print!("{t}");
            }
        }
    }

    // Generate remaining tokens. Each step is timed from the host's side,
    // sampling included: on a card the forward returns before the card has
    // finished, so only the step that reads the token back waits it out.
    let mut index_pos = token_ids.len();
    let decode_started = std::time::Instant::now();
    let mut decode_steps: u32 = 0;
    // The first steps pay one-time work (a graph's capture, the pool's
    // growth), so the steady rate is read from here on.
    const WARM_AFTER_STEPS: u32 = 8;
    let mut warm_from: Option<std::time::Instant> = None;
    #[allow(clippy::explicit_counter_loop)]
    for _ in 1..max_tokens {
        if decode_steps == WARM_AFTER_STEPS {
            warm_from = Some(std::time::Instant::now());
        }
        let last_token = *generated
            .last()
            .expect("generated tokens must be non-empty") as i64;
        let input =
            candle_core::Tensor::from_vec(vec![last_token], &[1, 1], &candle_core::Device::Cpu)?;

        let logits = tokio::task::block_in_place(|| {
            // Greedy below: the draw reads the highest score alone.
            model.reading_the_best(Some(1), |model| {
                model.forward(&input, index_pos, &kv_store, test_request_id)
            })
        })
        .map_err(|e| anyhow::anyhow!("{e}"))?;
        let token_id = sample_token(&logits, 0.0, 1.0).map_err(|e| anyhow::anyhow!("{e}"))?;
        index_pos += 1;
        decode_steps += 1;

        // Check EOS tokens loaded from GGUF metadata
        if model.eos_tokens().contains(&token_id) {
            println!(" [EOS:{}]", token_id);
            break;
        }

        generated.push(token_id);

        if let Some(vocab) = model.vocab() {
            if let Some(t) = vocab.get(token_id as usize) {
                if let Some(tokenizer) = model.tokenizer() {
                    let bytes = tokenizer.decode_token(t);
                    print!("{}", String::from_utf8_lossy(&bytes));
                } else {
                    print!("{t}");
                }
            }
        }
    }
    println!();
    let decode_secs = decode_started.elapsed().as_secs_f64();
    if decode_steps > 0 {
        println!(
            "Decode: {decode_steps} steps in {decode_secs:.2} s, {:.2} ms a step ({:.1} tokens a second)",
            decode_secs * 1000.0 / decode_steps as f64,
            decode_steps as f64 / decode_secs
        );
    }
    if let Some(warm) = warm_from {
        let steps = decode_steps - WARM_AFTER_STEPS;
        let secs = warm.elapsed().as_secs_f64();
        if steps > 0 {
            println!(
                "Decode after the first {WARM_AFTER_STEPS} steps: {steps} steps, {:.2} ms a step ({:.1} tokens a second)",
                secs * 1000.0 / steps as f64,
                steps as f64 / secs
            );
        }
    }
    let [first, groups, whole] = candle_core::quantized::repack::readings();
    if first + whole > 0 {
        println!(
            "Output head: {first} words found in its first reading ({:.0} groups of four read exactly for each), {whole} read whole",
            groups as f64 / first.max(1) as f64
        );
    }
    println!("Total generated: {} tokens", generated.len());
    println!("Token IDs: {:?}", generated);

    if check_rows > 0 && generated.len() > check_rows {
        read_again_as_checks(&mut model, &kv_store, &input, &generated, check_rows)?;
    }
    Ok(())
}

/// The reply read again as checks of guesses `rows` words wide, all of them right: whole output head,
/// best alone, best alone, whole (one process, so the machine's heat falls on both alike).
fn read_again_as_checks(
    model: &mut swarmllm::inference::split::SplitModel,
    kv_store: &swarmllm::inference::split::KvCacheStore,
    prompt: &candle_core::Tensor,
    reply: &[u32],
    rows: usize,
) -> anyhow::Result<()> {
    use swarmllm::inference::split::sample_token;
    for (pass, best) in [None, Some(1), Some(1), None].into_iter().enumerate() {
        let request = format!("test-checks-{pass}");
        let prompt_len = prompt.dim(1)?;
        let run = |model: &mut swarmllm::inference::split::SplitModel, input: &_, at| {
            tokio::task::block_in_place(|| {
                model.reading_the_best(best, |model| {
                    model.forward_verify_all_positions(input, at, kv_store, &request)
                })
            })
            .map_err(|e| anyhow::anyhow!("{e}"))
        };
        run(model, prompt, 0)?;
        let mut took = Vec::new();
        let mut others = 0;
        // Whole checks only: a last, narrower one would be timed as another shape.
        for (i, words) in reply[..reply.len() - 1].chunks_exact(rows).enumerate() {
            let ids: Vec<i64> = words.iter().map(|&w| w as i64).collect();
            let input = candle_core::Tensor::from_vec(ids, &[1, rows], &candle_core::Device::Cpu)?;
            let started = std::time::Instant::now();
            let scores = run(model, &input, prompt_len + i * rows)?;
            for r in 0..rows {
                let pick = sample_token(&scores.narrow(1, r, 1)?.squeeze(1)?, 0.0, 1.0)
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                others += usize::from(pick != reply[i * rows + r + 1]);
            }
            took.push(started.elapsed().as_secs_f64() * 1000.0);
        }
        took.sort_by(f64::total_cmp);
        println!(
            "Checks of {rows}, {}: {:.1} ms each (the quickest {:.1}, {} of them), {others} words other than the reply's",
            if best.is_some() { "best word alone" } else { "every score" },
            took[took.len() / 2],
            took[0],
            took.len()
        );
        kv_store.clear_request(model.kv_model_key(), &request);
    }
    Ok(())
}

/// Measurement only: one prompt read again and again in one process, each round in pieces of its own size, by the
/// processor alone (`p512`) or with the graphics allowed (`g512`), then 24 words.
#[cfg(target_os = "macos")]
fn read_in_pieces(
    model: &mut swarmllm::inference::split::SplitModel,
    token_ids: &[i64],
    rounds: &str,
) -> anyhow::Result<()> {
    use std::sync::atomic::Ordering::Relaxed;
    use swarmllm::inference::apple_graphics::{LEFT_ASIDE, SPENT};
    use swarmllm::inference::split::{sample_token, KvCacheStore};
    let cpu = candle_core::Device::Cpu;
    for (round, asked) in rounds.split_whitespace().enumerate() {
        let (reader, piece) = asked.split_at(1);
        let piece: usize = piece.parse()?;
        LEFT_ASIDE.store(reader == "p", Relaxed);
        SPENT.iter().for_each(|s| s.store(0, Relaxed));
        let kv = KvCacheStore::new(std::time::Duration::from_secs(600));
        let mut longest = 0f64;
        let mut logits = None;
        let began = std::time::Instant::now();
        let mut at = 0;
        while at < token_ids.len() {
            let ids = &token_ids[at..(at + piece).min(token_ids.len())];
            let input = candle_core::Tensor::from_vec(ids.to_vec(), &[1, ids.len()], &cpu)?;
            let step = std::time::Instant::now();
            logits = Some(
                tokio::task::block_in_place(|| model.forward(&input, at, &kv, "round"))
                    .map_err(|e| anyhow::anyhow!("{e}"))?,
            );
            longest = longest.max(step.elapsed().as_secs_f64());
            at += ids.len();
        }
        let read = began.elapsed().as_secs_f64();
        let s: Vec<u64> = SPENT.iter().map(|s| s.load(Relaxed)).collect();
        let sec = |i: usize| s[i] as f64 / 1e9;
        let logits = logits.ok_or_else(|| anyhow::anyhow!("no tokens"))?;
        let mut word = sample_token(&logits, 0.0, 1.0).map_err(|e| anyhow::anyhow!("{e}"))?;
        let mut words = vec![word];
        for n in 0..24 {
            let input = candle_core::Tensor::from_vec(vec![word as i64], &[1, 1], &cpu)?;
            let logits = tokio::task::block_in_place(|| {
                model.reading_the_best(Some(1), |model| {
                    model.forward(&input, token_ids.len() + n, &kv, "round")
                })
            })
            .map_err(|e| anyhow::anyhow!("{e}"))?;
            word = sample_token(&logits, 0.0, 1.0).map_err(|e| anyhow::anyhow!("{e}"))?;
            words.push(word);
        }
        // there: the chip's command waited for / its own clock / checked and copied out
        println!(
            "ROUND {round} {asked} tokens {} read_s {read:.2} tok_s {:.1} longest_forward_s {longest:.2} | products there {} wait {:.2} chip {:.2} check {:.2} here {:.2} | attention there {} whole {:.2} wait {:.2} chip {:.2} here {:.2} | rest {:.2} | words {:?}",
            token_ids.len(),
            token_ids.len() as f64 / read,
            s[8], sec(0), sec(6), sec(1), sec(2),
            s[9], sec(4), sec(3), sec(7), sec(5),
            read - sec(0) - sec(1) - sec(2) - sec(4) - sec(5),
            words,
        );
    }
    Ok(())
}
