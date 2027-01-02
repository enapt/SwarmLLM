use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::sync::Mutex;

use crate::error::SwarmError;
use crate::types::SamplingParams;

/// Thread-safe handle to the model executor.
pub type SharedExecutor = Arc<Mutex<ModelExecutor>>;

/// Detected GPU information — what does not change while the node runs. Free
/// memory is not here: a figure kept from startup is stale the moment a model
/// loads (it once made every node advertise zero room, `health::monitor`), so
/// it is read live (`vram::query_gpu_vram_free_mb`).
#[derive(Clone, Debug)]
pub struct GpuInfo {
    pub name: String,
    pub vram_total_mb: u64,
    pub backend: String,
}

/// Detect GPU devices via llama.cpp backend.
/// Returns None if no GPU found or llama feature not enabled.
pub fn detect_gpu() -> Option<GpuInfo> {
    #[cfg(feature = "llama")]
    {
        let devices = llama_cpp_2::list_llama_ggml_backend_devices();
        for dev in &devices {
            let is_gpu = format!("{:?}", dev.device_type).contains("Gpu");
            if is_gpu {
                return Some(GpuInfo {
                    name: dev.description.clone(),
                    vram_total_mb: (dev.memory_total / (1024 * 1024)) as u64,
                    backend: dev.backend.clone(),
                });
            }
        }
    }
    None
}

/// Manages a loaded model and provides token generation.
///
/// With the `llama` feature: wraps llama-cpp-2 for real GGUF model inference with GPU support.
/// Without the feature: stub implementation that returns placeholder responses.
pub struct ModelExecutor {
    model_path: Option<PathBuf>,
    loaded: bool,
    model_name: String,
    #[cfg(feature = "llama")]
    backend: Option<llama_cpp_2::llama_backend::LlamaBackend>,
    #[cfg(feature = "llama")]
    model: Option<llama_cpp_2::model::LlamaModel>,
    /// How many of the model's layers were asked onto the card, 999 for all of them.
    #[cfg(feature = "llama")]
    layers_on_card: u32,
}

// LlamaModel is Send but not Sync by default — we protect it with Mutex so this is safe.
#[cfg(feature = "llama")]
unsafe impl Send for ModelExecutor {}

impl Default for ModelExecutor {
    fn default() -> Self {
        Self::new()
    }
}

/// How long a conversation this backend will serve for a model trained at
/// `n_ctx_train`, as a `u32` for llama.cpp.
///
/// A thin adapter over [`crate::inference::split::effective_context_length`],
/// which is the single answer to that question and already governs the split
/// loader, the memory estimator and `/v1/models`. This backend was the one path
/// that did not ask it, and the cost of that is not a rounding error: a model
/// declaring a large training window sizes its KV cache for the whole of it, so
/// context creation fails outright on a card that would serve the same model
/// comfortably at the shipped default.
///
/// Same rule, so `inference.max_seq_len_override` raises this backend exactly as
/// it raises the others, and neither can exceed what the model declares.
pub fn effective_llama_context(n_ctx_train: u32) -> u32 {
    let effective = crate::inference::split::effective_context_length(n_ctx_train as usize);
    // The cap only ever lowers the figure, so this cannot widen past the u32 it
    // came from; clamped rather than cast so a future change cannot make it.
    effective.min(n_ctx_train as usize) as u32
}

/// The context one reply needs: its prompt and the most it may write, within `window`
/// ([`effective_llama_context`]). This engine makes a context for every request and a context holds its
/// whole cache from its first moment, so one of the window's full length cost what the longest
/// conversation would: 6.8 GB for a 3B at 65,536, which an 8 GB card under Windows takes without a
/// word and keeps half of in the computer's own memory (found 2027-01-02: 2.2 s for a one-word reply,
/// 74 s to read 14,400 tokens). llama.cpp's own `examples/simple` sizes its context this way.
#[cfg_attr(not(feature = "llama"), allow(dead_code))]
pub(crate) fn context_one_reply_needs(prompt: usize, most: u32, window: u32) -> u32 {
    /// llama.cpp rounds a context up to this many.
    const STEP: u32 = 256;
    let needs = u32::try_from(prompt)
        .unwrap_or(u32::MAX)
        .saturating_add(most);
    needs
        .checked_next_multiple_of(STEP)
        .unwrap_or(u32::MAX)
        .min(window)
}

/// The most a reply may write after a prompt of `prompt` tokens, where a card `holds` so many tokens
/// of conversation beside the weights (`tokens_a_card_holds`). What the caller asked for is what it
/// gets; only our own default (32,768, which most replies never come near) gives way to the card.
#[cfg_attr(not(feature = "llama"), allow(dead_code))]
fn most_a_reply_writes(
    params: &crate::types::SamplingParams,
    prompt: usize,
    holds: Option<u32>,
) -> u32 {
    /// Room enough for a long answer, whatever the card has free.
    const LEAST: u32 = 4096;
    match holds {
        Some(holds) if !params.max_tokens_explicit => {
            let left = holds.saturating_sub(u32::try_from(prompt).unwrap_or(u32::MAX));
            params.max_tokens.min(left.max(LEAST))
        }
        _ => params.max_tokens,
    }
}

/// How many tokens of conversation fit beside `model` on the card with `layers_on_card` of its layers,
/// by llama.cpp's own count of the memory free now: a cache in half precision, and room for the
/// graph's buffers. `None` where nothing is on a card.
#[cfg(feature = "llama")]
fn tokens_a_card_holds(model: &llama_cpp_2::model::LlamaModel, layers_on_card: u32) -> Option<u32> {
    use llama_cpp_2::LlamaBackendDeviceType::{Gpu, IntegratedGpu};
    const GRAPH_BYTES: usize = 640 << 20;
    let free = llama_cpp_2::list_llama_ggml_backend_devices()
        .into_iter()
        .filter(|d| matches!(d.device_type, Gpu | IntegratedGpu))
        .map(|d| d.memory_free)
        .max()?;
    let arch = model.meta_val_str("general.architecture").ok()?;
    let width = |of: &str| {
        let said = model.meta_val_str(&format!("{arch}.attention.{of}_length"));
        let said = said.ok().and_then(|w| w.parse::<u32>().ok());
        said.unwrap_or(model.n_embd().unsigned_abs() / model.n_head().max(1))
    };
    let heads = layers_on_card.min(model.n_layer()) * model.n_head_kv();
    let a_token = (heads * (width("key") + width("value")) * 2) as usize;
    let tokens = free.saturating_sub(GRAPH_BYTES).checked_div(a_token)?;
    Some(u32::try_from(tokens).unwrap_or(u32::MAX))
}

/// Read a prompt into `ctx`, the last of its tokens leaving its scores: the one way a prompt
/// reaches the bundled llama.cpp, which takes at most `n_batch` tokens a call (2,048 unless asked
/// otherwise) and ENDS THE PROCESS on more, whatever its context holds. Found 2027-01-02: a
/// prompt of 17,000 to a file opened with `--model` took the whole node down. Cut as llama.cpp's own
/// server cuts it (`update_slots`).
#[cfg(feature = "llama")]
pub(crate) fn read_prompt(
    ctx: &mut llama_cpp_2::context::LlamaContext<'_>,
    batch: &mut llama_cpp_2::llama_batch::LlamaBatch,
    tokens: &[llama_cpp_2::token::LlamaToken],
) -> Result<(), SwarmError> {
    let failed = |e: String| SwarmError::Inference(format!("Could not read the prompt: {e}"));
    let most = ctx.n_batch().max(1) as usize;
    let pieces = tokens.chunks(most).enumerate();
    for (i, piece) in pieces {
        batch.clear();
        for (j, token) in piece.iter().enumerate() {
            let place = i * most + j;
            let last = place + 1 == tokens.len();
            batch
                .add(*token, place as i32, &[0], last)
                .map_err(|e| failed(e.to_string()))?;
        }
        ctx.decode(batch).map_err(|e| failed(e.to_string()))?;
    }
    Ok(())
}

/// Context sizes to try, largest first, when the card may not hold the one the
/// model asks for.
///
/// What is halved is the room beside the `prompt`, which has to fit whatever is
/// tried: the whole halved, a prompt of 10,000 refused at 18,000 was next tried
/// at 9,000 and called too long. Halving rather than stepping, so a card that is
/// far too small reaches a workable size in a few tries instead of dozens. The
/// floor is a room short enough to be nearly free (a 144 KB-a-token model needs
/// 144 MB at 1024) but long enough to answer an ordinary question — below that,
/// failing with an explanation is more useful.
/// Only called from the `llama`-gated inference path, so every default build
/// reports this as dead and every default build is wrong about it (gotcha #264).
#[cfg_attr(not(feature = "llama"), allow(dead_code))]
pub(crate) fn context_retry_ladder(requested: u32, prompt: u32) -> Vec<u32> {
    const FLOOR: u32 = 1024;
    let requested = requested.max(1);
    let prompt = prompt.min(requested);
    let mut sizes = Vec::new();
    let mut room = requested - prompt;
    loop {
        sizes.push(prompt + room);
        if room <= FLOOR {
            break;
        }
        room = (room / 2).max(FLOOR);
    }
    sizes
}

/// What to say when llama.cpp refuses to load a model.
///
/// Upstream returns "null result from llama cpp" for every load failure, so the
/// message alone cannot distinguish a corrupt file from an unsupported
/// architecture from the weights not fitting on the card. The numbers that DO
/// distinguish them are known at the call site — free graphics memory was
/// enumerated moments earlier and the file's size is a `stat` away — so they
/// belong in the error rather than only in a log line the reporter may not
/// think to include.
///
/// Deliberately does NOT assert a cause. Free memory read before the load is
/// evidence, not proof: another process can take it in between, and a model can
/// fail to load for reasons that have nothing to do with size. It states the
/// figures and names the most likely explanation when they support it, which is
/// what lets the person reading decide.
/// Only called from the `llama`-gated loader, so every default build reports
/// this as dead and every default build is wrong about it (gotcha #264).
#[cfg_attr(not(feature = "llama"), allow(dead_code))]
pub(crate) fn load_failure_message(
    upstream: &str,
    n_gpu_layers: u32,
    free_vram_mb: Option<u64>,
    weights_mb: Option<u64>,
) -> String {
    let mut msg = format!("Failed to load model: {upstream}");
    match (free_vram_mb, weights_mb) {
        (Some(free), Some(weights)) => {
            msg.push_str(&format!(
                " (asked for {n_gpu_layers} layers on the graphics card; \
                 {weights} MB of weights against {free} MB free)"
            ));
            // The weights are not the whole story — llama.cpp also allocates a
            // compute buffer — so "does not fit" is claimed only with room to
            // spare, not on a near miss.
            if n_gpu_layers > 0 && weights >= free {
                msg.push_str(
                    ". The weights alone do not fit in the free graphics memory, \
                     so this is very likely why. Run with --gpu-layers=0 to use \
                     the processor, or a smaller quantisation.",
                );
            }
        }
        (Some(free), None) => {
            msg.push_str(&format!(" ({free} MB of graphics memory free)"));
        }
        _ => {}
    }
    msg
}

/// What to say when the card refused a model and the processor did too.
///
/// Both failures are kept. If the processor also refuses it the card was never
/// the problem, and the first error — which carries the memory figures — is the
/// one that explains it; reporting only the second would throw that away and
/// leave "null result from llama cpp" as the whole story again.
pub(crate) fn both_devices_refused(first: &SwarmError, second: &SwarmError) -> String {
    format!("{first} — and the processor refused it too: {second}")
}

impl ModelExecutor {
    pub fn new() -> Self {
        Self {
            model_path: None,
            loaded: false,
            model_name: String::new(),
            #[cfg(feature = "llama")]
            backend: None,
            #[cfg(feature = "llama")]
            model: None,
            #[cfg(feature = "llama")]
            layers_on_card: 0,
        }
    }

    /// Load a GGUF model from disk.
    ///
    /// With llama-cpp-2: initializes the backend, loads the model with GPU offloading.
    /// Without: validates the path exists and marks as loaded (stub).
    /// `gpu_layers` follows the config convention: `-1` = auto/all, `0` = CPU
    /// only, `n > 0` = offload n layers. llama.cpp's C API takes an unsigned
    /// count with no "all" sentinel, so auto maps to a value larger than any
    /// real model's layer count (llama.cpp clamps to `n_layer`), matching what
    /// the upstream CLI does for `-ngl -1`.
    // Without `llama` this returns early (see the refusal below), so the rest of
    // the body is deliberately unreachable in that configuration.
    #[cfg_attr(
        not(feature = "llama"),
        allow(unreachable_code, unused_variables, clippy::needless_return)
    )]
    fn load_model_once(&mut self, path: &Path, gpu_layers: i32) -> Result<(), SwarmError> {
        #[cfg_attr(not(feature = "llama"), allow(unused_variables))]
        let n_gpu_layers: u32 = if gpu_layers < 0 {
            999
        } else {
            gpu_layers as u32
        };

        // Prefer friendly name from GGUF metadata, fall back to filename stem
        let name = extract_gguf_name(path).unwrap_or_else(|| {
            path.file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("unknown")
                .to_string()
        });

        let load_start = std::time::Instant::now();
        tracing::info!(
            path = %path.display(),
            gpu_layers = gpu_layers,
            "DIAG: load_model starting"
        );

        // Refuse rather than pretend. Without the `llama` backend this executor
        // cannot run a full GGUF at all, and it used to accept the model, report
        // success, and then answer every prompt with a fixed sentence — over a
        // normal 200 with streaming and plausible token counts. Nothing but a
        // `backend_type="stub"` line in the daemon log distinguished it from
        // real inference, so a user could believe a model was running when it
        // was not (reported 2026-08-01).
        //
        // Three of the five released binaries are built without this feature —
        // Linux CPU (including the .deb), macOS, and Windows CPU — so this was
        // the common case, not an edge one. Fabricated output presented as
        // model output is worse than any error, so this now fails at load with
        // a message that names the alternative.
        #[cfg(not(feature = "llama"))]
        {
            return Err(SwarmError::Validation(format!(
                "This build cannot load a whole model file directly ({}). It runs models \
                 in shards instead, which is how SwarmLLM shares them across machines — \
                 add the model from the dashboard, or with `swarmllm get-model`, rather \
                 than passing `-m`. (A GPU build can load a file directly; this one \
                 cannot, and will not pretend to.)",
                path.display()
            )));
        }

        #[cfg(feature = "llama")]
        {
            use llama_cpp_2::llama_backend::LlamaBackend;
            use llama_cpp_2::model::params::LlamaModelParams;
            use llama_cpp_2::model::LlamaModel;

            // Release whatever a previous load left behind, BEFORE initialising.
            //
            // `LlamaBackend::init` is a process-wide one-shot: it flips a static
            // and returns `BackendAlreadyInitialized` on a second call, and only
            // dropping the backend clears it. This executor is shared state
            // (`SharedState::executor`), so the second model ever loaded into it
            // — a HuggingFace download after a `-m` model, or simply the second
            // download — failed at `init` with a message about the backend that
            // says nothing about the model. Model first: it was created from
            // this backend.
            self.model = None;
            self.backend = None;
            self.loaded = false;

            // Initialize backend (redirect logs to tracing)
            let backend = LlamaBackend::init()
                .map_err(|e| SwarmError::Inference(format!("Failed to init llama backend: {e}")))?;

            llama_cpp_2::send_logs_to_tracing(llama_cpp_2::LogOptions::default());

            // Log available devices
            let devices = llama_cpp_2::list_llama_ggml_backend_devices();
            for dev in &devices {
                tracing::info!(
                    name = %dev.name,
                    desc = %dev.description,
                    backend = %dev.backend,
                    mem_total_mb = dev.memory_total / (1024 * 1024),
                    mem_free_mb = dev.memory_free / (1024 * 1024),
                    device_type = ?dev.device_type,
                    "Detected compute device"
                );
            }

            tracing::info!(
                gpu_offload = backend.supports_gpu_offload(),
                mmap = backend.supports_mmap(),
                "Backend capabilities"
            );

            // The graphics memory free RIGHT NOW, and the file's size on disk.
            //
            // llama.cpp reports a failed load as "null result from llama cpp"
            // and nothing else. That is the same message whether the file is
            // corrupt, the architecture is unsupported, or — much the most
            // common — the weights did not fit on the card. A reporter running
            // an 8B Q4_K_M on a 6 GB card with every layer offloaded got that
            // bare sentence and reasonably concluded the architecture was
            // unsupported; the numbers that would have answered it were
            // enumerated a few lines above and then thrown away.
            let free_vram_mb: Option<u64> = devices
                .iter()
                .filter(|d| d.memory_total > 0)
                .map(|d| (d.memory_free / (1024 * 1024)) as u64)
                .max();
            let weights_mb = std::fs::metadata(path)
                .map(|m| m.len() / (1024 * 1024))
                .ok();

            // Load model with GPU layer offloading
            let model_params = LlamaModelParams::default().with_n_gpu_layers(n_gpu_layers);
            let model = LlamaModel::load_from_file(&backend, path, &model_params).map_err(|e| {
                SwarmError::Inference(load_failure_message(
                    &e.to_string(),
                    n_gpu_layers,
                    free_vram_mb,
                    weights_mb,
                ))
            })?;

            tracing::info!(n_vocab = model.n_vocab(), "Model loaded into llama.cpp");

            self.backend = Some(backend);
            self.model = Some(model);
            self.layers_on_card = n_gpu_layers;
        }

        self.model_path = Some(path.to_path_buf());
        self.model_name = name;
        self.loaded = true;

        let backend_type = if cfg!(feature = "llama") {
            "llama-cpp-2"
        } else {
            "stub"
        };
        tracing::info!(
            model = %self.model_name,
            path = %path.display(),
            gpu_layers,
            backend_type,
            elapsed_ms = load_start.elapsed().as_millis() as u64,
            "DIAG: load_model completed"
        );

        Ok(())
    }

    /// Load a GGUF model, falling back to the processor if the card refuses it.
    ///
    /// A node that cannot load its model serves nothing at all — the daemon logs
    /// "running without inference" and carries on as a peer with no answers.
    /// That is a poor trade against running the same model slowly: the sharded
    /// path has fallen back to the processor for many releases
    /// (`admit_to_gpu` → `effective_gpu_layers`), and this path, which is what
    /// `-m` and a HuggingFace download use, never learned to.
    ///
    /// One retry, only when graphics offload was actually asked for, and the
    /// original failure is kept in the message: if the processor also refuses
    /// it, the card was not the problem and the first error is the informative
    /// one.
    pub fn load_model(&mut self, path: &Path, gpu_layers: i32) -> Result<(), SwarmError> {
        // Checked once, before either attempt: a missing file is not something
        // the processor can fix, and retrying it would report it twice.
        if !path.exists() {
            return Err(SwarmError::Inference(format!(
                "Model file not found: {}",
                path.display()
            )));
        }
        let first = match self.load_model_once(path, gpu_layers) {
            Ok(()) => return Ok(()),
            Err(e) => e,
        };
        // `0` is already the processor, so there is nowhere to fall back to —
        // and a refusal that describes the BUILD or the REQUEST is reproduced
        // identically there, so retrying it only reports it twice and loses its
        // type on the way. Same reasoning as
        // `pipeline::every_holder_would_refuse`, which is deliberately narrow
        // for the same reason: a `Validation` describes the ask, anything else
        // might be about this device.
        if gpu_layers == 0 || matches!(first, SwarmError::Validation(_)) {
            return Err(first);
        }
        tracing::warn!(
            path = %path.display(),
            gpu_layers,
            error = %first,
            "Could not load this model onto the graphics card — retrying on the \
             processor. It will answer, more slowly."
        );
        self.load_model_once(path, 0)
            .map_err(|second| SwarmError::Inference(both_devices_refused(&first, &second)))
    }

    /// Check if a model is loaded and ready for inference.
    pub fn is_loaded(&self) -> bool {
        self.loaded
    }

    /// Expose the underlying `LlamaModel` for callers that need to create
    /// their own `LlamaContext` (e.g. the distributed speculative coordinator
    /// which persists a draft context across network round trips).
    #[cfg(feature = "llama")]
    pub fn raw_model(&self) -> Option<&llama_cpp_2::model::LlamaModel> {
        self.model.as_ref()
    }

    /// Expose the underlying `LlamaBackend` for the same reason as `raw_model`.
    #[cfg(feature = "llama")]
    pub fn raw_backend(&self) -> Option<&llama_cpp_2::llama_backend::LlamaBackend> {
        self.backend.as_ref()
    }

    /// Get the name of the currently loaded model.
    pub fn model_name(&self) -> &str {
        &self.model_name
    }

    /// Get the file size of the loaded model in bytes, if available.
    pub fn model_size_bytes(&self) -> Option<u64> {
        self.model_path
            .as_ref()
            .and_then(|p| std::fs::metadata(p).ok())
            .map(|m| m.len())
    }

    /// Generate a streaming response for the given prompt.
    ///
    /// Calls the callback with each generated token string. The callback
    /// returns `false` to stop generation early.
    pub fn generate_stream<F>(
        &mut self,
        prompt: &str,
        params: &SamplingParams,
        callback: F,
    ) -> Result<GenerationResult, SwarmError>
    where
        F: FnMut(&str) -> bool,
    {
        if !self.loaded {
            return Err(SwarmError::NoModelLoaded);
        }

        tracing::debug!(
            prompt_len = prompt.len(),
            temperature = params.temperature,
            max_tokens = params.max_tokens,
            "DIAG: generate_stream starting"
        );

        #[cfg(feature = "llama")]
        #[allow(clippy::needless_return)]
        {
            return self.generate_stream_llama(prompt, params, callback);
        }

        #[cfg(not(feature = "llama"))]
        {
            self.generate_stream_stub(prompt, params, callback)
        }
    }

    /// Real llama.cpp inference path.
    #[cfg(feature = "llama")]
    fn generate_stream_llama<F>(
        &mut self,
        prompt: &str,
        params: &SamplingParams,
        mut callback: F,
    ) -> Result<GenerationResult, SwarmError>
    where
        F: FnMut(&str) -> bool,
    {
        use llama_cpp_2::context::params::LlamaContextParams;
        use llama_cpp_2::llama_batch::LlamaBatch;
        use llama_cpp_2::model::AddBos;
        use llama_cpp_2::sampling::LlamaSampler;
        use std::num::NonZeroU32;

        let backend = self
            .backend
            .as_ref()
            .ok_or_else(|| SwarmError::Inference("Backend not initialized".into()))?;
        let model = self
            .model
            .as_ref()
            .ok_or_else(|| SwarmError::Inference("Model not loaded".into()))?;

        // What this node will actually serve, NOT what the model was trained at.
        //
        // `effective_context_length` documents itself as "the single answer to
        // what is this model's context here", and this backend was a fourth
        // path that never asked it — it handed llama.cpp `n_ctx_train()`
        // verbatim, so the KV cache was sized for the model's whole training
        // window however small the card.
        //
        // Reported against a Qwen3-8B on a 6 GB card: the model loaded and then
        // "Failed to create context: null reference from llama.cpp" on every
        // request. Nothing to do with Qwen3 — the architecture is handled
        // (`model_arch.rs` maps it) and the model had already loaded. It
        // declares 40,960 tokens, and at 36 layers x 8 KV heads x 128 dims in
        // f16 that is 144 KB a token, so the context alone asked for 5.6 GB
        // against roughly 1.3 GB left after the weights. Capped it needs
        // 1.1 GB. Any model with a large training window on a modest card hits
        // this; that one just declares a big enough number to make it certain.
        // The cap above is a CONSTANT, and whether the KV cache fits is not.
        //
        // Reported 2026-09-10: the same Qwen3-8B, an RTX 4050 with 5790 MB
        // total and 4534 MB free. Q4_K_M weights are ~4.7 GB, so they take
        // essentially all of it, and the capped 8192-token context wants
        // another 1.12 GB (36 layers x 8 KV heads x 128 dims, K and V, in f16
        // = 144 KB a token) that is not there. Context creation returned null
        // 11 ms later — too fast to be a real allocation — on every request.
        //
        // llama.cpp will not say how much it needs, and free memory read
        // beforehand is evidence rather than proof, so the honest approach is
        // to ASK: try the capped figure, and on refusal halve it and ask again.
        // A smaller context that works beats an exact one that does not, and
        // the figure actually granted is logged so a short context is visible
        // rather than mysterious.
        let tokens = model
            .str_to_token(prompt, AddBos::Always)
            .map_err(|e| SwarmError::Inference(format!("Tokenization failed: {e}")))?;
        let window = effective_llama_context(model.n_ctx_train());
        let holds = tokens_a_card_holds(model, self.layers_on_card);
        let most = most_a_reply_writes(params, tokens.len(), holds);
        let requested = context_one_reply_needs(tokens.len(), most, window);
        let mut attempt = Err(SwarmError::Inference(
            "no context size attempted".to_string(),
        ));
        let mut granted = requested;
        let prompt_tokens = tokens.len() as u32;
        for candidate in context_retry_ladder(requested, prompt_tokens) {
            let ctx_params = LlamaContextParams::default().with_n_ctx(NonZeroU32::new(candidate));
            match model.new_context(backend, ctx_params) {
                Ok(c) => {
                    if candidate < requested {
                        tracing::warn!(
                            requested,
                            granted = candidate,
                            "the graphics card would not hold a {requested}-token context for \
                             this model, so it is being served with {candidate}. Longer prompts \
                             will be refused. Free memory before loading, use a smaller \
                             quantisation, or lower `inference.gpu_layers` to move part of the \
                             model to the processor."
                        );
                    }
                    granted = candidate;
                    attempt = Ok(c);
                    break;
                }
                Err(e) => {
                    tracing::debug!(
                        n_ctx = candidate,
                        error = %e,
                        "context creation refused at this size, trying a smaller one"
                    );
                    attempt = Err(SwarmError::Inference(format!(
                        "Failed to create context: {e} — tried down to {candidate} tokens. The \
                         model loaded but its KV cache does not fit in the memory left after \
                         the weights. Free memory before loading, use a smaller quantisation, \
                         or lower `inference.gpu_layers`."
                    )));
                }
            }
        }
        let mut ctx = attempt?;
        let n_ctx = granted;

        let max_gen = most.min(n_ctx.saturating_sub(prompt_tokens));

        tracing::debug!(
            n_ctx,
            prompt_tokens,
            max_gen,
            temperature = params.temperature,
            "DIAG: generate_stream_llama starting decode"
        );

        if prompt_tokens >= n_ctx {
            return Err(SwarmError::Inference(format!(
                "Prompt too long: {prompt_tokens} tokens exceeds context size {n_ctx}"
            )));
        }

        let mut batch = LlamaBatch::new(n_ctx as usize, 1);
        read_prompt(&mut ctx, &mut batch, &tokens)?;

        // Build sampler chain: top-k → top-p → temperature → dist
        let sampler = LlamaSampler::chain_simple([
            LlamaSampler::top_k(params.top_k as i32),
            LlamaSampler::top_p(params.top_p, 1),
            LlamaSampler::temp(params.temperature),
            LlamaSampler::dist(rand::random::<u32>()),
        ]);
        let mut sampler = sampler;

        // Create a decoder for token-to-string conversion
        let mut decoder = encoding_rs::UTF_8.new_decoder();

        // Auto-regressive generation loop
        let mut completion_tokens = 0u32;
        let mut cur_pos = tokens.len();
        let stop_sequences = &params.stop;
        let mut accumulated_text = String::new();
        let mut matched_stop_sequence: Option<String> = None;

        // cur_pos tracks the absolute KV position of the next token to decode,
        // which starts at `tokens.len()` (after prefill) — not at 0. The loop
        // index is just a max_tokens bound, not a position counter.
        #[allow(clippy::explicit_counter_loop)]
        for _ in 0..max_gen {
            // Sample next token
            let new_token = sampler.sample(&ctx, -1);
            sampler.accept(new_token);

            // Any token that ends a turn, not only the one the file declares (Phi declares
            // another than the one it writes).
            if model.is_eog_token(new_token) {
                break;
            }

            // Convert token to string
            let piece = model
                .token_to_piece(new_token, &mut decoder, true, None)
                .map_err(|e| SwarmError::Inference(format!("Token to piece failed: {e}")))?;

            let piece_from = accumulated_text.len();
            accumulated_text.push_str(&piece);

            // Check user-provided stop sequences. The token that completes
            // one still gives out what it wrote before the stop (#545).
            if let Some(reached) =
                crate::inference::stop_reached(&accumulated_text, piece_from, stop_sequences)
            {
                matched_stop_sequence = Some(reached.stop.to_string());
                completion_tokens += 1;
                callback(reached.shown_of(&accumulated_text));
                break;
            }

            completion_tokens += 1;

            // Send to callback
            if !callback(&piece) {
                break;
            }

            // Prepare next batch
            batch.clear();
            batch
                .add(new_token, cur_pos as i32, &[0], true)
                .map_err(|e| SwarmError::Inference(format!("Batch add failed: {e}")))?;

            ctx.decode(&mut batch)
                .map_err(|e| SwarmError::Inference(format!("Decode failed: {e}")))?;

            cur_pos += 1;
        }

        Ok(GenerationResult {
            prompt_tokens,
            completion_tokens,
            finish_reason: if matched_stop_sequence.is_none() && completion_tokens >= max_gen {
                FinishReason::MaxTokens
            } else {
                FinishReason::Stop
            },
            matched_stop_sequence,
            reasoning: None,
        })
    }

    /// Stub path (no llama-cpp-2 feature): emit a placeholder response word by word.
    #[cfg(not(feature = "llama"))]
    fn generate_stream_stub<F>(
        &self,
        prompt: &str,
        params: &SamplingParams,
        mut callback: F,
    ) -> Result<GenerationResult, SwarmError>
    where
        F: FnMut(&str) -> bool,
    {
        let response = "Hello! I'm SwarmLLM, a decentralized inference node. \
                        The model executor is running in stub mode. \
                        Once a GGUF model is loaded with the 'llama' feature enabled, \
                        this will produce real model outputs.";

        let words: Vec<&str> = response.split_inclusive(' ').collect();
        let mut completion_tokens = 0u32;
        let max = params.max_tokens.min(words.len() as u32);

        for word in words.iter().take(max as usize) {
            completion_tokens += 1;
            if !callback(word) {
                break;
            }
        }

        let prompt_tokens = (prompt.len() / 4).max(1) as u32;

        Ok(GenerationResult {
            prompt_tokens,
            completion_tokens,
            finish_reason: if completion_tokens >= max {
                FinishReason::MaxTokens
            } else {
                FinishReason::Stop
            },
            matched_stop_sequence: None,
            reasoning: None,
        })
    }

    /// Generate a complete (non-streaming) response.
    ///
    /// `opened`: whether the chat prompt `prompt` was rendered from left the
    /// reply inside a reasoning block (#392). REQUIRED and not read off
    /// `prompt`, which may carry a continued reply after the template's turn.
    pub fn generate(
        &mut self,
        prompt: &str,
        params: &SamplingParams,
        opened: crate::inference::PromptOpened,
    ) -> Result<(String, GenerationResult), SwarmError> {
        let mut output = String::new();
        let result = self.generate_stream(prompt, params, |token| {
            output.push_str(token);
            true
        })?;
        // Reply text is finalised in exactly one place — see
        // `finalize_reply_text`.
        let mut result = result;
        result.reasoning = crate::inference::finalize_reply_text(
            &mut output,
            &params.stop,
            opened,
            crate::inference::ReplyEnded::of(result.matched_stop_sequence.as_deref()),
        )
        .reasoning;
        Ok((output, result))
    }

    /// Generate a response using speculative decoding with a draft model.
    ///
    /// The draft model proposes `gamma` tokens at a time, then the target model
    /// (self) verifies them in a single forward pass. Accepted tokens are emitted
    /// via the callback. The output distribution is mathematically identical to
    /// sampling from the target model alone.
    ///
    /// Falls back to standard generation if the `llama` feature is not enabled.
    pub fn generate_speculative<F>(
        &mut self,
        draft: &mut ModelExecutor,
        prompt: &str,
        params: &SamplingParams,
        gamma: u32,
        callback: F,
    ) -> Result<
        (
            GenerationResult,
            crate::inference::speculative::SpeculativeDraftState,
        ),
        SwarmError,
    >
    where
        F: FnMut(&str) -> bool,
    {
        if !self.loaded {
            return Err(SwarmError::NoModelLoaded);
        }
        if !draft.loaded {
            return Err(SwarmError::Inference("Draft model not loaded".to_string()));
        }

        tracing::info!(
            prompt_len = prompt.len(),
            gamma = gamma,
            draft_model = %draft.model_name,
            target_model = %self.model_name,
            "Starting speculative decoding"
        );

        #[cfg(feature = "llama")]
        #[allow(clippy::needless_return)]
        {
            return self.generate_speculative_llama(draft, prompt, params, gamma, callback);
        }

        #[cfg(not(feature = "llama"))]
        {
            // Stub mode: fall back to standard generation, no speculative benefit.
            // Shadow binding adds `mut` for generate_stream's &mut callback borrow.
            let mut callback = callback;
            let mut state = crate::inference::speculative::SpeculativeDraftState::new(
                crate::types::ModelId(draft.model_name.clone()),
                crate::types::ModelId(self.model_name.clone()),
                gamma,
            );
            let result = self.generate_stream(prompt, params, &mut callback)?;
            state.record_batch(0, 0);
            Ok((result, state))
        }
    }

    /// Speculative decoding with llama-cpp backend.
    ///
    /// Algorithm:
    /// 1. Prefill both models with the prompt, saving target's initial logits
    /// 2. Loop:
    ///    a. Draft phase: run draft model gamma times to get candidate tokens + logits
    ///    b. Verify phase: feed candidates through target one-by-one, collecting probs
    ///    c. Accept/reject using rejection sampling
    ///    d. Emit accepted tokens + bonus token
    ///    e. Resynchronize both models' KV-caches to the accepted prefix
    #[cfg(feature = "llama")]
    fn generate_speculative_llama<F>(
        &mut self,
        draft: &mut ModelExecutor,
        prompt: &str,
        params: &SamplingParams,
        gamma: u32,
        mut callback: F,
    ) -> Result<
        (
            GenerationResult,
            crate::inference::speculative::SpeculativeDraftState,
        ),
        SwarmError,
    >
    where
        F: FnMut(&str) -> bool,
    {
        use crate::inference::sampling::softmax_vec;
        use crate::inference::speculative::{self, SpeculativeDraftState};
        use llama_cpp_2::context::params::LlamaContextParams;
        use llama_cpp_2::llama_batch::LlamaBatch;
        use llama_cpp_2::model::AddBos;
        use llama_cpp_2::token::LlamaToken;
        use std::num::NonZeroU32;

        let mut spec_state = SpeculativeDraftState::new(
            crate::types::ModelId(draft.model_name.clone()),
            crate::types::ModelId(self.model_name.clone()),
            gamma,
        );

        // --- Set up target model context ---
        let target_backend = self
            .backend
            .as_ref()
            .ok_or_else(|| SwarmError::Inference("Target backend not initialized".into()))?;
        let target_model = self
            .model
            .as_ref()
            .ok_or_else(|| SwarmError::Inference("Target model not loaded".into()))?;

        // Tokenize prompt for both models
        let target_tokens = target_model
            .str_to_token(prompt, AddBos::Always)
            .map_err(|e| SwarmError::Inference(format!("Target tokenization failed: {e}")))?;
        let t_n_ctx = context_one_reply_needs(
            target_tokens.len(),
            params.max_tokens,
            effective_llama_context(target_model.n_ctx_train()),
        );
        let t_ctx_params = LlamaContextParams::default().with_n_ctx(NonZeroU32::new(t_n_ctx));
        let mut target_ctx = target_model
            .new_context(target_backend, t_ctx_params)
            .map_err(|e| SwarmError::Inference(format!("Target context failed: {e}")))?;

        // --- Set up draft model context ---
        let draft_backend = draft
            .backend
            .as_ref()
            .ok_or_else(|| SwarmError::Inference("Draft backend not initialized".into()))?;
        let draft_model = draft
            .model
            .as_ref()
            .ok_or_else(|| SwarmError::Inference("Draft model not loaded".into()))?;

        let draft_tokens_prompt = draft_model
            .str_to_token(prompt, AddBos::Always)
            .map_err(|e| SwarmError::Inference(format!("Draft tokenization failed: {e}")))?;
        // It holds the guesses past the reply's last word too.
        let d_n_ctx = context_one_reply_needs(
            draft_tokens_prompt.len(),
            params.max_tokens.saturating_add(gamma),
            effective_llama_context(draft_model.n_ctx_train()),
        );
        let d_ctx_params = LlamaContextParams::default().with_n_ctx(NonZeroU32::new(d_n_ctx));
        let mut draft_ctx = draft_model
            .new_context(draft_backend, d_ctx_params)
            .map_err(|e| SwarmError::Inference(format!("Draft context failed: {e}")))?;

        let prompt_tokens = target_tokens.len() as u32;
        let max_gen = params.max_tokens.min(t_n_ctx.saturating_sub(prompt_tokens));

        if prompt_tokens >= t_n_ctx {
            return Err(SwarmError::Inference(format!(
                "Prompt too long: {prompt_tokens} tokens exceeds context size {t_n_ctx}"
            )));
        }

        // --- Prefill target model ---
        let mut target_batch = LlamaBatch::new(t_n_ctx as usize, 1);
        read_prompt(&mut target_ctx, &mut target_batch, &target_tokens)?;

        // Save initial target logits (predict first generated token)
        let target_n_vocab = target_model.n_vocab() as usize;
        let draft_n_vocab = draft_model.n_vocab() as usize;

        // get_logits() returns the logits for the last token in the batch (no index check)
        let initial_target_logits: Vec<f32> = target_ctx.get_logits()[..target_n_vocab].to_vec();
        let mut next_target_probs = softmax_vec(&initial_target_logits);

        // --- Prefill draft model ---
        let mut draft_batch = LlamaBatch::new(d_n_ctx as usize, 1);
        read_prompt(&mut draft_ctx, &mut draft_batch, &draft_tokens_prompt)?;

        let mut decoder = encoding_rs::UTF_8.new_decoder();

        let mut completion_tokens = 0u32;
        let mut target_pos = target_tokens.len();
        let mut draft_pos = draft_tokens_prompt.len();
        let mut hit_eos = false;
        let mut user_stopped = false;

        while completion_tokens < max_gen && !hit_eos && !user_stopped {
            let remaining = max_gen - completion_tokens;
            let effective_gamma = gamma.min(remaining);

            // === DRAFT PHASE: generate gamma candidate tokens ===
            let mut draft_candidates: Vec<u32> = Vec::with_capacity(effective_gamma as usize);
            let mut draft_probs_list: Vec<Vec<f32>> = Vec::with_capacity(effective_gamma as usize);

            for _ in 0..effective_gamma {
                // get_logits() returns logits for the last decoded token
                let draft_logits: Vec<f32> = draft_ctx.get_logits()[..draft_n_vocab].to_vec();
                let probs = softmax_vec(&draft_logits);

                // Greedy sample from draft (maximizes acceptance rate)
                let draft_token = probs
                    .iter()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
                    .map(|(i, _)| i as u32)
                    .unwrap_or(0);

                draft_candidates.push(draft_token);
                draft_probs_list.push(probs);

                if target_model.is_eog_token(LlamaToken(draft_token as i32)) {
                    break;
                }

                // Feed this token into draft context for next step
                draft_batch.clear();
                draft_batch
                    .add(LlamaToken(draft_token as i32), draft_pos as i32, &[0], true)
                    .map_err(|e| SwarmError::Inference(format!("Draft batch add failed: {e}")))?;
                draft_ctx
                    .decode(&mut draft_batch)
                    .map_err(|e| SwarmError::Inference(format!("Draft decode failed: {e}")))?;
                draft_pos += 1;
            }

            let num_drafted = draft_candidates.len();

            // === VERIFY PHASE ===
            // We already have `next_target_probs` which is the target's prediction
            // for the first candidate position (saved from previous iteration or prefill).
            // Feed each candidate through target one-by-one to get subsequent distributions.
            let mut verify_probs: Vec<Vec<f32>> = Vec::with_capacity(num_drafted + 1);
            verify_probs.push(next_target_probs.clone()); // verifies candidate[0]

            let mut verify_pos = target_pos;
            for &candidate in &draft_candidates {
                target_batch.clear();
                target_batch
                    .add(LlamaToken(candidate as i32), verify_pos as i32, &[0], true)
                    .map_err(|e| {
                        SwarmError::Inference(format!("Target verify batch failed: {e}"))
                    })?;
                target_ctx.decode(&mut target_batch).map_err(|e| {
                    SwarmError::Inference(format!("Target verify decode failed: {e}"))
                })?;

                let logits: Vec<f32> = target_ctx.get_logits()[..target_n_vocab].to_vec();
                verify_probs.push(softmax_vec(&logits));
                verify_pos += 1;
            }

            // verify_probs[0] = target P(token | prompt + prev_accepted) — verifies candidate[0]
            // verify_probs[i] = target P(token | prompt + prev_accepted + candidates[0..i]) — verifies candidate[i]
            // verify_probs[num_drafted] = target P(token | prompt + prev_accepted + all_candidates) — for bonus

            // Pad draft probs to target vocab size (draft may have smaller vocab)
            let padded_draft_probs: Vec<Vec<f32>> = draft_probs_list
                .iter()
                .map(|dp| {
                    let mut padded = dp.clone();
                    if padded.len() < target_n_vocab {
                        padded.resize(target_n_vocab, 0.0);
                    }
                    padded
                })
                .collect();

            // === ACCEPT/REJECT PHASE ===
            let spec_result =
                speculative::accept_reject(&draft_candidates, &padded_draft_probs, &verify_probs)?;

            let num_accepted = spec_result.accepted_tokens.len();
            spec_state.record_batch(num_drafted as u32, num_accepted as u32);

            // Count how many new tokens we emit this round (accepted + bonus)
            let mut emitted_this_round = 0usize;

            // Emit accepted tokens
            for &token in &spec_result.accepted_tokens {
                if target_model.is_eog_token(LlamaToken(token as i32)) {
                    hit_eos = true;
                    break;
                }
                let piece = target_model
                    .token_to_piece(LlamaToken(token as i32), &mut decoder, true, None)
                    .map_err(|e| SwarmError::Inference(format!("Token to piece failed: {e}")))?;
                completion_tokens += 1;
                emitted_this_round += 1;
                if !callback(&piece) {
                    user_stopped = true;
                    break;
                }
            }

            // Emit bonus token
            if !hit_eos && !user_stopped {
                if let Some(bonus) = spec_result.bonus_token {
                    if target_model.is_eog_token(LlamaToken(bonus as i32)) {
                        hit_eos = true;
                    } else {
                        let piece = target_model
                            .token_to_piece(LlamaToken(bonus as i32), &mut decoder, true, None)
                            .map_err(|e| {
                                SwarmError::Inference(format!("Token to piece failed: {e}"))
                            })?;
                        completion_tokens += 1;
                        emitted_this_round += 1;
                        if !callback(&piece) {
                            user_stopped = true;
                        }
                    }
                }
            }

            // === RESYNCHRONIZE ===
            // Target KV cache: keep prompt + accepted + bonus, remove rejected candidates.
            let target_keep = target_pos + emitted_this_round;
            if target_keep < verify_pos {
                let _ = target_ctx.clear_kv_cache_seq(Some(0), Some(target_keep as u32), None);
            }
            target_pos = target_keep;

            // Draft KV cache: rewind to match the actual accepted sequence.
            // The draft's KV has prompt + all previously accepted + gamma draft candidates.
            // We need to keep only prompt + all accepted tokens (old + new) so we rewind
            // to that position. But the draft tokenization may differ from target, so we
            // track draft_pos separately.
            let draft_keep = draft_pos.saturating_sub(num_drafted.saturating_sub(num_accepted));
            // If we rejected some tokens, the bonus token replaced them.
            // We need to trim draft KV to the accepted prefix.
            if num_accepted < num_drafted {
                let _ = draft_ctx.clear_kv_cache_seq(Some(0), Some(draft_keep as u32), None);
                draft_pos = draft_keep;
            }

            // Feed bonus/rejected tokens into draft so it stays synchronized with target.
            if !hit_eos && !user_stopped {
                if let Some(bonus) = spec_result.bonus_token {
                    draft_batch.clear();
                    draft_batch
                        .add(LlamaToken(bonus as i32), draft_pos as i32, &[0], true)
                        .map_err(|e| {
                            SwarmError::Inference(format!("Draft sync batch failed: {e}"))
                        })?;
                    draft_ctx.decode(&mut draft_batch).map_err(|e| {
                        SwarmError::Inference(format!("Draft sync decode failed: {e}"))
                    })?;
                    draft_pos += 1;
                }
            }

            // Save target's last logits as `next_target_probs` for the next iteration.
            // After resync, the target's KV cache ends at target_pos.
            // If we have emitted tokens, we need the target's prediction at the
            // new position. The last verify_probs entry that we keep is at index
            // num_accepted (if bonus was emitted) or we need to re-evaluate.
            // If all were accepted + bonus, verify_probs[num_drafted] is the bonus distribution,
            // and we need the distribution AFTER the bonus token. Let's re-evaluate the
            // last emitted token through target to get fresh logits.
            if !hit_eos && !user_stopped && emitted_this_round > 0 {
                // The target KV cache already has the accepted + bonus tokens.
                // We need the logits from the last position. The last decode in the
                // verify phase or resync already has the right logits in target_ctx
                // if we didn't trim. But after trimming, the logits are stale.
                // Re-evaluate the last accepted/bonus token to get fresh logits.
                let last_emitted_idx = if spec_result.bonus_token.is_some() {
                    // verify_probs has num_drafted + 1 entries. The bonus was sampled from
                    // verify_probs[num_accepted]. The distribution AFTER the bonus is at
                    // verify_probs[num_accepted + 1] if it exists. But we fed candidates
                    // beyond num_accepted, so verify_probs[num_accepted+1..] are conditioned
                    // on wrong tokens. We need fresh logits.
                    // Simplest: just use the target's current logits after the KV trim +
                    // the verify steps we kept.
                    None // need re-eval
                } else {
                    // No bonus, all accepted. verify_probs[num_drafted] is the next distribution.
                    Some(num_drafted)
                };

                if let Some(idx) = last_emitted_idx {
                    next_target_probs = verify_probs[idx].clone();
                } else {
                    // Re-evaluate the last emitted token to regenerate target logits.
                    // The KV cache is correct (trimmed to accepted + bonus).
                    // Decoding a token at the current end position regenerates logits.
                    // But we already decoded the bonus in the verify phase... if we
                    // trimmed some tokens after it, we lost those KV entries.
                    // Actually, the bonus token IS the last token in the verify sequence
                    // at position target_pos - 1. Since we cleared KV after target_keep = target_pos,
                    // the bonus is still in KV. We need logits at that position.
                    // The simplest approach: re-decode the bonus token to regenerate logits.
                    let bonus = spec_result
                        .bonus_token
                        .expect("speculative result always has bonus token after accept");
                    target_batch.clear();
                    target_batch
                        .add(
                            LlamaToken(bonus as i32),
                            (target_pos - 1) as i32,
                            &[0],
                            true,
                        )
                        .map_err(|e| {
                            SwarmError::Inference(format!("Target re-eval failed: {e}"))
                        })?;
                    target_ctx.decode(&mut target_batch).map_err(|e| {
                        SwarmError::Inference(format!("Target re-eval decode failed: {e}"))
                    })?;
                    let logits: Vec<f32> = target_ctx.get_logits()[..target_n_vocab].to_vec();
                    next_target_probs = softmax_vec(&logits);
                }
            }
        }

        tracing::info!(
            completion_tokens,
            acceptance_rate = %spec_state.acceptance_rate(),
            total_proposed = spec_state.total_proposed,
            total_accepted = spec_state.accepted_count,
            "Speculative decoding complete"
        );

        let gen_result = GenerationResult {
            prompt_tokens,
            completion_tokens,
            finish_reason: if completion_tokens >= max_gen {
                FinishReason::MaxTokens
            } else {
                FinishReason::Stop
            },
            // Speculative path: stop-sequence detection lives in the worker
            // path (not exercised here today). Leave None.
            matched_stop_sequence: None,
            reasoning: None,
        };

        Ok((gen_result, spec_state))
    }
}

#[derive(Debug, Clone)]
pub struct GenerationResult {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub finish_reason: FinishReason,
    /// User-provided stop sequence that triggered termination, if any.
    /// Populated only when `finish_reason == Stop` and the match was a
    /// custom stop sequence (not EOS).
    pub matched_stop_sequence: Option<String>,
    /// The closed scratchpad `finalize_reply_text` took off the reply — set
    /// only by [`ModelExecutor::generate`], the one executor call that
    /// finalises; `None` from a streamed generation, whose consumer reads the
    /// text as it comes (#141).
    pub reasoning: Option<String>,
}

/// Run a synchronous generation loop without starving the async runtime.
///
/// The in-process llama.cpp executor (`-m`, i.e. every GPU build's whole-file
/// path) generates on the calling thread and never yields. Called straight from
/// a router task, that thread is a Tokio worker — and a worker inside a
/// multi-second C++ loop cannot poll the task that is draining this request's
/// tokens into the SSE response.
///
/// **That is why streamed replies did not stream.** Nothing reached the client
/// until generation finished; the 64-slot token channel then filled, and the
/// generation callback read a full channel as a departed client and ended the
/// reply — at 65 tokens, reported as `finish_reason: "stop"`. Field-reported on
/// v0.3.172 on two models and two devices. Measured here on a 0.5B: 65 tokens in
/// 121 s, against 123 events arriving ~20 ms apart in 2.5 s with this in place,
/// and a non-streamed request on the same node and prompt unaffected at 47 tok/s.
///
/// `block_in_place` hands the worker's remaining tasks to another thread for the
/// duration, which is exactly the need here. It panics on a current-thread
/// runtime, so that case — tests, and anything off a runtime entirely — runs the
/// closure directly; there is no other worker to starve there.
pub(crate) fn without_starving_the_runtime<R>(f: impl FnOnce() -> R) -> R {
    use tokio::runtime::{Handle, RuntimeFlavor};
    match Handle::try_current().map(|h| h.runtime_flavor()) {
        Ok(RuntimeFlavor::MultiThread) => tokio::task::block_in_place(f),
        _ => f(),
    }
}

#[derive(Debug, Clone)]
pub enum FinishReason {
    Stop,
    MaxTokens,
}

impl FinishReason {
    pub fn as_str(&self) -> &'static str {
        match self {
            FinishReason::Stop => "stop",
            FinishReason::MaxTokens => "length",
        }
    }
}

/// Metadata extracted from a GGUF file for model info caching.
#[derive(Clone, Debug, Default)]
pub struct GgufModelMeta {
    /// Friendly model name from `general.name`.
    pub name: Option<String>,
    /// Chat template from `tokenizer.chat_template` (Jinja2 format).
    pub chat_template: Option<String>,
    /// BOS token string (resolved from token ID + vocabulary).
    pub bos_token: String,
    /// EOS token string (resolved from token ID + vocabulary).
    pub eos_token: String,
    /// Architecture string from `general.architecture` (e.g., "llama", "qwen2").
    pub architecture: String,
}

/// Extract metadata from a GGUF file (name, chat template, special tokens).
/// Returns None if the file can't be read. Uses centralized `GgufTokenizerMeta`.
pub fn extract_gguf_metadata(path: &Path) -> Option<GgufModelMeta> {
    let ct = crate::inference::split::read_gguf_header(path).ok()?;

    let name = ct
        .metadata
        .get("general.name")
        .and_then(|v| v.to_string().ok().cloned())
        .filter(|s| !s.is_empty());

    let tok = crate::inference::split::GgufTokenizerMeta::from_content(&ct);

    let bos_token = tok.bos_string();
    let eos_token = tok.eos_string();
    let chat_template = tok.chat_template.filter(|s| !s.is_empty());

    if chat_template.is_some() {
        tracing::info!(
            has_template = true,
            bos = %bos_token,
            eos = %eos_token,
            "Extracted chat template from GGUF"
        );
    }

    let architecture = crate::inference::split::gguf_arch_str(&ct);

    Some(GgufModelMeta {
        name,
        chat_template,
        bos_token,
        eos_token,
        architecture,
    })
}

/// Extract the friendly model name from GGUF `general.name` metadata.
/// Returns None if the file can't be read or the field is absent.
fn extract_gguf_name(path: &Path) -> Option<String> {
    extract_gguf_metadata(path).and_then(|m| m.name)
}

#[cfg(test)]
mod tests {
    use super::{both_devices_refused, effective_llama_context, load_failure_message};

    /// Falling back to the processor must not hide why the card refused.
    #[test]
    fn both_failures_survive_the_fallback() {
        let card = SwarmError::Inference(load_failure_message(
            "null result from llama cpp",
            99,
            Some(4800),
            Some(4900),
        ));
        let cpu = SwarmError::Inference("Failed to load model: bad magic".into());
        let m = both_devices_refused(&card, &cpu);
        assert!(
            m.contains("4900") && m.contains("4800"),
            "keeps the figures: {m}"
        );
        assert!(m.contains("bad magic"), "keeps the processor's reason: {m}");
    }

    /// The bare upstream message cannot tell a user why a load failed.
    #[test]
    fn a_load_failure_carries_the_numbers_that_explain_it() {
        // The reported case: an 8B Q4_K_M, every layer offloaded, 6 GB card.
        let m = load_failure_message("null result from llama cpp", 99, Some(4800), Some(4900));
        assert!(m.contains("4900"), "must name the weights: {m}");
        assert!(m.contains("4800"), "must name the free memory: {m}");
        assert!(
            m.contains("do not fit"),
            "when the weights alone exceed free memory, say so: {m}"
        );
        assert!(m.contains("--gpu-layers=0"), "must say what to do: {m}");

        // A near miss must NOT claim a cause — llama.cpp also needs a compute
        // buffer, so fitting on paper is not fitting.
        let near = load_failure_message("null result from llama cpp", 99, Some(5000), Some(4900));
        assert!(near.contains("4900") && near.contains("5000"));
        assert!(
            !near.contains("do not fit"),
            "a near miss is not proof of the cause: {near}"
        );

        // Running on the processor: the card's memory explains nothing.
        let cpu = load_failure_message("null result from llama cpp", 0, Some(100), Some(4900));
        assert!(!cpu.contains("do not fit"), "not a GPU load: {cpu}");

        // Nothing known: still returns the upstream text, never panics.
        let bare = load_failure_message("null result from llama cpp", 99, None, None);
        assert!(bare.contains("null result from llama cpp"));
    }

    use crate::inference::split::DEFAULT_MAX_SEQ_LEN;

    /// The reported failure, as arithmetic. A model declaring 131,072 tokens
    /// (Llama 3.1 8B) at 32 layers x 8 KV heads x 128 dims in f16 is 128 KB a
    /// token, so asking llama.cpp for the whole training window wants 16 GB of
    /// KV cache up front — context creation fails outright on any card here.
    /// Capped at the default it asks for 8 GB, and `context_retry_ladder`
    /// halves from there to what the card takes.
    #[test]
    fn a_large_training_window_is_capped_to_what_this_node_serves() {
        assert_eq!(
            effective_llama_context(131_072),
            DEFAULT_MAX_SEQ_LEN as u32,
            "the model's training window is not a statement about this machine"
        );
    }

    /// The control: a model that already declares less than the cap keeps its
    /// own figure. The cap only ever lowers.
    #[test]
    fn a_small_context_is_left_alone() {
        assert_eq!(effective_llama_context(4096), 4096);
        assert_eq!(
            effective_llama_context(DEFAULT_MAX_SEQ_LEN as u32),
            DEFAULT_MAX_SEQ_LEN as u32
        );
    }

    /// This backend must obey the same override as every other path, or the
    /// setting means one thing for a sharded model and another for a whole one.
    #[test]
    fn the_override_reaches_this_backend_too() {
        use crate::inference::split::effective_context_length_with;
        // The rule this adapter defers to, exercised directly: an explicit
        // override raises the cap but can never exceed what the model declares.
        assert_eq!(effective_context_length_with(40_960, Some(32_768)), 32_768);
        assert_eq!(effective_context_length_with(4_096, Some(32_768)), 4_096);
    }

    use super::*;

    #[test]
    fn executor_starts_unloaded() {
        let exec = ModelExecutor::new();
        assert!(!exec.is_loaded());
    }

    #[test]
    fn load_nonexistent_model_fails() {
        let mut exec = ModelExecutor::new();
        let result = exec.load_model(&PathBuf::from("/nonexistent/model.gguf"), 0);
        assert!(result.is_err());
    }

    #[test]
    fn generate_without_model_fails() {
        let mut exec = ModelExecutor::new();
        let result = exec.generate(
            "test",
            &SamplingParams::default(),
            crate::inference::PromptOpened::Nothing,
        );
        assert!(result.is_err());
    }

    /// A build without the `llama` backend cannot run a whole GGUF, and must
    /// say so rather than accept the model and answer with a fixed sentence.
    ///
    /// That is what it used to do: `-m` returned a canned reply over a normal
    /// 200, with streaming and plausible token counts, and only a
    /// `backend_type="stub"` line in the daemon log gave it away. Three of the
    /// five released binaries are built this way (Linux CPU including the .deb,
    /// macOS, Windows CPU), so it was the common case. Reported 2026-08-01.
    #[cfg(not(feature = "llama"))]
    #[test]
    fn loading_a_gguf_without_the_backend_refuses_instead_of_faking_it() {
        use std::io::Write;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.gguf");
        // Content is irrelevant — the refusal must come before any parsing.
        std::fs::File::create(&path)
            .unwrap()
            .write_all(b"GGUF")
            .unwrap();

        let mut exec = ModelExecutor::new();
        let err = exec
            .load_model(&path, -1)
            .expect_err("must refuse a full GGUF without the llama backend");
        assert!(
            matches!(err, SwarmError::Validation(_)),
            "should be a user-facing validation error, got {err:?}"
        );
        let msg = err.to_string();
        assert!(
            msg.contains("shards"),
            "the message must point at the path that does work, got: {msg}"
        );
        assert!(
            !exec.is_loaded(),
            "a refused load must not leave the executor claiming a model is loaded"
        );
    }
}

#[cfg(test)]
mod runtime_starvation_tests {
    use super::without_starving_the_runtime;

    /// A synchronous generation loop must not stop the runtime from draining
    /// this request's tokens into the response.
    ///
    /// The defect, field-reported on v0.3.172: nothing reached a streaming
    /// client until generation finished, so the token channel filled and the
    /// reply was cut at 65 tokens. Modelled here as a consumer task that must
    /// make progress while a blocking loop runs — with a plain call it cannot,
    /// and the assertion below is what fails.
    #[tokio::test(flavor = "multi_thread", worker_threads = 1)]
    async fn a_blocking_loop_lets_the_rest_of_the_runtime_run() {
        // ONE worker, and the blocking loop inside a spawned TASK — both
        // deliberate, and each was needed to make this test able to fail.
        // With more workers the consumer is simply picked up elsewhere; and run
        // from the test body directly, the loop blocks `block_on`'s own thread
        // rather than a worker, which starves nothing. One worker, holding a
        // task, is the smallest faithful model of the real failure: the thread
        // running generation is the only thread that could be draining the
        // response.
        let (tx, mut rx) = tokio::sync::mpsc::channel::<u32>(4);
        let drained = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0));
        let seen = drained.clone();
        tokio::spawn(async move {
            while let Some(_v) = rx.recv().await {
                seen.fetch_add(1, std::sync::atomic::Ordering::Release);
            }
        });

        // The generation loop: emits more than the channel holds, so it can only
        // finish if the consumer runs alongside it. Bounded so the failure is a
        // failed assertion rather than a hung test.
        let placed = tokio::spawn(async move {
            without_starving_the_runtime(|| {
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
                let mut placed = 0u32;
                for i in 0..32u32 {
                    loop {
                        if std::time::Instant::now() >= deadline {
                            return placed;
                        }
                        match tx.try_send(i) {
                            Ok(()) => {
                                placed += 1;
                                break;
                            }
                            Err(tokio::sync::mpsc::error::TrySendError::Full(_)) => {
                                std::thread::sleep(std::time::Duration::from_millis(1));
                            }
                            Err(tokio::sync::mpsc::error::TrySendError::Closed(_)) => {
                                return placed
                            }
                        }
                    }
                }
                placed
            })
        })
        .await
        .unwrap();

        assert_eq!(
            placed, 32,
            "the consumer never ran while the blocking loop held the worker, so \
             generation stalled at the channel's capacity — exactly the reported \
             cutoff at 65 tokens on a 64-slot channel"
        );
        for _ in 0..200 {
            if drained.load(std::sync::atomic::Ordering::Acquire) == 32 {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        assert_eq!(drained.load(std::sync::atomic::Ordering::Acquire), 32);
    }

    /// It must also be safe off a multi-thread runtime: `block_in_place`
    /// panics on a current-thread one, which is what `#[tokio::test]` gives by
    /// default, and what a good deal of this suite runs on.
    #[tokio::test]
    async fn a_current_thread_runtime_runs_the_closure_instead_of_panicking() {
        assert_eq!(without_starving_the_runtime(|| 7u8), 7);
    }

    #[test]
    fn off_a_runtime_entirely_it_just_runs() {
        assert_eq!(without_starving_the_runtime(|| 9u8), 9);
    }
}

#[cfg(test)]
mod context_ladder_tests {
    use super::{context_one_reply_needs, context_retry_ladder, most_a_reply_writes};

    /// A context holds its whole cache from the start, so it is as long as the prompt and the reply
    /// it is made for, and never as long as the longest conversation unless they are.
    #[test]
    fn a_context_is_as_long_as_its_reply_needs() {
        const WINDOW: u32 = 65_536;
        assert_eq!(context_one_reply_needs(550, 400, WINDOW), 1024);
        assert_eq!(context_one_reply_needs(14_436, 300, WINDOW), 14_848);
        assert_eq!(context_one_reply_needs(60_000, 32_768, WINDOW), WINDOW);
        assert_eq!(
            context_one_reply_needs(usize::MAX, u32::MAX, WINDOW),
            WINDOW
        );
    }

    /// What a card has free bounds our own default, never what the caller asked for, and never below
    /// a long answer.
    #[test]
    fn only_a_reply_nobody_sized_gives_way_to_the_card() {
        let sized = |max_tokens, max_tokens_explicit| crate::types::SamplingParams {
            max_tokens,
            max_tokens_explicit,
            ..Default::default()
        };
        let ours = sized(32_768, false);
        assert_eq!(most_a_reply_writes(&ours, 500, None), 32_768);
        assert_eq!(most_a_reply_writes(&ours, 500, Some(100_000)), 32_768);
        assert_eq!(most_a_reply_writes(&ours, 500, Some(20_500)), 20_000);
        assert_eq!(most_a_reply_writes(&ours, 9_000, Some(8_000)), 4_096);
        assert_eq!(
            most_a_reply_writes(&sized(512, false), 9_000, Some(8_000)),
            512
        );
        assert_eq!(
            most_a_reply_writes(&sized(32_000, true), 500, Some(8_000)),
            32_000
        );
    }

    /// The ladder must reach a workable size in a few tries and stop, not walk
    /// down forever or skip the requested size.
    #[test]
    fn the_ladder_halves_from_the_request_down_to_the_floor() {
        assert_eq!(context_retry_ladder(8192, 0), vec![8192, 4096, 2048, 1024]);
        // Already at or below the floor: one attempt, the one asked for.
        assert_eq!(context_retry_ladder(1024, 0), vec![1024]);
        assert_eq!(context_retry_ladder(512, 0), vec![512]);
        // Never empty, never zero — a zero would be handed to NonZeroU32.
        assert_eq!(context_retry_ladder(0, 0), vec![1]);
        // The prompt fits at every size tried; one that fills the window has one size.
        let long = context_retry_ladder(18_176, 10_000);
        assert_eq!(long, vec![18_176, 14_088, 12_044, 11_024]);
        assert_eq!(context_retry_ladder(4096, 5000), vec![4096]);
        for requested in [1u32, 3, 999, 4096, 40_960, u32::MAX] {
            let ladder = context_retry_ladder(requested, 0);
            assert!(!ladder.is_empty(), "empty ladder for {requested}");
            assert_eq!(ladder[0], requested.max(1), "must try what was asked first");
            assert!(ladder.iter().all(|&n| n > 0), "zero size for {requested}");
            assert!(
                ladder.windows(2).all(|w| w[0] > w[1]),
                "must strictly descend for {requested}: {ladder:?}"
            );
            assert!(
                ladder.len() <= 24,
                "ladder for {requested} is {} long — that is a loop, not a retry",
                ladder.len()
            );
        }
    }

    /// The floor is the point of the ladder: a 144 KB-a-token model needs
    /// 144 MB at 1024 tokens, which fits where 1.12 GB at 8192 did not.
    #[test]
    fn the_floor_is_small_enough_to_fit_where_the_cap_did_not() {
        let ladder = context_retry_ladder(8192, 0);
        let floor = *ladder.last().expect("ladder is never empty");
        let kv_per_token_bytes: u64 = 144 * 1024;
        let at_floor = kv_per_token_bytes * u64::from(floor);
        assert!(
            at_floor < 256 * 1024 * 1024,
            "floor of {floor} tokens still needs {} MB",
            at_floor / 1024 / 1024
        );
    }
}
