//! Model architecture detection from GGUF metadata.

// ── Model architecture detection ──

/// Known model architectures from GGUF `general.architecture` metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelArch {
    /// Llama family (Llama 1/2/3, CodeLlama, Yi, Mistral 7B)
    Llama,
    /// Qwen2 / Qwen2.5 / Qwen3, and their MoE variants (Qwen2-MoE, Qwen3-MoE)
    Qwen2,
    /// Google Gemma 1
    Gemma,
    /// Google Gemma 2 — different RmsNorm (+1), Gelu activation, attention logit soft-capping
    Gemma2,
    /// Google Gemma 3 (text) — Gemma 2's layout with per-head Q/K norms, no
    /// soft-capping, five sliding-window layers to every global one, and a
    /// second RoPE on the windowed layers (`split::rope::LayerRope`)
    Gemma3,
    /// Google Gemma 4 (text) — Gemma 3's layout with a head width and K/V
    /// head count per layer, global layers whose K doubles as V, an
    /// unweighted norm on V, no query scaling, "proportional" RoPE on the
    /// global layers and a scale on each layer's output. The
    /// mixture-of-experts 26B-A4B runs a dense feed-forward beside its GELU
    /// experts (`layers::DenseBeside`); the E2B/E4B add a per-layer
    /// embedding to every layer (`split::per_layer`) and their last layers
    /// attend an earlier layer's cache (`split::kv_sources`), so they run only
    /// whole on one computer (`GgufTensorMeta::runs_only_whole`).
    Gemma4,
    /// Microsoft Phi-3/3.5 — SuRoPE scaling, partial rotary embedding
    Phi3,
    /// Mistral (when explicitly tagged, most Mistral GGUFs use "llama" arch), and Mistral 3
    Mistral,
    /// StarCoder2
    Starcoder2,
    /// DeepSeek-V2/V3 — MoE + MLA
    DeepSeek2,
    /// GLM-4 — partial RoPE (half head dims), QKV biases, extreme GQA (2 KV heads)
    Glm4,
    /// GLM-4.5 / 4.5-Air / 4.6 (`glm4moe`) — GLM-4's attention with NEOX
    /// partial RoPE and optional per-head Q/K norms, a dense first layer, then
    /// sigmoid-routed experts chosen with a selection bias
    /// (`layers::MoeFfn::selection_bias`) plus a shared expert. Its
    /// `post_attention_norm` is the norm BEFORE the feed-forward
    /// (`split::loader::NormNames`). Refused until a real file's reply is
    /// checked ([`Self::is_supported`], #390).
    Glm4Moe,
    /// Llama 4 Scout/Maverick — iRoPE (NoPE every 4th layer) + MoE
    Llama4,
    /// Qwen 3.5 dense — hybrid attention + Gated Delta Network (SSM) layers
    Qwen35,
    /// Qwen 3.5 MoE — hybrid attention + SSM layers with mixture-of-experts FFN
    Qwen35Moe,
    /// Qwen3-Next (Qwen3-Coder-Next 80B-A3B) — Qwen 3.5 MoE's layers with the
    /// value heads grouped by key head and beta/alpha in one tensor (`ssm_ba`;
    /// `layers::ValueHeadOrder`), NEOX RoPE. Refused until a real file's reply
    /// is checked ([`Self::is_supported`], #390).
    Qwen3Next,
    /// OpenAI's gpt-oss (`gpt-oss`, llama.cpp `LLM_ARCH_OPENAI_MOE`): every
    /// layer routes 4 of its experts, whose stacks are MXFP4, through
    /// [`Activation::SwigluOai`]; attention sinks, biases on the attention
    /// output and on the router and expert stacks, a 128-position window on
    /// the even layers, NEOX RoPE with YaRN. Supported since its real-file
    /// check ([`Self::is_supported`], #390 item 2), on the processor and on a
    /// card (MXFP4 card kernels, the experts' biases after each stacked
    /// product, the sinks in the decode kernel's merge); its reply channels
    /// are read by `inference::harmony`.
    GptOss,
    /// Meta's Muse Glimmer (`muse-glimmer`, llama.cpp `muse-glimmer.cpp`), a
    /// dense 30B: Gemma's sandwich norms over a SwiGLU, per-head Q/K norms,
    /// and a sigmoid gate read off the layer's input on the attention's output
    /// (`layers::LayerWeights::attn_gate`). Three layers in four attend a
    /// 2,048-position window and turn by RoPE; every fourth attends everything
    /// and turns nothing. The embeddings pass an RMS norm with no weight, the
    /// logits a scale before their soft cap (`split::FamilyFigures`). Its
    /// replies name a recipient per message, read by `inference::harmony`.
    MuseGlimmer,
    /// Qwen4 (`qwen4exp`, llama.cpp `qwen4exp.cpp`): Qwen 3.5's hybrid with
    /// several residual streams mixed before each half of a layer in place of
    /// its norms (`residual_streams`), a sigmoid on the recurrent layers'
    /// output gate, a sparse index by which the attention layers choose what
    /// they read of a long conversation (`layers::KeyIndex`) and a table of word
    /// groups (`split::word_groups`, #788).
    Qwen4,
    /// Inkling 2 (`inkling2`, and `inkling2_loop`: Inkling-2-Mini, whose middle
    /// layers run three times over; llama.cpp `inkling2.cpp`,
    /// `inkling2-loop.cpp`): experts in every layer, each layer reading a mix of
    /// residual blocks, positions told by a learned bias in place of a rotation,
    /// short convolutions behind the keys, the values and both halves' outputs
    /// (`layers::inkling2`, #390). Runs whole on one computer.
    Inkling2,
    /// Liquid AI's LFM2 and LFM2.5 (`lfm2`, and `lfm2moe`: the 24B-A2B, routed experts
    /// from its third layer on; llama.cpp `lfm2.cpp`, `lfm-base.cpp`, one graph for both):
    /// three layers in four are a gated convolution over the last words
    /// (`layers::short_conv`) and attend nothing, the others plain attention with normed
    /// queries and keys. And LFM3 (`lfm3`; `lfm3.cpp`), the same with seven taps, a window on
    /// every other attending layer, a gate a head and a norm behind both halves of a layer.
    Lfm2,
    /// Tencent's Hunyuan (`hunyuan-dense`: Hunyuan 0.5B-7B Instruct, and the translation models
    /// Hunyuan-MT and Hy-MT; llama.cpp `hunyuan-dense.cpp`, which is `hunyuan-vl.cpp`'s graph):
    /// Qwen 3's layers, except that a head's queries and keys are normed AFTER they are turned
    /// (`layers::AfterRope::Weighted`).
    Hunyuan,
    /// Architecture not recognized — falls back to Llama-like behavior
    Unknown(String),
}

impl ModelArch {
    /// Detect architecture from GGUF `general.architecture` metadata string.
    pub fn from_gguf_arch(arch: &str) -> Self {
        match arch {
            // IBM Granite is Llama read with four multipliers (llama.cpp
            // `granite.cpp`, NORM RoPE): its attention scale is
            // `split::query_scale`'s, and a file with a part not read yet is
            // refused with it named (`gguf_meta::unbuilt_granite_part`).
            "llama" | "granite" => ModelArch::Llama,
            // The MoE members are the same layout with routed experts in place
            // of the feed-forward, which the loader finds per layer
            // (`split::loader::load_moe_ffn`).
            //
            // Qwen3-VL's language model (`qwen3vl`) is Qwen3's, tensor for
            // tensor (Qwen3VL-4B-Instruct's header, read 2026-11-02). Its two
            // extras act only on pictures: llama.cpp pads a text token's
            // embedding with zeros for the `n_deepstack_layers` image features
            // added after the first layers (`llama-graph.cpp`
            // `build_inp_embd`), and its IMROPE turns a text position, the
            // same in every section, as NEOX does. Its image reader
            // (`qwen3vl_merger`) is not read here, so a picture is refused by
            // name (`vision::load_from_mmproj_gguf`). Qwen2.5-VL's (`qwen2vl`)
            // is Qwen2's the same way (Qwen2.5-VL-3B-Instruct's header): no
            // deepstack, and its MROPE also turns a text position as NEOX does.
            "qwen2" | "qwen2vl" | "qwen3" | "qwen3vl" | "qwen2moe" | "qwen3moe" => ModelArch::Qwen2,
            "gemma" => ModelArch::Gemma,
            "gemma2" => ModelArch::Gemma2,
            "gemma3" => ModelArch::Gemma3,
            "gemma4" => ModelArch::Gemma4,
            "phi3" => ModelArch::Phi3,
            // Mistral 3 (`mistral3`: Ministral 3, Devstral Small 2) is the same layers (llama.cpp
            // `mistral3.cpp`, NORM RoPE). Its YaRN lifts nothing (`split::rope::LayerRope`) and
            // its queries grow with their place in the text (`layers::QueryScale::ByPlace`).
            "mistral" | "mistral3" => ModelArch::Mistral,
            "starcoder2" => ModelArch::Starcoder2,
            "deepseek2" => ModelArch::DeepSeek2,
            "glm4" => ModelArch::Glm4,
            "glm4moe" => ModelArch::Glm4Moe,
            "llama4" => ModelArch::Llama4,
            "qwen35" => ModelArch::Qwen35,
            "qwen35moe" | "qwen3_5moe" => ModelArch::Qwen35Moe,
            "qwen3next" => ModelArch::Qwen3Next,
            "qwen4exp" => ModelArch::Qwen4,
            "inkling2" | "inkling2_loop" => ModelArch::Inkling2,
            "lfm2" | "lfm2moe" | "lfm3" => ModelArch::Lfm2,
            "hunyuan-dense" => ModelArch::Hunyuan,
            "gpt-oss" => ModelArch::GptOss,
            "muse-glimmer" => ModelArch::MuseGlimmer,
            other => ModelArch::Unknown(other.to_string()),
        }
    }

    /// Whether this architecture uses contiguous RoPE (NeoX-style halves) vs
    /// interleaved (original GPT-J/LLaMA pairs). Matches llama.cpp's
    /// `LLAMA_ROPE_TYPE_NEOX` (contiguous) vs `LLAMA_ROPE_TYPE_NORM`
    /// (interleaved), as `llama_model_rope_type` assigns them.
    ///
    /// **Read off llama.cpp, arch by arch — never inferred.** GLM-4, Llama-4 and
    /// DeepSeek-2 are NORM there and were contiguous here, with tests asserting
    /// the wrong answer because they were written against this function rather
    /// than against the reference. On GLM-4 that rotated every position of every
    /// layer the wrong way: short replies survived and anything longer came
    /// apart — broken, repeating code where llama.cpp, on the same file and the
    /// same 25 prompt tokens, wrote a correct function (FUTURE_WORK #96). HF's
    /// own implementations agree: GLM's `rotate_half` is the interleaved
    /// `0::2`/`1::2` form, Llama-4 and DeepSeek-V2 rotate complex pairs.
    /// ⚠ Llama-4 and DeepSeek-2 are matched to the reference and NOT run here —
    /// no such model is on the test fleet.
    pub fn use_rope_contiguous(&self) -> bool {
        // Interleaved (NORM): Llama, Mistral, GLM-4, Llama-4, DeepSeek-2,
        // Muse Glimmer
        // Contiguous (NEOX): everything else
        !matches!(
            self,
            ModelArch::Llama
                | ModelArch::Mistral
                | ModelArch::Glm4
                | ModelArch::Llama4
                | ModelArch::DeepSeek2
                | ModelArch::MuseGlimmer
                | ModelArch::Unknown(_)
        )
    }

    /// Whether only the layers with a sliding window turn their queries and
    /// keys by position, the others leaving them as they are (llama.cpp:
    /// `rope_pattern = is_swa_impl`).
    pub(crate) fn turns_windowed_layers_only(&self) -> bool {
        matches!(self, ModelArch::MuseGlimmer)
    }

    /// Whether the norms of a head's queries and keys run after RoPE, where Qwen 3's and
    /// Gemma 3's run before it. The two differ by the norm's weights alone, which a rotation
    /// does not pass through.
    pub(crate) fn norms_heads_after_rope(&self) -> bool {
        matches!(self, ModelArch::Hunyuan)
    }

    /// The epsilon of the norms on a layer's attention and feed-forward
    /// outputs, where it is not the file's own (llama.cpp `muse-glimmer.cpp`,
    /// `post_norm_eps`).
    pub(crate) fn output_norm_eps(&self) -> Option<f64> {
        matches!(self, ModelArch::MuseGlimmer).then_some(1e-8)
    }

    /// Whether the embeddings pass an RMS norm with no weight before the first
    /// layer.
    pub(crate) fn norms_its_embeddings(&self) -> bool {
        matches!(self, ModelArch::MuseGlimmer)
    }

    /// Whether a card keeps this architecture's attention output and
    /// feed-forward down projections accumulating in f32 in a prompt pass,
    /// where every other quantized product accumulates in f16 (FUTURE_WORK
    /// #147; `layers::accumulate_output_projections_in_f32`).
    ///
    /// **Read off llama.cpp, arch by arch** (`src/llama-graph.cpp`, master
    /// 4b1a27f, 2026-09-25): `ggml_prec_set_acc(cur, GGML_PREC_F32)` on
    /// `ffn_down` and on `wo` for `LLM_ARCH_GLM4`, `GLM4_MOE` and `JAIS2` —
    /// "seem to have numerical issues with half-precision accumulators". Of
    /// those, GLM-4 and GLM-4.5 load here. GLM-4's two arms already differed
    /// more than any other family's in the 4K check (worst cosine between them
    /// 0.99956 against ≥ 0.99985).
    pub(crate) fn accumulates_outputs_in_f32(&self) -> bool {
        matches!(self, ModelArch::Glm4 | ModelArch::Glm4Moe)
    }

    /// Default activation function for this architecture's MLP.
    pub(crate) fn default_activation(&self) -> Activation {
        match self {
            ModelArch::Gemma
            | ModelArch::Gemma2
            | ModelArch::Gemma3
            | ModelArch::Gemma4
            | ModelArch::Starcoder2 => Activation::Gelu,
            ModelArch::GptOss => Activation::SwigluOai,
            ModelArch::Inkling2 => Activation::Situ,
            _ => Activation::SiLU,
        }
    }

    /// Whether this architecture scales its token embeddings by
    /// `sqrt(hidden)` on the way in, as every Gemma does (llama.cpp's
    /// `ggml_scale(inpL, sqrtf(n_embd))`). The name is historical: Gemma's
    /// `+1` norm offset is already in the file's weights (the converter adds
    /// it), so no norm reads this.
    pub fn use_gemma_norm(&self) -> bool {
        matches!(
            self,
            ModelArch::Gemma | ModelArch::Gemma2 | ModelArch::Gemma3 | ModelArch::Gemma4
        )
    }

    /// Whether a picture's rows see each other only in the layers with a
    /// sliding window, the others reading them in order: Gemma 4 (llama.cpp's
    /// `LLAMA_NON_CAUSAL_TYPE_SWA_ONLY`). Gemma 3 reads them so in every layer.
    pub fn reads_a_picture_both_ways_in_windowed_layers_only(&self) -> bool {
        matches!(self, ModelArch::Gemma4)
    }

    /// Whether this architecture is supported for split inference — what the
    /// loader accepts, what a shard download and auto-manage will fetch.
    ///
    /// **DeepSeek-2 is recognised, not supported** (FUTURE_WORK #116). No file
    /// llama.cpp's converter writes can load here: every one names its KV
    /// down-projection `attn_kv_a_mqa` (the loader asks for `attn_kv_a`); a
    /// V2-Lite layer has `attn_q` and no `attn_q_a` (the loader then asks for
    /// `attn_k`/`attn_v`); files since mid-2025 split `attn_kv_b` into
    /// `attn_k_b`/`attn_v_b`; and every DeepSeek-V2/V3 file uses YaRN with a
    /// `yarn_log_multiplier`, which the MLA branch's own RoPE table does not
    /// apply (`split::rope::RopeScaling` reads YaRN for the other families,
    /// #280). Checked 2026-09-25 against the real header of
    /// DeepSeek-Coder-V2-Lite-Instruct. Claiming it let a user, or auto-manage,
    /// fetch gigabytes of a model that then could not load.
    ///
    /// **Qwen 3.5 was refused the same way** until its loader was rewritten
    /// against llama.cpp and a real file (dense #117, 2026-10-06; the MoE
    /// `qwen35moe` #228 (1), 2026-10-11 — an unquantized real file matched
    /// llama.cpp's logits at every position, whole and split, and the popular
    /// 35B-A3B upload's header names the tensors the loader reads).
    ///
    /// **And StarCoder2** (FUTURE_WORK #118): it is a LayerNorm model — its
    /// files carry `attention.layer_norm_epsilon` and a bias on every norm, on
    /// `attn_output`, `ffn_up` and `ffn_down` (starcoder2-3b header, read
    /// 2026-09-25). The shared metadata parser REQUIRES
    /// `attention.layer_norm_rms_epsilon`, so no file gets past it, and the
    /// loader reads none of those biases and normalises by RMS.
    ///
    /// **Qwen3-Next waits for a real file** (#390): its loader matched
    /// llama.cpp on test files with Qwen3-Coder-Next's ratios
    /// (`examples/make_tiny_qwen3next_gguf.py`, both input layouts), but no
    /// real file's reply has been compared — the smallest this engine reads is
    /// tens of gigabytes — and a family is claimed only after that (#715).
    /// Until then it is refused like an unknown family unless the operator
    /// names it in `SWARMLLM_UNCHECKED_FAMILIES` (comma-separated
    /// `general.architecture` names): the switch the rig running that check
    /// sets. **GLM-4.5 (`glm4moe`) waits the same way**: its loader matched
    /// llama.cpp on test files with GLM-4.5-Air's ratios
    /// (`examples/make_tiny_glm4moe_gguf.py`); the smallest real file is
    /// ~45 GB.
    ///
    /// **gpt-oss passed its real-file check** (#390 item 2, 2026-11-02): on
    /// `gpt-oss-20b-MXFP4.gguf` its greedy replies are llama.cpp master's —
    /// one word for word, one for 102 tokens to a tie — and an exact float64
    /// forward over the file's own numbers (`examples/gptoss_exact_reference.py`)
    /// puts this engine as near as llama.cpp, nearer at the one position the
    /// two disagree on. Its reply channels are read (`inference::harmony`).
    ///
    /// **Muse Glimmer passed its own** (2026-12-27): on the real 30B at Q2_K
    /// its greedy replies are llama.cpp master's word for word (62 and 60
    /// tokens), and card, processor and llama.cpp stand equally far apart.
    ///
    /// **Qwen4 passed its own too** (#788, 2026-12-28): the real 35B-A3B at
    /// Q2_K stands as near llama.cpp as llama.cpp does to itself, on a short
    /// text and on one past the 2,048 positions its attention chooses from.
    ///
    /// **Inkling 2 passed its own** (2027-01-01): along llama.cpp's greedy
    /// replies to two prompts the real Mini at Q2_K chose its next word at
    /// every one of 96 places on the card, 95 on the processor (a tie), and it
    /// writes there faster than llama.cpp.
    ///
    /// **LFM2 passed its own** (2027-01-02): a real 1.2B's weights as plain half precision
    /// score on the card as llama.cpp's do, to six digits at 120 places of 120, and at
    /// Q4_K_M it stands as near that as llama.cpp's own Q4_K_M does. **LFM3 did too**: the real
    /// 1.7B in its makers' half precision chooses llama.cpp's next word at 600 places of 600.
    ///
    /// **Hunyuan passed its own** (2027-01-02): the real 1.8B and the translator Hy-MT2 1.8B, as
    /// plain half precision, choose llama.cpp's next word at 600 places of 600 of a long text, and
    /// at Q4_K_M both stand nearer that than llama.cpp's own Q4_K_M does.
    pub fn is_supported(&self) -> bool {
        !matches!(
            self,
            ModelArch::Unknown(_) | ModelArch::DeepSeek2 | ModelArch::Starcoder2
        ) && (!self.awaits_a_real_check() || unchecked_family_named(&self.to_string()))
    }

    /// A family whose loader matched llama.cpp on test files only — see
    /// [`Self::is_supported`].
    fn awaits_a_real_check(&self) -> bool {
        matches!(self, ModelArch::Qwen3Next | ModelArch::Glm4Moe)
    }

    /// Every architecture this build knows by name, `Unknown` aside — what
    /// [`Self::manifest_architecture_is_refused`] reads a manifest's coarse
    /// variant against.
    const NAMED: [ModelArch; 22] = [
        ModelArch::Llama,
        ModelArch::Qwen2,
        ModelArch::Gemma,
        ModelArch::Gemma2,
        ModelArch::Gemma3,
        ModelArch::Gemma4,
        ModelArch::Phi3,
        ModelArch::Mistral,
        ModelArch::Starcoder2,
        ModelArch::DeepSeek2,
        ModelArch::Glm4,
        ModelArch::Glm4Moe,
        ModelArch::Llama4,
        ModelArch::Qwen35,
        ModelArch::Qwen35Moe,
        ModelArch::Qwen3Next,
        ModelArch::GptOss,
        ModelArch::MuseGlimmer,
        ModelArch::Qwen4,
        ModelArch::Inkling2,
        ModelArch::Lfm2,
        ModelArch::Hunyuan,
    ];

    /// Does a manifest that says `arch` describe a model this build refuses?
    /// Only when every named architecture its (coarse) variant stands for is
    /// refused: `Qwen35` stands for Qwen 3.5 alone, while `Llama` also stands
    /// for StarCoder2 and DeepSeek-2 beside the families that run, so it is
    /// never refused on the manifest's word.
    ///
    /// For `/v1/models`, which used to list a Qwen 3.5 model two peers held
    /// parts of while every request for it was a 400 (FUTURE_WORK #117) —
    /// `SharedState::refused_model` knows only once the model's header
    /// is here, i.e. after someone had tried it. Follows [`Self::is_supported`],
    /// so admitting an architecture lists its models again with no edit here.
    pub fn manifest_architecture_is_refused(arch: &crate::types::ModelArchitecture) -> bool {
        Self::refused_by(arch, Self::is_supported)
    }

    /// [`Self::manifest_architecture_is_refused`] under a given answer to
    /// "does this family run" — so the test can plant a refusal now that every
    /// variant with a family of its own runs (Qwen 3.5's MoE since #228 (1)).
    fn refused_by(
        arch: &crate::types::ModelArchitecture,
        supported: impl Fn(&ModelArch) -> bool,
    ) -> bool {
        let variant = std::mem::discriminant(arch);
        let mut named = Self::NAMED
            .iter()
            .filter(|a| std::mem::discriminant(&a.to_manifest_architecture()) == variant)
            .peekable();
        named.peek().is_some() && named.all(|a| !supported(a))
    }

    /// List of GGUF architecture strings supported by the split inference engine.
    pub fn supported_list() -> &'static [&'static str] {
        &[
            "llama",
            "granite",
            "qwen2",
            "qwen2vl",
            "qwen3",
            "qwen3vl",
            "qwen2moe",
            "qwen3moe",
            "gemma",
            "gemma2",
            "gemma3",
            "gemma4",
            "phi3",
            "mistral",
            "mistral3",
            "glm4",
            "llama4",
            "qwen35",
            "qwen35moe",
            "gpt-oss",
            "muse-glimmer",
            "qwen4exp",
            "inkling2",
            "inkling2_loop",
            "lfm2",
            "lfm2moe",
            "lfm3",
            "hunyuan-dense",
        ]
    }

    /// Whether this architecture uses hybrid attention + SSM (Gated Delta Network) layers.
    pub fn is_hybrid_ssm(&self) -> bool {
        matches!(
            self,
            ModelArch::Qwen35 | ModelArch::Qwen35Moe | ModelArch::Qwen3Next | ModelArch::Qwen4
        )
    }

    /// Whether a conversation keeps more than its attention caches: a recurrent
    /// layer's state ([`Self::is_hybrid_ssm`]), or the last words' inputs of
    /// Inkling 2's and LFM2's convolutions. Taken back only into the last check
    /// (`layers::SsmState::rewind_to`).
    pub fn keeps_state_beside_its_caches(&self) -> bool {
        self.is_hybrid_ssm() || matches!(self, ModelArch::Inkling2 | ModelArch::Lfm2)
    }

    /// Whether a split of this family is sent trees of guesses (#134): plain
    /// attention on every layer, over a full cache or a sliding window
    /// ([`Self::attends_a_sliding_window`], #753). An allowlist, so a new
    /// family checks chains until someone has run a tree on it. DeepSeek-2
    /// attends with MLA, Qwen 3.5 keeps a recurrent state, Llama 4 skips RoPE
    /// on some layers and Starcoder2 declares a window this engine does not
    /// read. Each worker asks its own layers too
    /// (`SplitModel::draft_tree_refusal`), which is the answer that holds; a
    /// model whose last layers share a cache (Gemma 4 E2B/E4B) reads none
    /// (`GgufTensorMeta::reads_draft_trees`).
    pub fn reads_draft_trees(&self) -> bool {
        self.attends_a_sliding_window()
            || matches!(
                self,
                ModelArch::Llama
                    | ModelArch::Qwen2
                    | ModelArch::Phi3
                    | ModelArch::Mistral
                    | ModelArch::Glm4
            )
    }

    /// Whether some of this family's layers attend a sliding window
    /// (`split::SlidingWindow::read`'s families). A tree of guesses then asks a
    /// peer for more ([`Self::windowed_tree_features`]).
    pub fn attends_a_sliding_window(&self) -> bool {
        matches!(
            self,
            ModelArch::Gemma2
                | ModelArch::Gemma3
                | ModelArch::Gemma4
                | ModelArch::GptOss
                | ModelArch::MuseGlimmer
        )
    }

    /// What a PEER must advertise beside `features::DRAFT_TREES` before it is
    /// sent any tree of guesses for this family: `WINDOWED_TREES` where layers
    /// attend a sliding window (a build before it refuses the tree), nothing
    /// for the others.
    pub fn windowed_tree_features(&self) -> u64 {
        if self.attends_a_sliding_window() {
            swarmllm_types::node::features::WINDOWED_TREES
        } else {
            0
        }
    }

    /// Do this family's hidden-state rows leave a worker as 8-bit FLOATS
    /// (`quant::float8`, FUTURE_WORK #757) and not as Q8_0? The families whose
    /// quiet channels Q8_0 erases, measured with
    /// `examples/activation_width_probe.rs`; never one `quant::rotated` narrows.
    pub fn rows_cross_as_floats(&self) -> bool {
        matches!(self, ModelArch::Gemma3 | ModelArch::Gemma4)
    }

    /// Whether this family reads chains of guesses only, though its recurrent
    /// layers could take a tree: Qwen4's first layers read the words before a
    /// row, and its attention chooses positions by a row's place in the text
    /// (`layers::KeyIndex`), and LFM2's convolutions read the words before a row.
    /// Asked before a recurrent model's tree flows.
    pub fn reads_chains_only(&self) -> bool {
        matches!(self, ModelArch::Qwen4 | ModelArch::Lfm2)
    }

    /// What every PEER segment of a split must advertise to be sent a BLOCK
    /// drafter's tree of guesses (#437) for this family — `None` where its
    /// layers check chains only: [`Self::reads_draft_trees`]' families and
    /// Qwen 3.5/3.6, whose recurrent layers read each row from its parent's
    /// state. `features::BLOCK_TREES` beside `features::DRAFT_TREES` for
    /// every one of them: a segment must also answer the drafter's rows for
    /// a tree, which no release before it did. Only a check: the block
    /// drafter grows its tree from its own marginals, never by reading one,
    /// so DSD's rule (target AND drafter read trees) stays
    /// [`Self::reads_draft_trees`]. This node's own segments are this build;
    /// each worker's `SplitModel::draft_tree_refusal` is the answer that
    /// holds.
    pub fn block_tree_features(&self) -> Option<u64> {
        use swarmllm_types::node::features;
        (self.reads_draft_trees() || matches!(self, ModelArch::Qwen35 | ModelArch::Qwen35Moe))
            .then_some(
                features::DRAFT_TREES | features::BLOCK_TREES | self.windowed_tree_features(),
            )
    }

    /// The rows a tree of guesses may have in one forward of this family, the
    /// words read again and the check's own last word among them. A recurrent
    /// layer takes back no more than it keeps (`SsmState::MOST_ROWS_KEPT`) and
    /// refuses a wider tree, which ends the reply: whoever makes the guesses —
    /// a drafter, a copy, the split's far end — is held to it where the check
    /// is cut (`dsd_tree::TreeRounds::check`).
    pub(crate) fn most_tree_rows(&self) -> usize {
        if matches!(self, Self::Qwen35 | Self::Qwen35Moe) {
            crate::inference::layers::SsmState::MOST_ROWS_KEPT
        } else {
            crate::inference::draft_tree::MAX_TREE_ROWS
        }
    }

    /// Map to the coarser `ModelArchitecture` variant used by `ModelManifest`.
    ///
    /// Most arches share the standard llama-compatible manifest layout, so they
    /// collapse to `Llama`. Only arches with distinct manifest handling (Qwen2,
    /// Qwen35, Qwen35Moe, Mistral, Phi) get their own variants. Unknown archs
    /// default to Llama — callers that want to log a warning should do so.
    pub fn to_manifest_architecture(&self) -> crate::types::ModelArchitecture {
        use crate::types::ModelArchitecture;
        match self {
            Self::Qwen2 => ModelArchitecture::Qwen2,
            Self::Qwen35 => ModelArchitecture::Qwen35,
            Self::Qwen35Moe | Self::Qwen3Next | Self::Qwen4 => ModelArchitecture::Qwen35Moe {
                num_experts: 0,
                experts_per_token: 0,
            },
            Self::Mistral => ModelArchitecture::Mistral,
            Self::Phi3 => ModelArchitecture::Phi,
            Self::Llama
            | Self::Gemma
            | Self::Gemma2
            | Self::Gemma3
            | Self::Gemma4
            | Self::Starcoder2
            | Self::DeepSeek2
            | Self::Glm4
            | Self::Glm4Moe
            | Self::Llama4
            | Self::GptOss
            | Self::MuseGlimmer
            | Self::Inkling2
            | Self::Lfm2
            | Self::Hunyuan
            | Self::Unknown(_) => ModelArchitecture::Llama,
        }
    }
}

impl std::fmt::Display for ModelArch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ModelArch::Llama => write!(f, "llama"),
            ModelArch::Qwen2 => write!(f, "qwen2"),
            ModelArch::Gemma => write!(f, "gemma"),
            ModelArch::Gemma2 => write!(f, "gemma2"),
            ModelArch::Gemma3 => write!(f, "gemma3"),
            ModelArch::Gemma4 => write!(f, "gemma4"),
            ModelArch::Phi3 => write!(f, "phi3"),
            ModelArch::Mistral => write!(f, "mistral"),
            ModelArch::Starcoder2 => write!(f, "starcoder2"),
            ModelArch::DeepSeek2 => write!(f, "deepseek2"),
            ModelArch::Glm4 => write!(f, "glm4"),
            ModelArch::Glm4Moe => write!(f, "glm4moe"),
            ModelArch::Llama4 => write!(f, "llama4"),
            ModelArch::Qwen35 => write!(f, "qwen35"),
            ModelArch::Qwen35Moe => write!(f, "qwen35moe"),
            ModelArch::Qwen3Next => write!(f, "qwen3next"),
            ModelArch::GptOss => write!(f, "gpt-oss"),
            ModelArch::MuseGlimmer => write!(f, "muse-glimmer"),
            ModelArch::Qwen4 => write!(f, "qwen4exp"),
            ModelArch::Inkling2 => write!(f, "inkling2"),
            ModelArch::Lfm2 => write!(f, "lfm2"),
            ModelArch::Hunyuan => write!(f, "hunyuan-dense"),
            ModelArch::Unknown(s) => write!(f, "{s}"),
        }
    }
}

/// Whether the operator named `family` in `SWARMLLM_UNCHECKED_FAMILIES`
/// (comma-separated `general.architecture` names, read once) — the switch that
/// loads a family awaiting its real-file check ([`ModelArch::is_supported`]).
fn unchecked_family_named(family: &str) -> bool {
    #[cfg(test)]
    if UNCHECKED_LOAD_HERE.get() {
        return true;
    }
    static NAMED: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    NAMED
        .get_or_init(|| {
            std::env::var("SWARMLLM_UNCHECKED_FAMILIES")
                .unwrap_or_default()
                .split(',')
                .map(|name| name.trim().to_ascii_lowercase())
                .filter(|name| !name.is_empty())
                .collect()
        })
        .iter()
        .any(|name| name == family)
}

#[cfg(test)]
thread_local! {
    static UNCHECKED_LOAD_HERE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Lets a family awaiting its real-file check load on this thread, as the
/// switch does for a whole process, until the answer is dropped.
#[cfg(test)]
pub(crate) fn unchecked_families_load_here() -> impl Drop {
    struct Until(bool);
    impl Drop for Until {
        fn drop(&mut self) {
            UNCHECKED_LOAD_HERE.set(self.0);
        }
    }
    Until(UNCHECKED_LOAD_HERE.replace(true))
}

/// Activation function used in the MLP/FFN.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Activation {
    /// SiLU / Swish — used by Llama, Qwen2, Mistral, Phi-3
    SiLU,
    /// Gelu — used by Gemma, Gemma 2, Gemma 3, Gemma 4
    Gelu,
    /// gpt-oss's clamped SwiGLU (llama.cpp `ggml_swiglu_oai`, α 1.702, limit
    /// 7): the gate clamped from above, `up` both ways and lifted by one —
    /// [`crate::inference::fast_math::swiglu_oai_mul`]. A gated activation
    /// only: llama.cpp aborts without a gate, and so does this engine.
    SwigluOai,
    /// Inkling 2's: a SiLU gate and an `up` that both level off
    /// ([`crate::inference::fast_math::situ_mul`]). A gated activation only.
    Situ,
}

#[cfg(test)]
mod tests {
    use super::ModelArch;
    use crate::types::ModelArchitecture;

    /// What a block drafter's tree needs of every peer segment (#437): both
    /// bits for a full-cache family AND for Qwen 3.5/3.6 — a released peer
    /// advertising `DRAFT_TREES` answers a tree with no rows — the windowed
    /// trees' bit beside them for a family with a sliding window (#753),
    /// nothing for an MLA one, and DSD's own rule is not widened.
    #[test]
    fn a_block_tree_asks_each_family_for_what_its_layers_need() {
        use swarmllm_types::node::features::{BLOCK_TREES, DRAFT_TREES, WINDOWED_TREES};
        let both = Some(DRAFT_TREES | BLOCK_TREES);
        assert_eq!(ModelArch::Llama.block_tree_features(), both);
        for qwen35 in [ModelArch::Qwen35, ModelArch::Qwen35Moe] {
            assert_eq!(qwen35.block_tree_features(), both);
            assert!(!qwen35.reads_draft_trees());
        }
        for windowed in ["gemma2", "gemma3", "gemma4", "gpt-oss"] {
            let arch = ModelArch::from_gguf_arch(windowed);
            assert_eq!(
                arch.block_tree_features(),
                Some(DRAFT_TREES | BLOCK_TREES | WINDOWED_TREES),
                "{windowed}"
            );
            assert_eq!(arch.windowed_tree_features(), WINDOWED_TREES);
        }
        assert_eq!(ModelArch::Llama.windowed_tree_features(), 0);
        assert_eq!(ModelArch::DeepSeek2.block_tree_features(), None);
        assert_eq!(ModelArch::Qwen3Next.block_tree_features(), None);
    }

    /// The families whose heads are normed after they are turned: Hunyuan's alone. Read the other
    /// way the real 1.8B still loads and answers, its scores six times as far from llama.cpp's.
    #[test]
    fn hunyuans_heads_alone_are_normed_after_they_are_turned() {
        assert!(ModelArch::from_gguf_arch("hunyuan-dense").norms_heads_after_rope());
        let named = ModelArch::NAMED
            .iter()
            .filter(|a| a.norms_heads_after_rope());
        assert_eq!(named.count(), 1);
    }

    /// `NAMED` lists every variant: adding one breaks this match until it has
    /// a slot, and the slot must be its place in `NAMED`.
    #[test]
    fn every_named_architecture_is_listed() {
        fn slot(a: &ModelArch) -> Option<usize> {
            match a {
                ModelArch::Llama => Some(0),
                ModelArch::Qwen2 => Some(1),
                ModelArch::Gemma => Some(2),
                ModelArch::Gemma2 => Some(3),
                ModelArch::Gemma3 => Some(4),
                ModelArch::Gemma4 => Some(5),
                ModelArch::Phi3 => Some(6),
                ModelArch::Mistral => Some(7),
                ModelArch::Starcoder2 => Some(8),
                ModelArch::DeepSeek2 => Some(9),
                ModelArch::Glm4 => Some(10),
                ModelArch::Glm4Moe => Some(11),
                ModelArch::Llama4 => Some(12),
                ModelArch::Qwen35 => Some(13),
                ModelArch::Qwen35Moe => Some(14),
                ModelArch::Qwen3Next => Some(15),
                ModelArch::GptOss => Some(16),
                ModelArch::MuseGlimmer => Some(17),
                ModelArch::Qwen4 => Some(18),
                ModelArch::Inkling2 => Some(19),
                ModelArch::Lfm2 => Some(20),
                ModelArch::Hunyuan => Some(21),
                ModelArch::Unknown(_) => None,
            }
        }
        for (i, a) in ModelArch::NAMED.iter().enumerate() {
            assert_eq!(slot(a), Some(i), "{a} is out of place in NAMED");
        }
    }

    /// A manifest says which family a model is; one that only a refused
    /// family can be is not offered as a model (#117). Dense Qwen 3.5 runs
    /// since #117 and its mixture-of-experts sibling since #228 (1), so every
    /// variant runs today; the refusal itself is checked with one planted.
    #[test]
    fn a_manifest_only_a_refused_family_can_be_is_refused() {
        let moe = ModelArchitecture::Qwen35Moe {
            num_experts: 128,
            experts_per_token: 8,
        };
        for runs in [
            moe.clone(),
            ModelArchitecture::Llama,
            ModelArchitecture::Qwen2,
            ModelArchitecture::Qwen35,
            ModelArchitecture::Mistral,
            ModelArchitecture::Phi,
        ] {
            assert!(
                !ModelArch::manifest_architecture_is_refused(&runs),
                "{runs:?} stands for a family that runs"
            );
        }
        // Planted: both families the MoE variant stands for refused (Qwen 3.5's
        // and Qwen4's), everything else as this build answers.
        let refuse_moe = |a: &ModelArch| {
            !matches!(a, ModelArch::Qwen35Moe | ModelArch::Qwen4) && a.is_supported()
        };
        assert!(ModelArch::refused_by(&moe, refuse_moe));
        assert!(!ModelArch::refused_by(
            &ModelArchitecture::Qwen35,
            refuse_moe
        ));
        // `Llama` also stands for families that run, so refusing one of the
        // families it covers (DeepSeek-2, StarCoder2 are) never hides it.
        assert!(!ModelArch::refused_by(
            &ModelArchitecture::Llama,
            ModelArch::is_supported
        ));
        // A variant no named family maps to says nothing either way.
        assert!(!ModelArch::manifest_architecture_is_refused(
            &ModelArchitecture::Glm4
        ));
    }
}
