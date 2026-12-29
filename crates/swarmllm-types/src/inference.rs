//! Inference request, pipeline/TP types, and layer forward/result messages.

use serde::{Deserialize, Serialize};

use crate::credits::PriorityTier;
use crate::ids::{ModelId, NodeId, ShardId};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InferenceRequest {
    pub id: uuid::Uuid,
    pub model_id: ModelId,
    pub messages: Vec<ChatMessage>,
    pub sampling_params: SamplingParams,
    pub stream: bool,
    pub requester: NodeId,
    pub priority: PriorityTier,
    pub created_at: chrono::DateTime<chrono::Utc>,
    /// Optional session ID for multi-turn KV-cache reuse.
    /// When provided, the router attempts to reuse cached KV state from a
    /// previous turn that shares the same prompt prefix, skipping redundant
    /// prefill and setting `start_pos` to the cached token count.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    /// Optional LoRA adapter ID for per-request fine-tuned inference.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lora_adapter: Option<String>,
    /// Tool definitions the caller supplied, in OpenAI's
    /// `{"type": "function", "function": {...}}` shape — which is also the
    /// shape HuggingFace chat templates expect their `tools` variable in, so
    /// it is carried through to the renderer unchanged.
    ///
    /// Kept BESIDE `messages` rather than flattened into a system message,
    /// because whether a model wants its tools described in prose or rendered
    /// by its own template is a question only the template can answer, and the
    /// template is not known here. `None` and `Some([])` both mean "no tools";
    /// a caller whose `tool_choice` forbids tool use sends `None`.
    ///
    /// Additive over the wire (`#[serde(default)]`), so a node on an older
    /// build simply does not see it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<serde_json::Value>>,
    /// The caller's chat-template variables ([`TemplateVars`], #391) —
    /// rendered with the conversation on every path, so carried wherever
    /// `messages` and `tools` are. Additive over the wire, like `tools`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub template_vars: Option<TemplateVars>,
    /// Optional cancellation flag. The router/pipeline checks this between
    /// per-token forward calls; flipping it to `true` causes the loop to
    /// stop with `finish_reason = "stop"` on the next iteration. Set by
    /// `api::submit_to_router` when its caller stops waiting (it makes the
    /// flag if a request has none), by the streaming surfaces when their
    /// client leaves, and by the `/v1/responses/{id}/cancel` handler.
    /// Skipped over the wire — only the originating node observes it.
    #[serde(skip)]
    pub cancel: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    /// A caller's instruction to plan this request as though the swarm's
    /// holdings were different — see [`RoutePlanOverride`].
    ///
    /// Skipped over the wire for the same reason as `cancel`: it is an
    /// instruction to THIS node's scheduler about its own candidate set, and a
    /// peer that received it would have nothing to do with it. Being
    /// `#[serde(skip)]` it is not a protocol change and needs no feature bit.
    #[serde(skip)]
    pub route_override: Option<RoutePlanOverride>,
    /// The reply so far, when this request is a CONTINUATION of one whose
    /// machine failed mid-stream: the executor renders the prompt as usual and
    /// appends this, inside the assistant turn, so the model goes on from where
    /// the reader's stream stopped (FUTURE_WORK #236, the mid-reply
    /// continuation plan). Local only, like `route_override`: never a protocol
    /// change.
    #[serde(skip)]
    pub continuation: Option<ReplyContinuation>,
    /// Whether the CALLER asked for this request to stay on this computer
    /// (FUTURE_WORK #251 (2b)) — beside the owner's per-model setting and
    /// private mode, never instead of them: whichever is strictest decides.
    /// Local only, like `route_override`: a request kept here never reaches a
    /// peer, so no peer is ever told.
    #[serde(skip)]
    pub keep: KeepAsked,
    /// Whether this node's OWNER asked for this reply — the one reading of
    /// "may it copy from, and be kept with, the owner's earlier replies"
    /// (FUTURE_WORK #337). Local only, like `keep`: a request that arrived
    /// over the network deserializes as [`RequestedBy::NotTheOwner`], which
    /// is the safe answer — a request wrongly called "not the owner's" only
    /// copies less.
    #[serde(skip)]
    pub requested_by: RequestedBy,
}

/// Who a request is answered for (#337): the owner — a caller holding this
/// node's API key, directly — or anyone else. There is one key per node, and
/// whoever holds it can already read every reply the node keeps (the
/// Responses API's stored responses), so the key is the boundary.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RequestedBy {
    /// A caller holding this node's key, on this node's own API — not a pool
    /// member's forward (`x-swarm-forwarded`), not a peer's hand-off.
    Owner,
    /// A peer, a pool member's forward, or anything not known to be the owner.
    #[default]
    NotTheOwner,
}

/// A caller's instruction about where ONE request may run (#251 (2b)).
///
/// There is no value that loosens anything: a request that does not ask is
/// placed by the node's own settings, exactly as before.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KeepAsked {
    /// The caller said nothing (or `false`): the node's settings decide.
    #[default]
    Unasked,
    /// Run it on this computer or refuse it — no peer, no pool device, no
    /// cloud provider, and nothing of its prompt shared.
    OnThisComputer,
}

impl KeepAsked {
    /// From a flag that says whether the request is kept here — the shape it
    /// crosses the worker's IPC in.
    pub fn kept_if(kept: bool) -> Self {
        if kept {
            Self::OnThisComputer
        } else {
            Self::Unasked
        }
    }

    /// Whether the request is kept on this computer.
    pub fn is_kept(self) -> bool {
        self == Self::OnThisComputer
    }
}

/// What a continued request has already sent its reader.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ReplyContinuation {
    /// The raw text streamed so far, exactly as the reader received it.
    pub text: String,
    /// How many text events carried it — the tokens already generated, as
    /// near as the stream can say (an event is one token on every path).
    pub tokens: u32,
}

impl InferenceRequest {
    /// Create an inference request originating from the local API (not a network peer).
    ///
    /// `tools` is a required parameter with no shorter form that omits it. A
    /// convenience wrapper passing `None` is exactly how a request loses the
    /// context that made it correct — see `chat_template::build_prompt`, which
    /// carries the same note for the same reason. `keep` is required for the
    /// same reason: a caller's instruction to keep a request on this computer
    /// is exactly the context a shorter form would lose (#251 (2b)), and
    /// `requested_by` for the same reason (#337), and `template_vars` (#391:
    /// a caller who turned thinking off).
    #[allow(clippy::too_many_arguments)]
    pub fn local(
        model_id: ModelId,
        messages: Vec<ChatMessage>,
        sampling_params: SamplingParams,
        stream: bool,
        session_id: Option<String>,
        lora_adapter: Option<String>,
        tools: Option<Vec<serde_json::Value>>,
        template_vars: Option<TemplateVars>,
        keep: KeepAsked,
        requested_by: RequestedBy,
    ) -> Self {
        Self {
            id: uuid::Uuid::new_v4(),
            model_id,
            messages,
            sampling_params,
            stream,
            requester: NodeId([0u8; 32]),
            priority: PriorityTier::Silver,
            created_at: chrono::Utc::now(),
            session_id,
            lora_adapter,
            tools,
            template_vars,
            cancel: None,
            route_override: None,
            continuation: None,
            keep,
            requested_by,
        }
    }

    /// True iff the request has been cancelled (cancel flag flipped to true).
    pub fn is_cancelled(&self) -> bool {
        self.cancel
            .as_ref()
            .map(|c| c.load(std::sync::atomic::Ordering::Relaxed))
            .unwrap_or(false)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: Role,
    pub content: String,
    /// Decoded image data for VLM inference (not serialized over the wire — populated
    /// by the API layer after parsing OpenAI-format image_url content parts).
    #[serde(skip)]
    pub images: Vec<ImageData>,
    /// The calls an assistant turn made, or the call a tool turn answers —
    /// flattened, so a chat template reads `message.tool_calls` /
    /// `message.tool_call_id` where HuggingFace's chat format puts them.
    #[serde(flatten)]
    pub tool: ToolTurn,
}

/// The tool side of one conversation turn (#283). Empty on every other turn,
/// and then absent from the JSON: a peer that predates it reads the turn it
/// always read, and a template sees no key it did not see before.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ToolTurn {
    /// An assistant turn's calls, in order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCallTurn>,
    /// A tool turn: the id of the call it answers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// A tool turn: the tool's name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

/// One call an assistant turn made, in the chat format templates are written
/// against: `{id, type: "function", function: {name, arguments}}`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolCallTurn {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: ToolCallFunction,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolCallFunction {
    pub name: String,
    /// The arguments as the OBJECT they spell. Templates iterate them
    /// (`arguments.items()`, Gemma 4's `dictsort`) or `tojson` them, and JSON
    /// text — OpenAI's wire form — double-encodes under `tojson`; vLLM parses
    /// them before rendering for the same reason. Text that is not an object
    /// stays text.
    pub arguments: serde_json::Value,
}

impl ToolCallTurn {
    /// A function call whose arguments arrive as JSON text.
    pub fn function(id: String, name: String, arguments: &str) -> Self {
        let arguments = match serde_json::from_str::<serde_json::Value>(arguments) {
            Ok(object @ serde_json::Value::Object(_)) => object,
            _ => serde_json::Value::String(arguments.to_string()),
        };
        Self {
            id,
            kind: "function".to_string(),
            function: ToolCallFunction { name, arguments },
        }
    }
}

/// Decoded image ready for vision encoder processing.
#[derive(Clone, Debug)]
pub struct ImageData {
    /// Raw RGB pixel data (H*W*3 bytes, row-major).
    pub rgb_bytes: Vec<u8>,
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// The picture as the model takes it (`vision::wire_payload`), where another
    /// computer read it and sent that in place of the pixels ([`PictureRows`]):
    /// there is nothing left to read, and no pixels to read it from.
    pub rows: Option<std::sync::Arc<Vec<u8>>>,
}

/// One picture of a conversation handed to the computer that leads it (#741), as
/// the asker already had it read: the rows the model takes, base64 in this JSON
/// message. `turn` is the message it belongs to; a turn's pictures come in order.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct PictureRows {
    pub turn: u32,
    pub rows: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    /// `developer` is OpenAI's newer name for it (field report 2026-12-18: a
    /// 400 on chat completions while `/v1/responses` took it); read only,
    /// always written `system`.
    #[serde(alias = "developer")]
    System,
    User,
    Assistant,
    Tool,
}

/// How many tokens a reply may use when the caller named no budget of its own:
/// what the model's context leaves, up to this — the most any caller may ask
/// (`api::DEFAULT_MAX_TOKENS`). A ceiling, never a demand: the serving node
/// lowers it to the room its window leaves (`resolve_max_new_tokens`), and a
/// split's reply ends at the window with `finish_reason: "length"`. vLLM
/// defaults a missing `max_tokens` to `max_model_len - prompt_tokens`;
/// llama.cpp's server (`n_predict = -1`) and Ollama run to the end of the text
/// or the context. It was 2048 until 2026-12-12, against vLLM's KV
/// over-reservation (verl#5504) — which no longer binds here, since a reply
/// reserves at most one growth quantum whatever its budget
/// (`reply_reserve_positions`) — and a reasoning model asked with no budget,
/// as the dashboard asks, could think through all 2048 and answer nothing.
pub const DEFAULT_REPLY_BUDGET: u32 = 32_768;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    /// Upper bound on generated tokens. ALWAYS a concrete number on the wire,
    /// so a peer that predates `max_tokens_explicit` reads exactly what it
    /// reads today.
    pub max_tokens: u32,
    /// Did `max_tokens` come from the CALLER, or is it our own fallback?
    ///
    /// The serving node resolves a non-explicit budget against the model's real
    /// context window (`model_worker::resolve_max_new_tokens`), because the
    /// effective window is a LOAD-time property — the GGUF's `context_length`
    /// after `effective_context_length`, `MAX_SEQ_LEN_OVERRIDE` and the memory
    /// budget have had their say — so no coordinator can know it before
    /// dispatch. Without the distinction a flat fallback is checked against a
    /// window it was never chosen for: every model with a 2048-token context
    /// refused EVERY non-empty prompt, TinyLlama-1.1B included (report #001).
    ///
    /// `#[serde(default)]` = `false`, which is deliberate in both directions:
    /// an older peer omits the field and we read "not explicit", so its request
    /// is clamped rather than refused — more permissive, never less. Going the
    /// other way an older peer ignores the unknown field and acts on
    /// `max_tokens` alone, exactly as it does today. No message becomes
    /// undecodable either way, so this needs no `features` bit and does NOT
    /// bump `PROTOCOL_VERSION` — see `.claude/rules/architecture.md`
    /// § "Additive Protocol Evolution".
    #[serde(default)]
    pub max_tokens_explicit: bool,
    #[serde(default)]
    pub stop: Vec<String>,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    /// Whether to return log probabilities for sampled tokens.
    #[serde(default)]
    pub logprobs: bool,
    /// Number of top log probabilities to return per token (0-20).
    #[serde(default)]
    pub top_logprobs: u32,
    /// The JSON the caller asked the reply to be (#336) — OpenAI's
    /// `response_format`, the Responses API's `text.format` — held at every
    /// draw where a worker on this node runs the whole model.
    ///
    /// Here, beside the rest of how a token is drawn, because a grammar IS a
    /// rule about the draw: vLLM carries it the same way
    /// (`SamplingParams.structured_outputs`), and every path that already
    /// hands a request's sampling to a worker carries it without a second
    /// argument to forget. Skipped over the wire — a peer is not told it in
    /// this first step, so no message changes and nothing needs a feature bit;
    /// the worker's own IPC carries it beside (`IpcGenerate::grammar`), which
    /// is why it is an `Arc`: cloned per request, never per token.
    #[serde(skip)]
    pub reply_grammar: Option<std::sync::Arc<ReplyGrammar>>,
    /// Anthropic's `thinking.budget_tokens` (#587): at most this many tokens
    /// of the reply's scratchpad, then its closer is written for the model and
    /// the answer runs — held, like [`Self::reply_grammar`], at every draw
    /// where a worker on this node runs the whole model
    /// (`inference::scratchpad_budget`). Set at the door only where it binds
    /// (below `max_tokens`). Skipped over the wire for the same reason as the
    /// grammar: no peer is told it, so no message changes; the worker's IPC
    /// carries it beside (`IpcGenerate::scratchpad_budget`).
    #[serde(skip)]
    pub scratchpad_budget: Option<u32>,
    /// vLLM's `min_p`: a token is drawn only if its probability, at the
    /// request's temperature, is at least this fraction of the likeliest
    /// token's. `0.0` (the default) keeps every token. This and the two fields
    /// below are the EXTRAS ([`SamplingParams::carries_extras`]):
    /// `#[serde(default)]` so an older peer's JSON reads as before, and sent on
    /// a forward only to a peer advertising `features::SAMPLING_EXTRAS` (field
    /// report 2026-12-11: the OpenAI door accepted `top_k`, `min_p`,
    /// `repetition_penalty` and `seed` and applied none of them).
    #[serde(default)]
    pub min_p: f32,
    /// vLLM's and Hugging Face's `repetition_penalty` (CTRL, Keskar et al.
    /// 2019; llama.cpp's `repeat_penalty`): a token already in the reply has
    /// its score divided by this where positive, multiplied where not. `1.0`
    /// (the default) changes nothing. Counted over the reply, as this server's
    /// frequency and presence penalties are; vLLM counts the prompt too.
    #[serde(default = "neutral_repetition_penalty")]
    pub repetition_penalty: f32,
    /// The caller's `seed`: every draw of the reply takes its noise from a
    /// counter-based stream keyed by this and the token's place in the reply
    /// (`inference::coupled_noise`), so the same seed, prompt and computers
    /// write the same reply — with or without speculation. Best effort, as
    /// OpenAI's own `seed` is: another computer's arithmetic can move a score.
    #[serde(default)]
    pub seed: Option<u64>,
}

fn neutral_repetition_penalty() -> f32 {
    1.0
}

impl SamplingParams {
    /// Is every draw of this reply held — to a grammar (#336) or to a
    /// scratchpad budget (#587)? Such a reply is drawn only through its
    /// `HeldReply`: SWIFT, whose drafts are drawn without it, stands aside.
    pub fn holds_the_draw(&self) -> bool {
        self.reply_grammar.is_some() || self.scratchpad_budget.is_some()
    }

    /// Does this request ask for anything only a peer advertising
    /// `features::SAMPLING_EXTRAS` applies — `min_p`, `repetition_penalty`
    /// or `seed` away from their neutral values?
    pub fn carries_extras(&self) -> bool {
        self.min_p > 0.0 || self.repetition_penalty != 1.0 || self.seed.is_some()
    }

    /// The same parameters with the extras at their neutral values — what a
    /// peer that cannot read them is sent.
    pub fn without_extras(&self) -> Self {
        Self {
            min_p: 0.0,
            repetition_penalty: 1.0,
            seed: None,
            ..self.clone()
        }
    }
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_p: 0.9,
            top_k: 40,
            max_tokens: DEFAULT_REPLY_BUDGET,
            max_tokens_explicit: false,
            stop: vec![],
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            logprobs: false,
            top_logprobs: 0,
            reply_grammar: None,
            scratchpad_budget: None,
            min_p: 0.0,
            repetition_penalty: 1.0,
            seed: None,
        }
    }
}

/// A reply held to JSON (#336): the JSON Schema it must match, exactly as the
/// worker compiles it — `{"type": "object"}` for OpenAI's `json_object`, the
/// caller's schema for `json_schema` — with the compiler's options (layout,
/// leniency) already written into its `x-guidance` member. The API settles it
/// ONCE, at the door (`inference::reply_grammar`), so the worker compiles what
/// the door checked and decides nothing about the caller's request.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReplyGrammar {
    /// The schema, `x-guidance` included.
    pub schema: serde_json::Value,
    /// The reply's text the reader already has, where a reply whose machine
    /// failed mid-stream is continued (#236): the grammar starts AFTER it, so
    /// the continued reply goes on in the JSON it began instead of opening a
    /// second one. Empty for a reply that starts fresh. Set only where a
    /// continued prompt is built (`PipelineExecutor::build_prompt_and_stops`).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub written: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PipelineAssignment {
    pub request_id: uuid::Uuid,
    pub segments: Vec<PipelineSegment>,
    pub standbys: Vec<PipelineSegment>,
    /// Tensor-parallel groups: each group of LAN peers processes the same layers
    /// in parallel, splitting attention heads and MLP dimensions across nodes.
    /// When present, the pipeline executor uses layer-by-layer AllReduce instead
    /// of sequential pipeline forwarding for these layer ranges.
    #[serde(default)]
    pub tp_groups: Vec<TensorParallelGroup>,
    /// All segment holders advertise support for speculative verify-batch
    /// (multi-position forward with spec_logits in the result). Set by the
    /// scheduler after checking peer capability; false disables the speculative
    /// distributed path for this request.
    #[serde(default)]
    pub supports_speculative: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PipelineSegment {
    pub node_id: NodeId,
    pub shard_id: ShardId,
    pub layer_range: (u32, u32),
    /// The planner priced this segment as its peer's slice loaded ON ITS OWN,
    /// not as a view of a wider copy that peer holds (FUTURE_WORK #574), so the
    /// pass that starts it asks for that (`LayerForward::fresh_slice`). Never
    /// serialized: a plan carried to another computer (a delegated split, a
    /// carried route) never inherits the ask, and a stand-in built for a
    /// failed segment is never asked.
    #[serde(skip)]
    pub fresh_slice: bool,
}

/// A group of LAN-local nodes that execute the same layers via tensor parallelism.
/// Instead of pipeline (sequential layers), each node computes a fraction of each
/// layer's computation (subset of attention heads + MLP columns) and results are
/// summed via AllReduce.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TensorParallelGroup {
    /// Ordered list of nodes in this TP group. Index = tp_rank.
    pub nodes: Vec<NodeId>,
    /// Which layers this group covers.
    pub layer_range: (u32, u32),
    /// Shard IDs needed (all nodes must have these shards).
    pub shard_ids: Vec<ShardId>,
}

impl TensorParallelGroup {
    /// Number of nodes in this tensor-parallel group.
    pub fn tp_size(&self) -> usize {
        self.nodes.len()
    }

    /// Get the TP rank for a given node (its index in the group).
    pub fn rank_of(&self, node_id: &NodeId) -> Option<usize> {
        self.nodes.iter().position(|n| n == node_id)
    }
}

/// Phase of a tensor-parallel layer computation.
///
/// Each transformer layer is split into two IPC calls so that FFN norm
/// is applied to the AllReduced post-attention tensor (not the partial).
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub enum TpPhase {
    /// Full layer (non-TP path, used when tp_meta is None).
    #[default]
    Full,
    /// Phase 1: attn_norm → attention (head-sliced) → return partial.
    /// Pipeline AllReduces, adds residual, then sends FfnOnly.
    AttnOnly,
    /// Phase 2: ffn_norm → FFN (column-sliced) → return partial.
    /// Pipeline AllReduces, adds residual to get full layer output.
    FfnOnly,
    /// Embedding only: tokenize + embed → return hidden states (no layer processing).
    /// Used by the coordinator to get the residual for the first layer.
    EmbedOnly,
}

/// Tensor-parallel metadata attached to a LayerForward for TP execution.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TensorParallelMeta {
    /// This node's rank within the TP group (0-indexed).
    pub tp_rank: u8,
    /// Total number of nodes in the TP group.
    pub tp_size: u8,
    /// Process only this single layer (layer-by-layer TP execution).
    pub single_layer: u32,
    /// Which phase of the layer to compute (default: Full for backwards compat).
    #[serde(default)]
    pub phase: TpPhase,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LayerForward {
    pub request_id: uuid::Uuid,
    pub sequence_num: u32,
    /// The absolute position in the sequence for RoPE and KV-cache indexing.
    /// For the prefill pass (seq_num=0) this is 0; for subsequent tokens it equals
    /// the cumulative number of tokens already processed.
    #[serde(default)]
    pub index_pos: u32,
    pub activations: Vec<u8>,
    pub format: TensorFormat,
    /// The model this forward belongs to. Every LayerForward must identify
    /// its model so the receiving node loads the correct weights.
    pub model_id: ModelId,
    /// The layer range this forward should be processed over.
    /// The receiving node uses this to look up the correct cached
    /// SplitModel segment (keyed by model_id + layer_start + layer_end).
    pub layer_range: (u32, u32),
    /// Tensor-parallel metadata. When present, the receiving node should process
    /// only the specified single layer using its TP rank/size for head and MLP slicing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tp_meta: Option<TensorParallelMeta>,
    /// Pre-computed vision embeddings (zstd-compressed FP16).
    /// Attached to the first LayerForward (seq_num==0) when the request contains images.
    /// Shape: (num_image_tokens, hidden_dim) — typically (577, 4096) for LLaVA.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vision_embeddings: Option<Vec<u8>>,
    /// The REST of the pipeline after this segment, in order.
    ///
    /// Empty — the default, and what every node predating the field sends —
    /// means "return a `LayerResult` to the coordinator", which is how every hop
    /// worked before chaining and is always correct.
    ///
    /// Non-empty asks the receiver to compute its layers and hand the
    /// activations straight to `chain[0]`, passing `chain[1..]` along with them.
    /// That turns an N-segment pipeline from N coordinator round trips per token
    /// into one trip out, N-1 hops between peers, and one trip back.
    ///
    /// **The whole remainder rather than just the next hop**, because a single
    /// hop only helps a two-segment pipeline: the second node would not know its
    /// own successor and would have to come back here, which is most of the cost
    /// again. Carrying the remainder makes the coordinator's round trips
    /// independent of chain length, which is the entire point for a model
    /// spread over many shards. It costs ~40 bytes per remaining hop against
    /// activations measured in kilobytes.
    ///
    /// Only ever set for a peer advertising `features::PIPELINE_CHAIN`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub chain: Vec<ChainHop>,
    /// Populated locally after receiving from the network — not serialized over the wire.
    /// Contains the libp2p PeerId bytes of the sender so we can route the result back.
    #[serde(skip)]
    pub sender_peer_bytes: Option<Vec<u8>>,
    /// Pipeline sealing: Ed25519 public key of the requesting node (32 bytes).
    /// Present on distributed pipeline forwards so the final segment can seal
    /// the result (token IDs) for the requester's X25519 key.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub requester_node_id: Option<[u8; 32]>,
    /// Local embedding privacy: when true, `activations` contains pre-embedded
    /// hidden-state tensors (serialized via tensor_to_bytes) instead of raw token
    /// IDs or prompt text. The receiving node skips its embedding lookup.
    #[serde(default)]
    pub pre_embedded: bool,
    /// Decoded-so-far token IDs for OpenAI-style frequency_penalty /
    /// presence_penalty. Populated by the daemon coordinator on the
    /// final-segment forward when penalties are non-zero, so the worker
    /// applies penalties against the completion-so-far.
    /// Serialized only when non-empty to keep zero-penalty requests on
    /// the existing wire size.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub generated_ids: Vec<u32>,
    /// LoRA adapter ID to apply during inference. When set, the worker loads the
    /// adapter from the data_dir and applies its low-rank deltas per-layer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// Sampling parameters for the segment that SAMPLES, carried in-process
    /// only (`serde(skip)`), so the wire format is unchanged.
    ///
    /// **Why this exists.** The node holding the last segment is the one that
    /// turns logits into a token, and nothing was telling it how. Both forward
    /// entry points built their worker request with `sampling:
    /// Default::default()`, so a request's temperature, top_p, top_k and stop
    /// strings were replaced with 0.7/0.9/40 the moment it went through the
    /// pipeline path instead of the local fast path — which is what every
    /// COLD-START request does, because a model that is not loaded yet has no
    /// entry for the fast path to find. The same request therefore sampled
    /// differently depending on whether the model happened to be resident
    /// (measured 2026-08-26).
    ///
    /// `None` means "no request context here" and keeps the previous
    /// behaviour. That is the honest state for a segment served on behalf of
    /// a REMOTE coordinator: the parameters are not on the wire, so a peer
    /// still samples with defaults. Closing that needs a protocol field and
    /// its own `build_layer_forward_aad` change — see `docs/FUTURE_WORK.md`.
    #[serde(skip)]
    pub sampling: Option<SamplingParams>,
    pub adapter_id: Option<String>,
    /// Speculative decoding: γ draft token IDs for the target model to verify.
    /// When non-empty, the worker runs a multi-position forward pass over these
    /// tokens and returns one logit vector per position (plus a bonus position)
    /// in `LayerResult.spec_logits`. `activations` carries the γ token IDs as
    /// i64 LE when `draft_tokens` is non-empty (redundant but keeps the single
    /// decode-path tensor build happy).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub draft_tokens: Vec<u32>,
    /// Set to true by the coordinator when it wants `spec_logits` populated on
    /// the result. Ignored when `draft_tokens` is empty.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub spec_logits_requested: bool,
    /// The last segment walks `draft_tokens` itself and answers with token ids
    /// (`LayerResult::token_ids` = the drafts it kept + the token it sampled
    /// where its own sample first disagreed, or the bonus) instead of
    /// `spec_logits`. Meaningful only beside `spec_logits_requested`, whose
    /// logits it consumes where they are computed. Sent only to a peer
    /// advertising `features::SPEC_WALK_AT_TAIL`, and only with the caller's
    /// `sampling` beside it — the walk IS sampling.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub spec_walk_at_tail: bool,
    /// The requester of a tree that FLOWS takes a row answered "not drawn"
    /// (`u32::MAX`) for a row it can do without (#510): the last segment may
    /// then run only the rows its own draws leave on the walk from
    /// `flow_walk`, reading `draft_tokens` as the whole tree's tokens. Sent
    /// only to a peer advertising `features::FLOW_LIVE_ROWS`; the `0x03`
    /// trailer's flag `0x04`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub rows_may_skip: bool,
    /// The request's SHARED noise seed (`inference::coupled_noise`): the
    /// segment that samples draws each token by Gumbel-max with noise keyed by
    /// (this seed, the token's absolute position, its id), so a drafter holding
    /// the same seed reproduces its draw at any temperature. Travels in the
    /// `0x0B` trailer, only to a peer advertising `features::COUPLED_SAMPLING`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coupling_seed: Option<u64>,
    /// This forward's place in a STREAM of verifies — laid out by
    /// [`stream_seq`]: the high bits name the ATTEMPT's stream, the low bits
    /// its turn in it, from 0. Several are in flight at once, and the receiver
    /// runs one stream's forwards strictly in turn order
    /// (`daemon::state::forward_streams`), whatever order they arrive in.
    /// `None` — every forward that is not part of such a stream — runs as it
    /// arrives, as before. Echoed in the answer (`ResultStep::stream_seq`).
    /// One carrying `truncate_kv_to` RESTARTS its stream: every earlier turn
    /// that has not run on the receiver is skipped, answered but not computed.
    /// Travels in the `0x0C` trailer, only to a peer advertising
    /// `features::STREAMED_VERIFY`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream_seq: Option<u32>,
    /// Speculative decoding KV-cache fixup: if `Some(L)`, the worker truncates
    /// the per-request KV cache to exactly L sequence positions BEFORE running
    /// this forward. Used after partial acceptance to discard the trailing γ-k
    /// draft entries committed in the previous verify round.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub truncate_kv_to: Option<u32>,
    /// A split's prompt pass that lets each segment keep its part of the
    /// prompt between turns (FUTURE_WORK #10, `docs/plans/split_prompt_cache.md`):
    /// the receiver restores positions `0..resume_at` from what it stored on an
    /// earlier turn — or refuses — and stores this prompt's blocks afterwards.
    /// Travels in the `0x0D` trailer, only to a peer advertising
    /// `features::SPLIT_PROMPT_CACHE`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_cache: Option<PromptCacheHint>,
    /// Tier 4K — daemon-side STREAM-chunked activation send. Present when this
    /// frame carries one chunk of a multi-chunk activation transfer; absent
    /// when the activation fits in a single frame (the common case for decode
    /// where activations are ~16 KB). Bound into the AAD via
    /// `protocol::build_layer_forward_aad` so a receiver cannot accept chunks
    /// out of order, with a wrong total, or with a forged final-flag.
    ///
    /// Backward compat: frames without the trailer behave as
    /// `(chunk_idx=0, total_chunks=1)` — single-chunk implicit. Existing wire
    /// paths and older peers see exactly today's behaviour.
    ///
    /// `is_final` is derived: `chunk_idx + 1 == total_chunks`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chunk_meta: Option<ChunkMeta>,
    /// This forward is one PIECE of a prompt pass (`sequence_num` 0) read in
    /// pieces (FUTURE_WORK #171, `docs/plans/pipelined_prompt_pass.md`): it
    /// carries positions `index_pos..` of a pass covering the whole span. The
    /// first piece starts the pass as an unpieced one would — clears, restores,
    /// is admitted for the whole span — and a later one continues it. Travels in
    /// the `0x0E` trailer, only to a peer advertising `features::PROMPT_CHUNKS`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_span: Option<PromptSpan>,
    /// The pictures in this prompt pass whose rows attend both ways
    /// (FUTURE_WORK #115 (2b), llama.cpp's non-causal image decode for Gemma
    /// 3), as absolute positions, ascending — the same list on every segment's
    /// forward of the pass, computed once by the coordinator
    /// (`vision::image_spans`). Travels in the `0x0F` trailer, bound into the
    /// AAD, only to a peer advertising `features::IMAGES_AT_MARKERS`. Empty on
    /// every other forward.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub image_spans: Vec<PromptSpan>,
    /// The shape of a tree of guesses (#134): one entry per row of this
    /// forward, `0` for a row that follows the position before the forward and
    /// `k` for one whose parent is row `k - 1`. Each segment gives a row the
    /// position `index_pos + depth` and lets it read only the cache and its own
    /// ancestors; the last segment walks the tree. Empty on a chain — every
    /// check before trees, and every other forward. Travels in the `0x10`
    /// trailer, bound into the AAD, only to a peer advertising
    /// `features::DRAFT_TREES`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub draft_parents: Vec<u16>,
    /// Where a tree of guesses that FLOWS starts (#134 (b), `docs/plans/
    /// large_model_splits.md` § "A tree that flows"): the requester streams one
    /// tree a few rows a forward while it grows, so this forward's rows are
    /// the tree's LAST, its earlier rows already in each segment's cache from
    /// the forwards before. `draft_parents` then names EVERY row from this
    /// position, and the last segment answers one draw per row of this
    /// forward (`LayerResult::token_ids`) — each row's own sample, keyed by
    /// the position it fills — never a walk. `None`: a tree, if any, starts at
    /// `index_pos` and is walked at the tail, as before. Travels in the `0x11`
    /// trailer, bound into the AAD, only to a peer advertising
    /// `features::DRAFT_TREE_FLOW`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_tree_from: Option<u32>,
    /// A streamed check's LOOK-AHEAD (#382): the guess one past its last row,
    /// which the coordinator built the stream's NEXT chunk on. A tail that
    /// walks the check, keeps every guess and draws another token there knows
    /// the chunks after it stood on a guess it refused — the coordinator
    /// restarts after exactly that answer — and skips them as it skips the
    /// turns after any refused guess (`forward_streams`), a round trip before
    /// the restart arrives. Only a token id: it changes no row and no draw.
    /// `None` on every other forward. Travels in the `0x12` trailer, bound
    /// into the AAD, only to a peer advertising `features::STREAM_LOOKAHEAD`
    /// that walks the check itself.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream_lookahead: Option<u32>,
    /// Where a streamed check stands against a SPARE restart (#381); `None`
    /// on every other forward. A [`StreamBranch::Spare`] is the restart its
    /// coordinator will need if an earlier check is walked to refuse one
    /// particular guess for one particular token: the tail runs it the moment
    /// that happens — a round trip before the coordinator could send it — and
    /// skips it unrun otherwise. A [`StreamBranch::AfterSpare`] builds on a
    /// spare's rows and is refused unless that spare ran there. Travels in
    /// the `0x13` trailer, bound into the AAD, only to a peer advertising
    /// `features::STREAM_SPARES` that walks the check itself.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream_branch: Option<StreamBranch>,
    /// The layers whose outputs a block drafter on the coordinator reads
    /// (#428 stage 3): a segment running any of them answers with their rows
    /// ([`LayerResult::block_rows`]). `None` on every other forward. Travels
    /// as the `0x14` trailer, bound into the AAD; sent only to a peer
    /// advertising `features::SENDS_BLOCK_ROWS`. vLLM relays a drafter's
    /// layer rows on the pipeline hand-off the same way (`aux_hidden_states`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub block_rows_wanted: Option<BlockRowsWanted>,
    /// The row of a tree that FLOWS ([`Self::draft_tree_from`]) the
    /// coordinator's walk stood on when this forward was sent
    /// (`docs/plans/recurrent_flow.md`): every row before it on its line is
    /// the reply's. A segment whose layers keep a recurrent state (Qwen 3.5's
    /// DeltaNet) keeps one checkpoint there and the inputs of the rows that
    /// still follow it, so a forward whose rows' parents are rows of earlier
    /// forwards is read from it; without it such a segment refuses a tree that
    /// flows. A row number of the tree, which the segment checks against the
    /// rows it holds. `None` on every other forward. Travels as the `0x15`
    /// trailer, bound into the AAD, only to a peer advertising
    /// `features::RECURRENT_FLOW`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flow_walk: Option<u16>,
    /// Asks the segment to serve [`Self::layer_range`] from a load of exactly
    /// that range (FUTURE_WORK #574), not as a view of a wider copy it holds:
    /// a copy's card share sits at the copy's front, so a slice past it runs
    /// on the processor, and the coordinator priced the fresh load cheaper. An
    /// ask, never a condition: a segment whose copy is in use serves the view
    /// and says so ([`LayersFrom::Copy`]). `false` on every other forward.
    /// Travels as the `0x17` trailer, bound into the AAD, only to a peer
    /// advertising `features::FRESH_SLICE`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub fresh_slice: bool,
}

/// What a forward asks of a segment for a block drafter
/// ([`LayerForward::block_rows_wanted`]).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockRowsWanted {
    /// The drafter's layers, absolute; a segment answers for those it runs.
    pub layers: Vec<u32>,
    /// Rows at most, the forward's last: a prompt pass's window. A check that
    /// is walked where it runs answers only the positions it kept.
    pub most_rows: u32,
}

impl BlockRowsWanted {
    /// Named among [`Self::layers`], it is no layer: the asker also reads
    /// rows PACKED (`pipeline::block_draft::packed`), and a segment that knows
    /// this answers so, naming it again in [`BlockRows::layers`]. An older
    /// segment answers for the layers it runs, and runs no such layer: it
    /// sends the rows as it always has, with no feature bit asked of it.
    pub const READS_PACKED: u32 = u32::MAX;

    /// Named among [`Self::layers`], it is no layer: the asker takes the rows
    /// of a prompt pass in a message of their own, behind the answer they
    /// would hold up (`pipeline::rows_behind`, FUTURE_WORK #814). An answer
    /// that names it brings none and says they follow; the message that names
    /// it last brings them. An older segment sends them along, as for
    /// [`Self::READS_PACKED`]: no feature bit is asked of it.
    pub const BEHIND: u32 = u32::MAX - 1;

    /// What marks a layer number as an ask for guesses ([`Self::guesses`]);
    /// alone, what an answer names its guesses by ([`BlockRows::layers`]).
    pub const GUESSES: u32 = 0xFFFF_0000;

    /// The most guesses an answer brings, whatever an ask names: they are made
    /// while the answer waits.
    pub const MOST_GUESSES: u8 = 63;

    /// Named among [`Self::layers`], it is no layer: the asker takes the next
    /// round's guesses from the segment that ends the model — up to `count`,
    /// `per_step` of them grown at once (1: a chain) — where a guesser sits
    /// beside its last layers (FUTURE_WORK #745). An older segment, or one
    /// with no guesser there, runs no such layer and answers without them, as
    /// for [`Self::READS_PACKED`]: no feature bit is asked of it.
    pub fn guesses(count: u8, per_step: u8) -> u32 {
        Self::GUESSES | (u32::from(per_step.clamp(1, 15)) << 8) | u32::from(count)
    }

    /// What a hop of a chain hands on of an ask: the guesses its tail makes,
    /// never a layer's rows, which the hop running it answers alone.
    pub fn for_the_tail(&self) -> Option<Self> {
        self.guesses_asked().map(|(count, per_step)| Self {
            layers: vec![Self::guesses(count, per_step)],
            most_rows: 1,
        })
    }

    /// The guesses asked for, `(count, per step)`, where any are:
    /// [`Self::MOST_GUESSES`] at most.
    pub fn guesses_asked(&self) -> Option<(u8, u8)> {
        self.layers.iter().find_map(|&l| {
            let (count, per_step) = ((l & 0xFF) as u8, ((l >> 8) & 0xF) as u8);
            (l & 0xFFFF_F000 == Self::GUESSES && count > 0 && per_step > 0)
                .then_some((count.min(Self::MOST_GUESSES), per_step))
        })
    }
}

/// The outputs of a block drafter's layers that ONE segment ran, for
/// consecutive positions ([`LayerResult::block_rows`]).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockRows {
    /// The layers, absolute, in the order their rows are joined.
    pub layers: Vec<u32>,
    /// The position of the first row.
    pub from: u32,
    /// `[positions, layers × hidden]` as little-endian bf16, row-major — the
    /// precision the drafters are trained on — or, where `layers` ends with
    /// [`BlockRowsWanted::READS_PACKED`], how many rows (`u32` LE) and the
    /// rows in the rotated encoding. Where `layers` ends with
    /// [`BlockRowsWanted::GUESSES`], guesses follow the rows, if any
    /// (`inference::far_guesses`). Numbers a peer chose: the coordinator
    /// holds them to what it asked before reading them.
    pub data: Vec<u8>,
}

/// Where a streamed check stands against a spare restart — see
/// [`LayerForward::stream_branch`]. Every number is a `stream_seq` of the
/// same attempt, earlier than the forward carrying it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum StreamBranch {
    /// Run only where check `of`'s walk kept `kept` guesses and drew `token`
    /// next — the refusal this spare is the restart for.
    Spare { of: u32, kept: u32, token: u32 },
    /// Built on spare `spare`'s rows: refused where that spare did not run.
    AfterSpare { spare: u32 },
}

impl LayerForward {
    /// The step this forward is — position, layers and stream number. EVERY
    /// result answering it names it (`LayerResult::answering_step`), failures
    /// and refusals included: the coordinator's wait for a streamed forward
    /// (a prompt piece, a streamed verify) is keyed by the number, so an
    /// answer without it reaches no one and the coordinator sits out its
    /// segment deadline for an answer given in milliseconds.
    pub fn step(&self) -> ResultStep {
        ResultStep {
            index_pos: self.index_pos,
            layer_range: self.layer_range,
            stream_seq: self.stream_seq,
        }
    }
}

/// The positions a prompt pass read in pieces covers — see
/// [`LayerForward::prompt_span`] — or a picture's rows take
/// ([`LayerForward::image_spans`]): `start..end`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptSpan {
    /// The pass's first position: 0, or where a resumed pass starts (#10).
    pub start: u32,
    /// One past its last position — the prompt's length.
    pub end: u32,
}

impl PromptSpan {
    /// Is a piece starting at `index_pos` the pass's first?
    pub fn starts_at(&self, index_pos: u32) -> bool {
        index_pos == self.start
    }

    /// Does a piece of `positions` starting at `index_pos` end the pass?
    pub fn ends_with(&self, index_pos: u32, positions: u32) -> bool {
        index_pos.saturating_add(positions) == self.end
    }

    /// Does a piece of `positions` starting at `index_pos` lie inside the span?
    pub fn holds(&self, index_pos: u32, positions: u32) -> bool {
        self.start < self.end
            && index_pos >= self.start
            && index_pos
                .checked_add(positions)
                .is_some_and(|piece_end| piece_end <= self.end)
    }
}

/// One segment of a chained pipeline: who computes it, and over which layers.
///
/// Deliberately carries the node id and NOT a network address. The receiver
/// resolves it through its own peer registry, so a coordinator cannot use this
/// field to make a serving node open a connection to an arbitrary host. If the
/// receiver does not know the peer, it returns the result to the coordinator
/// instead — one extra round trip, never a failure.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ChainHop {
    /// Who should compute the next segment.
    pub node_id: NodeId,
    /// The layer range that node is to run, so it can pick the right cached
    /// segment without consulting the coordinator.
    pub layer_range: (u32, u32),
}

/// Tier 4K — chunked activation transport metadata. Carried as the optional
/// 0x05 trailer on `LayerForward`. AAD-bound so reorder/truncation attempts
/// fail authentication before reaching the dispatch path.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ChunkMeta {
    /// 0-indexed chunk position within the logical activation transfer.
    pub chunk_idx: u32,
    /// Total number of chunks in this transfer. The receiver assembles all
    /// `total_chunks` frames (same `request_id`) into the original activation
    /// before dispatching to the worker.
    pub total_chunks: u32,
}

impl ChunkMeta {
    /// True for the last chunk of a transfer — terminates receiver assembly.
    pub fn is_final(&self) -> bool {
        self.chunk_idx + 1 == self.total_chunks
    }
}

/// Tier 4K receiver-side assembly state for a single chunked activation
/// transfer. Stored in `SharedState.pending_activation_chunks` keyed by
/// `request_id`. The receiver inserts each chunk at its `chunk_idx` slot;
/// when all slots are filled, the dispatch path concatenates and forwards
/// the reassembled activation to the worker as a single non-chunked
/// LayerForward.
///
/// `total_chunks` is set on the first chunk that arrives. Subsequent chunks
/// MUST agree on `total_chunks` (validated by AAD — flipping it on the wire
/// fails Poly1305 — and re-checked here as defence-in-depth). `last_update_at`
/// drives the TTL eviction sweep.
///
/// Fields are kept simple (no internal locks) — DashMap's per-entry lock is
/// sufficient because each chunk lookup/insert happens under `DashMap::entry`.
/// The dispatch path holds the entry while reassembling, then removes it
/// atomically.
#[derive(Debug)]
pub struct ChunkAssemblyState {
    /// Pre-allocated `Vec<Option<Vec<u8>>>` of length `total_chunks`.
    /// Index = `chunk_idx`. `None` until the chunk arrives.
    pub received: Vec<Option<Vec<u8>>>,
    /// Sender-asserted total, locked on first chunk; later chunks with a
    /// different `total_chunks` are rejected.
    pub total_chunks: u32,
    /// Cleartext template for the eventually-dispatched LayerForward
    /// (request_id, layer_range, model_id, sequence_num, ...). All chunks
    /// in a transfer carry identical cleartext metadata except for
    /// chunk_meta itself — captured once on first-chunk arrival.
    pub template: Box<LayerForward>,
    /// Sender peer ID (for routing the result back). Captured on first
    /// chunk; verified equal on subsequent chunks.
    pub sender_peer_bytes: Vec<u8>,
    /// Wall-clock instant of last chunk insertion. Used by the TTL sweep
    /// to evict stale incomplete assemblies.
    pub last_update_at: std::time::Instant,
    /// Cached count of slots filled — avoids an O(K) scan per insert.
    pub filled: u32,
}

impl ChunkAssemblyState {
    /// Allocate a new assembly with `total_chunks` empty slots.
    pub fn new(total_chunks: u32, template: LayerForward, sender_peer_bytes: Vec<u8>) -> Self {
        Self {
            received: (0..total_chunks).map(|_| None).collect(),
            total_chunks,
            template: Box::new(template),
            sender_peer_bytes,
            last_update_at: std::time::Instant::now(),
            filled: 0,
        }
    }

    /// True when every chunk slot has been filled.
    pub fn is_complete(&self) -> bool {
        self.filled == self.total_chunks
    }

    /// Concatenate received chunks in order. Caller must verify
    /// `is_complete()` first; this unwraps each `Option` directly.
    pub fn assemble(&self) -> Vec<u8> {
        let total: usize = self
            .received
            .iter()
            .map(|c| c.as_ref().map_or(0, |v| v.len()))
            .sum();
        let mut out = Vec::with_capacity(total);
        for bytes in self.received.iter().flatten() {
            out.extend_from_slice(bytes);
        }
        out
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum TensorFormat {
    FP16,
    FP32,
    INT8,
}

/// Request to encode an image into vision embeddings on a remote node that holds mmproj.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VisionEncodeRequest {
    pub request_id: uuid::Uuid,
    pub model_id: ModelId,
    /// The picture as a JPEG, small enough for a JSON message
    /// (`vision::jpeg_for_the_wire`).
    pub image_data: Vec<u8>,
    /// Its sender reads the rows as one binary payload
    /// (`protocol::picture_rows`). Absent from a release before 0.3.359, which
    /// reads only JSON, where no model's rows fit: it is refused (#738).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub takes_binary_rows: bool,
    /// Populated locally after receiving from the network — not serialized over the wire.
    /// Contains the libp2p PeerId bytes of the sender so we can route the response back.
    #[serde(skip)]
    pub sender_peer_bytes: Option<Vec<u8>>,
}

/// Response carrying pre-computed vision embeddings from the mmproj holder.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VisionEncodeResponse {
    pub request_id: uuid::Uuid,
    /// Zstd-compressed FP16 tensor: (num_image_tokens, hidden_dim).
    pub embeddings: Vec<u8>,
    pub num_tokens: u32,
    pub hidden_dim: u32,
    /// No rows because this computer is busy now, not because it cannot read
    /// pictures for the model: it may be asked about the next one.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub busy: bool,
}

/// AllReduce request: a node sends its partial tensor to be reduced.
///
/// Used in tensor-parallel inference where multiple nodes compute partial
/// results for the same layer and need to sum them.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TpAllReduceRequest {
    /// Inference request this belongs to.
    pub request_id: uuid::Uuid,
    /// Which layer is being reduced.
    pub layer_idx: u32,
    /// This node's TP rank within the group.
    pub tp_rank: u32,
    /// Total number of TP ranks in the group.
    pub tp_size: u32,
    /// Zstd-compressed partial tensor data (FP32).
    pub partial_data: Vec<u8>,
    /// Shape of the partial tensor: [batch_size, seq_len, hidden_dim].
    pub shape: Vec<u32>,
    /// Reduction operation (currently only Sum).
    pub op: AllReduceOp,
    /// Populated locally after receiving from the network — not serialized over the wire.
    /// Contains the libp2p PeerId bytes of the sender so we can route the response back.
    #[serde(skip)]
    pub sender_peer_bytes: Option<Vec<u8>>,
}

/// AllReduce response: the reduced (summed) tensor from the coordinator.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TpAllReduceResponse {
    pub request_id: uuid::Uuid,
    pub layer_idx: u32,
    /// Zstd-compressed reduced tensor (sum of all partials).
    pub reduced_data: Vec<u8>,
    pub shape: Vec<u32>,
}

/// Reduction operation for tensor parallelism.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum AllReduceOp {
    /// Element-wise sum of partial tensors across TP ranks.
    Sum,
}

/// Ring AllReduce chunk message: sent between adjacent TP ranks during
/// scatter-reduce and allgather phases.
///
/// Each step of the ring algorithm sends one chunk of the tensor to the
/// right neighbor and receives one chunk from the left neighbor.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TpRingChunk {
    /// Inference request this belongs to.
    pub request_id: uuid::Uuid,
    /// Which layer is being reduced.
    pub layer_idx: u32,
    /// Ring step index (0..2*(tp_size-1)).
    pub step: u32,
    /// Chunk index within the partitioned tensor.
    pub chunk_idx: u32,
    /// Phase: scatter-reduce (accumulate) or allgather (broadcast).
    pub is_allgather: bool,
    /// Zstd-compressed chunk data (FP32).
    pub chunk_data: Vec<u8>,
    /// Total number of chunks (= tp_size).
    pub num_chunks: u32,
    /// Populated locally after receiving from the network.
    #[serde(skip)]
    pub sender_peer_bytes: Option<Vec<u8>>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LayerResult {
    pub request_id: uuid::Uuid,
    pub token_ids: Vec<u32>,
    pub finish_reason: Option<NetworkFinishReason>,
    /// Intermediate hidden-state activations (for non-final pipeline segments).
    /// Empty for the final segment (which returns token_ids instead).
    #[serde(default)]
    pub activations: Vec<u8>,
    /// Pipeline sealing: sealed token IDs (SealedPrompt JSON).
    /// When present, `token_ids` is empty and the requester must unseal this
    /// with their X25519 secret to recover the real token IDs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sealed_token_ids: Option<Vec<u8>>,
    /// Speculative decoding: per-position logit vectors returned by the target
    /// model when `LayerForward.spec_logits_requested` was set. Length is
    /// always γ+1 — `greedy_accept_reject` indexes `spec_logits[drafts.len()]`
    /// (= γ) on the ALL-ACCEPTED branch as the bonus logit. A length-γ payload
    /// would OOB-panic that index. See gotcha #29 in `memory/MEMORY.md` for
    /// the R67 fix that nailed this contract.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub spec_logits: Vec<Vec<f32>>,
    /// The user-provided stop sequence that triggered termination, if any.
    /// Populated only when `finish_reason == Stop` AND a sequence from
    /// `SamplingParams.stop` matched the accumulated text. Carried so the
    /// distributed-path coordinator can populate
    /// `InferenceOutput.matched_stop_sequence` and Anthropic clients see
    /// the actual matched sequence rather than `null`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matched_stop_sequence: Option<String>,
    /// Per-token log probabilities streamed back through the distributed
    /// pipeline (one entry per token in `token_ids`). The local-worker
    /// path collects these via `IpcLayerResult.logprobs`; this field is
    /// the wire-side equivalent for cross-node inference. Empty when
    /// `logprobs=false` in the originating request.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub token_logprobs: Vec<TokenLogProbEntry>,
    /// Did THIS process build this result, as opposed to receiving it from the
    /// peer the forward went to?
    ///
    /// `#[serde(skip)]` is the whole mechanism, not an optimisation: the field
    /// cannot survive a trip through either codec, so anything that arrived
    /// over the network reads `false` by construction. That is the exact
    /// question a caller needs answered and it is answered by the wire format
    /// itself, rather than by matching on the reason string — which is the
    /// `reclassify_flattened_error` trap (gotcha #295) and would break the
    /// moment someone reworded a message.
    ///
    /// **Why anyone asks.** Three paths abandon a forward by handing the
    /// waiter a manufactured `LayerResult::error` rather than letting the wait
    /// expire — the ACK fast-fail sweep, a departed peer, and a closed
    /// pipeline stream. Those are transport failures. A serving node that
    /// refuses on its own account (out of memory, a missing shard) sends an
    /// error result that looks identical, and is a *perfect* delivery. Without
    /// this field `pipeline::local::wait_for_result` could not tell them apart
    /// and scored every one of them as intact, which left the peer-reliability
    /// term shipped in v0.3.164 unable to observe the failures it exists for.
    ///
    /// The binary decoder sets it `false` explicitly for the same reason serde
    /// skips it; see `network::protocol::decode_layer_result`.
    #[serde(skip)]
    pub locally_constructed: bool,
    /// Set when the peer turned the forward away WITHOUT running it, for a
    /// reason that changes what the sender should do next. `None` for every
    /// other result — a success, an ordinary error, and anything from a peer
    /// on a build that predates the field.
    ///
    /// A type rather than a phrase in `finish_reason`: the message is prose a
    /// person reads, and routing that switches on reworded prose is gotcha
    /// #295. Travels as the `0x06` trailer; see [`ForwardRefusal`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refusal: Option<ForwardRefusal>,
    /// The forward this result answers: its position AND the layers it ran.
    /// `None` from a build that predates it, and on every result a coordinator
    /// manufactures for itself.
    ///
    /// A request's forwards all carry its id, so without this a result can only
    /// be matched to a request: a copy of step N arriving after the coordinator
    /// moved on would answer step N+1 with N's activations — a silently wrong
    /// reply. The position alone is not enough either: one node can serve two
    /// segments of a pipeline at the SAME position (the planner may return to a
    /// node — A for 0..10, B, A again for 15..20 — and every failover replay is
    /// sent at position 0), so a copy of one segment's answer could complete
    /// the other's. Within one attempt a (position, layer range) pair names ONE
    /// forward. It is what makes a serving node's RESEND of a result it could
    /// not deliver safe (`docs/FUTURE_WORK.md` #113). Travels as the `0x07`
    /// trailer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub answers_step: Option<ResultStep>,
    /// How many leading blocks of a prompt pass's `PromptCacheHint` the
    /// answering segment stored for the next turn — what its coordinator may
    /// resume from there. Travels as the `0x09` trailer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_blocks_stored: Option<u32>,
    /// How long the answering node held the forward, in microseconds: from
    /// its arrival there to this answer leaving for the coordinator. What a
    /// round trip less this leaves is the LINK's, both ways — so a flow's
    /// guard can tell a queue on the link from a far computer slow on its own
    /// (#388; Swift's endpoint/fabric split, QUIC's `ack_delay`).
    ///
    /// A number another computer chose: the coordinator believes it only
    /// where the round trip less it stays at or above the least round trip
    /// measured to that peer (RFC 9002 § 5.3), never on its own. `None` from
    /// a build that predates it and to a coordinator not advertising
    /// `features::SERVED_TIME`. Travels as the `0x0A` trailer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub served_us: Option<u32>,
    /// The rows of the layers [`LayerForward::block_rows_wanted`] named that
    /// this segment ran (#428 stage 3), only where the forward asked. Travels
    /// as the `0x0B` trailer: a result's activations are hidden states too,
    /// and travel no more sealed than this.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub block_rows: Option<BlockRows>,
    /// Where the answering segment's layers came from for this forward and
    /// what reading them cost there — the report a coordinator reads to tell
    /// a run served from a copy already loaded (#449) from one read off disk
    /// again. Travels as the `0x0C` trailer, set only for the peer that sent
    /// the forward and only where it advertises `features::HOW_SERVED`. A
    /// number another computer chose: logged, and read for how long the pieces
    /// of its next prompt pass are (#820), never priced.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub how_served: Option<HowServed>,
}

/// How a segment served one forward ([`LayerResult::how_served`]).
///
/// The W3C `Server-Timing` header's idea for a split: the far computer names
/// its own parts of a forward's time, so the coordinator can tell what it did
/// from what the link did — measured where it happened, never inferred.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HowServed {
    /// Where the layers came from.
    pub layers: LayersFrom,
    /// Microseconds the model process spent making the layers ready — a read
    /// from disk, or building the view of a loaded copy (near zero).
    pub load_us: u32,
    /// Microseconds from the serving node taking the forward up to its model
    /// process's answer: its turn in a stream of checks, the model process's
    /// queue, the load and the layers' own work. `served_us` less this is the
    /// node's network side; this less `load_us` its work and queue.
    pub worker_us: u32,
}

/// Where a forward's layers came from ([`HowServed::layers`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayersFrom {
    /// Already loaded for exactly this run of layers.
    Loaded,
    /// Served from a longer run already loaded, sharing its weights (#449).
    Copy,
    /// Read from disk for this forward — the report of a peer that does not
    /// say why (an older build, or a coordinator not reading
    /// `features::HOW_SERVED_WHY`). A newer peer names one of the four below.
    Disk,
    /// Read from disk: the model process had never loaded this model (it is
    /// new — started for this run, or restarted since).
    DiskFirst,
    /// Read from disk: the model process had loaded this model before and
    /// held none of it now — its copy was taken away (an unload).
    DiskAgain,
    /// Read from disk although a loaded range held the whole run — the copy
    /// did not serve it (its views all in use, or layers that cannot be
    /// served apart), so those layers are now held twice.
    DiskBesideCover,
    /// Read from disk beside other ranges of the model, none holding the run.
    DiskBesideOthers,
}

impl LayersFrom {
    /// The byte the `0x0C` trailer carries.
    pub fn code(self) -> u8 {
        match self {
            Self::Loaded => 1,
            Self::Copy => 2,
            Self::Disk => 3,
            Self::DiskFirst => 4,
            Self::DiskAgain => 5,
            Self::DiskBesideCover => 6,
            Self::DiskBesideOthers => 7,
        }
    }

    /// The report for a recipient that does not read the reason
    /// (`features::HOW_SERVED_WHY`): every disk read as [`Self::Disk`] — an
    /// older build reads a code it does not know as no report at all, and
    /// would lose the timings with it.
    pub fn without_reason(self) -> Self {
        match self {
            Self::DiskFirst | Self::DiskAgain | Self::DiskBesideCover | Self::DiskBesideOthers => {
                Self::Disk
            }
            other => other,
        }
    }

    /// The trailer's byte read back; `None` for a code this build does not
    /// know (a later build's), which is read as no report.
    pub fn from_code(code: u8) -> Option<Self> {
        match code {
            1 => Some(Self::Loaded),
            2 => Some(Self::Copy),
            3 => Some(Self::Disk),
            4 => Some(Self::DiskFirst),
            5 => Some(Self::DiskAgain),
            6 => Some(Self::DiskBesideCover),
            7 => Some(Self::DiskBesideOthers),
            _ => None,
        }
    }

    /// The word the coordinator's log writes.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Loaded => "loaded",
            Self::Copy => "copy",
            Self::Disk => "disk",
            Self::DiskFirst => "disk_first",
            Self::DiskAgain => "disk_again",
            Self::DiskBesideCover => "disk_beside_cover",
            Self::DiskBesideOthers => "disk_beside_others",
        }
    }
}

/// What a split's prompt pass tells each segment about keeping the prompt
/// between turns (`LayerForward::prompt_cache`).
///
/// The prompt is cut into blocks of `block_tokens`; `keys[i]` names the
/// prompt up to the end of block `i` — vLLM's prefix-caching chain, each key
/// covering its parent's — hashed with a secret of the coordinator's, so a
/// segment holds names it cannot turn back into text and two coordinators'
/// entries never meet.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptCacheHint {
    /// Tokens per block.
    pub block_tokens: u32,
    /// One key per FULL block of this prompt.
    pub keys: Vec<[u8; 32]>,
    /// Positions the receiver restores instead of being sent — a whole
    /// number of blocks, short of the prompt; 0 = compute it all.
    pub resume_at: u32,
    /// The blocks of a FIRST conversation's opening — up to where its one
    /// user message starts — for a model whose layers keep a recurrent state
    /// (FUTURE_WORK #639): the segment saves there too, so a new conversation
    /// repeating the opening resumes from it. 0 = none. Its own trailer
    /// (`0x18`), sent only to a peer advertising
    /// `features::SPLIT_OPENING_SAVE`.
    #[serde(default)]
    pub opening_blocks: u32,
}

impl PromptCacheHint {
    /// The most keys a hint may carry: 8,192 blocks of 64 tokens is a
    /// 524,288-token prompt, past any context served here, in 256 KB.
    pub const MAX_KEYS: usize = 8192;
}

/// How a `LayerForward::stream_seq` is laid out: the attempt's stream in the
/// high bits, the forward's turn in it in the low [`stream_seq::TURN_BITS`].
///
/// **Why the attempt is in the number.** A router retries a failed request
/// under the SAME request id, and the failed attempt's chunks can still be in
/// flight — or waiting out their turn on the serving node, whose refusal then
/// arrives a minute later. Numbered from 0 per request, the retry's chunk N and
/// the dead attempt's chunk N would be the same number: one's answer, or one's
/// refusal, would land on the other's wait (gotcha #749's shape: attempt-scoped
/// state keyed by the request). With the attempt in the number they are two
/// streams at the serving node and two waits at the coordinator.
pub mod stream_seq {
    /// Bits for the turn: a million chunks per attempt, far past any reply.
    pub const TURN_BITS: u32 = 20;
    /// The largest turn a number can carry.
    pub const MAX_TURN: u32 = (1 << TURN_BITS) - 1;
    /// The largest attempt tag a number can carry.
    pub const MAX_ATTEMPT: u32 = u32::MAX >> TURN_BITS;

    /// The number of `turn` in attempt `attempt`'s stream, or `None` past
    /// either field's range.
    pub fn compose(attempt: u32, turn: u32) -> Option<u32> {
        (attempt <= MAX_ATTEMPT && turn <= MAX_TURN).then_some((attempt << TURN_BITS) | turn)
    }

    /// The attempt a number belongs to.
    pub fn attempt(seq: u32) -> u32 {
        seq >> TURN_BITS
    }

    /// The number's turn within its attempt's stream.
    pub fn turn(seq: u32) -> u32 {
        seq & MAX_TURN
    }
}

/// Which forward a [`LayerResult`] answers — see `LayerResult::answers_step`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ResultStep {
    /// The forward's `index_pos`: the position its first token occupies.
    pub index_pos: u32,
    /// The forward's `layer_range`, start inclusive, end exclusive.
    pub layer_range: (u32, u32),
    /// The forward's `stream_seq`, for one that was part of a stream of
    /// verifies — where (position, range) alone does not name one forward: a
    /// stream restarted after a refused guess sends its next chunk at the
    /// position a discarded chunk also started at. Travels as the `0x08`
    /// result trailer, after `0x07`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream_seq: Option<u32>,
}

/// Why a peer refused a forward before any of it ran.
///
/// The distinction is the one gRPC draws for a *transparent* retry (gRFC A6):
/// an RPC the server library received but its application logic never saw may
/// be retried at once, outside the retry policy and without counting as a
/// failure, because nothing was done that a second attempt could duplicate.
/// For a pipeline forward that is exact — the worker never saw it, so the
/// peer's KV cache for the conversation is as it was, and sending the same
/// step again is correct even in the middle of a reply, where handing the
/// segment to ANOTHER machine is not.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ForwardRefusal {
    /// The forward's seal did not open. The refusing node has already armed a
    /// repair handshake for the link (`SessionManager::request_rekey`), which
    /// completes in about a round trip — so the right next step is the same
    /// forward, to the same node, once the link has been re-keyed. Barring the
    /// node instead (Envoy's `previous_hosts` reasoning) is wrong here: it just
    /// failed for a reason that is already being fixed.
    Undecryptable,
}

impl ForwardRefusal {
    /// The byte this reason travels as in the `0x06` trailer.
    pub fn wire_code(self) -> u8 {
        match self {
            ForwardRefusal::Undecryptable => 1,
        }
    }

    /// The reason a trailer byte names. `None` for a code this build does not
    /// know — a newer peer's reason is read as no reason, which is today's
    /// behaviour, rather than as a malformed result.
    pub fn from_wire_code(code: u8) -> Option<Self> {
        match code {
            1 => Some(ForwardRefusal::Undecryptable),
            _ => None,
        }
    }
}

/// A single token's log-probability info for distributed inference responses.
/// Mirrors the type used by the local worker path so the same structure flows
/// through both code paths.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TokenLogProbEntry {
    /// The token text.
    pub token: String,
    /// Log probability of this token.
    pub logprob: f32,
    /// Top-N alternative tokens with their logprobs.
    pub top_logprobs: Vec<(String, f32)>,
}

impl LayerResult {
    /// Canonical empty/error response: no tokens, no activations, no spec
    /// logits, just a `finish_reason::Error(reason)`. Used by every site that
    /// has to fail a pending pipeline forward (encryption-session loss,
    /// pending-channel capacity exceeded, missing shards, stream-reader
    /// termination, dispatch failure). Centralising this constructor keeps
    /// the empty-error wire shape in one place — adding a new field to
    /// `LayerResult` only needs an update here, mirroring
    /// `ShardResponse::empty()` in `swarmllm-types`.
    pub fn error(request_id: uuid::Uuid, reason: impl Into<String>) -> Self {
        Self {
            request_id,
            token_ids: Vec::new(),
            finish_reason: Some(NetworkFinishReason::Error(reason.into())),
            activations: Vec::new(),
            sealed_token_ids: None,
            spec_logits: Vec::new(),
            matched_stop_sequence: None,
            token_logprobs: Vec::new(),
            // Every caller of this constructor is building a result rather
            // than receiving one. On the serving side that is a refusal about
            // to be serialised, and the flag is stripped in transit — so it
            // reaches the coordinator as `false` and is correctly credited as
            // a delivery. On the coordinator side the result never leaves the
            // process, and `true` is what stops a manufactured failure being
            // read as the peer having answered.
            locally_constructed: true,
            refusal: None,
            answers_step: None,
            prompt_blocks_stored: None,
            block_rows: None,
            served_us: None,
            how_served: None,
        }
    }

    /// Is this no answer but the rows that follow one
    /// ([`BlockRowsWanted::BEHIND`])?
    pub fn is_rows_behind(&self) -> bool {
        self.block_rows.as_ref().is_some_and(|r| {
            r.layers.last() == Some(&BlockRowsWanted::BEHIND) && !r.data.is_empty()
        })
    }

    /// Mark this result as the answer to the forward at `index_pos` over
    /// `layer_range`.
    pub fn answering(mut self, index_pos: u32, layer_range: (u32, u32)) -> Self {
        self.answers_step = Some(ResultStep {
            index_pos,
            layer_range,
            stream_seq: None,
        });
        self
    }

    /// Mark this result as the answer to `step` — the forward's position,
    /// layers and, for a streamed verify, its number.
    pub fn answering_step(mut self, step: ResultStep) -> Self {
        self.answers_step = Some(step);
        self
    }

    /// This error, marked as a refusal the sender can act on. See
    /// [`ForwardRefusal`] for which refusals exist and what each asks for.
    pub fn with_refusal(mut self, refusal: ForwardRefusal) -> Self {
        self.refusal = Some(refusal);
        self
    }
}

/// A single token streamed back from the final pipeline node to the originator.
/// Used for SSE streaming in distributed inference.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StreamingToken {
    pub request_id: uuid::Uuid,
    pub token_id: u32,
    pub finish_reason: Option<NetworkFinishReason>,
    /// Pre-decoded token text. Populated by the remote-generate fast path so
    /// the coordinator doesn't need to hold the tokenizer. Empty on the
    /// per-token pipeline path (backward-compatible via serde default).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub text: String,
    /// Token counts for the final "done" event. Populated only when
    /// `finish_reason` is `Some`. Ignored on in-flight tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<GenerateUsage>,
    /// User-provided stop sequence that triggered termination, if any.
    /// Populated only on the terminal token (`finish_reason == Some(Stop)`),
    /// and only when the remote worker's stop-string detection produced a
    /// match. Mirrors the local-worker contract; safe to leave `None` on
    /// in-flight tokens or when EOS terminated generation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matched_stop_sequence: Option<String>,
    /// Optional per-token log probability streamed alongside the token text
    /// for distributed remote-generate. Empty when `logprobs=false` in the
    /// request or when the remote worker doesn't compute logprobs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logprob: Option<TokenLogProbEntry>,
    /// The reply's token ids accepted since the last token sent, for a
    /// requester that guesses (`DelegatedSplit::guesses`, #318). `None`
    /// everywhere else.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reply_ids: Option<ReplyIds>,
}

#[derive(Clone, Debug, Serialize, Deserialize, Default)]
pub struct GenerateUsage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    /// How many of the prompt's tokens that computer did not read again: they
    /// were in its prompt cache. `None` from a computer older than v0.3.359.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_prompt_tokens: Option<u32>,
    /// How the computer that wrote a whole reply guessed ahead — its own
    /// word, told with the reply's last frame and only LOGGED by the requester
    /// (never priced: a peer chose these numbers). `None` from an older
    /// computer and from a split led there; a record this build cannot read
    /// is `None` too, never a failed frame ([`how_guessed_or_none`]).
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "how_guessed_or_none"
    )]
    pub how_guessed: Option<HowGuessed>,
}

/// `GenerateUsage::how_guessed` as read off the wire: a record in a shape this
/// build does not know (a count dropped, a tag that is not a word) is `None`,
/// so the reply's last frame — which ends the reply — still decodes
/// (security review 2026-11-14). serde's `untagged` + `IgnoredAny` fallback.
fn how_guessed_or_none<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<Option<HowGuessed>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Read {
        Known(HowGuessed),
        Other(serde::de::IgnoredAny),
    }
    Ok(match Option::<Read>::deserialize(d)? {
        Some(Read::Known(how)) => Some(how),
        Some(Read::Other(_)) | None => None,
    })
}

/// How a whole reply's writer guessed ahead (#3, diagnosis, 2026-11-14).
///
/// A hand-off's speed is mostly how many tokens a check kept, and that was
/// known only in the far computer's own log. Prior art: llama.cpp's server
/// returns `draft_n` / `draft_n_accepted` in a reply's final timings
/// (`server_slot_stats::to_json`); this adds WHY no block drafter guessed,
/// which neither llama.cpp nor vLLM reports. Counts and fixed words only —
/// nothing a peer writes here is text.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HowGuessed {
    /// Whether guesses were checked on this reply.
    #[serde(default)]
    pub path: GuessPath,
    /// The speculating loop's rounds (plain steps included), the tokens they
    /// wrote, and the guesses its checks kept.
    #[serde(default)]
    pub rounds: u32,
    #[serde(default)]
    pub produced: u32,
    #[serde(default)]
    pub accepted: u32,
    /// The block drafter's share of those rounds (#428).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub block: Option<Guesser>,
    /// The file's own guess head's share (#425).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head: Option<Guesser>,
    /// A card/processor split's card guesses' share.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub card: Option<Guesser>,
    /// The block drafter beside the model, or why there is none.
    #[serde(default)]
    pub block_drafter: BlockDrafterState,
    /// A small sibling model's share, guessing beside a whole model on the
    /// processor (#541).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sibling: Option<Guesser>,
    /// The sibling beside the model, or why there is none (#541) — what a
    /// processor peer's replies say of the room it found for one. Told only
    /// with `Speculated` (the lone loop, which attaches it); `Unknown` on every
    /// plain frame alike, or it would say which loop ran (#389 (a)).
    #[serde(default)]
    pub sibling_drafter: SiblingState,
    /// The load this reply's first word waited for, no longer than it waited.
    /// Whoever began the load: a reply told only of its own would say, by the
    /// word's absence, that another request had begun it (#389 (a)).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loaded: Option<LoadTook>,
}

/// A model's load, as the computer that did it timed it (#424). A cold
/// hand-off's first word waited 34 s on a computer whose disk nobody here
/// knew (2026-12-28): reading against the rest says which of the two it was.
/// Prior art: Ollama answers with a `load_duration` beside its timings.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoadTook {
    /// The whole load, any guesser's beside the model included. Never with how
    /// much was read: a size beside a time cut to the reply's own wait would
    /// say the load was under way before it came.
    #[serde(default)]
    pub ms: u32,
    /// Of it, waiting for the files.
    #[serde(default)]
    pub read_ms: u32,
}

/// One guesser's rounds, the guesses it proposed and those a check kept.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Guesser {
    pub rounds: u32,
    pub proposed: u32,
    pub accepted: u32,
}

/// The decode loop a reply was written by.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GuessPath {
    /// Guesses were checked on this reply.
    Speculated,
    /// No guesses checked on this reply — and never WHY: the batched loop is
    /// taken while another request decodes on the worker, so saying so (or
    /// saying "speculating, found nothing", which only an idle worker runs)
    /// would tell a peer when the computer was busy, perhaps for its owner
    /// (#389 (a), security review 2026-11-14).
    Plain,
    /// A word a newer computer sent.
    #[default]
    #[serde(other)]
    Unknown,
}

/// Whether a block drafter sits beside the model, and if not, why.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlockDrafterState {
    Attached,
    /// Attached in system memory beside a card that had no room for it.
    AttachedInSystemMemory,
    /// No drafter file beside the model.
    NotHeld,
    /// Switched off on that computer.
    Off,
    /// The layers loaded do not start the model, or hold no output head.
    NotThisSegment,
    /// The model's own guess head (on the processor) or helper (Gemma 4's)
    /// writes faster.
    HeadWritesFaster,
    /// Its weights do not fit beside one conversation of the model.
    NoRoom,
    /// Its file did not load.
    FailedToLoad,
    /// Not asked, or a word a newer computer sent.
    #[default]
    #[serde(other)]
    Unknown,
}

/// Whether a small sibling model guesses beside a whole model, and if not, why
/// (#541).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SiblingState {
    Attached,
    /// None held there suits the model (or none is wanted: switched off, a
    /// recurrent model).
    NoneHeld,
    /// The model is not whole on the processor there.
    NotThisPlacement,
    /// Its weights and cache do not fit beside one conversation of the model.
    NoRoom,
    /// Its parts did not load.
    FailedToLoad,
    /// Not asked, or a word a newer computer sent.
    #[default]
    #[serde(other)]
    Unknown,
}

/// Request a remote peer to run the full generation loop for a single-segment
/// pipeline. The remote tokenizes the prompt, prefills, runs the decode loop
/// in its local worker subprocess (no per-token IPC round trip to the
/// coordinator), and streams back each generated token as a `StreamingToken`.
///
/// Only eligible when:
/// - the pipeline is single-segment (one peer holds the entire layer range)
/// - no TP groups
/// - no vision / LoRA / pipeline sealing (those need coordinator involvement)
///
/// Reduces the per-token latency from ~140 ms (libp2p substream + IPC round
/// trip per token) to ~network-transit + compute (~20-30 ms on loopback).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RemoteGenerateRequest {
    pub request_id: uuid::Uuid,
    pub model_id: ModelId,
    pub layer_range: (u32, u32),
    /// Already-formatted prompt (chat template applied by coordinator).
    pub prompt: String,
    pub sampling: SamplingParams,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    /// `Some` asks the receiver to COORDINATE a split rather than run the
    /// whole model: it holds the model's first layers, plans the rest among
    /// its own peers with itself at the head, runs the decode loop and
    /// streams the reply back exactly as a whole-model hand-off does
    /// (`docs/FUTURE_WORK.md` #143). `layer_range` then names the whole model
    /// and `prompt` is informational — the receiver renders `messages` itself,
    /// so every path its own planner can choose builds the prompt the one way
    /// it always does.
    ///
    /// Sent only to a peer advertising `features::DELEGATED_SPLIT`; an older
    /// one would refuse it as a whole model it does not hold.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delegation: Option<DelegatedSplit>,
    /// The requester asks to be told how far the prompt has been read while
    /// it waits for the first token (`SwarmMessage::PromptProgress`, #430).
    /// Set only for a whole-model hand-off to a peer advertising
    /// `features::PROMPT_PROGRESS`; an older peer never sees it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub wants_prompt_progress: bool,
    /// The JSON the reply is held to (#336) — `sampling.reply_grammar`, which
    /// `SamplingParams` skips on every wire, carried beside it on this one
    /// message (#587). Sent only to a peer advertising `features::HELD_DRAW`,
    /// which settles it again with its OWN compiler options and bounds before
    /// a draw is held to it; an older peer would ignore it and write the reply
    /// unheld.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reply_grammar: Option<ReplyGrammar>,
    /// The reply's scratchpad budget (#587) — `sampling.scratchpad_budget`,
    /// carried beside it as [`Self::reply_grammar`] is, to the same peers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scratchpad_budget: Option<u32>,
    /// Populated locally after receiving from the network — never on the wire.
    #[serde(skip)]
    pub sender_peer_bytes: Option<Vec<u8>>,
}

/// The conversation a delegated split is asked to answer — what the
/// requester's own router would have rendered, so the delegate's renders it
/// the same way (`InferenceRequest::messages` and `tools`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DelegatedSplit {
    pub messages: Vec<ChatMessage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<serde_json::Value>>,
    /// The requester will send guesses for this reply (#318). Set only for a
    /// head advertising `features::REQUESTER_GUESSES`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guesses: Option<GuessesAsked>,
    /// The requester's `swarm_route` instruction, for the head to plan under
    /// (#318 (b)). Set only for a head advertising `features::CARRIED_ROUTE`;
    /// a request with an instruction is never handed to one that does not.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub route: Option<CarriedRoute>,
    /// The caller's chat-template variables (#391). Set only for a head
    /// advertising `features::TEMPLATE_VARS`; a request carrying them is never
    /// handed to one that does not.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub template_vars: Option<TemplateVars>,
    /// The conversation's pictures (`ChatMessage::images` crosses no wire, #741).
    /// Set only for a head that takes them (`SharedState::pictures_cross_to`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pictures: Vec<PictureRows>,
}

/// Variables a caller asked its chat template to be rendered with (#391) —
/// `chat_template_kwargs` as vLLM, SGLang and llama.cpp's server take it.
/// `enable_thinking` is the one the families people run read (Qwen 3 / 3.5,
/// Gemma 4). Settled once at each API's door (`chat_template::vars`), carried
/// beside `messages` and `tools`, and given to the template UNDER the
/// renderer's own variables (`messages`, `tools`, …), which no caller's name
/// replaces (`chat_template::apply_chat_template`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct TemplateVars(pub serde_json::Map<String, serde_json::Value>);

/// A requester's `swarm_route` instruction as its head receives it (#318 (b)).
/// Every part of it only SHRINKS the head's candidate set, as it shrank the
/// requester's; the head reads it from where it stands
/// (`route_override::led_override`): an entry naming the head is what the
/// head pretends to hold, and `requester_holds` applies to the peer that
/// handed the request over.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct CarriedRoute {
    /// The requester's `pretend_local_holds` — about the requester itself.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub requester_holds: Option<PretendLocalHolds>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub exclude_node_prefixes: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub peer_holds: Vec<(String, PretendLocalHolds)>,
}

/// What a requester that will guess for a split's head tells it (#318).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct GuessesAsked {
    /// The shared noise the requester's drafter draws with
    /// (`inference::coupled_noise`), so at a temperature above zero a close
    /// drafter reproduces the target's SAMPLE. `None` for a greedy reply,
    /// where both sides take the argmax.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coupling_seed: Option<u64>,
    /// How many tokens the requester's tokenizer made of the prompt. The noise
    /// is keyed by absolute position, so the head draws with it only where its
    /// own prompt is as long; otherwise guesses are still checked, uncoupled.
    pub prompt_tokens: u32,
}

/// Reply token ids a head attaches to its text stream for a requester that
/// guesses (#318): `ids` are the reply's tokens from position `from` (0 is
/// the reply's first token), in the target's own vocabulary.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct ReplyIds {
    pub from: u32,
    pub ids: Vec<u32>,
}

/// Finish reason for network protocol messages (distinct from inference::executor::FinishReason).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum NetworkFinishReason {
    Stop,
    MaxTokens,
    Error(String),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InferenceError {
    pub request_id: uuid::Uuid,
    pub error: String,
    pub recoverable: bool,
}

#[cfg(test)]
mod chunk_assembly_tests {
    use super::*;
    use uuid::Uuid;

    fn base_template() -> LayerForward {
        LayerForward {
            request_id: Uuid::from_u128(0xFEED_FACE_DEAD_BEEF_1234_5678_9ABC_DEF0),
            sequence_num: 1,
            index_pos: 0,
            activations: Vec::new(),
            format: TensorFormat::FP32,
            model_id: ModelId("test-model".into()),
            layer_range: (0, 8),
            tp_meta: None,
            vision_embeddings: None,
            chain: Vec::new(),
            sender_peer_bytes: None,
            requester_node_id: None,
            pre_embedded: false,
            generated_ids: Vec::new(),
            adapter_id: None,
            draft_tokens: Vec::new(),
            spec_logits_requested: false,
            spec_walk_at_tail: false,
            rows_may_skip: false,
            coupling_seed: None,
            stream_seq: None,
            truncate_kv_to: None,
            prompt_cache: None,
            chunk_meta: None,
            // In-process only (`serde(skip)`): a decoded forward always has
            // `None`, which is what these round-trip tests assert against.
            sampling: None,
            prompt_span: None,
            image_spans: Vec::new(),
            draft_parents: Vec::new(),
            draft_tree_from: None,
            stream_lookahead: None,
            block_rows_wanted: None,
            stream_branch: None,
            flow_walk: None,
            fresh_slice: false,
        }
    }

    /// A request that crossed the network is never the owner's, whatever the
    /// sender's node said: the field is local, and its default is the safe
    /// answer (#337).
    #[test]
    fn a_request_off_the_wire_is_never_the_owners() {
        let request = InferenceRequest::local(
            ModelId("m".into()),
            Vec::new(),
            SamplingParams::default(),
            false,
            None,
            None,
            None,
            None,
            KeepAsked::Unasked,
            RequestedBy::Owner,
        );
        let bytes = serde_json::to_vec(&request).unwrap();
        assert!(!String::from_utf8_lossy(&bytes).contains("requested_by"));
        let arrived: InferenceRequest = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(request.requested_by, RequestedBy::Owner);
        assert_eq!(arrived.requested_by, RequestedBy::NotTheOwner);
    }

    /// A delegated split's template variables (#391) cross the wire as the
    /// caller's plain object; without any, nothing new is sent, and an older
    /// sender's delegation (no such field) arrives as "none asked".
    #[test]
    fn a_delegations_template_vars_cross_the_wire_and_are_absent_when_unasked() {
        let mut vars = serde_json::Map::new();
        vars.insert("enable_thinking".into(), serde_json::json!(false));
        let asked = DelegatedSplit {
            messages: Vec::new(),
            tools: None,
            guesses: None,
            route: None,
            template_vars: Some(TemplateVars(vars.clone())),
            pictures: Vec::new(),
        };
        let json = serde_json::to_value(&asked).unwrap();
        assert!(json.get("pictures").is_none(), "words alone name none");
        assert_eq!(
            json["template_vars"],
            serde_json::json!({"enable_thinking": false})
        );
        let back: DelegatedSplit = serde_json::from_value(json).unwrap();
        assert_eq!(back.template_vars, Some(TemplateVars(vars)));

        let unasked = DelegatedSplit {
            template_vars: None,
            ..asked
        };
        let json = serde_json::to_value(&unasked).unwrap();
        assert!(json.get("template_vars").is_none());
        let older: DelegatedSplit =
            serde_json::from_value(serde_json::json!({"messages": []})).unwrap();
        assert_eq!(older.template_vars, None);
    }

    #[test]
    fn chunk_meta_is_final_only_for_last_index() {
        assert!(!ChunkMeta {
            chunk_idx: 0,
            total_chunks: 4
        }
        .is_final());
        assert!(!ChunkMeta {
            chunk_idx: 1,
            total_chunks: 4
        }
        .is_final());
        assert!(!ChunkMeta {
            chunk_idx: 2,
            total_chunks: 4
        }
        .is_final());
        assert!(ChunkMeta {
            chunk_idx: 3,
            total_chunks: 4
        }
        .is_final());
    }

    #[test]
    fn assembly_state_reports_complete_after_all_slots_filled() {
        let mut state = ChunkAssemblyState::new(3, base_template(), vec![1, 2, 3]);
        assert!(!state.is_complete());
        state.received[0] = Some(vec![1, 2]);
        state.filled = 1;
        assert!(!state.is_complete());
        state.received[2] = Some(vec![5, 6]);
        state.filled = 2;
        assert!(!state.is_complete());
        state.received[1] = Some(vec![3, 4]);
        state.filled = 3;
        assert!(state.is_complete());
    }

    #[test]
    fn assembly_concatenates_chunks_in_index_order() {
        let mut state = ChunkAssemblyState::new(3, base_template(), vec![]);
        state.received[2] = Some(vec![7, 8, 9]);
        state.received[0] = Some(vec![1, 2, 3]);
        state.received[1] = Some(vec![4, 5, 6]);
        state.filled = 3;
        assert_eq!(state.assemble(), vec![1, 2, 3, 4, 5, 6, 7, 8, 9]);
    }

    /// **A peer that predates `max_tokens_explicit` must still be understood,
    /// and must still understand us.** This is the additive-protocol contract
    /// from `.claude/rules/architecture.md`: a new optional field may not make
    /// any message undecodable in either direction.
    ///
    /// Old → new: the field is simply absent, and `#[serde(default)]` reads
    /// `false` — "not explicit" — so that peer's request is CLAMPED to the
    /// window rather than refused. More permissive, never less.
    #[test]
    fn a_peer_without_the_explicit_flag_is_read_as_not_explicit() {
        let from_an_older_peer = r#"{
            "temperature": 0.7, "top_p": 0.9, "top_k": 40,
            "max_tokens": 2048, "stop": [],
            "frequency_penalty": 0.0, "presence_penalty": 0.0
        }"#;
        let p: SamplingParams = serde_json::from_str(from_an_older_peer).unwrap();
        assert_eq!(p.max_tokens, 2048);
        assert!(
            !p.max_tokens_explicit,
            "an absent flag means the budget was not the caller's choice"
        );
    }

    /// New → old: `max_tokens` stays a plain number on the wire, so a peer that
    /// has never heard of the flag reads exactly what it reads today and
    /// ignores the extra field. If this ever serialises `max_tokens` as `null`
    /// or omits it, every older peer fails to deserialise the whole request.
    #[test]
    fn the_wire_still_carries_a_concrete_max_tokens_for_older_peers() {
        let v = serde_json::to_value(SamplingParams::default()).unwrap();
        assert!(
            v.get("max_tokens").and_then(|m| m.as_u64()).is_some(),
            "max_tokens must stay a concrete number on the wire, got {:?}",
            v.get("max_tokens")
        );
        assert_eq!(v["max_tokens"], DEFAULT_REPLY_BUDGET);
    }

    #[test]
    fn assembly_with_uneven_chunks_preserves_total_length() {
        // 5000 bytes, K=3 → 2048, 2048, 904
        let mut state = ChunkAssemblyState::new(3, base_template(), vec![]);
        state.received[0] = Some(vec![0xAAu8; 2048]);
        state.received[1] = Some(vec![0xBBu8; 2048]);
        state.received[2] = Some(vec![0xCCu8; 904]);
        state.filled = 3;
        let asm = state.assemble();
        assert_eq!(asm.len(), 5000);
        assert_eq!(asm[0], 0xAA);
        assert_eq!(asm[2047], 0xAA);
        assert_eq!(asm[2048], 0xBB);
        assert_eq!(asm[4095], 0xBB);
        assert_eq!(asm[4096], 0xCC);
        assert_eq!(asm[4999], 0xCC);
    }
}

// ---------------------------------------------------------------------------
// Per-request routing override
//
// A LOCAL planning instruction that rides on `InferenceRequest` and is skipped
// by every codec, exactly like `cancel`: no peer is ever told the coordinator
// was pretending, so this is not a protocol change and needs no feature bit.
// The API shape it is parsed from, and the reasoning for what it deliberately
// cannot do, live in `swarmllm::inference::route_override`.
// ---------------------------------------------------------------------------

/// How much of a model this node should be treated as holding while planning.
///
/// `Copy` because it is two integers at most, and the fast-path gate reads it
/// out of a borrowed override on a per-request path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PretendLocalHolds {
    /// Plan against what this node really holds. The default.
    Everything,
    /// Plan as though this node held none of it, forcing every layer onto peers.
    Nothing,
    /// Plan as though this node held only these shard indices, inclusive at both
    /// ends — the same spelling as `inference.shard_range`, so a scenario
    /// written here can be transplanted into a config without re-learning it.
    Shards(u32, u32),
}

/// The parsed `swarm_route` block of a request.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoutePlanOverride {
    /// `None` when the caller said nothing about local holdings.
    pub pretend_local_holds: Option<PretendLocalHolds>,
    /// Node ids to leave out of the candidate set, as lowercase hex prefixes —
    /// the same short form the logs, the diagnostics report and the peer list
    /// all print, so a node can be excluded by copying it off a screen.
    pub exclude_node_prefixes: Vec<String>,
    /// Per peer (a hex prefix, as above): plan as though that peer held only
    /// these shards. The peer-side sibling of `pretend_local_holds`, and like it
    /// only ever SHRINKS the candidate set — which is how a benchmark makes the
    /// two-machine split it wants to measure the only plan there is, while the
    /// plan itself is still the search's.
    #[serde(default)]
    pub peer_holds: Vec<(String, PretendLocalHolds)>,
    /// This node must LEAD the plan: no peer may take the first segment, so the
    /// plan either starts here or does not exist. Set only on a request a peer
    /// DELEGATED to us (`RemoteGenerateRequest::delegation`, FUTURE_WORK #143):
    /// the requester chose this node to read its plaintext prompt — the trust
    /// bar it applies to layer 0 — so handing layer 0 to anyone else would read
    /// the prompt to a node the requester never vetted, and handing the whole
    /// model to one peer would delegate a second time. Never parsed from a
    /// client's `swarm_route` block.
    #[serde(default)]
    pub lead_here: bool,
}

impl RoutePlanOverride {
    /// Nothing was asked for, so planning is untouched.
    ///
    /// Checked before the map is consulted at all, so an override that parsed to
    /// no instruction costs the scheduler nothing.
    pub fn is_noop(&self) -> bool {
        self.pretend_local_holds.is_none()
            && self.exclude_node_prefixes.is_empty()
            && self.peer_holds.is_empty()
            && !self.lead_here
    }

    /// The instruction a delegated split is planned under: lead it here, and
    /// change nothing else.
    pub fn lead_here() -> Self {
        Self {
            lead_here: true,
            ..Self::default()
        }
    }

    /// May a PEER take the first segment of this plan?
    pub fn lets_peer_lead(&self) -> bool {
        !self.lead_here
    }

    /// Should this node be treated as holding `shard_index` of the model?
    ///
    /// Answers for the LOCAL node only — `excludes_peer` is the question for
    /// everyone else, and the two are deliberately separate because pretending
    /// about ourselves and pretending about a peer mean different things: one
    /// changes what we would run, the other what we would ask for.
    pub fn local_holds(&self, shard_index: u32) -> bool {
        match self.pretend_local_holds {
            None | Some(PretendLocalHolds::Everything) => true,
            Some(PretendLocalHolds::Nothing) => false,
            Some(PretendLocalHolds::Shards(start, end)) => {
                shard_index >= start && shard_index <= end
            }
        }
    }

    /// Should `node_id` — a PEER — be treated as holding `shard_index`? True
    /// unless a `peer_holds` entry names it; the first entry whose prefix
    /// matches decides.
    pub fn peer_holds_shard(&self, node_id: &NodeId, shard_index: u32) -> bool {
        if self.peer_holds.is_empty() {
            return true;
        }
        let hex = hex::encode(node_id.0);
        match self
            .peer_holds
            .iter()
            .find(|(prefix, _)| hex.starts_with(prefix.as_str()))
        {
            None | Some((_, PretendLocalHolds::Everything)) => true,
            Some((_, PretendLocalHolds::Nothing)) => false,
            Some((_, PretendLocalHolds::Shards(start, end))) => {
                shard_index >= *start && shard_index <= *end
            }
        }
    }

    /// Has the caller asked for this peer to be left out?
    pub fn excludes_peer(&self, node_id: &NodeId) -> bool {
        if self.exclude_node_prefixes.is_empty() {
            return false;
        }
        let hex = hex::encode(node_id.0);
        self.exclude_node_prefixes
            .iter()
            .any(|p| hex.starts_with(p.as_str()))
    }
}

#[cfg(test)]
mod delegated_split_wire_tests {
    use super::*;

    fn request(delegation: Option<DelegatedSplit>) -> RemoteGenerateRequest {
        RemoteGenerateRequest {
            request_id: uuid::Uuid::from_u128(7),
            model_id: ModelId("m".into()),
            layer_range: (0, 32),
            prompt: "rendered".into(),
            sampling: SamplingParams::default(),
            session_id: None,
            delegation,
            wants_prompt_progress: false,
            reply_grammar: None,
            scratchpad_budget: None,
            sender_peer_bytes: None,
        }
    }

    /// A whole-model hand-off is encoded exactly as before the field existed,
    /// so every older peer reads it unchanged — and a request from one (no
    /// field at all) decodes as a whole-model hand-off.
    #[test]
    fn a_whole_model_hand_off_carries_no_delegation_on_the_wire() {
        let json = serde_json::to_value(request(None)).unwrap();
        assert!(json.get("delegation").is_none(), "{json}");
        let back: RemoteGenerateRequest = serde_json::from_value(json).unwrap();
        assert!(back.delegation.is_none());
    }

    /// A hand-off that does not ask for prompt progress (#430) is encoded as
    /// before the field existed, and one from an older requester decodes as
    /// not asking; one that asks says so on the wire.
    #[test]
    fn only_a_request_asking_for_prompt_progress_carries_the_field() {
        let json = serde_json::to_value(request(None)).unwrap();
        assert!(json.get("wants_prompt_progress").is_none(), "{json}");
        let back: RemoteGenerateRequest = serde_json::from_value(json).unwrap();
        assert!(!back.wants_prompt_progress);
        let mut asking = request(None);
        asking.wants_prompt_progress = true;
        let json = serde_json::to_value(&asking).unwrap();
        assert_eq!(json["wants_prompt_progress"], serde_json::json!(true));
        let back: RemoteGenerateRequest = serde_json::from_value(json).unwrap();
        assert!(back.wants_prompt_progress);
    }

    /// #587: a request whose draws are not held is encoded exactly as before
    /// the fields existed; one whose are carries the grammar and the budget
    /// across unchanged — `SamplingParams` itself still skips both.
    #[test]
    fn a_held_draw_crosses_beside_the_sampling_only_when_there_is_one() {
        let json = serde_json::to_value(request(None)).unwrap();
        assert!(json.get("reply_grammar").is_none(), "{json}");
        assert!(json.get("scratchpad_budget").is_none(), "{json}");
        let mut held = request(None);
        let grammar = ReplyGrammar {
            schema: serde_json::json!({"type": "object", "required": ["a"]}),
            written: "{\"a\": ".into(),
        };
        held.reply_grammar = Some(grammar.clone());
        held.scratchpad_budget = Some(48);
        held.sampling.reply_grammar = Some(std::sync::Arc::new(grammar.clone()));
        let json = serde_json::to_value(&held).unwrap();
        assert!(
            json["sampling"].get("reply_grammar").is_none(),
            "the sampling itself never carries it: {json}"
        );
        let back: RemoteGenerateRequest = serde_json::from_value(json).unwrap();
        assert_eq!(back.reply_grammar, Some(grammar));
        assert_eq!(back.scratchpad_budget, Some(48));
        assert!(back.sampling.reply_grammar.is_none());
    }

    /// A delegated split carries the conversation and the tools as given.
    #[test]
    fn a_delegated_split_round_trips_its_conversation() {
        let sent = request(Some(DelegatedSplit {
            messages: vec![ChatMessage {
                role: Role::User,
                content: "hello".into(),
                images: vec![],
                tool: Default::default(),
            }],
            tools: Some(vec![serde_json::json!({"type": "function"})]),
            guesses: Some(GuessesAsked {
                coupling_seed: Some(7),
                prompt_tokens: 12,
            }),
            route: Some(CarriedRoute {
                requester_holds: Some(PretendLocalHolds::Nothing),
                exclude_node_prefixes: vec!["abcd".into()],
                peer_holds: vec![("bf7b".into(), PretendLocalHolds::Shards(4, 7))],
            }),
            template_vars: None,
            pictures: Vec::new(),
        }));
        let bytes = serde_json::to_vec(&sent).unwrap();
        let back: RemoteGenerateRequest = serde_json::from_slice(&bytes).unwrap();
        let d = back.delegation.expect("delegation survives the wire");
        assert_eq!(d.messages.len(), 1);
        assert_eq!(d.messages[0].content, "hello");
        assert_eq!(d.tools.map(|t| t.len()), Some(1));
        assert_eq!(
            d.guesses,
            Some(GuessesAsked {
                coupling_seed: Some(7),
                prompt_tokens: 12,
            })
        );
        let route = d.route.expect("the route survives the wire");
        assert_eq!(route.requester_holds, Some(PretendLocalHolds::Nothing));
        assert_eq!(route.exclude_node_prefixes, vec!["abcd".to_string()]);
        assert_eq!(
            route.peer_holds,
            vec![("bf7b".to_string(), PretendLocalHolds::Shards(4, 7))]
        );
    }

    /// A delegation that will not guess, and a token carrying no ids, are
    /// encoded exactly as before the fields existed (#318) — an older peer
    /// reads them unchanged, and one from it decodes as "no guesses".
    #[test]
    fn a_reply_with_no_guesses_is_encoded_as_before() {
        let sent = request(Some(DelegatedSplit {
            messages: vec![],
            tools: None,
            guesses: None,
            route: None,
            template_vars: None,
            pictures: Vec::new(),
        }));
        let json = serde_json::to_value(&sent).unwrap();
        assert!(json["delegation"].get("guesses").is_none(), "{json}");
        assert!(json["delegation"].get("route").is_none(), "{json}");
        assert!(json["delegation"].get("template_vars").is_none(), "{json}");
        let token = StreamingToken {
            request_id: uuid::Uuid::nil(),
            token_id: 3,
            finish_reason: None,
            text: "x".into(),
            usage: None,
            matched_stop_sequence: None,
            logprob: None,
            reply_ids: None,
        };
        let json = serde_json::to_value(&token).unwrap();
        assert!(json.get("reply_ids").is_none(), "{json}");
        let older = serde_json::json!({"request_id": uuid::Uuid::nil(), "token_id": 3, "finish_reason": null});
        let back: StreamingToken = serde_json::from_value(older).unwrap();
        assert!(back.reply_ids.is_none());
        let with = StreamingToken {
            reply_ids: Some(ReplyIds {
                from: 4,
                ids: vec![9, 8],
            }),
            ..token
        };
        let back: StreamingToken =
            serde_json::from_slice(&serde_json::to_vec(&with).unwrap()).unwrap();
        assert_eq!(
            back.reply_ids,
            Some(ReplyIds {
                from: 4,
                ids: vec![9, 8]
            })
        );
    }

    /// How a reply's writer guessed rides the last frame's usage: absent when
    /// unknown, read by an older requester as nothing (it ignores the key), and
    /// a word a newer writer sends reads as `Unknown`, never a failed frame.
    #[test]
    fn how_a_reply_was_guessed_is_additive_on_the_wire() {
        let plain = GenerateUsage {
            prompt_tokens: 5,
            completion_tokens: 7,
            cached_prompt_tokens: None,
            how_guessed: None,
        };
        let json = serde_json::to_value(&plain).unwrap();
        assert!(json.get("how_guessed").is_none(), "{json}");
        assert!(json.get("cached_prompt_tokens").is_none(), "{json}");
        let told = GenerateUsage {
            cached_prompt_tokens: Some(4),
            how_guessed: Some(HowGuessed {
                path: GuessPath::Speculated,
                rounds: 10,
                produced: 31,
                accepted: 21,
                block: Some(Guesser {
                    rounds: 6,
                    proposed: 90,
                    accepted: 18,
                }),
                head: None,
                card: None,
                block_drafter: BlockDrafterState::Attached,
                sibling: Some(Guesser {
                    rounds: 4,
                    proposed: 12,
                    accepted: 9,
                }),
                sibling_drafter: SiblingState::Attached,
                loaded: Some(LoadTook {
                    ms: 13_900,
                    read_ms: 12_800,
                }),
            }),
            ..plain
        };
        let json = serde_json::to_value(&told).unwrap();
        // An older requester's `GenerateUsage` has only the two counts.
        #[derive(serde::Deserialize)]
        struct OlderUsage {
            prompt_tokens: u32,
            completion_tokens: u32,
        }
        let older: OlderUsage = serde_json::from_value(json.clone()).unwrap();
        assert_eq!((older.prompt_tokens, older.completion_tokens), (5, 7));
        let back: GenerateUsage = serde_json::from_value(json).unwrap();
        assert_eq!(back.how_guessed, told.how_guessed);
        assert_eq!(back.cached_prompt_tokens, Some(4));
        let newer = serde_json::json!({
            "prompt_tokens": 1,
            "completion_tokens": 2,
            "how_guessed": {
                "path": "a_loop_not_yet_written",
                "rounds": 0, "produced": 0, "accepted": 0,
                "block_drafter": "a_reason_not_yet_written",
                "sibling_drafter": "a_reason_not_yet_written"
            }
        });
        let back: GenerateUsage = serde_json::from_value(newer).unwrap();
        let how = back.how_guessed.unwrap();
        assert_eq!(how.path, GuessPath::Unknown);
        assert_eq!(how.block_drafter, BlockDrafterState::Unknown);
        assert_eq!(how.sibling_drafter, SiblingState::Unknown);
        // A dropped count reads as none of it; a shape this build cannot read
        // at all is no record — never a frame that fails to decode.
        let dropped = serde_json::json!({
            "prompt_tokens": 1, "completion_tokens": 2,
            "how_guessed": {"path": "speculated"}
        });
        let back: GenerateUsage = serde_json::from_value(dropped).unwrap();
        assert_eq!(back.how_guessed.unwrap().rounds, 0);
        let odd = serde_json::json!({
            "prompt_tokens": 1, "completion_tokens": 2,
            "how_guessed": {"path": 7, "rounds": "many"}
        });
        let back: GenerateUsage = serde_json::from_value(odd).unwrap();
        assert_eq!((back.completion_tokens, back.how_guessed), (2, None));
        let null = serde_json::json!({
            "prompt_tokens": 1, "completion_tokens": 2, "how_guessed": null
        });
        let back: GenerateUsage = serde_json::from_value(null).unwrap();
        assert!(back.how_guessed.is_none());
    }
}
