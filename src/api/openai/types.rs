use serde::{Deserialize, Serialize};

use crate::types::{ChatMessage, ImageData, SamplingParams, ToolCallTurn, ToolTurn};

use super::DEFAULT_TOP_K;

// ---- Request types ----

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionRequest {
    pub model: String,
    pub messages: Vec<ApiChatMessage>,
    /// As sent, like `top_p`: this struct is what a cloud provider receives, and
    /// a default written into it reads there as the caller's choice, which
    /// current Claude models refuse. The defaults for a model run here are
    /// `to_sampling_params`'s.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    /// Upper bound on generated tokens. Accept either `max_tokens` (legacy)
    /// or `max_completion_tokens` (the spelling current OpenAI SDKs default to
    /// for o-series / gpt-5 reasoning models). Without this alias, a caller
    /// targeting a reasoning model through our proxy silently gets the default
    /// budget, and reasoning tokens eat the whole of it before any content is
    /// emitted.
    ///
    /// `None` means the caller named no budget — NOT that it asked for zero.
    /// OpenAI itself treats an absent `max_tokens` as "whatever the context
    /// allows", so resolving it to a flat constant here and checking that
    /// constant against the model's window is what refused every non-empty
    /// prompt on every 2048-context model (report #001). The resolution happens
    /// on the serving node, which is the only place the real window is known.
    ///
    /// Not serialized when unset, like every field below that a provider would
    /// read as the caller's choice (#665): OpenAI's reasoning models refuse a
    /// penalty or `logprobs` by name, whatever its value.
    #[serde(
        default,
        alias = "max_completion_tokens",
        skip_serializing_if = "Option::is_none"
    )]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop: Option<StopSequence>,
    #[serde(default, skip_serializing_if = "is_unset")]
    pub frequency_penalty: f32,
    #[serde(default, skip_serializing_if = "is_unset")]
    pub presence_penalty: f32,
    /// Tool definitions for function calling (OpenAI-compatible).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<ToolDefinition>>,
    /// Controls which tool the model calls: "none", "auto", or {"type":"function","function":{"name":"..."}}.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<serde_json::Value>,
    /// Whether to return log probabilities for output tokens.
    #[serde(default, skip_serializing_if = "is_unset")]
    pub logprobs: bool,
    /// Number of top log probabilities to return per token (0-20). Requires logprobs=true.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_logprobs: Option<u32>,
    /// Structured output format. `to_internal_messages` prepends a system
    /// message asking for JSON (and the schema), and where a worker on this
    /// node runs the whole model every token is held to it as well
    /// (`reply_grammar`, #336); elsewhere — a split, a peer — it is the
    /// instruction alone.
    /// - `{"type": "json_object"}` — one JSON object
    /// - `{"type": "json_schema", "json_schema": {"name": "...", "schema": {...}}}` — that schema
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_format: Option<ResponseFormat>,
    /// `response_format` as the worker holds the reply to it (#336): set ONLY
    /// by `validate_chat_request`, which settles it once at the door
    /// (`inference::reply_grammar`), and read only by `to_sampling_params`.
    /// Never from the body, never serialized — a forwarded or proxied request
    /// carries `response_format` itself, settled again where it lands.
    #[serde(skip)]
    pub reply_grammar: Option<std::sync::Arc<crate::types::ReplyGrammar>>,
    /// The variables the chat template is rendered with (#391): set ONLY by
    /// `validate_chat_request` from `chat_template_kwargs` and
    /// `reasoning_effort` (`chat_template::vars::from_openai`), which stay in
    /// `extras` as sent so a cloud provider is handed them unchanged. Never
    /// from the body under this name, never serialized.
    #[serde(skip)]
    pub template_vars: Option<crate::types::TemplateVars>,
    /// `top_k`, `min_p`, `repetition_penalty` and `seed` as the reply is drawn
    /// with them: set ONLY by `validate_chat_request` (`SettledSampling::from_extras`),
    /// read only by `to_sampling_params`. They stay in `extras` as sent, so a
    /// cloud provider is handed them unchanged. Never from the body under this
    /// name, never serialized.
    #[serde(skip)]
    pub settled_sampling: SettledSampling,
    /// Optional session ID for multi-turn KV-cache reuse.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    /// Optional LoRA adapter ID for per-request fine-tuned inference (SwarmLLM extension).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lora_adapter: Option<String>,
    /// Plan this one request as though the swarm's holdings were different
    /// (SwarmLLM extension, for testing the distributed path).
    ///
    /// ```json
    /// "swarm_route": { "pretend_local_holds": "none", "exclude_nodes": ["bf7b3263"] }
    /// ```
    ///
    /// It only ever narrows this node's own candidate set and never leaves this
    /// machine, so the worst it can do is make the caller's own request slower
    /// or fail — see [`crate::inference::route_override`] for the full scope and
    /// for why there is deliberately no "give me N segments" knob.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub swarm_route: Option<crate::inference::route_override::SwarmRouteRequest>,
    /// SwarmLLM's own options (`api::keep_here`): `{"keep_on_this_computer":
    /// true}` keeps this one request here (#251 (2b)). `validate_chat_request`
    /// folds the header into it, so it is the request's whole instruction.
    /// Never serialized: a cloud provider would refuse a field it does not
    /// know, and a request kept here is never forwarded.
    #[serde(default, skip_serializing)]
    pub swarmllm: Option<crate::api::keep_here::SwarmllmOptions>,
    /// Whether the owner asked (#337): never read from the body, set ONLY by
    /// `validate_chat_request` from the headers — a pool member's forward
    /// (`x-swarm-forwarded`) is not the owner. Unset, it is not the owner.
    #[serde(skip)]
    pub requested_by: crate::types::RequestedBy,
    /// How often the stream says what the request is doing: never read from the
    /// body, set ONLY by `validate_chat_request` from the header
    /// (`api::sse::STATUS_EVERY_HEADER`).
    #[serde(skip)]
    pub status_every: crate::api::sse::StatusEvery,
    /// Optional cache control hints for prefix caching (Anthropic-compatible).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_control: Option<CacheControl>,
    /// Catch-all for OpenAI request fields we don't explicitly model
    /// (`reasoning_effort`, `service_tier`, `seed`, `metadata`, `store`,
    /// `parallel_tool_calls`, `stream_options`, `prediction`, …).
    /// `#[serde(flatten)]` preserves them verbatim through the round-trip, so
    /// the cloud-proxy path (handlers::try_cloud_proxy → serde_json::to_value)
    /// forwards the original caller's knobs instead of silently dropping
    /// anything unknown to our struct.
    #[serde(flatten)]
    pub extras: std::collections::HashMap<String, serde_json::Value>,
}

/// A field at the value it has when a caller leaves it out, so sending it on
/// would say something the caller did not.
fn is_unset<T: Default + PartialEq>(value: &T) -> bool {
    *value == T::default()
}

/// Cache control hints for prefix caching (Anthropic-compatible).
#[derive(Debug, Clone, Deserialize, Serialize, Default)]
pub struct CacheControl {
    /// Cache type: "ephemeral" (session-only, default) or "persistent" (longer TTL).
    #[serde(default)]
    pub r#type: Option<String>,
    /// Number of messages from the start to include in the cache prefix.
    /// Default: all system messages.
    #[serde(default)]
    pub prefix_messages: Option<usize>,
}

/// OpenAI-compatible tool definition.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolDefinition {
    #[serde(rename = "type")]
    pub tool_type: String,
    pub function: FunctionDefinition,
}

/// Function definition within a tool.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionDefinition {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameters: Option<serde_json::Value>,
}

/// A tool call generated by the model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub tool_type: String,
    pub function: FunctionCall,
}

/// Function call details within a tool call.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionCall {
    pub name: String,
    pub arguments: String,
}

/// Log probability information for a single token.
#[derive(Debug, Clone, Serialize)]
pub struct TokenLogProb {
    pub token: String,
    pub logprob: f32,
    pub bytes: Option<Vec<u8>>,
    pub top_logprobs: Vec<TopLogProb>,
}

/// A single entry in the top_logprobs array.
#[derive(Debug, Clone, Serialize)]
pub struct TopLogProb {
    pub token: String,
    pub logprob: f32,
    pub bytes: Option<Vec<u8>>,
}

/// Log probability container for a choice.
#[derive(Debug, Clone, Serialize)]
pub struct ChoiceLogProbs {
    pub content: Vec<TokenLogProb>,
}

/// OpenAI-compatible response_format for structured outputs.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum ResponseFormat {
    /// Default text output.
    #[serde(rename = "text")]
    Text,
    /// Model must output valid JSON.
    #[serde(rename = "json_object")]
    JsonObject,
    /// Model output constrained to a JSON schema.
    #[serde(rename = "json_schema")]
    JsonSchema { json_schema: JsonSchemaSpec },
}

/// JSON schema specification for structured output.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JsonSchemaSpec {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    pub schema: serde_json::Value,
    #[serde(default)]
    pub strict: bool,
}

/// API-layer chat message supporting OpenAI's multimodal content format.
///
/// The `content` field can be either:
/// - A plain string: `"content": "Hello"`
/// - An array of content parts: `"content": [{"type": "text", "text": "..."}, {"type": "image_url", ...}]`
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApiChatMessage {
    pub role: crate::types::Role,
    #[serde(default, deserialize_with = "deserialize_nullable_content")]
    pub content: MessageContent,
    /// Tool calls generated by the assistant (present in assistant messages with tool use).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    /// The ID of the tool call this message is responding to (present in tool role messages).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// Tool name (present in tool role messages).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Per-message cache control hint (Anthropic-compatible).
    /// Messages with `{"type": "ephemeral"}` mark the cache breakpoint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_control: Option<CacheControl>,
}

/// OpenAI-compatible content field: either a plain string or an array of content parts.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MessageContent {
    Text(String),
    Parts(Vec<ContentPart>),
}

/// Deserialize content that can be a string, array of parts, or null.
fn deserialize_nullable_content<'de, D>(deserializer: D) -> Result<MessageContent, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let opt: Option<MessageContent> = Option::deserialize(deserializer)?;
    Ok(opt.unwrap_or_default())
}

impl Default for MessageContent {
    fn default() -> Self {
        Self::Text(String::new())
    }
}

/// A single content part in a multimodal message.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum ContentPart {
    #[serde(rename = "text")]
    Text { text: String },
    #[serde(rename = "image_url")]
    ImageUrl { image_url: ImageUrlRef },
}

/// Image URL reference — supports base64 data URIs.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageUrlRef {
    pub url: String,
}

/// Maximum allowed base64-encoded image size (20MB decoded).
const MAX_IMAGE_BASE64_BYTES: usize = 20 * 1024 * 1024;

impl ApiChatMessage {
    /// Convert to the internal `ChatMessage` type, decoding any base64 images.
    pub fn to_chat_message(&self) -> Result<ChatMessage, crate::error::SwarmError> {
        let (text, images) = match &self.content {
            MessageContent::Text(s) => (s.clone(), vec![]),
            // Each image leaves a marker where it was among the text
            // (`vision::join_content`, llama.cpp's joining rule), so the model
            // sees it there — not ahead of the whole prompt.
            MessageContent::Parts(parts) => {
                use crate::inference::vision::ContentPiece;
                let mut pieces = Vec::with_capacity(parts.len());
                let mut images = Vec::new();
                for part in parts {
                    match part {
                        ContentPart::Text { text } => pieces.push(ContentPiece::Text(text)),
                        ContentPart::ImageUrl { image_url } => {
                            images.push(decode_image_url(&image_url.url)?);
                            pieces.push(ContentPiece::Image);
                        }
                    }
                }
                (crate::inference::vision::join_content(pieces), images)
            }
        };

        // The conversation's earlier calls and their answers reach the template
        // as the structure it renders them from (#283). Dropped here, a tool
        // result vanished from Gemma 4's prompt — its template reads one only
        // beside the call it answers — and every other template showed the
        // model an empty assistant turn where its call had been.
        let tool = ToolTurn {
            tool_calls: self
                .tool_calls
                .iter()
                .flatten()
                .map(|call| {
                    ToolCallTurn::function(
                        call.id.clone(),
                        call.function.name.clone(),
                        &call.function.arguments,
                    )
                })
                .collect(),
            tool_call_id: self.tool_call_id.clone(),
            // A participant's `name` on a user turn is not a tool's.
            name: matches!(self.role, crate::types::Role::Tool)
                .then(|| self.name.clone())
                .flatten(),
        };
        Ok(ChatMessage {
            role: self.role.clone(),
            content: text,
            images,
            tool,
        })
    }
}

impl ChatCompletionRequest {
    /// Convert API messages to internal ChatMessage format, decoding images.
    /// When tools or response_format are provided, injects system message(s).
    pub fn to_internal_messages(&self) -> Result<Vec<ChatMessage>, crate::error::SwarmError> {
        let mut messages: Vec<ChatMessage> = self
            .messages
            .iter()
            .map(|m| m.to_chat_message())
            .collect::<Result<_, _>>()?;

        // Inject structured output instructions
        if let Some(ref fmt) = self.response_format {
            let instruction = match fmt {
                ResponseFormat::Text => None,
                ResponseFormat::JsonObject => Some(
                    "You must respond with valid JSON only. Do not include any text \
                     outside the JSON object. Do not use markdown code blocks."
                        .to_string(),
                ),
                ResponseFormat::JsonSchema { json_schema } => {
                    let schema_str = serde_json::to_string_pretty(&json_schema.schema)
                        .unwrap_or_else(|_| json_schema.schema.to_string());
                    Some(format!(
                        "You must respond with valid JSON that conforms to the following schema. \
                         Do not include any text outside the JSON object. Do not use markdown code blocks.\n\n\
                         Schema name: {}\n\
                         Schema:\n{schema_str}",
                        json_schema.name
                    ))
                }
            };
            if let Some(inst) = instruction {
                messages.insert(
                    0,
                    ChatMessage {
                        role: crate::types::Role::System,
                        content: inst,
                        images: vec![],
                        tool: Default::default(),
                    },
                );
            }
        }

        Ok(messages)
    }

    /// The tools this request should be served with, in the shape a chat
    /// template expects, or `None` when the model must not use any.
    ///
    /// Tools deliberately do NOT become a system message here. Whether a model
    /// wants them rendered by its own template or described in prose is a
    /// question only the template can answer, and the template is not known at
    /// this layer — flattening them here is what left Qwen3's own `# Tools`
    /// section unreachable while the model was handed a JSON format it had
    /// never been trained on. `chat_template::build_prompt` owns that choice
    /// now; this method's only job is `tool_choice`.
    ///
    /// A local model knows its tools only because the prompt describes them,
    /// so the settled `tool_choice` ([`Self::tool_choice_settled`]) is held by
    /// describing only what it allows: `"none"` returns `None`, a named
    /// function only that tool (#595).
    pub(super) fn tool_definitions(&self) -> Option<Vec<serde_json::Value>> {
        let tools = self.tools.as_ref()?;
        // A choice that does not settle was refused at the door
        // (`validate_chat_request`), so this default is never what a reply sees.
        let choice = self.tool_choice_settled().unwrap_or_default();
        choice.described(
            tools
                .iter()
                .filter_map(|t| serde_json::to_value(t).ok())
                .collect(),
        )
    }

    /// `tool_choice` read against the tools offered (#595) — a pure function
    /// of the request, so the door that refuses a bad one and every path that
    /// describes the tools read ONE answer, with nothing to set or forget.
    pub(super) fn tool_choice_settled(&self) -> Result<crate::api::tool_parse::ToolChoice, String> {
        let offered: Vec<&str> = self
            .tools
            .iter()
            .flatten()
            .map(|t| t.function.name.as_str())
            .collect();
        crate::api::tool_parse::ToolChoice::settle(self.tool_choice.as_ref(), &offered)
    }

    /// The tools a reply is read against: the ones described, and at most one
    /// call where the caller turned parallel calls off (#595). The ONE way a
    /// chat reply's reader is built, on every path.
    pub(super) fn reply_tools(&self) -> crate::api::tool_parse::RequestTools {
        self.offered_tools().reader()
    }

    /// The definitions and the call bound together, for a path that builds the
    /// prompt and reads the reply apart.
    pub(super) fn offered_tools(&self) -> crate::api::tool_parse::OfferedTools {
        // A choice that does not settle was refused at the door.
        let choice = self.tool_choice_settled().unwrap_or_default();
        crate::api::tool_parse::OfferedTools {
            definitions: self.tool_definitions(),
            most_calls: self.most_tool_calls(),
            must_call: choice.must_call(),
            names_one_tool: choice.names_one_tool(),
        }
    }

    /// At most one call where the caller turned parallel calls off (#595); a
    /// value that is not a boolean was refused at the door.
    pub(super) fn most_tool_calls(&self) -> Option<usize> {
        crate::api::tool_parse::calls_allowed(
            self.extras.get("parallel_tool_calls"),
            self.tool_choice.as_ref(),
            self.extras.get("max_tool_calls"),
        )
        .unwrap_or(None)
    }

    /// The parsed `swarm_route` block, for attaching to the `InferenceRequest`.
    ///
    /// The single conversion from the wire shape to the planner's, so the two
    /// dispatch paths — streaming and not — cannot come to different
    /// conclusions about the same request body.
    ///
    /// A parse failure answers `None` rather than propagating, and that is safe
    /// for one reason only: `chat_completions` parses the same field first and
    /// returns 400 on anything invalid, so a bad block never reaches here. If
    /// that validation is ever moved, this must stop swallowing the error.
    pub(super) fn route_plan_override(
        &self,
    ) -> Option<crate::inference::route_override::RoutePlanOverride> {
        self.swarm_route.as_ref()?.parse().ok()
    }

    /// The caller's instruction about where this request may run (#251 (2b)),
    /// header included once `validate_chat_request` has folded it in.
    pub fn keep_asked(&self) -> crate::types::KeepAsked {
        self.swarmllm
            .as_ref()
            .map_or(crate::types::KeepAsked::Unasked, |o| o.asked())
    }

    pub(super) fn to_sampling_params(&self) -> SamplingParams {
        let stop = match &self.stop {
            Some(StopSequence::Single(s)) => vec![s.clone()],
            Some(StopSequence::Multiple(v)) => v.clone(),
            None => vec![],
        };
        let settled = &self.settled_sampling;
        let mut params = crate::api::build_sampling_params(
            self.temperature.unwrap_or(DEFAULT_TEMPERATURE),
            self.top_p.unwrap_or(DEFAULT_TOP_P),
            settled.top_k.unwrap_or(DEFAULT_TOP_K),
            self.max_tokens,
            stop,
            self.frequency_penalty,
            self.presence_penalty,
            self.logprobs,
            self.top_logprobs.unwrap_or(0),
        );
        params.reply_grammar = self.reply_grammar.clone();
        params.min_p = settled.min_p;
        params.repetition_penalty = settled.repetition_penalty;
        params.seed = settled.seed;
        params
    }
}

/// The sampling knobs OpenAI's chat API leaves out but vLLM-style clients send
/// — `top_k`, `min_p`, `repetition_penalty` — and OpenAI's own `seed`, read
/// from a request's `extras` and checked ONCE at the door
/// (`validate_chat_request`). Until 2026-12-12 all four were accepted and
/// applied nowhere (field report 2026-12-11): a caller asking `top_k: 1` for
/// a repeatable reply got three different ones, with no error.
#[derive(Debug, Clone, PartialEq)]
pub struct SettledSampling {
    /// `None`: the server's default (`DEFAULT_TOP_K`). `Some(0)`: no top-k
    /// cut — what vLLM's `-1` (and `0`) means.
    pub top_k: Option<u32>,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub seed: Option<u64>,
}

impl Default for SettledSampling {
    fn default() -> Self {
        Self {
            top_k: None,
            min_p: 0.0,
            repetition_penalty: 1.0,
            seed: None,
        }
    }
}

impl SettledSampling {
    /// The request fields [`Self::from_extras`] reads — the one list a surface
    /// that translates into a chat request hands across (`/v1/responses`).
    pub(crate) const KNOBS: [&'static str; 4] = ["top_k", "min_p", "repetition_penalty", "seed"];

    /// Read and check the four knobs, as vLLM checks them: `top_k` an integer,
    /// `-1` or `0` for none, else at least 1; `min_p` in `[0, 1]`;
    /// `repetition_penalty` above 0 (and at most `REPETITION_PENALTY_MAX`);
    /// `seed` any integer (a negative one is taken as its 64 bits). `null` is
    /// the same as leaving a knob out. Anything else is a 400 naming the field.
    pub(crate) fn from_extras(
        extras: &std::collections::HashMap<String, serde_json::Value>,
    ) -> Result<Self, crate::error::SwarmError> {
        let bad = |msg: String| crate::error::SwarmError::Validation(msg);
        let given = |key: &str| extras.get(key).filter(|v| !v.is_null());
        let mut out = Self::default();
        if let Some(v) = given("top_k") {
            let k = v
                .as_i64()
                .ok_or_else(|| bad(format!("top_k must be an integer, got {v}")))?;
            out.top_k = Some(match k {
                -1 | 0 => 0,
                k if k >= 1 => u32::try_from(k).unwrap_or(u32::MAX),
                _ => {
                    return Err(bad(format!(
                        "top_k must be -1 or 0 (no limit) or at least 1, got {k}"
                    )))
                }
            });
        }
        if let Some(v) = given("min_p") {
            let p = v
                .as_f64()
                .filter(|p| (0.0..=1.0).contains(p))
                .ok_or_else(|| bad(format!("min_p must be a number from 0 to 1, got {v}")))?;
            out.min_p = p as f32;
        }
        if let Some(v) = given("repetition_penalty") {
            let max = f64::from(crate::api::REPETITION_PENALTY_MAX);
            // Checked as the f32 the sampler divides by: 1e-46 is above 0 as
            // an f64 and exactly 0 once rounded (security review, 2026-12-12).
            let r = v
                .as_f64()
                .filter(|r| (*r as f32) > 0.0 && *r <= max)
                .ok_or_else(|| {
                    bad(format!(
                        "repetition_penalty must be a number above 0 and at most {max} \
                         (1 changes nothing), got {v}"
                    ))
                })?;
            out.repetition_penalty = r as f32;
        }
        if let Some(v) = given("seed") {
            let seed = v
                .as_u64()
                .or_else(|| v.as_i64().map(|i| i as u64))
                .ok_or_else(|| bad(format!("seed must be an integer, got {v}")))?;
            out.seed = Some(seed);
        }
        Ok(out)
    }
}

/// Decode a base64 data URI image to raw RGB pixels.
pub(crate) fn decode_image_url(url: &str) -> Result<ImageData, crate::error::SwarmError> {
    let base64_data = if let Some(rest) = url.strip_prefix("data:") {
        if let Some(comma_pos) = rest.find(',') {
            let header = &rest[..comma_pos];
            if !header.contains("base64") {
                return Err(crate::error::SwarmError::Validation(
                    "Only base64 data URIs are supported for image_url".into(),
                ));
            }
            &rest[comma_pos + 1..]
        } else {
            return Err(crate::error::SwarmError::Validation(
                "Invalid data URI format".into(),
            ));
        }
    } else {
        return Err(crate::error::SwarmError::Validation(
            "Only data: URIs are supported for image_url (not remote URLs)".into(),
        ));
    };

    if base64_data.len() > MAX_IMAGE_BASE64_BYTES * 4 / 3 + 4 {
        return Err(crate::error::SwarmError::Validation(format!(
            "Image too large (max {}MB)",
            MAX_IMAGE_BASE64_BYTES / (1024 * 1024)
        )));
    }

    use base64::Engine;
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(base64_data)
        .map_err(|e| crate::error::SwarmError::Validation(format!("Invalid base64 image: {e}")))?;

    if bytes.len() > MAX_IMAGE_BASE64_BYTES {
        return Err(crate::error::SwarmError::Validation(format!(
            "Decoded image too large: {}MB (max {}MB)",
            bytes.len() / (1024 * 1024),
            MAX_IMAGE_BASE64_BYTES / (1024 * 1024)
        )));
    }

    crate::inference::vision::decode_picture(
        &bytes,
        crate::inference::vision::MOST_PIXELS_FROM_THE_OWNER,
    )
    .map_err(|e| crate::error::SwarmError::Validation(format!("Failed to decode image: {e}")))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum StopSequence {
    Single(String),
    Multiple(Vec<String>),
}

/// What a model run here samples with when the caller named neither.
const DEFAULT_TEMPERATURE: f32 = 0.7;
const DEFAULT_TOP_P: f32 = 0.9;
// ---- Response types (OpenAI-compatible) ----

#[derive(Debug, Serialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: &'static str,
    pub created: i64,
    pub model: String,
    pub choices: Vec<ChatChoice>,
    pub usage: Usage,
    /// Session ID for multi-turn KV-cache reuse. Echoed from the request
    /// or auto-generated. Clients should pass this back in subsequent
    /// requests to reuse cached KV state and skip redundant prefill.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    /// Which computers served the request (`swarmllm.route`, #251 (3)) —
    /// the same facts as the `x-swarm-*` headers. `None` (left out) where
    /// there is no swarm route.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub swarmllm: Option<crate::api::SwarmllmReply>,
}

#[derive(Debug, Serialize)]
pub struct ChatChoice {
    pub index: u32,
    pub message: ChatMessageResponse,
    pub finish_reason: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<ChoiceLogProbs>,
}

#[derive(Debug, Serialize)]
pub struct ChatMessageResponse {
    pub role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    /// A reasoning model's scratchpad, as the stream sends it in
    /// `delta.reasoning_content`: the closed block the reply source took off
    /// the text (`InferenceOutput::reasoning`), and one the reply ENDED inside
    /// (`tool_parse::split_unfinished_reasoning`), in that order (#141).
    /// llama.cpp, SGLang and DeepSeek use this name; vLLM renamed its field
    /// `reasoning`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
}

#[derive(Debug, Serialize)]
pub struct Usage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
    /// OpenAI's own place for how much of the prompt was not read again;
    /// absent where the computer that wrote the reply did not say.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens_details: Option<PromptTokensDetails>,
}

#[derive(Debug, Serialize)]
pub struct PromptTokensDetails {
    pub cached_tokens: u32,
}

impl Usage {
    pub fn from_counts(
        prompt: crate::inference::router::PromptCounts,
        completion_tokens: u32,
    ) -> Self {
        Self {
            prompt_tokens: prompt.tokens,
            completion_tokens,
            total_tokens: prompt.tokens + completion_tokens,
            prompt_tokens_details: prompt
                .cached
                .map(|cached_tokens| PromptTokensDetails { cached_tokens }),
        }
    }
}

#[derive(Debug, Serialize)]
pub struct ChatCompletionChunk {
    pub id: String,
    pub object: &'static str,
    pub created: i64,
    pub model: String,
    pub choices: Vec<ChunkChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    /// OpenAI 2024+ spec: when the request includes
    /// `stream_options: {"include_usage": true}`, an extra terminal chunk
    /// is emitted with `choices: []` and this field populated. Skipped on
    /// every intermediate chunk so existing clients see no change.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
    /// Which computers served the request (`swarmllm.route`, #251 (3)), on
    /// the FINISH chunk only — a streamed reply has no `x-swarm-*` headers
    /// (they flush before a route exists). Left out of every other chunk.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub swarmllm: Option<crate::api::SwarmllmReply>,
}

#[derive(Debug, Serialize)]
pub struct ChunkChoice {
    pub index: u32,
    pub delta: Delta,
    pub finish_reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<ChoiceLogProbs>,
}

#[derive(Debug, Serialize)]
pub struct Delta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    /// A reasoning model's scratchpad — see `StreamEvent::Reasoning`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<StreamToolCall>>,
}

/// Tool call in a streaming delta (includes index for reassembly).
#[derive(Debug, Clone, Serialize)]
pub struct StreamToolCall {
    pub index: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    pub tool_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub function: Option<StreamFunctionCall>,
}

/// Function call fragment in a streaming tool call delta.
#[derive(Debug, Clone, Serialize)]
pub struct StreamFunctionCall {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub arguments: Option<String>,
}

// ---- Model list types ----

#[derive(Debug, Serialize)]
pub struct ModelListResponse {
    pub object: &'static str,
    pub data: Vec<ModelInfo>,
}

#[derive(Debug, Serialize)]
pub struct ModelInfo {
    pub id: String,
    pub object: &'static str,
    pub created: i64,
    pub owned_by: String,
    /// Longest conversation this node will actually serve for the model, in
    /// tokens — prompt plus reply, after the shipped cap and any
    /// `inference.max_seq_len_override`.
    ///
    /// Not part of OpenAI's own schema, but the field vLLM added for exactly
    /// this reason, so OpenAI-compatible clients already look for it and the
    /// rest ignore an unknown key. Omitted when the model's declared context
    /// cannot be read rather than guessed at, since a wrong number here is
    /// worse than none.
    ///
    /// Reported 2026-08-10: with nothing advertised, a client registered a
    /// 32k-capable model at its full length against a node serving 4096, and
    /// the mismatch surfaced as a request with "no room for any prompt at all".
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_model_len: Option<usize>,
    /// The same figure under the name OpenClaw's self-hosted model discovery
    /// reads. Its discovery looks for `context_length`, `context_window` or
    /// `context_size` and, finding none, assumes **128,000** — so a client that
    /// was told nothing sent prompts sized for 128k to a node serving 8192 and
    /// was refused every time (researched 2026-09-02; `max_model_len` is only
    /// consulted by its generic live-catalog path, not the self-hosted one).
    /// Always equal to `max_model_len`, which `ModelInfo::new` guarantees;
    /// never set one without the other.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_length: Option<usize>,
    /// What the model takes and gives, as OpenRouter's and llama.cpp's lists
    /// say it: `image` is there only while a picture sent to it is answered
    /// (`PictureSupport::answers`, #709).
    pub architecture: Modalities,
}

#[derive(Debug, Serialize)]
pub struct Modalities {
    pub input_modalities: &'static [&'static str],
    pub output_modalities: &'static [&'static str],
}

impl ModelInfo {
    /// Build an entry whose two context fields cannot disagree.
    ///
    /// `effective_context` is the longest conversation this node will serve,
    /// or `None` when the model's declared context cannot be read — in which
    /// case BOTH fields are omitted rather than guessed.
    pub fn new(
        id: String,
        created: i64,
        owned_by: String,
        effective_context: Option<usize>,
        pictures: crate::daemon::state::pictures::PictureSupport,
    ) -> Self {
        Self {
            id,
            object: "model",
            created,
            owned_by,
            max_model_len: effective_context,
            context_length: effective_context,
            architecture: Modalities {
                input_modalities: if pictures.answers() {
                    &["text", "image"]
                } else {
                    &["text"]
                },
                output_modalities: &["text"],
            },
        }
    }
}

// ---- Embeddings request/response ----

#[derive(Debug, Deserialize)]
pub struct EmbeddingRequest {
    pub model: String,
    pub input: EmbeddingInput,
    #[serde(default = "default_encoding_format")]
    pub encoding_format: String,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum EmbeddingInput {
    Single(String),
    Batch(Vec<String>),
}

fn default_encoding_format() -> String {
    "float".into()
}
