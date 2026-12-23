//! Conversion helpers between Anthropic API wire types and internal types.

use crate::error::SwarmError;
use crate::types::{
    ChatMessage, ImageData, Role, SamplingParams, ToolCallFunction, ToolCallTurn, ToolTurn,
};

use super::types::{AnthropicContent, ContentBlock, MessagesRequest};

/// Check if a request is a connectivity probe (Claude Code sends these to test the endpoint).
/// Narrowed to also check message content to avoid false-positiving on legitimate max_tokens=1 requests.
pub(super) fn is_connectivity_probe(req: &MessagesRequest) -> bool {
    if req.max_tokens != 1 || req.messages.len() != 1 || req.stream {
        return false;
    }
    // Check if the single message has very short content (probes are typically <20 chars)
    let content_len = match &req.messages[0].content {
        AnthropicContent::Text(s) => s.len(),
        AnthropicContent::Blocks(blocks) => blocks
            .iter()
            .map(|b| match b {
                ContentBlock::Text { text } => text.len(),
                _ => 100, // non-text content = not a probe
            })
            .sum(),
    };
    content_len <= 20
}

/// An Anthropic image block's `source` as the image it carries, through the
/// OpenAI surface's decoder (one size cap, one format check). `base64` is a
/// data URI in all but name; `url` is refused like an OpenAI remote URL.
fn decode_image_source(source: &serde_json::Value) -> Result<ImageData, SwarmError> {
    let field = |name: &str| source.get(name).and_then(|v| v.as_str());
    match field("type") {
        Some("base64") => {
            let media_type = field("media_type").unwrap_or("image/png");
            let data = field("data").ok_or_else(|| {
                SwarmError::Validation("image source of type base64 has no `data`".into())
            })?;
            crate::api::openai::decode_image_url(&format!("data:{media_type};base64,{data}"))
        }
        Some("url") => crate::api::openai::decode_image_url(field("url").unwrap_or("")),
        other => Err(SwarmError::Validation(format!(
            "image source type {} is not supported here; send the picture as base64",
            other.unwrap_or("<none>")
        ))),
    }
}

/// The text a model reads for a `document` block: a `text` source's `data`,
/// or a `content` source's text blocks, under its title and context. A source
/// the models here cannot read — a PDF as `base64`, a `url`, a `file` id — is
/// refused by name. Both were skipped until 2026-12-18 (field report): the
/// model answered as if no document had been sent, `input_tokens` the same
/// with the document or fifty copies of it. Prior art: Anthropic's own
/// shapes (`docs.claude.com`, "Citations"); a plain-text document is text the
/// model reads, which is all a local model can do with one.
fn document_text(
    source: &serde_json::Value,
    title: Option<&str>,
    context: Option<&str>,
) -> Result<String, SwarmError> {
    let body = match source.get("type").and_then(|v| v.as_str()) {
        Some("text") => source
            .get("data")
            .and_then(|v| v.as_str())
            .ok_or_else(|| {
                SwarmError::Validation("a document's `text` source has no `data`".into())
            })?
            .to_string(),
        Some("content") => text_blocks(source.get("content"), "document")?,
        other => {
            return Err(SwarmError::Validation(format!(
                "a document with a `{}` source cannot be read by the models on this server; \
                 send its text as a `text` source ({{\"type\": \"text\", \"media_type\": \
                 \"text/plain\", \"data\": \"...\"}})",
                other.unwrap_or("<none>")
            )))
        }
    };
    Ok(headed("Document", title, None, context, &body))
}

/// The text a model reads for a `search_result` block: its text blocks under
/// its title and source. Its `content` was not even read until 2026-12-18, so
/// a search result reached the model as nothing at all.
fn search_result_text(
    source: Option<&serde_json::Value>,
    title: Option<&str>,
    content: Option<&serde_json::Value>,
) -> Result<String, SwarmError> {
    let body = text_blocks(content, "search result")?;
    let source = source.and_then(|s| s.as_str());
    Ok(headed("Search result", title, source, None, &body))
}

/// `[Kind: title (source)]`, the context, then the body, blank-line apart.
fn headed(
    kind: &str,
    title: Option<&str>,
    source: Option<&str>,
    context: Option<&str>,
    body: &str,
) -> String {
    let mut head = kind.to_string();
    if let Some(t) = title.map(str::trim).filter(|t| !t.is_empty()) {
        head.push_str(": ");
        head.push_str(t);
    }
    if let Some(s) = source.map(str::trim).filter(|s| !s.is_empty()) {
        head.push_str(&format!(" ({s})"));
    }
    let mut parts = vec![format!("[{head}]")];
    parts.extend(
        context
            .map(str::trim)
            .filter(|c| !c.is_empty())
            .map(String::from),
    );
    parts.push(body.trim().to_string());
    parts.join("\n\n")
}

/// A string, or an array of `text` blocks joined — the content of a
/// document's `content` source or a search result. Any other block is refused
/// by name: it would otherwise vanish as the whole block once did.
fn text_blocks(content: Option<&serde_json::Value>, what: &str) -> Result<String, SwarmError> {
    let Some(content) = content else {
        return Err(SwarmError::Validation(format!("a {what} has no `content`")));
    };
    if let Some(s) = content.as_str() {
        return Ok(s.to_string());
    }
    let Some(blocks) = content.as_array() else {
        return Err(SwarmError::Validation(format!(
            "a {what}'s `content` must be a string or a list of text blocks"
        )));
    };
    let mut texts = Vec::with_capacity(blocks.len());
    for block in blocks {
        match (
            block.get("type").and_then(|v| v.as_str()),
            block.get("text").and_then(|v| v.as_str()),
        ) {
            (Some("text"), Some(text)) => texts.push(text),
            (kind, _) => {
                return Err(SwarmError::Validation(format!(
                    "a {what} carries a `{}` block; only text blocks can be read here",
                    kind.unwrap_or("<none>")
                )))
            }
        }
    }
    Ok(texts.join("\n\n"))
}

/// A `tool_result` block's content as the tool turn's text and pictures: a
/// string as it is, an array's text blocks joined and its image blocks at their
/// place (`vision::join_content`) — what llama.cpp's server makes of one (a
/// tool message with image parts), and what the OpenAI surface does with a
/// tool message's image parts. The pictures were dropped here until #310: a
/// tool that returned a screenshot reached the model as its caption alone.
fn tool_result_content(
    content: Option<&serde_json::Value>,
) -> Result<(String, Vec<ImageData>), SwarmError> {
    use crate::inference::vision::{join_content, ContentPiece};
    let Some(content) = content else {
        return Ok((String::new(), vec![]));
    };
    if let Some(s) = content.as_str() {
        return Ok((s.to_string(), vec![]));
    }
    let mut images = Vec::new();
    let mut pieces: Vec<Option<String>> = Vec::new();
    let text_of = |item: &serde_json::Value, name: &str| {
        item.get(name).and_then(|v| v.as_str()).map(String::from)
    };
    for item in content.as_array().into_iter().flatten() {
        match item.get("type").and_then(|v| v.as_str()) {
            Some("image") => {
                let source = item.get("source").unwrap_or(&serde_json::Value::Null);
                images.push(decode_image_source(source)?);
                pieces.push(None);
            }
            // A tool's search results and documents are read as the blocks
            // themselves are ([`search_result_text`], [`document_text`]).
            Some("search_result") => pieces.push(Some(search_result_text(
                item.get("source"),
                text_of(item, "title").as_deref(),
                item.get("content"),
            )?)),
            Some("document") => pieces.push(Some(document_text(
                item.get("source").unwrap_or(&serde_json::Value::Null),
                text_of(item, "title").as_deref(),
                text_of(item, "context").as_deref(),
            )?)),
            _ => {
                if let Some(t) = text_of(item, "text") {
                    pieces.push(Some(t));
                }
            }
        }
    }
    let text = join_content(pieces.iter().map(|p| match p {
        Some(t) => ContentPiece::Text(t),
        None => ContentPiece::Image,
    }));
    Ok((text, images))
}

/// Is a tool of this `type` one Anthropic's own servers run — a search, a
/// fetch, a sandbox — rather than one the caller's code runs? (`bash_*`,
/// `text_editor_*` and `computer_*` are Anthropic-defined but the CALLER runs
/// them, so a model here may call them like any tool.)
fn runs_on_anthropics_servers(kind: &str) -> bool {
    ["web_search", "web_fetch", "code_execution", "tool_search"]
        .iter()
        .any(|server| kind == *server || kind.starts_with(&format!("{server}_")))
}

/// The request as a model on this computer or the swarm reads it: what only
/// Anthropic's own API carries out — an MCP server, a container, context
/// editing, a server tool — refused by name, then the messages
/// ([`to_internal_messages`]). Each was a 200 until 2026-12-18 (field report):
/// the request answered as if the field had not been sent, and a server tool
/// described to the model as one the caller would run, its call handed back
/// for nobody to run. The cloud branches read the raw request instead, and
/// Anthropic's API does all of it. Claude Code's own requests carry none of
/// these (its `WebSearch` is a tool with an `input_schema`, captured
/// 2026-12-18).
pub(super) fn for_local_inference(req: &MessagesRequest) -> Result<Vec<ChatMessage>, SwarmError> {
    for field in ["mcp_servers", "container", "context_management"] {
        if req.extras.get(field).is_some_and(|v| !v.is_null()) {
            return Err(SwarmError::Validation(format!(
                "{field} is carried out by Anthropic's own API, which a model on this \
                 computer or the swarm does not run — remove it, or choose a Claude model"
            )));
        }
    }
    for (i, tool) in req.tools.iter().flatten().enumerate() {
        let kind = tool
            .get("type")
            .and_then(|v| v.as_str())
            .unwrap_or_default();
        if runs_on_anthropics_servers(kind) {
            return Err(SwarmError::Validation(format!(
                "tools[{i}] is `{kind}`, a tool Anthropic's servers run — a model on this \
                 computer or the swarm cannot run it. Remove it, or offer it as a tool your \
                 code runs (with an input_schema)"
            )));
        }
    }
    to_internal_messages(req)
}

/// A block no type here models, met on the way to anything but Anthropic: said,
/// never dropped, or the model answers a question with a part missing.
pub(super) fn block_only_anthropic_reads() -> SwarmError {
    SwarmError::Validation(
        "a message holds a content block of a type only Anthropic's own API reads — remove it, \
         or choose a Claude model"
            .into(),
    )
}

/// Convert Anthropic messages to internal ChatMessage format.
///
/// A user's image blocks become images at their place in the text
/// (`vision::join_content`, the OpenAI surface's rule). They were dropped
/// here until #115 (2), under a comment saying the OpenAI path handled them;
/// a tool result's until #310 ([`tool_result_content`]).
pub(super) fn to_internal_messages(req: &MessagesRequest) -> Result<Vec<ChatMessage>, SwarmError> {
    let mut messages = Vec::new();

    // System prompt → System role
    if let Some(ref system) = req.system {
        let text = system.to_plain_text();
        if !text.is_empty() {
            messages.push(ChatMessage {
                role: Role::System,
                content: text,
                images: vec![],
                tool: Default::default(),
            });
        }
    }

    for msg in &req.messages {
        let role = match msg.role.as_str() {
            "user" => Role::User,
            "assistant" => Role::Assistant,
            _ => Role::User,
        };
        // A call and its answer travel as the structure a chat template renders
        // them from (#283), never as made-up text: `tool_use` becomes this
        // turn's `tool_calls`, and each `tool_result` a tool turn of its own,
        // ahead of whatever the user wrote beside it (the API puts results
        // first). The template's own call and response syntax — or, for one
        // that has none, the shape the tool description asked the model for —
        // is chosen where the prompt is built (`chat_template::tool_turns`).
        let mut calls = Vec::new();
        let mut images = Vec::new();
        let text = match &msg.content {
            AnthropicContent::Text(s) => s.clone(),
            AnthropicContent::Blocks(blocks) => {
                // `None` marks where an image was (`vision::ContentPiece::Image`).
                let mut texts: Vec<Option<String>> = Vec::new();
                for b in blocks {
                    match b {
                        ContentBlock::Text { text } => texts.push(Some(text.clone())),
                        ContentBlock::Image { source } => {
                            images.push(decode_image_source(source)?);
                            texts.push(None);
                        }
                        ContentBlock::ToolResult {
                            tool_use_id,
                            content,
                            ..
                        } => {
                            let (answer, result_images) = tool_result_content(content.as_ref())?;
                            messages.push(ChatMessage {
                                role: Role::Tool,
                                content: answer,
                                images: result_images,
                                tool: ToolTurn {
                                    tool_call_id: Some(tool_use_id.clone()),
                                    ..Default::default()
                                },
                            });
                        }
                        ContentBlock::ToolUse { id, name, input }
                            if matches!(role, Role::Assistant) =>
                        {
                            calls.push(ToolCallTurn {
                                id: id.clone(),
                                kind: "function".to_string(),
                                function: ToolCallFunction {
                                    name: name.clone(),
                                    arguments: input.clone(),
                                },
                            });
                        }
                        ContentBlock::ToolUse { name, input, .. } => {
                            texts.push(Some(format!("[Tool call: {name}({input})]")));
                        }
                        ContentBlock::Thinking { thinking } => {
                            // Include thinking in context for local models
                            texts.push(Some(format!("<thinking>{thinking}</thinking>")));
                        }
                        ContentBlock::RedactedThinking { .. } => {}
                        ContentBlock::Unknown => return Err(block_only_anthropic_reads()),
                        // Server-tool & citation blocks: the local-inference path
                        // doesn't execute server tools, so flatten them to text
                        // hints that preserve conversational continuity. The
                        // proxy path never takes this branch (it forwards the
                        // request as it was sent).
                        ContentBlock::ServerToolUse { name, input, .. } => {
                            texts.push(Some(format!("[Server tool call: {name}({input})]")));
                        }
                        ContentBlock::WebSearchToolResult { content, .. }
                        | ContentBlock::CodeExecutionToolResult { content, .. }
                        | ContentBlock::BashToolResult { content, .. }
                        | ContentBlock::TextEditorToolResult { content, .. } => {
                            texts.push(Some(format!("[Tool result: {content}]")));
                        }
                        ContentBlock::Document {
                            source,
                            title,
                            context,
                            ..
                        } => texts.push(Some(document_text(
                            source,
                            title.as_deref(),
                            context.as_deref(),
                        )?)),
                        ContentBlock::SearchResult {
                            source,
                            title,
                            content,
                            ..
                        } => texts.push(Some(search_result_text(
                            source.as_ref(),
                            title.as_deref(),
                            content.as_ref(),
                        )?)),
                    }
                }
                crate::inference::vision::join_content(texts.iter().map(|t| match t {
                    Some(t) => crate::inference::vision::ContentPiece::Text(t),
                    None => crate::inference::vision::ContentPiece::Image,
                }))
            }
        };
        // A user turn that only carried results has said everything already.
        let only_results = matches!(&msg.content, AnthropicContent::Blocks(blocks)
            if !blocks.is_empty()
                && blocks.iter().all(|b| matches!(b, ContentBlock::ToolResult { .. })));
        if only_results {
            continue;
        }
        messages.push(ChatMessage {
            role,
            content: text,
            images,
            tool: ToolTurn {
                tool_calls: calls,
                ..Default::default()
            },
        });
    }

    Ok(messages)
}

/// Convert Anthropic request to SamplingParams — with `thinking.budget_tokens`
/// as the reply's scratchpad budget where thinking is enabled (#587; the door,
/// `validate_anthropic_options`, has already held it below `max_tokens`).
pub(super) fn to_sampling_params(req: &MessagesRequest) -> SamplingParams {
    let mut params = crate::api::build_sampling_params(
        req.temperature.unwrap_or(1.0),
        req.top_p.unwrap_or(0.9),
        req.top_k.unwrap_or(crate::api::DEFAULT_TOP_K),
        // Always explicit: the Messages API makes `max_tokens` a REQUIRED
        // field, and `anthropic::validate` has already rejected 0 and anything
        // over MAX_TOKENS_HARD_CAP by the time we get here.
        Some(req.max_tokens),
        req.stop_sequences.clone().unwrap_or_default(),
        0.0,
        0.0,
        false,
        0,
    );
    params.scratchpad_budget = scratchpad_budget(req);
    params.reply_grammar = tool_definitions_for_template(req).held_call();
    params
}

/// The scratchpad budget a request's `thinking` asks for: `budget_tokens` of an
/// `enabled` block below `max_tokens`, else none (disabled, adaptive, absent).
fn scratchpad_budget(req: &MessagesRequest) -> Option<u32> {
    let thinking = req.thinking.as_ref()?;
    if thinking.get("type").and_then(|t| t.as_str()) != Some("enabled") {
        return None;
    }
    let budget = thinking.get("budget_tokens")?.as_u64()?;
    (budget >= 1 && budget < u64::from(req.max_tokens)).then_some(budget as u32)
}

/// Map internal finish reason to Anthropic stop_reason.
///
/// The catch-all is `end_turn`, and that is right for an unrecognised value —
/// but it must never be reached by a reply that did NOT finish, because
/// `end_turn` is one of only two values Anthropic defines as "the turn
/// completed naturally". Reporting a failure as the model choosing to stop is
/// the defect gotcha #433 was filed for, on the other surface.
///
/// So [`crate::inference::FINISH_REASON_INTERRUPTED`] gets an explicit arm.
/// Anthropic's vocabulary has no member for a turn cut short by the
/// infrastructure — the set is `end_turn`, `max_tokens`, `stop_sequence`,
/// `tool_use`, `pause_turn`, `refusal`, `model_context_window_exceeded` — and
/// inventing one is not open to us either: this surface shipped an undefined
/// `stop_reason: "error"` once and it was removed for exactly that reason
/// (gotcha #300). Of the defined values, `max_tokens` is the only one whose
/// contract is "this reply is incomplete because it was cut off", which is the
/// fact a client has to act on; every Anthropic client already handles it as
/// truncation and may continue from it. That is a translation into the target
/// vocabulary — the same thing this function does for `stop` — and it is the
/// nearest true statement available, not the nearest-sounding one.
///
/// `pause_turn` was considered and rejected: it means a server-tool loop hit
/// its iteration limit and the caller should resend to continue, so a client
/// obeying it would silently retry into the failure with nothing said.
pub(super) fn map_finish_reason(reason: &str) -> &'static str {
    match reason {
        "stop" => "end_turn",
        "length" => "max_tokens",
        crate::inference::FINISH_REASON_INTERRUPTED => "max_tokens",
        _ => "end_turn",
    }
}

/// Map internal finish reason + matched-stop-string to the Anthropic
/// `stop_reason`. When a user-provided custom stop sequence matched (rather
/// than EOS), the spec requires `stop_sequence` instead of `end_turn`.
pub(super) fn map_finish_reason_with_match(
    reason: &str,
    matched_stop: Option<&str>,
) -> &'static str {
    match (reason, matched_stop) {
        ("stop", Some(_)) => "stop_sequence",
        _ => map_finish_reason(reason),
    }
}

/// Resolve model name: strip `provider:` prefix if present, then expand the
/// bare family aliases `opus` / `sonnet` / `haiku` / `fable` to the current
/// full IDs.
///
/// Claude Code + the official SDK often send the full model ID (e.g.
/// `claude-opus-5-6`), but users / `.claude/settings.json` configs
/// sometimes use the shorthand — and Claude Code 2.1's default is now the
/// bare `sonnet` alias (the current Sonnet). Without alias expansion the router
/// at mod.rs:241 (`.starts_with("claude")`) drops the bare alias to the
/// non-Claude path, which then fails to find a provider. Keep the bump point
/// here — if/when Anthropic ships new aliases we only edit this table.
pub(super) fn resolve_model(model: &str) -> &str {
    let stripped = crate::api::strip_provider_prefix(model);
    match stripped {
        "opus" => "claude-opus-5-6",
        "sonnet" => "claude-sonnet-5-6",
        "haiku" => "claude-haiku-5-5",
        "fable" => "claude-fable-5-2",
        _ => stripped,
    }
}

/// The tools this request should be served with, translated into the shape a
/// chat template expects, or `None` when the model must not use any.
///
/// Anthropic describes a tool as `{"name", "description", "input_schema"}`;
/// every HuggingFace chat template is written against the OpenAI/transformers
/// shape, `{"type": "function", "function": {"name", "description",
/// "parameters"}}`, and dumps it verbatim — Qwen3 does `{{- tool | tojson }}`
/// straight into its `<tools>` block. Handing it Anthropic's shape would put a
/// tool with no `parameters` key in front of the model.
///
/// Tools deliberately do NOT become a system message here. See
/// `ChatCompletionRequest::tool_definitions` on the OpenAI surface for why that
/// choice belongs to `chat_template::build_prompt` instead; a local model would
/// otherwise be told about Anthropic's tools in a format its own template
/// already knows how to write.
///
/// The settled `tool_choice` (`tool_choice_settled`) is held by describing only
/// what it allows — `{"type": "none"}` describes nothing, `{"type": "tool"}`
/// only that tool (#595) — and `disable_parallel_tool_use` by reading at most
/// one call. A choice that does not settle was refused at the door.
pub(super) fn tool_definitions_for_template(
    req: &MessagesRequest,
) -> crate::api::tool_parse::OfferedTools {
    let most_calls =
        crate::api::tool_parse::calls_allowed(None, req.tool_choice.as_ref(), None).unwrap_or(None);
    let converted: Vec<serde_json::Value> = req
        .tools
        .iter()
        .flatten()
        .filter_map(|t| {
            let name = t.get("name")?.as_str()?;
            let mut function = serde_json::Map::new();
            function.insert("name".into(), serde_json::Value::String(name.to_string()));
            if let Some(desc) = t.get("description") {
                function.insert("description".into(), desc.clone());
            }
            if let Some(schema) = t.get("input_schema") {
                function.insert("parameters".into(), schema.clone());
            }
            Some(serde_json::json!({"type": "function", "function": function}))
        })
        .collect();
    let choice = tool_choice_settled(req).unwrap_or_default();
    crate::api::tool_parse::OfferedTools {
        must_call: choice.must_call(),
        names_one_tool: choice.names_one_tool(),
        definitions: choice.described(converted),
        most_calls,
    }
}

/// `tool_choice` read against the tools offered (#595): the door refuses an
/// `Err`, and [`tool_definitions_for_template`] describes what it allows.
pub(super) fn tool_choice_settled(
    req: &MessagesRequest,
) -> Result<crate::api::tool_parse::ToolChoice, String> {
    let offered: Vec<&str> = req
        .tools
        .iter()
        .flatten()
        .filter_map(|t| t.get("name").and_then(|n| n.as_str()))
        .collect();
    crate::api::tool_parse::ToolChoice::settle(req.tool_choice.as_ref(), &offered)
}
