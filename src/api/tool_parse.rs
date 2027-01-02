//! Extracting tool calls from a local model's raw text output.
//!
//! A cloud provider returns tool calls as structured fields. A local GGUF just
//! emits text, so somebody has to parse it — and until now nobody did: we
//! injected a system prompt asking for `{"tool_calls": [...]}` (see
//! `openai::types::format_tool_system_prompt`), the model complied, and the JSON
//! was handed back to the client verbatim as assistant content with
//! `finish_reason: "length"`. Any standard OpenAI or Anthropic client saw a
//! model that ignored its tools.
//!
//! ## Approach
//!
//! This mirrors llama.cpp's design: per-family native formats, plus a *generic*
//! fallback for a model whose template we don't recognise, where we ask for a
//! known shape and parse that back. The generic path is the one we prompt for,
//! so it is tried first; the native formats exist because an instruction-tuned
//! model will often emit its *trained* format regardless of what the system
//! prompt asked for.
//!
//! Formats are tried in order, each independent:
//!
//! 1. **Generic** — `{"tool_calls": [{"name", "arguments"}]}`, and the nested
//!    `{"function": {"name", "arguments"}}` form. The flat one is what
//!    [`format_tool_prompt`] requests; the nested one is the OpenAI wire shape,
//!    which it used to request and which models still produce.
//!
//!    **What we ask for is as shallow as the parser allows, deliberately.** The
//!    request used to be the full wire shape — five levels of nesting, plus an
//!    `id` that [`assign_unique_ids`] always overwrites and a `type` nothing
//!    reads — and a 4-bit 8B asked for that reproducibly miscounted its closing
//!    delimiters: `"arguments": {"command": "date"}]}]}`, two `]` where `}`
//!    belonged, identically on two different prompts (field report, Qwen3-8B,
//!    2026-09-10). Asking for two useless fields and then discarding them buys
//!    nothing and costs exactly the brace-matching the model got wrong.
//! 2. **Hermes / Qwen-Instruct** — `<tool_call>{"name", "arguments"}</tool_call>`,
//!    one block per call. The most common native format in circulating GGUFs.
//!    Also `<tools>…</tools>`, which is the tag the model was shown its
//!    DEFINITIONS in and reaches for by mistake — see [`try_hermes`].
//! 3. **Mistral** — `[TOOL_CALLS][{"name", "arguments"}]`, and since Magistral, Devstral and
//!    Ministral 3 `[TOOL_CALLS]name[ARGS]{…}`, one behind another ([`try_mistrals_named`]).
//! 4. **Phi-4** — `functools[{"name", "arguments"}]`, or that array wrapped in
//!    `<|tool_calls|>…<|/tool_calls|>`.
//! 5. **Llama 3.x** — a bare `{"name", "parameters"}` object, optionally behind
//!    a `<|python_tag|>` marker. Last, because it accepts a bare object and so
//!    would swallow a more specific family's payload if tried before it.
//!
//! Adding a family means adding one `try_*` function and one line in
//! [`parse_tool_calls`]. Deliberately NOT a trait or registry: four small
//! functions with a fixed order are easier to read and to reason about than an
//! abstraction over four things.
//!
//! ## What this does not do
//!
//! No attempt is made to repair truncated JSON. A generation that hits
//! `max_tokens` mid-call is never reported as a silently-wrong tool call —
//! inventing arguments a user never approved would be worse than either other
//! answer. (The report that prompted this work included exactly such a
//! truncated response, `finish_reason: "length"`.) Nor is the cut call handed
//! back as the reply's text: where one recognisably began, the content ends
//! there ([`cut_call_starts_at`]) and `finish_reason: "length"` says why.

use serde_json::Value;

use crate::inference::{
    opening_reasoning_block, PromptOpenedSlot, ReasoningBlock, Rewriter, REASONING_BLOCKS,
};

/// Build the system-prompt text that tells a local model how to call a tool.
///
/// Shared by both API layers deliberately. The OpenAI path had its own copy and
/// the Anthropic path had none — so `/v1/messages` never told a local model its
/// tools existed at all, and the model would answer "I'm unable to access
/// external tools" (external report 2026-07-25). Sharing one formatter also
/// keeps the requested shape identical to what [`parse_tool_calls`] looks for
/// first; two wordings would mean two formats to parse.
///
/// `tools` is `(name, description, schema)` so each endpoint can map its own
/// wire shape — OpenAI nests under `function`, Anthropic uses `input_schema`.
///
/// Says when NOT to call one, before the list and again after it, right before
/// the question: told only how to call, Mistral 7B called a tool for 7 of 8
/// messages that needed none ("Write a haiku about autumn" searched the code).
/// With both it answered all 8, and its calls and the answers it built on their
/// results stayed as they were (11 of 12, 5 of 6); said after the list alone, 3
/// of 8 (2026-12-23). `call_required` — the caller's `tool_choice` leaves no
/// such freedom — asks for the call instead.
pub fn format_tool_prompt(
    tools: &[(String, Option<String>, Option<String>)],
    call_required: bool,
) -> String {
    const FORMAT: &str = "respond with only a JSON object in the following format:\n\
         {\"tool_calls\": [{\"name\": \"<function_name>\", \"arguments\": {…}}]}\n\n\
         `arguments` is a JSON object whose keys are the argument names listed below. \
         Do not quote it as a string, and do not wrap it in `properties`, `parameters`, \
         or a type declaration.\n\n";
    let mut prompt = if call_required {
        format!(
            "You have access to the tools listed below. This message must be answered with a \
             call to one of them: {FORMAT}Available tools:\n"
        )
    } else {
        format!(
            "You have access to the tools listed below. Most messages need none of them: a \
             greeting, a question you can answer yourself or a piece of writing is answered in \
             plain words, without a tool.\n\n\
             When a request does need a tool, {FORMAT}\
             Once a tool's result is in the conversation, answer from it in plain words.\n\n\
             Available tools:\n"
        )
    };
    for (name, description, schema) in tools {
        prompt.push_str(&format!("- {name}"));
        if let Some(desc) = description {
            prompt.push_str(&format!(": {desc}"));
        }
        prompt.push('\n');
        if let Some(schema) = schema {
            match describe_arguments(schema) {
                Some(rendered) => prompt.push_str(&rendered),
                // Unrecognised schema shape — fall back to the raw text rather
                // than describing it wrongly.
                None => prompt.push_str(&format!("  Parameters: {schema}\n")),
            }
        }
    }
    if !call_required {
        prompt.push_str("\nIf the message needs none of these tools, answer it in plain words.\n");
    }
    prompt
}

/// Render a JSON-Schema parameter object as the ARGUMENT shape a model should
/// produce, rather than as the schema itself.
///
/// Handing a model the raw schema and asking it for `<json_args>` invites it to
/// copy the schema's own structure: `llama-3.2-3b` reproducibly answered
/// `{"properties":{"city":"Paris"}}` instead of `{"city":"Paris"}` (live
/// 2026-07-26, 2/2 runs). That is the worst kind of failure — a tool call that
/// parses cleanly and passes validation while carrying arguments the caller
/// cannot read, so `args.city` is silently undefined.
///
/// Emits a concrete example object plus one line per argument, and never uses
/// the word `properties`. What an argument is made of is said at every depth —
/// the fields of an object, the entries of a list, the values a choice allows:
/// until 2026-12-23 a nested argument read `reminder (object, required)` and a
/// choice `unit (string, required)`, and Mistral 7B made up both, eleven of 24
/// calls (`old_content` for `old_text`, `Rust` for `rs`). Returns `None` for
/// anything that is not an object with properties, so the caller keeps the raw
/// schema instead of a lossy paraphrase.
fn describe_arguments(schema: &str) -> Option<String> {
    let root: Value = serde_json::from_str(schema).ok()?;
    if root.get("properties")?.as_object()?.is_empty() {
        return None;
    }
    let mut left = MOST_DESCRIBED_FIELDS;
    let shape = argument_shape(&root, &root, 0, &mut left);
    let mut out = format!("  arguments: {shape}\n");
    describe_fields(&root, &root, 0, &mut left, &mut out);
    (left > 0).then_some(out)
}

/// How deep a tool's arguments are described: a definition may refer to itself.
const MOST_DESCRIBED_DEPTH: usize = 5;

/// How many fields of one tool are described, each counted in the shape and in
/// its own line; past it the caller's schema is shown as it came. Depth alone
/// bounds nothing: thirty fields that each refer back to their own definition
/// are twenty-four million lines five deep, from a few kilobytes of schema.
const MOST_DESCRIBED_FIELDS: usize = 2_000;

/// An argument's shape with a `<type>` where each value goes:
/// `{"path": <string>, "edits": [{"old_text": <string>}]}`.
fn argument_shape(schema: &Value, root: &Value, depth: usize, left: &mut usize) -> String {
    let Some(schema) = shown_as(schema, root) else {
        return "<value>".into();
    };
    if depth < MOST_DESCRIBED_DEPTH {
        if let Some(fields) = fields_of(schema) {
            let fields: Vec<String> = fields
                .iter()
                .map_while(|(name, field)| {
                    *left = left.checked_sub(1)?;
                    let shape = argument_shape(field, root, depth + 1, left);
                    Some(format!("\"{name}\": {shape}"))
                })
                .collect();
            return format!("{{{}}}", fields.join(", "));
        }
        if let Some(entry) = schema.get("items").filter(|s| s.is_object()) {
            return format!("[{}]", argument_shape(entry, root, depth + 1, left));
        }
    }
    format!("<{}>", type_in_words(schema, root))
}

/// One line for each field of `schema`, those of a field after it, further in.
fn describe_fields(schema: &Value, root: &Value, depth: usize, left: &mut usize, out: &mut String) {
    let Some(fields) = fields_of(schema).filter(|_| depth < MOST_DESCRIBED_DEPTH) else {
        return;
    };
    let required = |name: &str| {
        schema
            .get("required")
            .and_then(Value::as_array)
            .is_some_and(|names| names.iter().any(|n| n == name))
    };
    for (name, field) in fields {
        let Some(fewer) = left.checked_sub(1) else {
            return;
        };
        *left = fewer;
        let meant = shown_as(field, root).unwrap_or(field);
        out.push_str(&format!(
            "{:indent$}{name} ({}, {})",
            "",
            type_in_words(meant, root),
            if required(name) {
                "required"
            } else {
                "optional"
            },
            indent = 4 + 2 * depth,
        ));
        let said = |s: &Value| Some(s.get("description")?.as_str()?.to_string());
        if let Some(description) = said(field).or_else(|| said(meant)) {
            out.push_str(&format!(": {description}"));
        }
        out.push('\n');
        // A list's entries are described as the list's own fields.
        let inner = match meant.get("items") {
            Some(entry) => shown_as(entry, root),
            None => Some(meant),
        };
        if let Some(inner) = inner {
            describe_fields(inner, root, depth + 1, left, out);
        }
    }
}

/// An object schema's named fields, where it has any.
fn fields_of(schema: &Value) -> Option<&serde_json::Map<String, Value>> {
    schema
        .get("properties")?
        .as_object()
        .filter(|fields| !fields.is_empty())
}

/// The schema a model is shown for `schema`: the definition it refers to, and
/// of a choice between one shape and nothing (`Optional[…]`) the shape.
fn shown_as<'a>(schema: &'a Value, root: &'a Value) -> Option<&'a Value> {
    let schema = meant_by(schema, root)?;
    let Some(members) = members_of(schema) else {
        return Some(schema);
    };
    let mut shapes = members
        .iter()
        .filter_map(|member| meant_by(member, root))
        .filter(|member| schema_types(member) != ["null"]);
    match (shapes.next(), shapes.next()) {
        (Some(only), None) => Some(only),
        _ => Some(schema),
    }
}

/// What an argument may be, as a reader is told it: `integer`, `string or
/// null`, or the values themselves where only a few are allowed.
fn type_in_words(schema: &Value, root: &Value) -> String {
    let values = match (schema.get("enum"), schema.get("const")) {
        (Some(Value::Array(values)), _) if !values.is_empty() => Some(values.iter().collect()),
        (_, Some(value)) => Some(vec![value]),
        _ => None,
    };
    if let Some(values) = values {
        let values: Vec<String> = values.into_iter().map(Value::to_string).collect();
        return values.join(" or ");
    }
    let mut types = types_allowed(schema, root);
    types.dedup();
    if types.is_empty() {
        return "value".into();
    }
    types.join(" or ")
}

/// What a request's `tool_choice` lets its reply call, settled ONCE at the
/// door (#595) from any of the three spellings this server takes: OpenAI's chat
/// (`"auto"`, `"none"`, `"required"`, `{"type": "function", "function":
/// {"name"}}`, `{"type": "allowed_tools", "allowed_tools": {"mode", "tools"}}`),
/// the Responses API's (the same, with the name and the list at the top level)
/// and Anthropic's (`{"type": "auto" | "any" | "none" | "tool", "name"}`).
///
/// A local model knows its tools only because the prompt describes them, so
/// the choice is held by what the prompt describes ([`Self::offers`]): `None`
/// describes nothing, a named function or an allowed list only those. A forced
/// call (`Required`, or a list with `required`) is asked of the model, not
/// compelled — no draw here is held to a call's grammar. Prior art: llama.cpp's
/// `common_chat_tool_choice_parse_oaicompat` (`common/chat.cpp`, 0bc838c7) — a
/// named function is "required" with only that tool allowed,
/// `common_chat_foreach_tool` renders only the allowed ones, and an unknown
/// name or value is refused.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum ToolChoice {
    #[default]
    Auto,
    /// No tool may be called: none is described.
    None,
    /// A call must be made, to any tool offered.
    Required,
    /// Only these tools are described; `required` says a call must be made.
    Only { names: Vec<String>, required: bool },
}

impl ToolChoice {
    /// `tool_choice` read against the names of the tools the request offers —
    /// `Err` naming the field for a value of no known spelling, a name no
    /// offered tool carries, or a call asked for with no tools to call (OpenAI
    /// and llama.cpp refuse each). `"auto"` and `"none"` without tools are held
    /// trivially and pass.
    pub fn settle(tool_choice: Option<&Value>, offered: &[&str]) -> Result<Self, String> {
        let Some(value) = tool_choice else {
            return Ok(Self::Auto);
        };
        let named = |name: Option<&str>| -> Result<String, String> {
            match name {
                Some(n) if !n.is_empty() => Ok(n.to_string()),
                _ => Err("tool_choice names a function without its name".to_string()),
            }
        };
        fn name_in(entry: &Value) -> Option<&str> {
            entry
                .get("function")
                .and_then(|f| f.get("name"))
                .or_else(|| entry.get("name"))
                .and_then(Value::as_str)
        }
        let choice = match value {
            Value::Null => Self::Auto,
            Value::String(s) => match s.as_str() {
                "auto" => Self::Auto,
                "none" => Self::None,
                "required" => Self::Required,
                other => {
                    return Err(format!(
                        "tool_choice must be \"auto\", \"none\", \"required\" or an object \
                         naming a function, got {other:?}"
                    ))
                }
            },
            Value::Object(o) => match o.get("type").and_then(Value::as_str) {
                Some("auto") => Self::Auto,
                Some("none") => Self::None,
                Some("any") => Self::Required,
                Some("tool") | Some("function") => Self::Only {
                    names: vec![named(name_in(value))?],
                    required: true,
                },
                Some("allowed_tools") => {
                    // The chat shape nests the list; the Responses one does not.
                    let list = o.get("allowed_tools").unwrap_or(value);
                    let required = match list.get("mode").and_then(Value::as_str) {
                        Some("auto") => false,
                        Some("required") => true,
                        _ => {
                            return Err("tool_choice allowed_tools needs a mode of \"auto\" \
                                        or \"required\""
                                .to_string())
                        }
                    };
                    let Some(tools) = list.get("tools").and_then(Value::as_array) else {
                        return Err("tool_choice allowed_tools needs a tools array".to_string());
                    };
                    let names = tools
                        .iter()
                        .map(|t| named(name_in(t)))
                        .collect::<Result<Vec<_>, _>>()?;
                    match (names.is_empty(), required) {
                        (true, true) => {
                            return Err("tool_choice allowed_tools with mode \"required\" \
                                        must allow at least one tool"
                                .to_string())
                        }
                        (true, false) => Self::None,
                        (false, _) => Self::Only { names, required },
                    }
                }
                other => {
                    return Err(format!(
                        "tool_choice type must be auto, none, required, function or \
                         allowed_tools (Anthropic's: auto, any, none or tool), got {:?}",
                        other.unwrap_or("nothing")
                    ))
                }
            },
            _ => return Err("tool_choice must be a string or an object".to_string()),
        };
        if matches!(choice, Self::Required | Self::Only { .. }) && offered.is_empty() {
            return Err(
                "tool_choice asks for a tool call, but the request offers no tools".to_string(),
            );
        }
        if let Self::Only { names, .. } = &choice {
            if let Some(unknown) = names.iter().find(|n| !offered.contains(&n.as_str())) {
                return Err(format!(
                    "tool_choice names {unknown:?}, which is not among the tools offered"
                ));
            }
        }
        Ok(choice)
    }

    /// Must the reply make a call — `"required"`, Anthropic's `any`, a named
    /// tool, or an allowed list with `mode: "required"`? Such a reply's call to
    /// any tool the prompt does not describe is refused, never handed back
    /// ([`RequestTools`]'s `must_call`).
    pub fn must_call(&self) -> bool {
        matches!(self, Self::Required | Self::Only { required: true, .. })
    }

    /// Does the choice name the ONE tool to call?
    pub fn names_one_tool(&self) -> bool {
        matches!(self, Self::Only { names, required: true } if names.len() == 1)
    }

    /// Whether the prompt describes the tool `name` — the one way a local
    /// model is held to the choice.
    pub fn offers(&self, name: &str) -> bool {
        match self {
            Self::Auto | Self::Required => true,
            Self::None => false,
            Self::Only { names, .. } => names.iter().any(|n| n == name),
        }
    }

    /// `definitions` (OpenAI's shape, or a bare `{"name", …}`) cut to what the
    /// prompt describes — `None` where that is nothing. The ONE filter every
    /// surface's tool list goes through before the prompt is built.
    pub fn described(&self, definitions: Vec<Value>) -> Option<Vec<Value>> {
        let kept: Vec<Value> = definitions
            .into_iter()
            .filter(|t| {
                let name = t
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .or_else(|| t.get("name"))
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                self.offers(name)
            })
            .collect();
        (!kept.is_empty()).then_some(kept)
    }
}

/// How many calls one reply may make: `Some(1)` where the caller turned off
/// parallel calls — OpenAI's `parallel_tool_calls: false`, Anthropic's
/// `tool_choice.disable_parallel_tool_use: true` — at most the Responses API's
/// `max_tool_calls`, `None` otherwise; `Err` for a value of the wrong kind. A
/// reply's calls past the bound are dropped where every reply's calls are read
/// ([`parse_tool_calls`]), as llama.cpp's parser reads one call when
/// `parallel_tool_calls` is false.
pub fn calls_allowed(
    parallel_tool_calls: Option<&Value>,
    tool_choice: Option<&Value>,
    max_tool_calls: Option<&Value>,
) -> Result<Option<usize>, String> {
    let most = match max_tool_calls {
        None | Some(Value::Null) => None,
        Some(v) => match v.as_u64() {
            Some(n) if n >= 1 => Some(usize::try_from(n).unwrap_or(usize::MAX)),
            _ => {
                return Err(format!(
                    "max_tool_calls must be a whole number of 1 or more, got {v}"
                ))
            }
        },
    };
    let one_at_a_time = match parallel_tool_calls {
        None | Some(Value::Null) => false,
        Some(Value::Bool(parallel)) => !parallel,
        Some(_) => return Err("parallel_tool_calls must be true or false".to_string()),
    };
    let disabled_in_choice = match tool_choice.and_then(|c| c.get("disable_parallel_tool_use")) {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => {
            return Err("tool_choice.disable_parallel_tool_use must be true or false".to_string())
        }
    };
    let one = (one_at_a_time || disabled_in_choice).then_some(1);
    Ok(match (one, most) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    })
}

/// The tools a reply is offered, as a reply path takes them: the definitions
/// the prompt describes (already cut to the settled `tool_choice`) and the most
/// calls the reply may make. One value, so a path that builds the prompt from
/// the definitions cannot read the reply past the caller's
/// `parallel_tool_calls: false` (#595).
#[derive(Clone, Debug, Default)]
pub struct OfferedTools {
    pub definitions: Option<Vec<Value>>,
    pub most_calls: Option<usize>,
    /// The settled choice asks for a call ([`ToolChoice::must_call`]).
    pub must_call: bool,
    /// … and names the one tool to call ([`ToolChoice::names_one_tool`]).
    pub names_one_tool: bool,
}

impl OfferedTools {
    /// How the reply is read: [`RequestTools::from_definitions`] over all three.
    pub fn reader(&self) -> RequestTools {
        RequestTools::from_definitions(self.definitions.as_deref(), self.most_calls, self.must_call)
    }

    /// What a reply that must make a call is held to, wherever a worker runs
    /// the model whole (#710); `None` where the choice leaves the call to the
    /// model.
    pub fn held_call(&self) -> Option<std::sync::Arc<crate::types::ReplyGrammar>> {
        if !self.must_call {
            return None;
        }
        // A choice naming a function asks for exactly one call of it (OpenAI's
        // "forced function"); `required` with one tool offered may call it
        // more than once ("the weather in Paris and in London").
        let most_calls = if self.names_one_tool {
            Some(1)
        } else {
            self.most_calls
        };
        crate::inference::reply_grammar::settle_forced_call(
            self.definitions.as_deref()?,
            most_calls,
        )
    }
}

/// The request's tools, as reading its reply needs them (#395).
///
/// Two answers: whether to look for a call at all, and each tool's argument
/// schema by name. Qwen's XML calls (`<parameter=days>\n3\n</parameter>`)
/// carry every argument as text, and only the schema says whether `3` is the
/// number or the string — llama.cpp (`common/parsers/qwen3-coder.cpp`) and
/// vLLM both type it from the schema. Built once per request from the SAME
/// definitions the prompt was built from, and REQUIRED by [`parse_tool_calls`]
/// and [`StreamingToolText::new`]: a flag beside the definitions is how a
/// reader ends up knowing a call was asked for but not what its arguments are.
#[derive(Clone, Debug, Default)]
pub struct RequestTools {
    requested: bool,
    /// Each tool's `parameters` schema, by name.
    schemas: std::collections::HashMap<String, Value>,
    /// The most calls one reply may make ([`calls_allowed`]); `None` = any.
    most_calls: Option<usize>,
    /// The settled `tool_choice` asks for a call ([`ToolChoice::must_call`]):
    /// a call to a tool the prompt does not describe is then a failure, where
    /// otherwise it is read as the text the model wrote ([`Self::allowed`]).
    must_call: bool,
}

impl RequestTools {
    /// From the definitions the prompt was built from — OpenAI's shape,
    /// `{"type": "function", "function": {"name", "parameters"}}`, which the
    /// Anthropic surface translates its tools to first; a bare
    /// `{"name", "parameters"}` is read too. `None` or an empty list: a reply
    /// no one asked to call anything, read as text. `most_calls` is
    /// [`calls_allowed`]'s answer for the request — REQUIRED, so no surface can
    /// read a reply past a caller's `parallel_tool_calls: false` (#595), and
    /// `must_call` [`ToolChoice::must_call`]'s, so none can hand back a call
    /// the caller's choice did not allow.
    pub fn from_definitions(
        tools: Option<&[Value]>,
        most_calls: Option<usize>,
        must_call: bool,
    ) -> Self {
        let tools = tools.unwrap_or_default();
        let schemas = tools
            .iter()
            .filter_map(|tool| {
                let function = tool.get("function").unwrap_or(tool);
                let name = function.get("name")?.as_str()?;
                let schema = function.get("parameters").cloned().unwrap_or(Value::Null);
                Some((name.to_string(), schema))
            })
            .collect();
        Self {
            requested: !tools.is_empty(),
            schemas,
            most_calls,
            must_call,
        }
    }

    /// The calls a reply made, held to the tools the prompt described (#595
    /// R1, field report 2026-12-13). A local model is ASKED for its call in
    /// the prompt, never held to it on a split (FUTURE_WORK #336), and a
    /// forced `calculator` came back as `get_weather` — or as `weather_api`,
    /// which no one offered — answered 200 to a client that dispatches by
    /// name. Prior art: OpenAI, and llama.cpp's grammar (`common/chat.cpp`,
    /// the tool-name rule built from the offered tools only), never emit a call
    /// to a tool outside the request; vLLM holds a named or required choice
    /// with guided decoding. Unheld, ours checks what came back:
    ///
    /// - every call names a described tool: the calls, as they are;
    /// - one names another, and the choice asks for a call: a failure naming
    ///   both, never a call the caller's code did not ask for;
    /// - one names another under `auto`: the reply is the text the model
    ///   wrote — a bare JSON object carrying a `"name"` is as likely an answer
    ///   as a call, and only a call to an offered tool is the request's.
    fn allowed(
        &self,
        calls: Option<Vec<ParsedToolCall>>,
    ) -> Result<Option<Vec<ParsedToolCall>>, crate::error::SwarmError> {
        let Some(calls) = calls else {
            return Ok(None);
        };
        // No names to hold a call to (a test's untyped reader).
        if self.schemas.is_empty() {
            return Ok(Some(calls));
        }
        let outside: Vec<&str> = calls
            .iter()
            .map(|c| c.name.as_str())
            .filter(|name| !self.defines(name))
            .collect();
        match (outside.is_empty(), self.must_call) {
            (true, _) => Ok(Some(calls)),
            (false, false) => Ok(None),
            (false, true) => {
                let mut allowed: Vec<&str> = self.schemas.keys().map(String::as_str).collect();
                allowed.sort_unstable();
                let quoted = |names: &[&str]| {
                    names
                        .iter()
                        .map(|n| format!("`{n}`"))
                        .collect::<Vec<_>>()
                        .join(", ")
                };
                Err(crate::error::SwarmError::ToolChoiceNotFollowed(format!(
                    "the model called {}, but this request's tool_choice allows a call to {} \
                     only. The reply was not held to the call: that needs the whole model on \
                     one computer",
                    quoted(&outside),
                    quoted(&allowed)
                )))
            }
        }
    }

    /// Did the request ask for tools — is the reply searched for a call?
    pub fn requested(&self) -> bool {
        self.requested
    }

    /// Does the request define a tool of this name?
    fn defines(&self, name: &str) -> bool {
        self.schemas.contains_key(name)
    }

    /// Does the name of a tool of this request begin with `cut`, all that was
    /// written of one? Nothing written yet is no name.
    fn defines_one_opening(&self, cut: &str) -> bool {
        !cut.is_empty() && self.schemas.keys().any(|name| name.starts_with(cut))
    }

    /// Write `call`'s arguments with the types its tool's schema gives them
    /// ([`typed_by`]); a call that has them already is left as written.
    fn type_the_arguments(&self, call: &mut ParsedToolCall) {
        let Some(schema) = self.schemas.get(&call.name).filter(|s| s.is_object()) else {
            return;
        };
        let Ok(written) = serde_json::from_str::<Value>(&call.arguments) else {
            return;
        };
        let typed = typed_by(&written, schema, schema, MOST_SPELLED);
        if typed != written {
            call.arguments = typed.to_string();
        }
    }

    /// The schema of `tool`'s argument `name`, where the request gives one.
    fn argument_schema(&self, tool: &str, name: &str) -> Option<&Value> {
        self.schemas.get(tool)?.get("properties")?.get(name)
    }

    /// Tools asked for (or not) with no schemas: what every format but Qwen's
    /// XML reads the same either way, for the tests of those formats.
    #[cfg(test)]
    pub(crate) fn untyped(requested: bool) -> Self {
        Self {
            requested,
            schemas: Default::default(),
            most_calls: None,
            must_call: false,
        }
    }
}

/// How a stream's held-back reply went out, for the surface's finish.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Flushed {
    /// Text only: the finish the generator gave stands.
    Text,
    /// Calls went out: the finish says so.
    Calls,
    /// The reply called a tool the request's `tool_choice` does not allow
    /// ([`parse_tool_calls`]): a failure frame went out in its place, and no
    /// natural finish may follow it.
    Refused,
}

/// One tool call recovered from model output, in the shape both API layers need.
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedToolCall {
    /// Call id, always assigned here — never the one the model wrote.
    ///
    /// A client correlates a tool result back to its call by this id, so it has
    /// to be unique across everything the client is tracking, which is a whole
    /// conversation and not one response. Models do not do that: llama-3.2-3b
    /// at temperature 0 emits `call_1`, `call_2`, `call_3` in that order for
    /// EVERY tool-calling response it produces, so a conversation with three
    /// such turns contains three different calls all claiming to be `call_1`.
    /// Nothing stops a model reusing one id twice inside a single response
    /// either, which breaks correlation outright.
    pub id: String,
    pub name: String,
    /// Arguments as a JSON **string**, which is what the OpenAI wire format
    /// uses. Anthropic wants an object, so its handler parses this back; keeping
    /// the string canonical avoids a lossy round-trip for a model that emitted
    /// arguments as a string in the first place.
    pub arguments: String,
}

/// Try every known format against `text`, returning the first that yields at
/// least one call. `None` means "this is ordinary prose" — the overwhelmingly
/// common case, so every path must be cheap to reject.
/// The part of a tool-carrying reply that is genuinely content, or `None`.
///
/// **The single answer for both non-streaming surfaces**, which each used to
/// compute `text[..content_prefix_len(text)].trim()` themselves and so each had
/// to be fixed separately for anything the other learned.
///
/// It is [`content_prefix_len`] plus one rule that only makes sense once a call
/// has been found: **a reasoning block ended by a tool call rather than by
/// `</think>` is still a reasoning block.** `inference::take_leading_reasoning_block`
/// removes a leading `<think>…</think>`, and deliberately requires the closing
/// tag — without one it cannot know where the scratchpad stops and the reply
/// starts, and guessing would eat a genuine mid-thought answer. Here that
/// question is already answered: the tool call is where it stops. Observed on
/// Qwen3-1.7B, one run in three — the model opened `<think>`, went straight to
/// the call, and a bare `<think>` was returned to the client beside a perfectly
/// good tool call.
///
/// Anything after a CLOSED reasoning block is ordinary content and is kept, as
/// is any prose that never opened one.
pub fn leading_content(text: &str) -> Option<&str> {
    let prefix = text[..content_prefix_len(text)].trim();
    if opening_reasoning_block(prefix).is_some_and(|block| !prefix.contains(block.close)) {
        return None;
    }
    (!prefix.is_empty()).then_some(prefix)
}

/// Was the reply cut short — by its token budget, or because the computer
/// writing it went away — rather than ended by the model? A reply cut short can
/// stop inside a call, which is then neither content ([`cut_call_starts_at`])
/// nor a call to be completed ([`close_open_delimiters`]). REQUIRED by both
/// stream flush helpers and by every reading of a reply's calls, so a surface
/// can neither release a cut call as text nor run one by leaving it out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CutShort {
    Yes,
    No,
}

impl CutShort {
    /// From a finish reason in either surface's words: OpenAI's `"length"`,
    /// Anthropic's `"max_tokens"`, or our own for a reply whose computer went
    /// away part-way ([`crate::inference::FINISH_REASON_INTERRUPTED`]).
    pub(crate) fn of(finish_reason: &str) -> Self {
        if matches!(
            finish_reason,
            "length" | "max_tokens" | crate::inference::FINISH_REASON_INTERRUPTED
        ) {
            Self::Yes
        } else {
            Self::No
        }
    }
}

/// Where a call cut short begins, in a reply no call
/// could be read from — its content ends there; `None` when nothing that
/// recognisably starts a call is there to cut.
///
/// A field report (2026-12-12, #621 (20)) asked for a 200-character argument
/// with `max_tokens: 8`: Qwen2.5-0.5B's reply came back as the content
/// `<tool_call>\n{"name": "f",` and Mistral-7B's as `{"tool_calls": [{"name"`,
/// both `finish_reason: "length"` — half a call shown to the user as the
/// assistant's words. Prior art splits two ways: OpenAI returns the call with
/// its arguments cut (`finish_reason: "length"`); vLLM's Hermes parser and
/// llama.cpp hand the text back as content when the call does not parse. We
/// do neither — no call is invented from a cut one (module docs), and none is
/// shown as text.
///
/// "Recognisably" is narrower than [`content_prefix_len`]'s "could be": a cut
/// reply's held tail is the model's own text, so it is dropped only where it
/// opens with a framed marker (`<tool_call>`, `[TOOL_CALLS]`, …; Phi-4's
/// `functools` only before its `[`), or with a JSON object — bare, in a list
/// or a code fence — whose first key is a call's: `tool_calls` (the format
/// [`format_tool_prompt`] asks for), `function`, `type: "function"`, or
/// `name` naming a tool the request offered. A brace in ordinary prose, or
/// JSON the caller asked for, stays content.
pub(crate) fn cut_call_starts_at(text: &str, tools: &RequestTools) -> Option<usize> {
    let framed = before_any_marker(text, &FRAMED_CALL_MARKERS);
    let at = content_prefix_len(text).min(framed);
    if at >= text.len() {
        return None;
    }
    let mut tail = text[at..].trim_start();
    if let Some(fenced) = tail.strip_prefix("```") {
        tail = fenced
            .trim_start_matches(|c: char| c.is_ascii_alphanumeric())
            .trim_start();
    }
    if let Some(marker) = FRAMED_CALL_MARKERS.iter().find(|m| tail.starts_with(**m)) {
        let after = &tail[marker.len()..];
        let word_marker = marker.chars().all(|c| c.is_ascii_alphanumeric());
        return (!word_marker || after.is_empty() || after.trim_start().starts_with('['))
            .then_some(at);
    }
    let object = tail.strip_prefix('[').map_or(tail, str::trim_start);
    let body = object.strip_prefix('{')?.trim_start();
    let (key, rest) = body.strip_prefix('"')?.split_once('"')?;
    let quoted = || -> Option<&str> {
        let after = rest.trim_start().strip_prefix(':')?.trim_start();
        after.strip_prefix('"')
    };
    let value = || quoted()?.split_once('"').map(|(v, _)| v);
    match key {
        "tool_calls" | "tool_call" | "function" => Some(at),
        "type" => (value()? == "function").then_some(at),
        // Cut inside the name, it is an offered tool's so far.
        "name" => match value() {
            Some(name) => tools.defines(name),
            None => tools.defines_one_opening(quoted()?),
        }
        .then_some(at),
        _ => None,
    }
}

/// A reply no call was read from, as content: whole, unless it was cut
/// short inside a call ([`cut_call_starts_at`]) — then only what came before
/// the call. The non-streamed half of [`StreamingToolText::pending_all_but_a_cut_call`].
pub(crate) fn content_without_a_cut_call<'a>(
    text: &'a str,
    cut: CutShort,
    tools: &RequestTools,
) -> &'a str {
    match cut {
        CutShort::Yes if tools.requested() => {
            cut_call_starts_at(text, tools).map_or(text, |at| text[..at].trim_end())
        }
        _ => text,
    }
}

/// The calls a reply makes, held to the request's tools
/// ([`RequestTools::allowed`]): `Ok(None)` for prose, `Err` for a call the
/// settled `tool_choice` refuses. The one reading every surface's reply takes.
/// `cut`: a reply cut short makes only the calls it finished writing (#723).
pub(crate) fn parse_tool_calls(
    text: &str,
    cut: CutShort,
    tools: &RequestTools,
) -> Result<Option<Vec<ParsedToolCall>>, crate::error::SwarmError> {
    tools.allowed(calls_in(text, cut, tools))
}

/// Every call `text` makes, in any format read here, with no question of
/// whether the request allows it — [`parse_tool_calls`] asks that.
fn calls_in(text: &str, cut: CutShort, tools: &RequestTools) -> Option<Vec<ParsedToolCall>> {
    let trimmed = strip_code_fences(text.trim());

    // Cheap pre-filter: every supported format contains one of these. Avoids
    // running four parsers over normal chat output.
    let looks_like_tool_call = trimmed.contains("tool_call")
        || trimmed.contains(QWEN_XML_FUNCTION)
        || trimmed.contains(FUNCTION_ELEMENT)
        || trimmed.contains(MISTRAL_CALLS)
        || trimmed.contains("<|python_tag|>")
        || trimmed.contains("functools")
        // Not `starts_with('{')`: a model often prefixes prose before the
        // object, and requiring the object to be first re-introduces the bug
        // `parse_embedded_json` exists to fix.
        || (trimmed.contains('{')
            && (trimmed.contains("\"name\"") || trimmed.contains("'name'")));
    if !looks_like_tool_call {
        return None;
    }

    // Qwen's XML before every JSON reader: an argument may itself be JSON
    // carrying a `"name"`, which the generic and Llama readers would take for
    // the call.
    let read = |text: &str| {
        try_qwen_xml(text, tools)
            .or_else(|| try_function_element(text, tools))
            .or_else(|| try_hunyuans(text))
            .or_else(|| try_generic(text, cut))
            .or_else(|| try_hermes(text))
            .or_else(|| try_mistral(text))
            .or_else(|| try_phi(text))
            .or_else(|| try_llama3(text, cut))
            .or_else(|| try_invented_wrapper(text))
            .or_else(|| try_template_doubled_braces(text))
            .filter(|calls| !calls.is_empty())
    };
    // A call no reader takes as JSON may be Python's: Llama 3.1 8B wrote
    // `"background": False` in 3 of 24 calls (2026-12-23).
    let calls = if opens_with_a_marked_call(trimmed) {
        try_gemma4(trimmed)
            .or_else(|| try_python_calls(trimmed))
            .or_else(|| try_mistrals_named(trimmed))
    } else {
        read(trimmed).or_else(|| read(&pythons_json(trimmed)?))
    };
    calls
        .map(|mut calls| {
            // A caller that turned parallel calls off gets the first (#595).
            if let Some(most) = tools.most_calls {
                calls.truncate(most);
            }
            for call in &mut calls {
                tools.type_the_arguments(call);
            }
            calls
        })
        .map(assign_unique_ids)
}

/// The strings that can begin a tool call, in any format this module parses.
///
/// A bare `{` is one of them, and it is the load-bearing entry: `try_generic`
/// and `try_llama3` accept an object with no marker at all, so an unadorned
/// brace is the start of a possible call. Given that, the bare word
/// `tool_call` needs no entry of its own — every parser that keys on it also
/// needs an object, so the brace is reached first or the text cannot parse as
/// a call at all. Leaving it out lets prose that merely mentions tool calls
/// keep streaming.
const CALL_MARKERS: [&str; 10] = [
    FRAMED_CALL_MARKERS[0],
    FRAMED_CALL_MARKERS[1],
    FRAMED_CALL_MARKERS[2],
    FRAMED_CALL_MARKERS[3],
    FRAMED_CALL_MARKERS[4],
    FRAMED_CALL_MARKERS[5],
    FRAMED_CALL_MARKERS[6],
    FRAMED_CALL_MARKERS[7],
    FRAMED_CALL_MARKERS[8],
    "{",
];

/// The call markers that announce a tool call by themselves — all but the bare
/// brace. What an UNCLOSED scratchpad is held back at while it streams
/// (`StreamingToolText::take_reasoning`): a brace is everywhere in a model
/// thinking about code, and stopping at it would silence exactly the
/// scratchpads that run longest.
const FRAMED_CALL_MARKERS: [&str; 9] = [
    "<tool_call>",
    MISTRAL_CALLS,
    "<|python_tag|>",
    "<|tool_calls|>",
    // Phi-4's marker sits BEFORE the brace, so without it the streaming
    // surfaces emit the literal word `functools` as content and then withhold
    // the call — the same leak the code-fence retraction above exists to stop.
    "functools",
    // Gemma 4's ([`try_gemma4`]): its call's name sits between the marker and
    // the brace, so the brace alone let `<|tool_call>call:name` stream.
    "<|tool_call>",
    // Qwen3-Coder's call when it leaves out `<tool_call>` ([`try_qwen_xml`]).
    QWEN_XML_FUNCTION,
    // Qwen2.5-Coder's made-up element ([`try_function_element`]).
    FUNCTION_ELEMENT,
    // LFM2's ([`try_python_calls`]), which holds no brace at all.
    PYTHON_CALLS,
];

/// How many bytes at the END of `text` could be the beginning of `marker`.
///
/// A marker arrives a token at a time, so `<tool` may be all that has been
/// generated when we are asked whether it is safe to emit. Emitting it would
/// leak half a control marker into the reply; holding the whole reply back
/// because of it is the bug this exists to fix. So hold back exactly the
/// ambiguous suffix and no more.
///
/// vLLM calls the same thing `partial_tag_overlap`; the technique is theirs,
/// bound included: `min(len(tag) - 1, len(text))`. This read
/// `min(marker, text) - 1`, which never looked at the WHOLE text — so a reply
/// that OPENS with a marker arriving a token at a time (`[` of `[TOOL_CALLS]`,
/// `f` of `functools`, xLAM's array `[`) streamed its first characters.
fn partial_marker_overlap(text: &str, marker: &str) -> usize {
    let max = marker.len().saturating_sub(1).min(text.len());
    (1..=max)
        .rev()
        .find(|&n| {
            text.is_char_boundary(text.len() - n)
                && text.as_bytes().ends_with(&marker.as_bytes()[..n])
        })
        .unwrap_or(0)
}

/// Length of the prefix of `text` that holds none of `markers` and does not end
/// in the start of one. Not cut inside a character: every marker is ASCII.
fn before_any_marker(text: &str, markers: &[&str]) -> usize {
    markers
        .iter()
        .fold(text.len(), |safe, marker| match text.find(marker) {
            Some(at) => safe.min(at),
            None => safe.min(text.len() - partial_marker_overlap(text, marker)),
        })
}

/// Length of the prefix of `text` that is certainly ordinary content: it can be
/// neither part of a tool call nor the beginning of one.
///
/// **This is what makes a tool-carrying request streamable.** A local model can
/// only express a call as text, so `parse_tool_calls` needs the whole reply to
/// recognise one — and the streaming encoders therefore buffered every token
/// and flushed once at the end. Measured on llama-3.2-3b: 120 content deltas
/// without `tools`, **1 with them**. Every agentic client sends `tools`, so
/// every agentic client got a single lump at the end of a generation that can
/// run for minutes, which is indistinguishable from a hang and is what a client
/// timeout actually fires on.
///
/// The rule: emit up to the first thing that could start a call, hold back the
/// rest. A reply with no brace and no marker — the common case when a model is
/// answering rather than calling — streams in full. A reply that opens with a
/// call streams nothing, which is right, because there is no content in it.
///
/// Prose BEFORE a call is now kept rather than discarded, on both surfaces.
/// That is what vLLM's reference parser does (`content = model_output[:
/// model_output.find(start_token)]`, `None` only when empty) and what the
/// OpenAI wire format allows — `content` and `tool_calls` coexist in one
/// message. The alternative, which this replaced, threw away text the model
/// had actually produced.
pub fn content_prefix_len(text: &str) -> usize {
    let mut safe = before_any_marker(text, &CALL_MARKERS);
    // A code fence that opens right where a call may begin is scaffolding FOR
    // the call, not content. `strip_code_fences` already removes it before
    // parsing, so a fenced call parses fine — but the prefix was measured on the
    // unstripped text, and a reply of "```json\n{…call…}" therefore returned a
    // structured tool call beside a `content` of exactly "```json". Observed on
    // phi-3.5-mini, 2026-09-11.
    //
    // Pulled back only when something follows: a trailing fence with nothing
    // after it is an ordinary unterminated code block and stays content.
    // The array opener first, so a fence around an array (```json\n[{…}]) is
    // still found right where the cut lands.
    if safe < text.len() {
        safe = retract_over_array_opener(text, safe);
        safe = retract_over_angle_opener(text, safe);
        safe = retract_over_tag_opener(text, safe);
        safe = retract_over_fence_opener(text, safe);
    } else if let Some(start) = unfinished_opener_start(text) {
        // Nothing in the reply can start a call YET, but its end may be the
        // scaffolding of one still arriving — `<tools>\n  ` or "```json\n"
        // with the brace a token away. Released, it can no longer be taken
        // back when the brace comes: Qwen2.5-Coder-7B's streamed replies
        // carried `<tools>\n  ` (temperature 0, every run) and "```json\n"
        // beside a correct call (2026-10-05). Held only until the next token
        // shows it is not followed by a call; the end of a stream releases it.
        safe = start;
    }
    // Never cut inside a character.
    while safe > 0 && !text.is_char_boundary(safe) {
        safe -= 1;
    }
    safe
}

/// Move `safe` back over a JSON array opener that ends the safe prefix.
///
/// The bracket is part of the call, not content. xLAM's trained call format is
/// a bare array (`[{"name": …, "arguments": …}]`) and qwen2.5-14b wraps the
/// object we ask for in one (`array_wrapped_calls`); `parse_tool_calls` reads
/// both, but the prefix was cut at the first brace, so `xlam-2-3b-fc-r` answered
/// `content: "["` beside a correct tool call, streamed and not (2026-10-04).
/// vLLM's xLAM parser reads it the same way: output opening with `[` is the
/// call and its content is `None` (`vllm/tool_parsers/xlam_tool_parser.py`,
/// `preprocess_model_output`).
fn retract_over_array_opener(text: &str, safe: usize) -> usize {
    let head = text[..safe].trim_end();
    if head.ends_with('[') {
        head.len() - 1
    } else {
        safe
    }
}

/// Move `safe` back over a `<` that touches the brace the cut lands on.
///
/// Qwen2.5-Coder-7B opens a call with the first character of `<tool_call>` and
/// goes straight to the object: `<{{"name": …}}}` ([`try_template_doubled_braces`],
/// #214). The `<` is the call's, not a word of the reply. Only a `<` touching the
/// brace is taken: anything with a space between stays content.
fn retract_over_angle_opener(text: &str, safe: usize) -> usize {
    if text[..safe].ends_with('<') && text[safe..].starts_with('{') {
        safe - 1
    } else {
        safe
    }
}

/// Move `safe` back over an opening tag (and the whitespace after it) that ends
/// the safe prefix.
///
/// Qwen2.5-Coder-7B wraps its call in the tag it was shown its DEFINITIONS in —
/// `<tools>\n  {"name": …}\n</tools>`, reproducibly at temperature 0 — or in one
/// it makes up (`<xml>`, [`try_invented_wrapper`]). Both parse, but the cut
/// landed on the brace, so `content: "<tools>"` went out beside a correct call
/// on all four surfaces (2026-10-05). llama.cpp's Hermes parser consumes the
/// same openers as part of the call (`common/chat.cpp`,
/// `common_chat_parse_hermes_2_pro`: `<tool_call>|<function_call>|<tool>|<tools>|
/// <response>|<json>|<xml>|<JSON>` before `\s*\{\s*"name"`); the tag here is
/// [`is_tag_name`], the rule [`try_invented_wrapper`] reads a wrapper by, so a
/// tag the parser accepts is never left behind as content.
fn retract_over_tag_opener(text: &str, safe: usize) -> usize {
    let head = text[..safe].trim_end();
    match trailing_open_tag(head) {
        Some(at) => at,
        None => safe,
    }
}

/// Move `safe` back over a code-fence opener that ends the safe prefix.
///
/// Recognises the two shapes a model actually emits before a fenced tool call:
/// `` "```" `` and `` "```<lang>" ``, each optionally followed by a newline. Anything else
/// is left alone, so a fence with real prose before it keeps that prose.
fn retract_over_fence_opener(text: &str, safe: usize) -> usize {
    let head = text[..safe].trim_end_matches(['\n', '\r']);
    trailing_fence_opener(head).unwrap_or(safe)
}

/// Where a `` ``` `` or `` ```<lang> `` that ends `head` begins.
fn trailing_fence_opener(head: &str) -> Option<usize> {
    let at = head.rfind("```")?;
    // Everything between the backticks and the end must be a bare language tag.
    head[at + 3..]
        .chars()
        .all(|c| c.is_ascii_alphanumeric())
        .then_some(at)
}

/// Where an opening tag `<name>` that ends `head` begins. Not a closing tag,
/// and not one with attributes.
fn trailing_open_tag(head: &str) -> Option<usize> {
    let inner = head.strip_suffix('>')?;
    let at = inner.rfind('<')?;
    is_tag_name(&inner[at + 1..]).then_some(at)
}

/// A tag name as a model writes one: letters, digits, `_`, `-`, `:`.
fn is_tag_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == ':')
}

/// Where a call opener that has not finished arriving begins, if the reply so
/// far ends in one: an opening tag or a fence opener with only whitespace after
/// it (and a fence before the tag, as in `` ```json\n<tools>\n ``), or the first
/// characters of either — `<too`, a lone `` ` `` or ` `` `.
///
/// The streaming half of the retractions above, and the same thing llama.cpp
/// does with its opener regex: a reply that ends in a PARTIAL match is not
/// released until the rest arrives (`common_regex` partial matching). Without
/// it the retractions only work when tag and brace arrive in one token.
fn unfinished_opener_start(text: &str) -> Option<usize> {
    // A tag or fence still being spelled. A space ends the possibility: a tag
    // with attributes is not one we read.
    if let Some(at) = text.rfind('<') {
        let name = &text[at + 1..];
        if name.is_empty() || is_tag_name(name) {
            return Some(fence_before(text, at));
        }
    }
    let ticks = text.len() - text.trim_end_matches('`').len();
    if ticks == 1 || ticks == 2 {
        return Some(text.len() - ticks);
    }
    // A complete tag or fence opener, then nothing but whitespace.
    let head = text.trim_end();
    if let Some(at) = trailing_open_tag(head) {
        return Some(fence_before(text, at));
    }
    trailing_fence_opener(head)
}

/// `at`, moved back over a fence opener directly before it.
fn fence_before(text: &str, at: usize) -> usize {
    trailing_fence_opener(text[..at].trim_end()).unwrap_or(at)
}

/// A tool-carrying reply as it is generated, releasing the part that is
/// certainly ordinary content as soon as it is certainly content.
///
/// The single place both streaming encoders decide what may go out early, so
/// the two cannot disagree about the same reply. See [`content_prefix_len`] for
/// why holding the whole thing back was the bug.
/// Where a reasoning model's `<think>` preamble has got to.
#[derive(Default, PartialEq, Clone, Copy)]
enum Reasoning {
    /// Too early to say — the reply so far could still be the start of
    /// `<think>`, so nothing may go out yet.
    #[default]
    Undecided,
    /// Inside the block. Everything up to `</think>` is scratchpad.
    Inside,
    /// Either it never began or it has ended; ordinary streaming from here.
    Absent,
}

/// Where a reasoning model's scratchpad goes while its reply streams.
///
/// A REQUIRED constructor argument for the same reason `tools` is: the
/// two surfaces answer it differently, and a default would let one of them
/// answer it by accident.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ReasoningOut {
    /// Streamed as it is written, through [`StreamingToolText::take_reasoning`],
    /// because the surface has a field for it — OpenAI's `delta.reasoning_content`,
    /// the name llama.cpp's server and DeepSeek's API use. Withholding it made a
    /// reasoning model's stream silent until the block closed, and a reply cut
    /// off inside the block arrived as ONE chunk of scratchpad when the stream
    /// ended (field report 2026-09-28: qwen3-1.7b, 1 content chunk thinking
    /// against 50 with `/no_think`). An unfinished block is reasoning to the
    /// end — it is never released as the answer.
    Separate,
    /// Not shown at all: the surface has no field it may use. Anthropic's
    /// `thinking` blocks exist only for a request that enabled thinking, and
    /// carry a signature this server cannot produce (#141 (b)). An unfinished
    /// block is withheld too — never released as the answer: released as text
    /// at the end, a reply cut by `max_tokens` inside its scratchpad arrived as
    /// one text block opening `<think>` (#587). The non-streamed half is
    /// [`split_unfinished_reasoning`], as on the surface with a field.
    Withheld,
}

pub struct StreamingToolText {
    text: String,
    emitted: usize,
    reasoning: Reasoning,
    /// The request's tools: whether this reply is inspected for calls, and
    /// how a call's arguments are typed.
    ///
    /// Deliberately a field rather than a condition at the call site, and
    /// deliberately NOT defaulted — see [`StreamingToolText::new`].
    tools: RequestTools,
    reasoning_out: ReasoningOut,
    /// Where the scratchpad's own text begins (just past `<think>`), once the
    /// reply is known to open with one.
    reasoning_from: Option<usize>,
    /// Where it ends (the `</think>`), once that has arrived.
    reasoning_to: Option<usize>,
    /// How much of the scratchpad has been handed out by `take_reasoning`.
    reasoning_released: usize,
    /// Where the reply proper begins: past a closed scratchpad and the
    /// whitespace after it, else 0. The tool-call search starts here.
    content_from: usize,
    /// The markers of the block the reply opened with (`<think>`'s until it
    /// is known to have opened with one).
    block: ReasoningBlock,
    /// Whether the PROMPT left the reply inside a block (#392), until the
    /// reply's first non-blank character is read against it — then `None`.
    prompt_opened: Option<PromptOpenedSlot>,
    /// The rewriter of a family with a reply format of its own (gpt-oss, #390;
    /// Hunyuan), settled at the reply's first non-blank piece from the same
    /// verdict: every later piece goes through it before anything here reads
    /// it, as `finalize_reply_text` rewrites a whole reply.
    rewritten: Rewritten,
    /// The stops whose start is held back at the end of the text (#542): the
    /// caller's, and every stop a template can add
    /// (`chat_template::every_stop_a_template_adds`) — the template is often
    /// rendered after this buffer exists, on another computer. A generator
    /// withholds only the token that COMPLETES a stop, so the pieces before it
    /// arrive here first; held, they are dropped if that stop ends the reply
    /// ([`StreamingToolText::reply_ended`]) and released at any other end.
    /// Emptied once the reply has ended.
    stops: Vec<String>,
    /// The end of the reply so far that could still become, or extend, a
    /// control marker (`inference::control_marker_start_len`, #623): kept
    /// back at the entry until the next piece says, so every piece is
    /// scrubbed as the unstreamed reply is. Joins the text, scrubbed, at the
    /// reply's end.
    marker_tail: String,
}

/// Whether a streamed reply is read through a [`Rewriter`].
enum Rewritten {
    /// No non-blank piece yet: the prompt's verdict is not read.
    Undecided,
    Not,
    By(Rewriter),
}

/// A finalised reply that ended INSIDE its reasoning block, split for a
/// surface with a field for the scratchpad: `(String::new(), Some(reasoning))`.
/// Any other reply comes back unchanged with `None`.
///
/// `finalize_reply_text` leaves an unclosed block in the text on purpose — it
/// serves surfaces with nowhere else to put it, and an empty reply there cannot
/// be told from a blank answer. Where `reasoning_content` exists that argument
/// is gone: the scratchpad is visible in its own field and `finish_reason` says
/// `length`. This is the non-streamed half of [`ReasoningOut::Separate`], and
/// the two are held to agreeing on `content` by
/// `streamed_and_unstreamed_replies_strip_the_same_scratchpad`. The reasoning
/// is trimmed as `take_reasoning` trims what it streams.
pub fn split_unfinished_reasoning(content: String) -> (String, Option<String>) {
    let lead = content.len() - content.trim_start().len();
    let Some(block) = opening_reasoning_block(&content[lead..]) else {
        return (content, None);
    };
    if content.contains(block.close) {
        return (content, None);
    }
    let reasoning = content[lead + block.open.len()..].trim();
    let reasoning = (!reasoning.is_empty()).then(|| reasoning.to_string());
    (String::new(), reasoning)
}

/// A reply's scratchpads for the reasoning field, in the order the model wrote
/// them: the CLOSED block `finalize_reply_text` took off the front
/// (`InferenceOutput::reasoning`), then one the reply ended inside
/// ([`split_unfinished_reasoning`]). Both are kept, never one dropped for the
/// other. The non-streamed half of what [`ReasoningOut::Separate`] streams
/// (#141).
pub fn scratchpads_in_order(closed: Option<String>, unfinished: Option<String>) -> Option<String> {
    match (closed, unfinished) {
        (Some(closed), Some(unfinished)) => Some(format!("{closed}\n\n{unfinished}")),
        (closed, unfinished) => closed.or(unfinished),
    }
}

impl StreamingToolText {
    /// A buffer for one streamed reply.
    ///
    /// `tools` says whether this request asked for tools, and so whether
    /// text must be held back until it is clear it is not the beginning of a
    /// tool call — and how a call found at the end is typed ([`RequestTools`]). It does NOT gate the reasoning-block filter, which applies to
    /// every reply — that distinction is the whole reason this is a
    /// constructor parameter instead of an `if` around `push`.
    ///
    /// **There is no `Default`, on purpose.** All four streaming surfaces built
    /// one with `::default()` and then wrapped every `push` in
    /// `if tools_requested { … } else { send the raw token }`. The buffer is
    /// also the only thing that removes a reasoning model's `<think>` preamble
    /// from a streamed reply, so on an ordinary chat message — no tools, which
    /// is nearly all real traffic — the filter was never reached and the whole
    /// scratchpad streamed to the user as the answer. Reproduced on v0.3.179
    /// against qwen3-1.7b: the same prompt, streamed, leaked `<think>` without
    /// `tools` and was clean with them (report #032).
    ///
    /// Requiring the answer here is what makes the mistake unrepresentable: a
    /// caller must say which kind of reply it is reading, and cannot express
    /// "do not use the buffer at all".
    ///
    /// `prompt_opened` — the stream's `StreamingTokenRx::prompt_opened` — says
    /// whether the prompt left the reply inside a reasoning block (#392), and
    /// is REQUIRED for the same reason: Qwen 3.5's template opens `<think>`
    /// itself, and a buffer that looked only at the reply streamed the whole
    /// scratchpad as the answer. It is read when the reply's first non-blank
    /// character arrives, since the prompt is rendered after the stream exists.
    ///
    /// `callers_stops` — the request's own `stop` sequences — is REQUIRED for
    /// the same reason: the start of a stop must not reach the caller before
    /// the generator has decided whether it IS the stop (#542). A streamed
    /// reply sent `2, ` for a caller's `"2, 3"` while the unstreamed one ended
    /// cleanly. The template's stops are added here, never by the caller.
    pub(crate) fn new(
        tools: RequestTools,
        reasoning_out: ReasoningOut,
        prompt_opened: PromptOpenedSlot,
        callers_stops: &[String],
    ) -> Self {
        let mut stops: Vec<String> = callers_stops.to_vec();
        for stop in crate::inference::chat_template::every_stop_a_template_adds() {
            if !stops.iter().any(|s| s == stop) {
                stops.push(stop.to_string());
            }
        }
        Self {
            text: String::new(),
            emitted: 0,
            reasoning: Reasoning::default(),
            tools,
            reasoning_out,
            reasoning_from: None,
            reasoning_to: None,
            reasoning_released: 0,
            content_from: 0,
            block: REASONING_BLOCKS[0],
            prompt_opened: Some(prompt_opened),
            rewritten: Rewritten::Undecided,
            stops,
            marker_tail: String::new(),
        }
    }

    /// A piece as the buffer keeps it (#623): scrubbed of other families'
    /// control markers as `finalize_reply_text` scrubs an unstreamed reply —
    /// after its family's [`Rewriter`], before anything here reads it — less a tail
    /// that could still become one, kept back for the next piece. A stream
    /// ends at its template's stops, so a marker they do not name (a model
    /// file whose template disagrees with its weights) streamed as text.
    fn scrubbed(&mut self, piece: &str) -> String {
        if self.marker_tail.is_empty() && !piece.contains(['<', '|']) {
            return piece.to_string();
        }
        let mut text = std::mem::take(&mut self.marker_tail);
        text.push_str(piece);
        let held = crate::inference::control_marker_start_len(&text);
        self.marker_tail = text.split_off(text.len() - held);
        crate::inference::strip_control_token_artifacts(&mut text);
        text
    }

    /// A piece of the reply as everything here reads it: through its family's
    /// rewriter when the prompt handed the model such a turn. Decided at
    /// the first non-blank piece — the prompt is rendered before the model
    /// writes anything, and before `withholding_reasoning` takes the verdict.
    fn read_piece<'t>(&mut self, token: &'t str) -> std::borrow::Cow<'t, str> {
        if matches!(self.rewritten, Rewritten::Undecided) {
            if self.text.trim().is_empty() && token.trim().is_empty() {
                return std::borrow::Cow::Borrowed(token);
            }
            let verdict = self.prompt_opened.as_ref().map(PromptOpenedSlot::get);
            self.rewritten = match verdict.and_then(Rewriter::of) {
                Some(reply) => Rewritten::By(reply),
                None => Rewritten::Not,
            };
        }
        match &mut self.rewritten {
            Rewritten::By(reply) => std::borrow::Cow::Owned(reply.push(token)),
            _ => std::borrow::Cow::Borrowed(token),
        }
    }

    /// The reply has ended: what the entry still held — a tail that could
    /// have become a control marker (#623), and what its family's [`Rewriter`]
    /// kept (a call's closing, a closed scratchpad's `</think>`) — joins the
    /// text, scrubbed, and nothing more is held back for a stop — reached without [`Self::reply_ended`],
    /// that is the release `ReplyEnded::Otherwise` makes. Every end-of-stream
    /// method calls it first, so no surface can forget it; a second call adds
    /// nothing.
    fn end_of_reply(&mut self) {
        let mut rest = std::mem::take(&mut self.marker_tail);
        if let Rewritten::By(reply) = &mut self.rewritten {
            rest.push_str(&reply.finish());
        }
        crate::inference::strip_control_token_artifacts(&mut rest);
        if !rest.is_empty() {
            self.text.push_str(&rest);
            self.withholding_reasoning();
        }
        self.stops.clear();
    }

    /// The reply has ended, and how (#542): where generation ended at a stop,
    /// that stop's leading pieces — held back by [`Self::push`] — are dropped,
    /// as `finalize_reply_text` drops them from an unstreamed reply; after any
    /// other ending they are the model's own text and go out with the rest.
    /// Called by both flush helpers (`emit_openai_tool_calls`,
    /// `emit_anthropic_tool_blocks`), whose `ended` is REQUIRED, before any
    /// end-of-stream method.
    pub(crate) fn reply_ended(&mut self, ended: crate::inference::ReplyEnded<'_>) {
        self.end_of_reply();
        let left_behind = ended.partial_left_behind(&self.text);
        // Never into what has already gone out, nor into a scratchpad's markers.
        let floor = self
            .emitted
            .max(self.content_from)
            .max(self.reasoning_released)
            .max(
                self.reasoning_to
                    .map_or(0, |at| at + self.block.close.len()),
            );
        let keep = (self.text.len() - left_behind).max(floor);
        self.text.truncate(keep);
    }

    /// Is this buffer inspecting the reply for tool calls? Read by the flush
    /// helpers, which must not try to parse a call out of a reply that never
    /// asked for one.
    pub fn detects_tools(&self) -> bool {
        self.tools.requested()
    }

    /// The calls the finished reply makes, read against the request's tools —
    /// `Ok(None)` for a reply that never asked for one, or that makes none;
    /// `Err` for a call the settled `tool_choice` refuses ([`parse_tool_calls`]).
    pub(crate) fn parsed_calls(
        &mut self,
        cut: CutShort,
    ) -> Result<Option<Vec<ParsedToolCall>>, crate::error::SwarmError> {
        self.end_of_reply();
        if !self.tools.requested() {
            return Ok(None);
        }
        parse_tool_calls(self.reply_text(), cut, &self.tools)
    }

    /// How much of the buffer is safe to release now.
    ///
    /// With tool detection on, that is the part that cannot still be the start
    /// of a tool call. With it off only the start of a stop is held back, so a
    /// token is released as soon as the reasoning filter is done with it and
    /// nothing at its end could begin a stop — ordinary chat streams at the rate
    /// it always did, a token late only where one ends on `<` or `[`.
    fn releasable_len(&self) -> usize {
        let safe = if self.tools.requested() {
            // Searched from where the reply proper begins, never from the top:
            // a closed scratchpad is not a place a call can start, and a `{` in
            // it — a model thinking about code writes them constantly — sat
            // behind everything already released and held the whole answer
            // back to the end of the stream.
            let from = self.content_from;
            from + content_prefix_len(&self.text[from..])
        } else {
            self.text.len()
        };
        // Never the start of a stop: it is not known yet whether it IS one
        // (#542). Usually one token's wait, on a tail of `<` or `[`.
        safe.min(self.text.len() - self.stop_start_held())
            .max(self.emitted)
    }

    /// How many bytes at the end of the text could be the start of a stop.
    fn stop_start_held(&self) -> usize {
        crate::inference::partial_stop_len(&self.text, &self.stops)
    }

    /// Advance the reasoning state, consuming a completed preamble.
    ///
    /// Returns `true` while content must be withheld — either because the reply
    /// is still too short to tell whether it opens with `<think>`, or because we
    /// are inside the block.
    ///
    /// **Why streaming needs this at all.** `finalize_reply_text` removes the
    /// preamble on the non-streaming paths, and a reply's content must not
    /// depend on whether the caller asked for `stream` — a fork on a
    /// presentation flag is a fork in policy, which is what
    /// `a_stream_that_fails_never_pretends_the_model_chose_to_stop` exists
    /// about one level up. Without this, the same question answered by a
    /// reasoning model returns the scratchpad when streamed and the answer when
    /// not.
    ///
    /// The silence while the model reasons is real and is covered: `sse::
    /// progress_ticker` is already merged into both encoders precisely so a
    /// slow reply does not look dead to the client.
    ///
    /// Unlike the non-streaming path this cannot decline an UNTERMINATED block,
    /// because it does not know the reply has ended — `pending_all` is the
    /// escape hatch and releases everything, so a reply cut off mid-reasoning
    /// still reaches the caller rather than vanishing.
    fn withholding_reasoning(&mut self) -> bool {
        match self.reasoning {
            Reasoning::Absent => false,
            Reasoning::Undecided => {
                // The reply as the prompt left it: put the template's opener
                // back in front, as `finalize_reply_text` does (llama.cpp
                // parses `generation_prompt + output`). Only once there is a
                // non-blank character — a reply of nothing is not a scratchpad
                // — and before anything is released, so no offset has moved.
                if !self.text.trim().is_empty() {
                    if let Some(slot) = self.prompt_opened.take() {
                        slot.get().put_in_front_of(&mut self.text);
                    }
                }
                let lead = self.text.len() - self.text.trim_start().len();
                let rest = &self.text[lead..];
                if let Some(block) = opening_reasoning_block(rest) {
                    self.reasoning = Reasoning::Inside;
                    self.block = block;
                    let from = lead + block.open.len();
                    self.reasoning_from = Some(from);
                    self.reasoning_released = from;
                    return self.withholding_reasoning();
                }
                // Still a possible prefix of `<think>`? Then wait. Otherwise the
                // reply plainly does not open with one and never will.
                //
                // **An empty `rest` is the weakest evidence there is, not the
                // strongest.** It means every token so far trimmed away to
                // nothing, i.e. we have seen zero characters that could decide
                // anything — so it must WAIT. This read `&& !rest.is_empty()`,
                // which carved that exact case out of "undecidable" and latched
                // `Absent` on it; since `Absent` short-circuits the whole match
                // and never re-examines the text, one whitespace-only first
                // chunk disabled the filter for the rest of the reply and the
                // model's entire scratchpad streamed to the user as the answer.
                //
                // A lone leading space as its own chunk is ordinary rather than
                // exotic: a BPE tokenizer decodes its word-boundary marker to a
                // literal space, so that is how a great many replies begin.
                // Reported from the field on qwen3-1.7b (report #031).
                //
                // Waiting for ever is not the risk it looks like. A reply that
                // is nothing but whitespace is released by `pending_all`, which
                // both streaming surfaces already call when the stream ends —
                // the same way a reply that opens with a bare `<` and stops has
                // always been released.
                let undecidable = REASONING_BLOCKS
                    .iter()
                    .any(|block| block.open.starts_with(rest));
                if undecidable {
                    true
                } else {
                    // Nothing has been released yet, so the reply's opening
                    // whitespace can still be dropped — by the same rule the
                    // non-streamed finaliser applies, so a reply does not open
                    // differently when streamed (FUTURE_WORK #103).
                    let opening = self.text.len()
                        - self
                            .text
                            .trim_start_matches(crate::inference::REPLY_LEADING_WHITESPACE)
                            .len();
                    self.emitted = self.emitted.max(opening);
                    self.reasoning = Reasoning::Absent;
                    false
                }
            }
            Reasoning::Inside => match self.text.find(self.block.close) {
                Some(at) => {
                    self.reasoning_to = Some(at);
                    let after = at + self.block.close.len();
                    let tail = &self.text[after..];
                    let ws = tail.len() - tail.trim_start().len();
                    // Keep waiting while everything after the closer is still
                    // whitespace. The blank line between scratchpad and answer
                    // arrives in a LATER token than `</think>` does, so
                    // deciding on the first sight of the closer emits it — the
                    // reply then opens with a stray newline.
                    if ws == tail.len() {
                        return true;
                    }
                    // Never emitted, and never will be: this is the deliberate
                    // loss the non-streaming finaliser also makes.
                    self.emitted = self.emitted.max(after + ws);
                    self.content_from = after + ws;
                    self.reasoning = Reasoning::Absent;
                    false
                }
                None => true,
            },
        }
    }

    /// Append a token and return whatever has just become safe to emit.
    pub fn push(&mut self, token: &str) -> Option<String> {
        let piece = self.read_piece(token);
        let piece = self.scrubbed(&piece);
        self.text.push_str(&piece);
        if self.withholding_reasoning() {
            return None;
        }
        // `safe` cannot fall below `emitted`: nothing already released could be
        // the start of a marker, because a possible marker prefix is exactly
        // what was withheld. `max` is belt and braces against a future marker
        // set that breaks that.
        let safe = self.releasable_len();
        (safe > self.emitted).then(|| {
            let out = self.text[self.emitted..safe].to_string();
            self.emitted = safe;
            out
        })
    }

    /// Content not yet emitted that is still certainly content — flushed
    /// alongside the tool calls when the reply turned out to contain one.
    pub fn pending_content(&mut self) -> Option<String> {
        self.end_of_reply();
        if self.withholding_reasoning() {
            return None;
        }
        let safe = self.releasable_len();
        (safe > self.emitted).then(|| {
            let out = self.text[self.emitted..safe].to_string();
            self.emitted = safe;
            out
        })
    }

    /// Scratchpad text that has become safe to show since the last call —
    /// `None` unless this buffer streams reasoning ([`ReasoningOut::Separate`]).
    /// Call it after [`push`](Self::push), and send what it returns BEFORE the
    /// content `push` returned: a token that closes the block can release both,
    /// and the scratchpad came first.
    ///
    /// Holds back what the end of the block could still be: a tail that may be
    /// the start of `</think>`, and trailing whitespace, which is released once
    /// something follows it and dropped if `</think>` does. The block's opening
    /// whitespace is dropped too — the same trimming llama.cpp applies to
    /// `reasoning_content`.
    pub fn take_reasoning(&mut self) -> Option<String> {
        let limit = match (self.reasoning_to, self.reasoning_from) {
            (Some(end), _) => end,
            (None, Some(from)) if self.reasoning == Reasoning::Inside => {
                let held = partial_marker_overlap(&self.text, self.block.close)
                    .max(self.stop_start_held());
                // Never before the scratchpad's start: a caller's stop can end
                // in the opener's last characters (`"k>…"`), and the slice
                // below would start past its end.
                let open = (self.text.len() - held).max(from);
                // With tools in play an unclosed block can end in a call
                // instead of `</think>` (Qwen3 does it); its markup is not
                // thinking. Held at the framed markers only — see
                // `FRAMED_CALL_MARKERS` for why not at a brace.
                if self.tools.requested() {
                    from + before_any_marker(&self.text[from..open], &FRAMED_CALL_MARKERS)
                } else {
                    open
                }
            }
            _ => return None,
        };
        self.release_reasoning(limit)
    }

    /// Everything of the scratchpad not yet handed out, for the END of a
    /// stream: a block the reply never closed is released whole, a tail that
    /// looked like the start of `</think>` included, because nothing more is
    /// coming to finish it.
    ///
    /// `a_call_ends_it`: the reply turned out to hold a tool call. A block
    /// closed by `</think>` is unaffected; an UNCLOSED one ends where the call
    /// begins — Qwen3 goes straight from `<think>` to the call without closing
    /// it, and the rest of the text is the call, not thinking. Same rule as
    /// [`leading_content`]. What streamed before the end cannot be taken back:
    /// a call begun inside an unclosed block can have part of its text in the
    /// streamed reasoning. Holding reasoning back at every `{` would have
    /// stopped a code-heavy scratchpad streaming on every tool request, which
    /// is the silence this channel exists to end.
    pub fn finish_reasoning(&mut self, a_call_ends_it: bool) -> Option<String> {
        self.end_of_reply();
        let limit = match (self.reasoning_to, self.reasoning_from) {
            (Some(end), _) => end,
            (None, Some(from)) if a_call_ends_it => from + content_prefix_len(&self.text[from..]),
            (None, Some(_)) => self.text.len(),
            (None, None) => return None,
        };
        self.release_reasoning(limit)
    }

    fn release_reasoning(&mut self, limit: usize) -> Option<String> {
        if self.reasoning_out != ReasoningOut::Separate {
            return None;
        }
        let from = self.reasoning_from?;
        let mut start = self.reasoning_released.min(limit);
        if start == from {
            let seg = &self.text[start..limit];
            start += seg.len() - seg.trim_start().len();
        }
        let end = start + self.text[start..limit].trim_end().len();
        (end > start).then(|| {
            self.reasoning_released = end;
            self.text[start..end].to_string()
        })
    }

    /// [`Self::pending_all`] for a reply no call was read from, less a call
    /// that was cut short ([`cut_call_starts_at`], read over the reply
    /// proper): what such a reply holds from the call on is neither content
    /// nor a call. Never takes back what has gone out.
    pub(crate) fn pending_all_but_a_cut_call(&mut self, cut: CutShort) -> Option<String> {
        self.end_of_reply();
        if cut == CutShort::Yes && self.tools.requested() {
            let from = self.content_from.min(self.text.len());
            if let Some(at) = cut_call_starts_at(&self.text[from..], &self.tools) {
                let end = from + self.text[from..from + at].trim_end().len();
                self.text.truncate(end.max(self.emitted));
            }
        }
        self.pending_all()
    }

    /// Everything not yet emitted — the fallback for a reply that turned out
    /// to be ordinary text after all (a model given tools may simply answer).
    pub fn pending_all(&mut self) -> Option<String> {
        self.end_of_reply();
        // A reply that ended INSIDE its scratchpad has no answer to release
        // when the scratchpad has its own field: it went out as reasoning, and
        // releasing it again here would show it twice, once as the reply.
        //
        // Nor does one whose block CLOSED with nothing but whitespace after it
        // (`withholding_reasoning` waits there for the answer's first
        // character) — on either surface: the finaliser drops a closed block,
        // and this released it whole as the answer where the surface has no
        // field for it.
        //
        // Nor, where the surface has NO field, does one the reply ended inside:
        // it is withheld, as the closed one is (#587).
        if self.reasoning == Reasoning::Inside {
            self.emitted = self.text.len();
            return None;
        }
        // Nothing released yet means the reply's opening has not been dropped
        // — a reply that never left `Undecided`, e.g. one that was only
        // whitespace. Drop it here by the same rule, or the stream would end
        // with text the non-streamed reply does not have (#103).
        if self.emitted == 0 {
            self.emitted = self.text.len()
                - self
                    .text
                    .trim_start_matches(crate::inference::REPLY_LEADING_WHITESPACE)
                    .len();
        }
        (self.emitted < self.text.len()).then(|| {
            let out = self.text[self.emitted..].to_string();
            self.emitted = self.text.len();
            out
        })
    }

    /// The reply to search for a tool call at the end of the stream: past a
    /// scratchpad that CLOSED, everything otherwise. The non-streamed surfaces
    /// parse the finalised reply, which has already lost a closed block — so
    /// searching the whole text here let JSON a model sketched while thinking
    /// become a `tool_calls` answer when streamed and a `stop` when not. An
    /// UNCLOSED block is searched whole: the call is what ended it.
    pub fn reply_text(&self) -> &str {
        match self.reasoning_to {
            Some(at) => &self.text[at + self.block.close.len()..],
            None => &self.text,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.text.is_empty() && self.marker_tail.is_empty()
    }
}

/// Replace whatever id the model wrote with one that is actually unique.
///
/// Done here rather than in each parser or each API layer because this is the
/// single point every tool call crosses on its way out — all four callers
/// (Anthropic streaming and not, OpenAI streaming and not) go through
/// `parse_tool_calls`, so a new caller inherits this instead of having to
/// remember it. See [`ParsedToolCall::id`] for why the model's own id will not
/// do.
fn assign_unique_ids(mut calls: Vec<ParsedToolCall>) -> Vec<ParsedToolCall> {
    for call in &mut calls {
        call.id = format!("call_{}", uuid::Uuid::new_v4().simple());
    }
    calls
}

/// Strip a markdown code fence, with or without a language tag.
///
/// Models wrap JSON in ``` constantly — the report that prompted this included a
/// response ending in a stray fence. An unterminated opening fence is also
/// handled, since that is what truncation at `max_tokens` produces.
///
/// **The block is taken up to its CLOSING fence, not to the end of the text.**
/// Requiring the whole reply to be one fenced block is the same
/// whole-string-must-parse mistake [`parse_embedded_json`] exists to undo, and it
/// defeated the one case a chatty model reliably produces: a fenced call followed
/// by an explanation of it. Measured on phi-3.5-mini, 2026-09-11 — the identical
/// call parsed alone and fenced, and returned `tool_calls: null` with the whole
/// thing as text once the model added "Cette demande JSON spécifie…" after the
/// closing fence, because the trailing fence and prose reached the brace scan.
fn strip_code_fences(text: &str) -> &str {
    let t = text.trim();
    let Some(rest) = t.strip_prefix("```") else {
        return t;
    };
    // Drop an optional language tag on the first line.
    let rest = match rest.find('\n') {
        Some(nl) => &rest[nl + 1..],
        None => rest,
    };
    match rest.find("```") {
        // Closing fence found: the block is what is between the two, whatever
        // follows it.
        Some(end) => rest[..end].trim(),
        // No closing fence — an unterminated block, i.e. truncation.
        None => rest.trim(),
    }
}

/// Parse the first complete JSON object embedded in `text`.
///
/// Models rarely emit a bare JSON object. They wrap it in prose ("Here is the
/// tool call:"), append an explanation after it, or both — and requiring the
/// WHOLE string to parse means all of those are reported as ordinary text with
/// the JSON visible to the user. Reported live 2026-07-25 against
/// qwen2.5-coder-7b, which produced a correct tool call the parser then
/// rejected.
///
/// Scans for the first `{` and returns the substring up to its balanced close,
/// tracking string literals and escapes so a brace inside a string value does
/// not end the object early. Returns `None` if no balanced object exists, which
/// is also what a truncated generation produces — deliberately left as text
/// rather than repaired.
///
/// One near-miss IS repaired: a mismatched closer where an array is still open.
/// The brace scan below deliberately ignores `[`/`]`, so a model that closes its
/// array with `}` instead of `]` yields a brace-balanced slice that `serde_json`
/// then rejects, and a perfectly good tool call is handed to the user as raw
/// JSON. Observed live on llama-3.2-3b, **1 run in 3** at default temperature:
///
/// ```text
/// {"tool_calls": [{"id": …, "function": {"name": "get_weather",
///                  "arguments": {"city": "Paris"}}}}
///                                                 ^ should be ]}
/// ```
///
/// [`repair_unbalanced_close`] only ever INSERTS the closer the open delimiter
/// requires. It never invents a key, a value or a name, so it cannot turn
/// garbage into a plausible-but-wrong call — the failure mode the argument
/// renderer above exists to prevent. Everything it produces still has to satisfy
/// `try_generic`'s requirement of a string `name`.
fn parse_embedded_json(text: &str, cut: CutShort) -> Option<Value> {
    // Fast path: the whole thing is already JSON.
    if let Ok(v) = serde_json::from_str::<Value>(text) {
        return Some(v);
    }
    let bytes = text.as_bytes();
    let start = bytes.iter().position(|&b| b == b'{')?;
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    for (i, &b) in bytes.iter().enumerate().skip(start) {
        if escaped {
            escaped = false;
            continue;
        }
        match b {
            b'\\' if in_string => escaped = true,
            b'"' => in_string = !in_string,
            b'{' if !in_string => depth += 1,
            b'}' if !in_string => {
                depth -= 1;
                if depth == 0 {
                    let slice = text.get(start..=i)?;
                    return match serde_json::from_str(slice) {
                        Ok(v) => Some(v),
                        // Brace-balanced but still invalid — the array case above.
                        Err(_) => repair_unbalanced_close(slice)
                            .and_then(|fixed| serde_json::from_str(&fixed).ok()),
                    };
                }
            }
            _ => {}
        }
    }
    // Never reached brace depth 0 — the generation stopped before closing up.
    // If the ONLY thing missing is closing delimiters, completing them invents
    // nothing, so the call is recoverable; anything else stays text.
    close_open_delimiters(text.get(start..)?, cut)
        .and_then(|fixed| serde_json::from_str(&fixed).ok())
}

/// Complete a candidate that ends with delimiters still open, e.g. a model that
/// stopped one `}` short of finishing.
///
/// Observed live on llama-3.2-3b alongside the mismatched-closer case, and it is
/// the same defect from the user's side — a complete, correct tool call shown as
/// raw text because of one absent character:
///
/// ```text
/// {"tool_calls": [{"id": …, "function": {"name": "get_weather",
///                  "arguments": {"city": "Paris"}}}]
///                                                  ^ missing final }
/// ```
///
/// **This is NOT general truncation repair.** It refuses anything where the cut
/// landed mid-value, because completing THOSE would fabricate an argument the
/// model never finished saying — a tool call that parses cleanly and does the
/// wrong thing, which is worse than the leak. Specifically it refuses when the
/// text ends inside a string literal, or on a dangling `,` or `:`.
///
/// **And only where the MODEL ended the reply.** One cut short
/// ([`CutShort::Yes`]) may have had more to say after any value: `"rm -r build"`
/// with `, "dry_run": true` still to come, or `10` of `1000`. Completed, either
/// is a call the model did not make, reported as `tool_calls` with nothing to
/// show that it was cut (#723, 2026-12-24).
fn close_open_delimiters(slice: &str, cut: CutShort) -> Option<String> {
    /// Same near-miss budget as [`repair_unbalanced_close`].
    const MAX_CLOSERS: usize = 4;
    if cut == CutShort::Yes {
        return None;
    }
    let mut stack: Vec<u8> = Vec::new();
    let mut in_string = false;
    let mut escaped = false;
    for &b in slice.as_bytes() {
        if escaped {
            escaped = false;
            continue;
        }
        match b {
            b'\\' if in_string => escaped = true,
            b'"' => in_string = !in_string,
            b'{' | b'[' if !in_string => stack.push(b),
            b'}' if !in_string => {
                if stack.last() != Some(&b'{') {
                    return None;
                }
                stack.pop();
            }
            b']' if !in_string => {
                if stack.last() != Some(&b'[') {
                    return None;
                }
                stack.pop();
            }
            _ => {}
        }
    }
    // Cut mid-string: the next characters were part of a value we do not have.
    if in_string || stack.is_empty() || stack.len() > MAX_CLOSERS {
        return None;
    }
    // Cut immediately after a separator: a key or value was about to follow.
    match slice.trim_end().chars().last()? {
        ',' | ':' => return None,
        _ => {}
    }
    let mut out = String::with_capacity(slice.len() + stack.len());
    out.push_str(slice.trim_end());
    for open in stack.iter().rev() {
        out.push(if *open == b'[' { ']' } else { '}' });
    }
    Some(out)
}

/// Rewrite a JSON candidate whose closers are the wrong KIND, e.g. `}` used to
/// close an array.
///
/// Tracks the real delimiter stack (`{` and `[`) and, on a closer that does not
/// match the innermost open delimiter, emits the closers that are actually
/// required. Purely structural: no key, value or name is ever invented, so a
/// repaired string cannot carry arguments the model did not produce.
///
/// Returns `None` when nothing needed fixing, when the input is unsalvageable,
/// or when more than `MAX_REPAIRS` corrections would be required — a long run
/// of mismatches means the output is not a near-miss tool call and guessing at
/// it is worse than showing it.
fn repair_unbalanced_close(slice: &str) -> Option<String> {
    /// Beyond a couple of corrections this stops being a near miss.
    const MAX_REPAIRS: usize = 4;
    // Bytes, as they came: pushed one at a time as characters, every letter past
    // ASCII in a repaired call was garbled (`é` became `Ã©`).
    let mut out = Vec::with_capacity(slice.len() + MAX_REPAIRS);
    let mut stack: Vec<u8> = Vec::new();
    let mut in_string = false;
    let mut escaped = false;
    let mut repairs = 0usize;

    for (at, &b) in slice.as_bytes().iter().enumerate() {
        // Whole already, once put right: closers left over close nothing.
        let only_closers = |rest: &[u8]| {
            rest.iter()
                .all(|c| matches!(c, b'}' | b']') || c.is_ascii_whitespace())
        };
        if repairs > 0 && stack.is_empty() && only_closers(&slice.as_bytes()[at..]) {
            break;
        }
        if escaped {
            escaped = false;
            out.push(b);
            continue;
        }
        match b {
            b'\\' if in_string => {
                escaped = true;
                out.push(b);
            }
            b'"' => {
                in_string = !in_string;
                out.push(b);
            }
            b'{' | b'[' if !in_string => {
                stack.push(b);
                out.push(b);
            }
            b'}' | b']' if !in_string => {
                let want = if b == b'}' { b'{' } else { b'[' };
                // Close any delimiters the model skipped over.
                while let Some(&top) = stack.last() {
                    if top == want {
                        break;
                    }
                    repairs += 1;
                    if repairs > MAX_REPAIRS {
                        return None;
                    }
                    stack.pop();
                    out.push(if top == b'[' { b']' } else { b'}' });
                }
                stack.pop()?;
                out.push(b);
            }
            _ => out.push(b),
        }
    }
    // Anything still open was never closed at all; that is truncation, which
    // stays text by design.
    if !stack.is_empty() || repairs == 0 {
        return None;
    }
    String::from_utf8(out).ok()
}

/// Is this entry a tool CALL, or a tool DEFINITION the model echoed back?
///
/// They are nearly the same object. A call in the OpenAI wire shape is
/// `{"type": "function", "function": {"name", "arguments"}}`; a definition is
/// `{"type": "function", "function": {"name", "parameters"}}`, and
/// [`arguments_to_string`] accepts `parameters` as an alias for `arguments`
/// because the bare Llama-3 form (`{"name", "parameters"}`) really does use it
/// for values.
///
/// So an echoed definition parsed cleanly as a call — and its `parameters` is a
/// JSON *schema*, which went to the client as the arguments:
/// `{"properties": {}, "type": "object"}`. That is the failure
/// [`describe_arguments`] and [`unwrap_schema_echo`] both exist to prevent,
/// arriving by a different door, and it is the worst kind: it parses, it
/// validates, and `args.zone` is silently undefined.
///
/// The wrapper is what tells them apart, and the test is narrow: inside a
/// `function` object, `parameters` can only be a schema — nothing emits argument
/// VALUES there — so the wrapped form carrying `parameters` and no `arguments` is
/// a definition. The bare form keeps the alias it needs.
///
/// Absent arguments are NOT the signal. `{"function": {"name": "list_files"}}` is
/// a legitimate zero-argument call and stays one; only supplying a schema where
/// arguments belong marks the object out.
///
/// Found while adding `<tools>` support: a reply echoing the definitions AND
/// making a real call reported the echoed one, with a schema for its arguments.
fn entry_is_a_call_not_a_definition(entry: &Value) -> bool {
    match entry.get("function") {
        Some(f) if f.is_object() => f.get("arguments").is_some() || f.get("parameters").is_none(),
        _ => true,
    }
}

/// `{"tool_calls": [{"id"?, "function": {"name", "arguments"}}]}` — the shape
/// `format_tool_system_prompt` asks for. Also accepts a flattened
/// `{"name", "arguments"}` entry, which models produce about as often as the
/// nested form even when shown the nested one.
fn try_generic(text: &str, cut: CutShort) -> Option<Vec<ParsedToolCall>> {
    let v: Value = parse_embedded_json(text, cut)?;
    // A model often drops the wrapper and emits the ARRAY ELEMENT on its own:
    // `{"id": …, "type": "function", "function": {"name": …, "arguments": …}}`.
    // That is unambiguous, and refusing it returned a perfectly good call to the
    // user as raw JSON text (observed live on qwen2.5-0.5b, 2026-07-26). Only a
    // `function` object carrying a string `name` qualifies, so ordinary prose
    // containing JSON is not swept up.
    let single = v
        .get("function")
        .and_then(|f| f.get("name"))
        .and_then(Value::as_str)
        .filter(|_| entry_is_a_call_not_a_definition(&v))
        .map(|_| std::slice::from_ref(&v));
    // Gather the call entries from whichever shape came back.
    //
    // **A model may wrap the object we asked for in an array**, and that is not
    // it being creative — `format_tool_prompt` asks for
    // `{"tool_calls": [...]}` and `qwen2.5-14b-instruct` reproducibly answers
    // `[{"tool_calls": [...]}]`, which is the requested shape inside a
    // one-element list. Refusing it returned two perfectly good calls to the
    // user as raw JSON prose with `finish_reason: stop`, so an agentic client
    // executed nothing and reported no error — the silent failure this parser
    // exists to prevent. Reported from the field 2026-08-31 and reproduced
    // here; `qwen2.5-coder-7b` on the identical chat template does not do it,
    // so it is a per-model habit rather than anything about the prompt.
    //
    // A bare array of entries (`[{"id": …, "function": …}]`, the wrapper
    // dropped) is accepted for the same reason the single-entry case below is.
    // Nothing is swept up by this: an entry only survives if it yields a
    // string `name`, and an all-junk array collapses to zero calls, which
    // `parse_tool_calls` discards.
    let mut entries: Vec<&Value> = Vec::new();
    if let Some(a) = v.get("tool_calls").and_then(Value::as_array) {
        entries.extend(a.iter());
    } else if let Some(outer) = v.as_array() {
        for item in outer {
            match item.get("tool_calls").and_then(Value::as_array) {
                Some(inner) => entries.extend(inner.iter()),
                None => entries.push(item),
            }
        }
    } else {
        entries.extend(single?.iter());
    }
    let calls: Vec<ParsedToolCall> = entries
        .iter()
        .enumerate()
        .filter_map(|(i, entry)| {
            let entry: &Value = entry;
            if !entry_is_a_call_not_a_definition(entry) {
                return None;
            }
            let id = entry
                .get("id")
                .and_then(Value::as_str)
                .map(str::to_string)
                .unwrap_or_else(|| synth_id(i));
            // Nested under "function", or flattened onto the entry.
            let f = entry.get("function").unwrap_or(entry);
            let name = f.get("name")?.as_str()?.to_string();
            Some(ParsedToolCall {
                id,
                name,
                arguments: arguments_to_string(f),
            })
        })
        .collect();
    Some(calls)
}

/// `<tool_call>{"name": ..., "arguments": {...}}</tool_call>`, repeated.
/// Hermes 2/3 and Qwen-Instruct. A trailing unterminated block is skipped
/// rather than guessed at.
fn try_hermes(text: &str) -> Option<Vec<ParsedToolCall>> {
    // `<tool_call>` is the format. `<tools>` is the tag the model was shown its
    // tool DEFINITIONS in, and models reach for it by mistake: Qwen2.5-Coder-7B
    // reproducibly answered an imperative tool request with
    // `<tools>\n{"name": "get_time", "arguments": {"zone": "UTC"}}\n</tools>`
    // (found by `examples/family_conformance.sh`, 2026-09-11). Qwen's own template
    // names both tags a few lines apart — "signatures within <tools></tools>" and
    // "return a json object ... within <tool_call></tool_call>" — so the confusion
    // is built into the prompt the model is given.
    //
    // Accepting it is safe rather than merely convenient: `single_object_call`
    // requires a top-level `name`, and an echoed DEFINITION nests its name under
    // `function` (`{"type": "function", "function": {"name": …}}`), so a model
    // repeating the definitions back yields no calls.
    //
    // `<tool_call>` is tried first and `<tools>` only if it produced nothing, so a
    // reply that echoes the definitions AND makes a real call is read from the
    // real call.
    for (open, close) in [("<tool_call>", "</tool_call>"), ("<tools>", "</tools>")] {
        if !text.contains(open) {
            continue;
        }
        let mut calls = Vec::new();
        let mut rest = text;
        while let Some((_, body)) = rest.split_once(open) {
            let mut values = serde_json::Deserializer::from_str(body).into_iter::<Value>();
            if let Some(Ok(value)) = values.next() {
                let behind = body[values.byte_offset()..].trim_start();
                if let Some(behind) = behind.strip_prefix(close) {
                    calls.extend(single_value_call(&value, calls.len()));
                    rest = behind;
                    continue;
                }
            }
            // Not a call. What stands behind its close tag may be one; what opens before that
            // is text it quotes, and no close tag is a call cut off.
            match body.split_once(close) {
                Some((unread, behind)) if !unread.contains(open) => rest = behind,
                Some((unread, _)) if !unread.trim_start().starts_with('{') => rest = body,
                _ => break,
            }
        }
        if !calls.is_empty() {
            return Some(calls);
        }
    }
    None
}

/// A call the model wrapped in a tag it made up.
///
/// Qwen2.5-Coder-7B does this reproducibly, and **which** tag it picks moves
/// with the prompt. On 2026-09-11 it answered the same imperative tool request
/// with `<tools>…</tools>`, which `try_hermes` was taught to accept; later the
/// same day, once `tojson` began emitting `transformers`' spacing, the same
/// model at `temperature: 0` answered
/// `<xml>\n  {"name": "get_time", "arguments": {"zone": "UTC"}}\n</xml>`
/// instead. Both were verified against a baseline binary, so the tag really did
/// move with the rendering rather than with sampling.
///
/// Enumerating tags is therefore a treadmill, and the next prompt change picks
/// the next tag. The rule here is structural instead: the ENTIRE reply must be
/// one element — no prose before it, none after — and its body must parse as a
/// single call object. That is strictly tighter than the `<tools>` branch it
/// generalises, which tolerates surrounding text.
///
/// Nothing is swept up. `single_object_call` requires a top-level `name`, so a
/// model echoing its DEFINITIONS back (`{"type": "function", "function":
/// {"name": …}}`) yields nothing, and a reply that merely discusses JSON is not
/// wrapped in a lone tag to begin with. This runs last, so every named format
/// answers first.
fn try_invented_wrapper(text: &str) -> Option<Vec<ParsedToolCall>> {
    let text = text.trim();
    let inner = text.strip_prefix('<')?;
    // The tag name, up to the end of the opening tag. Attributes are allowed
    // and ignored; a closing tag (`</…`) is not an opening one.
    let (open_tag, body) = inner.split_once('>')?;
    let name = open_tag
        .split([' ', '\t', '\n', '/'])
        .next()
        .filter(|n| is_tag_name(n))?;
    let body = body.strip_suffix(&format!("</{name}>"))?;
    single_object_call(body.trim(), 0).map(|call| vec![call])
}

/// A call written the way Qwen's chat template SHOWS one — braces doubled.
///
/// Qwen2.5's template prints its example call as
/// `<tool_call>\n{{"name": <function-name>, "arguments": <args-json-object>}}\n</tool_call>`
/// — the braces doubled — and Qwen2.5-Coder-7B copies them. Asked to call
/// `get_time` for zone UTC it answers `<{{"name": "get_time", "arguments":
/// {"zone": "UTC"}}}}`, and llama.cpp (llama-cpp-python 0.3.16) gives the
/// identical reply on the identical prompt rendered from the GGUF's own
/// template (#214, 2026-10-04), so it is the model, not our render. It is a
/// known habit: Qwen2.5-Coder was not trained on a tool format, and vLLM users
/// carry a separate parser for it (vllm-project/vllm#32926). llama.cpp's
/// Hermes/Qwen parser searches for `{"name"` anywhere and would read this call
/// with `<{` left over as content.
///
/// The rule is as tight as [`try_invented_wrapper`]'s: the WHOLE reply is the
/// call — at most `<tool_call>` or a lone `<` before it, then the doubled
/// brace, ONE object with a string `name`, then at most two closing braces (the
/// doubled one, and the extra one the model adds) and an optional
/// `</tool_call>` or `>`. Prose before or after, or an echoed definition (its
/// `name` nests under `function`), yields nothing.
///
/// None at all is the model's too: sampled, it also answers
/// `{{"name": "get_weather", "arguments": {"city": "Paris"}}` — the doubled
/// opener, then only the object's own close — and that came back as text with
/// no call while this rule required at least one brace after (2026-10-05).
fn try_template_doubled_braces(text: &str) -> Option<Vec<ParsedToolCall>> {
    let t = text.trim();
    let t = t
        .strip_prefix("<tool_call>")
        .or_else(|| t.strip_prefix('<'))
        .unwrap_or(t)
        .trim_start();
    let t = t.strip_prefix('{')?;
    if !t.trim_start().starts_with('{') {
        return None;
    }
    let mut objects = serde_json::Deserializer::from_str(t).into_iter::<Value>();
    let v = objects.next()?.ok()?;
    let rest = t[objects.byte_offset()..].trim();
    let rest = rest
        .strip_suffix("</tool_call>")
        .or_else(|| rest.strip_suffix('>'))
        .unwrap_or(rest)
        .trim_end();
    if rest.len() > 2 || !rest.chars().all(|c| c == '}') {
        return None;
    }
    single_value_call(&v, 0).map(|call| vec![call])
}

/// What opens a call of Mistral's, a list of them ([`try_mistral`]) or one by its name.
const MISTRAL_CALLS: &str = "[TOOL_CALLS]";

/// The tool that what follows [`MISTRAL_CALLS`] names there, and its arguments on. `None` for a
/// list, and for a name no arguments follow: a sentence about the format, not a call. A call cut
/// off in front of them is one still.
fn mistrals_named_call(opened: &str) -> Option<(&str, &str)> {
    let (name, given) = opened.split_at(opened.find(['[', '{'])?);
    let given = match given.strip_prefix("[CALL_ID]") {
        Some(numbered) => {
            let (id, given) =
                numbered.split_at(numbered.find(['[', '{']).unwrap_or(numbered.len()));
            if id.trim().contains(char::is_whitespace) {
                return None;
            }
            given
        }
        None => given,
    };
    let given = given.strip_prefix("[ARGS]").unwrap_or(given).trim_start();
    let called = given.is_empty() || given.starts_with('{');
    (called && is_a_name(name.trim())).then_some((name.trim(), given))
}

/// `[TOOL_CALLS]name[ARGS]{…}`, one behind another — Mistral's since Magistral and Devstral,
/// Ministral 3's among them; some number the call between the two (`name[CALL_ID]id[ARGS]`),
/// and the first of them left `[ARGS]` out. vLLM's `MistralToolParser` reads the three, the
/// name up to the first bracket or brace; llama.cpp the two with `[ARGS]`.
fn try_mistrals_named(text: &str) -> Option<Vec<ParsedToolCall>> {
    calls_one_by_one(text, MISTRAL_CALLS, |call| {
        let (name, given) = mistrals_named_call(call)?;
        let mut objects = serde_json::Deserializer::from_str(given).into_iter();
        let arguments = objects.next()?.ok()?;
        let behind = &given[objects.byte_offset()..];
        Some((vec![(name.to_string(), arguments)], behind))
    })
}

/// Hunyuan's, as its template asks for them: the tool's name alone on the line of `<tool_call>`,
/// its arguments in a fenced JSON block below, all of a reply's calls inside one `<tool_calls>`.
/// Read before the JSON readers, as Qwen's XML is: an argument called `name` is no call's.
fn try_hunyuans(text: &str) -> Option<Vec<ParsedToolCall>> {
    calls_one_by_one(text, "<tool_call>", |call| {
        let (name, given) = call.trim_start().split_once('\n')?;
        let name = name.trim();
        let named = |c: char| c.is_alphanumeric() || "_-.:/".contains(c);
        if name.is_empty() || !name.chars().all(named) {
            return None;
        }
        let given = given.trim_start().strip_prefix("```json")?;
        let mut objects = serde_json::Deserializer::from_str(given).into_iter();
        let arguments = objects.next()?.ok()?;
        let behind = given[objects.byte_offset()..].trim_start();
        let behind = behind.strip_prefix("```")?;
        Some((vec![(name.to_string(), arguments)], behind))
    })
}

/// `[TOOL_CALLS][{"name": ..., "arguments": {...}}]` — Mistral.
fn try_mistral(text: &str) -> Option<Vec<ParsedToolCall>> {
    const OPEN: &str = MISTRAL_CALLS;
    let (_, rest) = text.split_once(OPEN)?;
    let mut values = serde_json::Deserializer::from_str(rest).into_iter::<Value>();
    let v = values.next()?.ok()?;
    // Read past its strings, which may hold the marker too; behind it, nothing or another list.
    let behind = rest[values.byte_offset()..].trim_start();
    if !(behind.is_empty() || behind.starts_with(OPEN)) {
        return None;
    }
    let arr = v.as_array()?;
    Some(
        arr.iter()
            .enumerate()
            .filter_map(|(i, e)| single_value_call(e, i))
            .collect(),
    )
}

/// A bare `{"name": ..., "parameters": {...}}`, optionally behind
/// `<|python_tag|>` — Llama 3.x. Tried last because it is the loosest pattern
/// and would otherwise shadow the more specific formats.
///
/// Several calls come one after another, `{…}; {…}`, as Llama 3 was trained to
/// write them; vLLM's `Llama3JsonToolParser` reads them the same way. The last
/// one is read without the closing brace the model left out
/// ([`close_open_delimiters`]). Until 2026-12-23 either came back as the
/// reply's text: 4 of 24 replies of Llama 3.2 3B to an agent's six tools.
///
/// The whole reply must be calls: an object that is none, or prose around them,
/// leaves it text.
fn try_llama3(text: &str, cut: CutShort) -> Option<Vec<ParsedToolCall>> {
    const TAG: &str = "<|python_tag|>";
    // Prose may stand before the tag; a call before it is one of the calls.
    let mut rest = match text.split_once(TAG) {
        Some((before, body)) if !before.trim_start().starts_with(['{', '[']) => body.trim(),
        _ => text.trim(),
    };
    let mut calls = Vec::new();
    while !rest.is_empty() {
        let mut values = serde_json::Deserializer::from_str(rest).into_iter::<Value>();
        let (value, read) = match values.next()? {
            Ok(value) => (value, values.byte_offset()),
            // Cut inside this one: the calls before it are finished.
            Err(_) if cut == CutShort::Yes && !calls.is_empty() && rest.starts_with(['{', '[']) => {
                break
            }
            // Only a closing brace: every value the model began is whole.
            Err(_) if !rest.ends_with('}') => return None,
            Err(_) => {
                let closed = close_open_delimiters(rest, cut)?;
                (serde_json::from_str(&closed).ok()?, rest.len())
            }
        };
        match value.as_array() {
            // A list of them.
            Some(list) => {
                for entry in list {
                    calls.extend(single_value_call(entry, calls.len()));
                }
            }
            None => calls.push(single_value_call(&value, calls.len())?),
        }
        rest = rest[read..].trim_start();
        rest = rest.strip_prefix([';', ',']).unwrap_or(rest).trim_start();
        rest = rest.strip_prefix(TAG).unwrap_or(rest).trim_start();
    }
    Some(calls)
}

/// Phi-4 — `functools[{"name", "arguments"}, …]`, or the same array wrapped in
/// `<|tool_calls|>…<|/tool_calls|>`.
///
/// Phi-4-mini-instruct is trained by its publisher specifically for function
/// calling and documents both spellings, and neither parsed: every call it made
/// was handed to the caller as raw assistant text with no `tool_calls` field, so
/// an agentic client executed nothing and saw no error. Reported from the field
/// 2026-09-10 against `microsoft_Phi-4-mini-instruct-GGUF`, chosen by the
/// reporter *as a control* on the grounds that a model built for this should be
/// the case that works.
///
/// The array is parsed with a streaming deserializer rather than
/// `serde_json::from_str`, because the model appends prose after the closing
/// bracket about as often as not — and requiring the whole remainder to be JSON
/// is the same mistake [`parse_embedded_json`] exists to undo.
fn try_phi(text: &str) -> Option<Vec<ParsedToolCall>> {
    // LFM2's own markers hold the same list of JSON where its caller asked for JSON.
    let lfm2s = || {
        let list = text.split_once(PYTHON_CALLS);
        list.filter(|(ahead, _)| !is_inside_a_call(ahead, PYTHON_CALLS))
    };
    let body = text
        .split_once("<|tool_calls|>")
        .or_else(lfm2s)
        .or_else(|| text.split_once("functools"))
        .map(|(_, rest)| rest)?
        .trim_start();
    let body = body
        .split_once("<|/tool_calls|>")
        .map_or(body, |(before, _)| before);
    let v: Value = serde_json::Deserializer::from_str(body)
        .into_iter::<Value>()
        .next()?
        .ok()?;
    // An array of calls is the documented shape; a lone object is accepted for
    // the same reason `try_generic` accepts one — the wrapper is what models drop.
    match v.as_array() {
        Some(arr) => Some(
            arr.iter()
                .enumerate()
                .filter_map(|(i, e)| single_value_call(e, i))
                .collect(),
        ),
        None => single_value_call(&v, 0).map(|c| vec![c]),
    }
}

/// Gemma 4 — `<|tool_call>call:NAME{key:value,…}<tool_call|>`, one per call.
///
/// Not JSON, so nothing else here reads it, and every call Gemma 4 made reached
/// the client as reply text (#282). The grammar is llama.cpp master's
/// (`common/parsers/gemma4.cpp`; `gemma4_to_json` in `common/chat-peg-parser.cpp`
/// rebuilds the JSON): a key is bare (`[^:}]+`), a string is quoted by the
/// `<|"|>` marker on both sides with nothing escaped inside, and numbers,
/// `true`, `false` and `null` are JSON's. The arguments are rebuilt as the JSON
/// object they spell, keys in the order written. A call with no closing marker
/// was cut off and is skipped, as `try_hermes` skips one.
fn try_gemma4(text: &str) -> Option<Vec<ParsedToolCall>> {
    const CLOSE: &str = "<tool_call|>";
    calls_one_by_one(text, GEMMA4_CALL, |call| {
        let (name, _) = call.split_once('{')?;
        if name.is_empty() || name.contains(char::is_whitespace) {
            return None;
        }
        let mut args = Gemma4Args(&call[name.len()..], MOST_NESTED);
        let arguments = args.dict()?;
        let rest = args.0.trim_start().strip_prefix(CLOSE)?;
        Some((vec![(name.to_string(), arguments)], rest))
    })
}

/// What opens a call of Gemma 4's ([`try_gemma4`]).
const GEMMA4_CALL: &str = "<|tool_call>call:";

/// Does `text` make its first call in Gemma 4's, LFM2's or Mistral's named format? Then only that format's
/// reader reads it: where it reads nothing, a call cut off or written wrong, what another
/// reader would find is text the call was quoting.
fn opens_with_a_marked_call(text: &str) -> bool {
    [GEMMA4_CALL, PYTHON_CALLS, MISTRAL_CALLS]
        .iter()
        .any(|open| {
            text.split_once(open).is_some_and(|(ahead, opened)| {
                // LFM2 also writes JSON between its markers, when told to: the JSON readers' call.
                let listed = opened.trim_start().trim_start_matches('[').trim_start();
                let json = *open == PYTHON_CALLS && listed.starts_with('{');
                let other = *open == MISTRAL_CALLS && mistrals_named_call(opened).is_none();
                !json && !other && !is_inside_a_call(ahead, open)
            })
        })
}

/// A tool's name and its arguments, as a reader rebuilt them.
type NamedCall = (String, serde_json::Map<String, Value>);

/// The calls `text` makes behind each `open`, `read` from there to the end of what was opened.
///
/// Each is looked for behind the LAST one read, never by cutting the text at every `open`: an
/// argument may hold one, a page the model was given and copies, and its text must not become
/// the call the model makes. For the same reason nothing is read behind a call that does not
/// read, nor inside another format's call ([`is_inside_a_call`]).
fn calls_one_by_one<'a>(
    text: &'a str,
    open: &str,
    read: impl Fn(&'a str) -> Option<(Vec<NamedCall>, &'a str)>,
) -> Option<Vec<ParsedToolCall>> {
    let mut calls = Vec::new();
    let mut rest = text;
    while let Some((ahead, opened)) = rest.split_once(open) {
        let readable = (!is_inside_a_call(ahead, open)).then(|| read(opened));
        let Some((more, behind)) = readable.flatten() else {
            break;
        };
        calls.extend(more);
        rest = behind;
    }
    let calls = calls.into_iter().enumerate();
    let calls: Vec<ParsedToolCall> = calls
        .map(|(i, (name, arguments))| ParsedToolCall {
            id: synth_id(i),
            name,
            arguments: Value::Object(arguments).to_string(),
        })
        .collect();
    (!calls.is_empty()).then_some(calls)
}

/// Is what follows `ahead` inside a call of another format than `open`'s: behind its marker, in
/// an object that has begun to name a call, or behind one that is a call, whose quotes a model
/// may have got wrong? An object that is none, a file's contents shown before the call, is not.
fn is_inside_a_call(ahead: &str, open: &str) -> bool {
    // `functools` is a word of Python's too: its call is an object.
    let of_another = |m: &&str| !open.starts_with(*m) && *m != "functools";
    let mut others = FRAMED_CALL_MARKERS.iter().copied().filter(of_another);
    let called = |m: &str| {
        let mut named = ahead.match_indices(m);
        named.any(|(at, _)| begins_a_call(m, &ahead[at + m.len()..]))
    };
    let (call_behind, unfinished) = calling_object(ahead);
    others.any(called) || call_behind || unfinished.is_some_and(|o| is_named(o) || is_given(o))
}

/// Does `behind` go on from a format's `marker` as its calls do, and not as words about it?
fn begins_a_call(marker: &str, behind: &str) -> bool {
    let opens = |text: &str| {
        let text = text.trim_start();
        let as_a_call = ["{", "[", "<function", "<parameter=", "</function>", "call:"];
        as_a_call.iter().any(|o| text.starts_with(o))
    };
    if !marker.starts_with("<function") {
        return opens(behind) || (marker == MISTRAL_CALLS && mistrals_named_call(behind).is_some());
    }
    // Behind the function's name, which is short.
    let name = behind.char_indices().take(200).find(|&(_, c)| c == '>');
    name.is_some_and(|(at, _)| opens(&behind[at + 1..]) || behind[..at].contains("arguments="))
}

fn holds_key(object: &str, key: &str) -> bool {
    object.contains(&format!("\"{key}\"")) || object.contains(&format!("'{key}'"))
}

fn is_named(object: &str) -> bool {
    holds_key(object, "name")
}

fn is_given(object: &str) -> bool {
    holds_key(object, "arguments") || holds_key(object, "parameters")
}

/// Does one of the JSON objects `text` closes make a call, and what does it hold of one still
/// open at its end?
fn calling_object(text: &str) -> (bool, Option<&str>) {
    let (mut depth, mut start, mut quoted, mut escaped) = (0usize, 0, false, false);
    let mut call_behind = false;
    for (at, c) in text.char_indices() {
        match c {
            _ if escaped => escaped = false,
            '\\' if quoted => escaped = true,
            '"' if depth > 0 => quoted = !quoted,
            '{' if !quoted => {
                if depth == 0 {
                    start = at;
                }
                depth += 1;
            }
            '}' if !quoted && depth > 0 => {
                depth -= 1;
                let object = &text[start..=at];
                call_behind |= depth == 0 && is_named(object) && is_given(object);
            }
            _ => {}
        }
    }
    (call_behind, (depth > 0).then(|| &text[start..]))
}

/// Is what follows `ahead` text in the arguments of a JSON call not finished yet? What the
/// readers of calls written as elements ask, which are tried before JSON's.
fn is_in_a_json_call(ahead: &str) -> bool {
    let unfinished = calling_object(ahead).1;
    unfinished.is_some_and(|object| is_named(object) && is_given(object))
}

/// A reader over Gemma 4's argument syntax ([`try_gemma4`]). Each method
/// consumes what it read and answers `None` where the text is not that value.
struct Gemma4Args<'a>(&'a str, usize);

/// How many lists and objects one value may hold inside one another, as `serde_json` counts
/// them: each is a call of the reader's own, and a reply of nothing but `[` (a model in a
/// loop, or another computer's answer) ended the whole program when its stack ran out.
const MOST_NESTED: usize = 128;

impl Gemma4Args<'_> {
    const QUOTE: &'static str = "<|\"|>";

    fn skip_space(&mut self) {
        self.0 = self.0.trim_start();
    }

    fn eat(&mut self, literal: &str) -> bool {
        match self.0.strip_prefix(literal) {
            Some(rest) => {
                self.0 = rest;
                true
            }
            None => false,
        }
    }

    fn value(&mut self) -> Option<Value> {
        self.1 = self.1.checked_sub(1)?;
        let value = self.value_here();
        self.1 += 1;
        value
    }

    fn value_here(&mut self) -> Option<Value> {
        if self.eat(Self::QUOTE) {
            let end = self.0.find(Self::QUOTE)?;
            let text = self.0[..end].to_string();
            self.0 = &self.0[end + Self::QUOTE.len()..];
            return Some(Value::String(text));
        }
        if self.0.starts_with('{') {
            return self.dict().map(Value::Object);
        }
        if self.eat("[") {
            let mut items = Vec::new();
            self.skip_space();
            if self.eat("]") {
                return Some(Value::Array(items));
            }
            loop {
                items.push(self.value()?);
                self.skip_space();
                if self.eat("]") {
                    return Some(Value::Array(items));
                }
                if !self.eat(",") {
                    return None;
                }
                self.skip_space();
            }
        }
        // `true`, `false`, `null` or a number — or a bare word the model meant
        // as text (`unit:celsius`): llama.cpp's grammar forces the quotes, and
        // nothing constrains generation here, so a word is read as the string
        // it spells rather than losing the whole call.
        let len = self.0.find([',', '}', ']']).unwrap_or(self.0.len());
        let word = self.0[..len].trim_end();
        // No marker of the format's own is a word's: it is text whose quotes the model left out.
        if word.is_empty() || word.contains("<|") {
            return None;
        }
        self.0 = &self.0[word.len()..];
        Some(match word {
            "true" => Value::Bool(true),
            "false" => Value::Bool(false),
            "null" => Value::Null,
            _ => match word.parse::<serde_json::Number>() {
                Ok(number) => Value::Number(number),
                Err(_) => Value::String(word.to_string()),
            },
        })
    }

    fn dict(&mut self) -> Option<serde_json::Map<String, Value>> {
        if !self.eat("{") {
            return None;
        }
        let mut map = serde_json::Map::new();
        self.skip_space();
        if self.eat("}") {
            return Some(map);
        }
        loop {
            let key_len = self.0.find([':', '}'])?;
            if !self.0[key_len..].starts_with(':') {
                return None;
            }
            // A key the model quoted anyway (JSON's quotes, or its own marker)
            // is the same key: quoted, it would reach the client as `"city"`.
            let key = self.0[..key_len].trim();
            let key = [Self::QUOTE, "\""]
                .iter()
                .find_map(|q| key.strip_prefix(q)?.strip_suffix(q))
                .unwrap_or(key);
            if key.is_empty() {
                return None;
            }
            let key = key.to_string();
            self.0 = &self.0[key_len + 1..];
            self.skip_space();
            let value = self.value()?;
            map.insert(key, value);
            self.skip_space();
            if self.eat("}") {
                return Some(map);
            }
            if !self.eat(",") {
                return None;
            }
            self.skip_space();
        }
    }
}

/// What opens LFM2's list of calls ([`try_python_calls`]).
const PYTHON_CALLS: &str = "<|tool_call_start|>";

/// LFM2 — `<|tool_call_start|>[NAME(key=value, …), …]<|tool_call_end|>`: a list of
/// Python calls, each argument by its name and its value as Python writes it (its chat
/// template's `render_tool_calls`; llama.cpp `common_chat_dialect_lfm2`). A list with no
/// closing marker was cut off and is skipped, as [`try_gemma4`] skips one.
fn try_python_calls(text: &str) -> Option<Vec<ParsedToolCall>> {
    calls_one_by_one(text, PYTHON_CALLS, python_calls_in)
}

/// The calls of one list of [`try_python_calls`], read from its bracket to its closing
/// marker, and the text behind that; `None` where the text is not such a list to its end.
fn python_calls_in(list: &str) -> Option<(Vec<NamedCall>, &str)> {
    const CLOSE: &str = "<|tool_call_end|>";
    let past_comma = |rest: &str| rest.strip_prefix(',').unwrap_or(rest).trim_start().len();
    let mut rest = list.trim_start().strip_prefix('[')?.trim_start();
    let mut calls = Vec::new();
    while !rest.starts_with(']') {
        let (name, after) = rest.split_once('(')?;
        let name = name.trim_end();
        if !is_a_name(name) {
            return None;
        }
        let mut arguments = serde_json::Map::new();
        rest = after.trim_start();
        while !rest.starts_with(')') {
            // An argument without a name is no argument of a tool's: its value would be read
            // as part of the next one's name, past the end of its own call.
            let (key, after) = rest.split_once('=').filter(|(k, _)| is_a_name(k.trim()))?;
            let (value, after) = after.split_at(python_value_ends(after)?);
            arguments.insert(key.trim().to_string(), python_value(value.trim())?);
            rest = &after[after.len() - past_comma(after)..];
        }
        calls.push((name.to_string(), arguments));
        let after = rest[1..].trim_start();
        rest = &after[after.len() - past_comma(after)..];
    }
    let behind = rest[1..].trim_start().strip_prefix(CLOSE)?;
    Some((calls, behind))
}

/// Does `text` name a tool or an argument in a list of [`try_python_calls`]?
fn is_a_name(text: &str) -> bool {
    let of_a_name = |c: char| c.is_alphanumeric() || "_-.".contains(c);
    !text.is_empty() && text.chars().all(of_a_name)
}

/// Where the value at the start of `text` ends: the comma or the bracket behind it, past
/// whatever its own quotes and brackets hold.
fn python_value_ends(text: &str) -> Option<usize> {
    let (mut depth, mut quote, mut escaped) = (0usize, None, false);
    for (at, c) in text.char_indices() {
        match (quote, c) {
            (Some(_), _) if escaped => escaped = false,
            (Some(_), '\\') => escaped = true,
            (Some(open), _) if c == open => quote = None,
            (Some(_), _) => {}
            (None, '\'' | '"') => quote = Some(c),
            (None, '(' | '[' | '{') => depth += 1,
            (None, ',' | ')') if depth == 0 => return Some(at),
            (None, ')' | ']' | '}') => depth = depth.checked_sub(1)?,
            (None, _) => {}
        }
    }
    None
}

/// A Python value as JSON's; a bare word is the string it spells, as [`Gemma4Args`] reads
/// one.
fn python_value(text: &str) -> Option<Value> {
    let of_a_word = |c: char| c.is_alphanumeric() || "_-.:/".contains(c);
    let word = || !text.is_empty() && text.chars().all(of_a_word);
    serde_json::from_str(&pythons_json(text)?)
        .ok()
        .or_else(|| word().then(|| Value::String(text.to_string())))
}

/// Parse one `{"name", "arguments"|"parameters"}` object from a JSON string.
fn single_object_call(body: &str, index: usize) -> Option<ParsedToolCall> {
    let v: Value = serde_json::from_str(body).ok()?;
    single_value_call(&v, index)
}

/// Parse one already-decoded `{"name", ...}` value.
fn single_value_call(v: &Value, index: usize) -> Option<ParsedToolCall> {
    let name = v.get("name")?.as_str()?.to_string();
    let id = v
        .get("id")
        .and_then(Value::as_str)
        .map(str::to_string)
        .unwrap_or_else(|| synth_id(index));
    Some(ParsedToolCall {
        id,
        name,
        arguments: arguments_to_string(v),
    })
}

/// Normalise an arguments field to a JSON string.
///
/// Accepts `arguments` or `parameters` (families differ), and either an object
/// or an already-serialised string (models emit both). Missing arguments become
/// `{}` rather than failing the whole call — a zero-argument tool is legitimate.
fn arguments_to_string(v: &Value) -> String {
    let raw = v
        .get("arguments")
        .or_else(|| v.get("parameters"))
        .or_else(|| v.get("input"));
    match raw {
        // Already a string: the model serialised it itself. Pass through so we
        // don't double-encode — but re-parse first so a schema-echoed wrapper
        // is unwrapped here too (models serialise arguments both ways).
        Some(Value::String(s)) => match serde_json::from_str::<Value>(s) {
            Ok(parsed) => unwrap_schema_echo(&parsed).to_string(),
            Err(_) => s.clone(),
        },
        Some(other) => unwrap_schema_echo(other).to_string(),
        None => "{}".to_string(),
    }
}

/// Undo a model copying the JSON-Schema wrapper into its arguments.
///
/// Asked for arguments while being shown a schema, a small model may answer
/// `{"properties":{"city":"Paris"}}` instead of `{"city":"Paris"}` —
/// `llama-3.2-3b` did so reproducibly (live 2026-07-26). The call parses, looks
/// valid, and passes straight to the caller, who reads `args.city` and gets
/// nothing. A silently-wrong tool call is worse than a rejected one, and the
/// caller has no way to tell.
///
/// `format_tool_prompt` no longer shows the raw schema, which removes most of
/// the temptation; this is the backstop for models that do it anyway.
///
/// Deliberately narrow: unwraps ONLY an object whose single key is `properties`
/// or `parameters` and whose value is itself an object. A tool whose one and
/// only argument is an object literally named `properties` would be unwrapped
/// wrongly — accepted, because that shape is vanishingly rare next to the
/// schema echo, which is reproducible on a current model.
fn unwrap_schema_echo(v: &Value) -> &Value {
    let Some(obj) = v.as_object() else { return v };
    if obj.len() != 1 {
        return v;
    }
    match obj.iter().next() {
        Some((k, inner)) if (k == "properties" || k == "parameters") && inner.is_object() => inner,
        _ => v,
    }
}

fn synth_id(index: usize) -> String {
    format!("call_{}", index + 1)
}

/// What opens the call [`try_function_element`] reads.
const FUNCTION_ELEMENT: &str = "<function name=";

/// A call as an element of its own, `<function name="read_file" …>`, with its
/// arguments as a JSON object in an attribute or as its body:
///
/// ```text
/// <function name="read_file" arguments='{"path": "a.py"}' />
/// <function name="read_file">{"path": "a.py"}</function>
/// ```
///
/// Qwen2.5-Coder-7B wrote the first in 4 of 10 replies to an agent's two tools,
/// alone or inside `<response>`, always in an ```` ```xml ```` fence, and once
/// with `}` where the tag should close (2026-12-23); each came back as text.
/// llama.cpp's Hermes parser reads the second (`<function name="([^"]+)">`).
///
/// Only for a tool the request defines, like a bare `<function=…>`: the element
/// alone could be anything. An object that never closed was cut off, and is no
/// call, as everywhere here.
fn try_function_element(text: &str, tools: &RequestTools) -> Option<Vec<ParsedToolCall>> {
    let mut calls = Vec::new();
    let mut rest = text;
    let mut since = 0;
    while let Some(at) = rest.find(FUNCTION_ELEMENT) {
        let ahead = since..text.len() - rest.len() + at;
        rest = &rest[at + FUNCTION_ELEMENT.len()..];
        let Some((name, arguments, read)) = function_element(rest) else {
            continue;
        };
        if !tools.defines(name) {
            continue;
        }
        if is_in_a_json_call(&text[ahead]) {
            break;
        }
        calls.push(ParsedToolCall {
            id: synth_id(calls.len()),
            name: name.to_string(),
            arguments: Value::Object(arguments).to_string(),
        });
        // Past the arguments: a value may spell the element itself.
        rest = &rest[read..];
        since = text.len() - rest.len();
    }
    (!calls.is_empty()).then_some(calls)
}

/// A function element from its name on: the name, the arguments, and how much of
/// `text` they took.
fn function_element(text: &str) -> Option<(&str, serde_json::Map<String, Value>, usize)> {
    let quote = text.chars().next().filter(|c| matches!(c, '"' | '\''))?;
    let (name, after) = text[1..].split_once(quote)?;
    let after = after.trim_start();
    let body = match after.strip_prefix('>') {
        Some(body) => body,
        None => after
            .strip_prefix("arguments=")
            .or_else(|| after.strip_prefix("parameters="))?
            .strip_prefix(['"', '\''])?,
    };
    let mut values = serde_json::Deserializer::from_str(body).into_iter::<Value>();
    let Value::Object(arguments) = values.next()?.ok()? else {
        return None;
    };
    let read = text.len() - body.len() + values.byte_offset();
    Some((name, arguments, read))
}

/// Where Qwen's XML call names its function ([`try_qwen_xml`]).
const QWEN_XML_FUNCTION: &str = "<function=";

/// Qwen's XML calls — Qwen3-Coder, Qwen 3.5 and the families after (#395):
///
/// ```text
/// <tool_call>
/// <function=get_weather>
/// <parameter=city>
/// Paris
/// </parameter>
/// </function>
/// </tool_call>
/// ```
///
/// Read as llama.cpp reads it (`common/parsers/qwen3-coder.cpp`, master
/// `4b1a27f`): one newline after `<parameter=…>` and one before
/// `</parameter>` belong to the format, the rest is the value, and the value
/// is TYPED by the request's schema ([`typed_argument`]). Qwen3-Coder
/// sometimes leaves out the opening `<tool_call>`, so a bare `<function=…>` is
/// a call too — only for a tool the request defines, as llama.cpp accepts it,
/// since `<function=` alone could be anything. A call whose `</function>`
/// never came was cut off and is not a call, as everywhere here; so is a body
/// holding anything but parameters.
///
/// Every call here was text before: the shipped templates of Qwen 3.5 and
/// later describe tools in this format, a reply in it parsed as nothing, and
/// the call reached the client as prose (Qwen3.5-4B, v0.3.266, 2026-11-01).
fn try_qwen_xml(text: &str, tools: &RequestTools) -> Option<Vec<ParsedToolCall>> {
    const CLOSE: &str = "</function>";
    let mut calls = Vec::new();
    let mut rest = text;
    // What stands between the last call read and the marker.
    let mut since = 0;
    while let Some(at) = rest.find(QWEN_XML_FUNCTION) {
        let ahead = since..text.len() - rest.len() + at;
        let wrapped = rest[..at].trim_end().ends_with("<tool_call>");
        let after = &rest[at + QWEN_XML_FUNCTION.len()..];
        let Some(name_end) = after.find('>') else {
            break;
        };
        let name = after[..name_end].trim();
        let body_and_rest = &after[name_end + 1..];
        let Some(close) = body_and_rest.find(CLOSE) else {
            break;
        };
        let body = &body_and_rest[..close];
        let arguments = if name.is_empty()
            || name.contains(char::is_whitespace)
            || !(wrapped || tools.defines(name))
        {
            None
        } else {
            qwen_xml_arguments(body, name, tools)
        };
        let Some(arguments) = arguments else {
            // Not a call — prose that names the marker ("use <function=foo>
            // syntax") — so the search goes on from just past it: a real call
            // after it ends at the same `</function>` (pre-release review).
            rest = after;
            continue;
        };
        if is_in_a_json_call(&text[ahead]) {
            break;
        }
        rest = &body_and_rest[close + CLOSE.len()..];
        since = text.len() - rest.len();
        calls.push(ParsedToolCall {
            id: synth_id(calls.len()),
            name: name.to_string(),
            arguments: Value::Object(arguments).to_string(),
        });
    }
    (!calls.is_empty()).then_some(calls)
}

/// A function body's `<parameter=…>` blocks, in the order written, or `None`
/// when it holds anything else or a block is not closed.
fn qwen_xml_arguments(
    body: &str,
    tool: &str,
    tools: &RequestTools,
) -> Option<serde_json::Map<String, Value>> {
    const OPEN: &str = "<parameter=";
    const CLOSE: &str = "</parameter>";
    let mut arguments = serde_json::Map::new();
    let mut rest = body.trim_start();
    while !rest.is_empty() {
        let after = rest.strip_prefix(OPEN)?;
        let name_end = after.find('>')?;
        let name = after[..name_end].trim();
        if name.is_empty() {
            return None;
        }
        let value_and_rest = &after[name_end + 1..];
        // The format's own newline before the close tag is the value's end;
        // a bare close tag only where the model left it out.
        let (end, close_len) = match value_and_rest.find(&format!("\n{CLOSE}")) {
            Some(end) => (end, CLOSE.len() + 1),
            None => (value_and_rest.find(CLOSE)?, CLOSE.len()),
        };
        let raw = &value_and_rest[..end];
        let raw = raw.strip_prefix('\n').unwrap_or(raw);
        arguments.insert(
            name.to_string(),
            typed_argument(raw, tools.argument_schema(tool, name)),
        );
        rest = value_and_rest[end + close_len..].trim_start();
    }
    Some(arguments)
}

/// One XML argument's text as the JSON value its schema says it is.
///
/// llama.cpp's rule (`qwen3-coder.cpp`): a parameter whose schema allows no
/// string is JSON; one that allows only strings is the text as written; one
/// that allows both is JSON where the text is a JSON value of an allowed
/// non-string type, else the text. An argument the request gives no schema
/// for is the text — vLLM's choice, since nothing says it is anything else.
/// A boolean or null the model wrote Python's way (`True`, `None` — what these
/// templates render a boolean argument as, through Jinja's `string`) is read
/// as one where the schema allows it, as vLLM reads it.
fn typed_argument(raw: &str, schema: Option<&Value>) -> Value {
    let text = || Value::String(raw.to_string());
    let Some(schema) = schema else {
        return text();
    };
    let types = schema_types(schema);
    if !types.is_empty() && types.iter().all(|t| *t == "string") {
        return text();
    }
    // A whole number is a `number` too.
    let allows = |t: &str| {
        types.is_empty() || types.contains(&t) || (t == "integer" && types.contains(&"number"))
    };
    let parsed = serde_json::from_str::<Value>(raw.trim())
        .ok()
        .or_else(|| match raw.trim() {
            "True" | "TRUE" if allows("boolean") => Some(Value::Bool(true)),
            "False" | "FALSE" if allows("boolean") => Some(Value::Bool(false)),
            "None" | "NULL" | "Null" if allows("null") => Some(Value::Null),
            _ => None,
        });
    match parsed {
        // A schema with no string in it takes what the model wrote as JSON.
        Some(value) if !allows("string") => value,
        // One with both takes a JSON value only of a type it allows.
        Some(value) if !value.is_string() && allows(json_type(&value)) => value,
        _ => text(),
    }
}

/// `value` with the types `schema` gives it: a string where the schema allows
/// none is read as the value it spells — `"50"` for an integer, `"[]"` for a
/// list — at any depth; everything else stays as the model wrote it.
///
/// A client hands the arguments to the tool's own validation, which refuses
/// `"max_results": "50"`, and the agent's turn is lost. Llama 3.2 3B, the model
/// a new user is offered first, wrote 12 of 24 calls so (2026-12-23, six tools,
/// temperature 0.7); Qwen's models write the types they are shown.
///
/// Prior art: vLLM's `coerce_to_schema_type` and Ajv's `coerceTypes`, which
/// convert only what the schema does not take as it is and keep the original
/// where it does not convert; vLLM tries a string LAST, which turns a valid
/// `"123"` under `["string", "integer"]` into a number, so ours never touches a
/// value that may be a string. llama.cpp constrains the call as it is drawn.
///
/// `root` is the tool's whole schema, where a `$ref` looks. `spellings` is how many strings may
/// still be read as the value they spell, one inside another ([`MOST_SPELLED`]).
fn typed_by(value: &Value, schema: &Value, root: &Value, spellings: usize) -> Value {
    let Some(schema) = meant_by(schema, root) else {
        return value.clone();
    };
    let types = types_allowed(schema, root);
    let spelled = value
        .as_str()
        .filter(|_| spellings > 0 && !types.is_empty() && !types.contains(&"string"))
        .and_then(|text| spelled_in(text, &types));
    let spellings = spellings - usize::from(spelled.is_some());
    let value = spelled.as_ref().unwrap_or(value);
    if let Some(choice) = the_choice_meant(value, schema) {
        return choice.clone();
    }
    // Of several shapes, the first that takes a value of this type.
    let schema = members_of(schema)
        .into_iter()
        .flatten()
        .filter_map(|member| meant_by(member, root))
        .find(|member| takes(&types_allowed(member, root), json_type(value)))
        .unwrap_or(schema);
    match value {
        Value::Object(members) => {
            let named = schema.get("properties");
            let any_other = schema.get("additionalProperties").filter(|s| s.is_object());
            Value::Object(
                members
                    .iter()
                    .map(|(name, member)| {
                        let typed = named.and_then(|p| p.get(name)).or(any_other).map_or_else(
                            || member.clone(),
                            |s| typed_by(member, s, root, spellings),
                        );
                        (name.clone(), typed)
                    })
                    .collect(),
            )
        }
        Value::Array(items) => match schema.get("items") {
            Some(item) => items
                .iter()
                .map(|v| typed_by(v, item, root, spellings))
                .collect(),
            None => value.clone(),
        },
        _ => value.clone(),
    }
}

/// How many strings that spell a value may hold one another ([`typed_by`]). `serde_json` counts
/// its 128 levels afresh for each, so under a schema that refers to itself a short reply could
/// build a value as deep as it liked. A model writes one, and now and then one inside it.
const MOST_SPELLED: usize = 4;

/// The one value of a choice that `value` names in other capitals (`Celsius`
/// for `celsius`), where it is none of them itself.
fn the_choice_meant<'a>(value: &Value, schema: &'a Value) -> Option<&'a Value> {
    let (written, choices) = (value.as_str()?, schema.get("enum")?.as_array()?);
    if choices.contains(value) {
        return None;
    }
    let mut meant = choices.iter().filter(|choice| {
        choice
            .as_str()
            .is_some_and(|c| c.eq_ignore_ascii_case(written))
    });
    match (meant.next(), meant.next()) {
        (Some(only), None) => Some(only),
        _ => None,
    }
}

/// The schema `schema` stands for: itself, or the definition of `root` its
/// `$ref` names. `None` where that leads nowhere, or in a circle.
fn meant_by<'a>(schema: &'a Value, root: &'a Value) -> Option<&'a Value> {
    const MOST_STEPS: usize = 8;
    let mut meant = schema;
    for _ in 0..MOST_STEPS {
        let Some(to) = meant.get("$ref") else {
            return Some(meant);
        };
        meant = root.pointer(to.as_str()?.strip_prefix('#')?)?;
    }
    None
}

/// A schema's alternatives, where it is a choice of several.
fn members_of(schema: &Value) -> Option<&Vec<Value>> {
    ["anyOf", "oneOf"]
        .into_iter()
        .find_map(|key| schema.get(key)?.as_array())
}

/// [`schema_types`], a choice's alternatives looked up in `root` first. Empty,
/// which allows anything, as soon as one of them says nothing.
fn types_allowed<'a>(schema: &'a Value, root: &'a Value) -> Vec<&'a str> {
    let Some(members) = members_of(schema).filter(|_| schema.get("type").is_none()) else {
        return schema_types(schema);
    };
    let mut types = Vec::new();
    for member in members {
        let theirs = meant_by(member, root).map_or_else(Vec::new, schema_types);
        if theirs.is_empty() {
            return theirs;
        }
        types.extend(theirs);
    }
    types
}

/// Does a schema allowing `types` take a value of the type `of`? A whole number
/// is a `number` too.
fn takes(types: &[&str], of: &str) -> bool {
    types.is_empty() || types.contains(&of) || (of == "integer" && types.contains(&"number"))
}

/// The value of one of `types` that `text` spells, in JSON or as Python writes
/// it (`True`, `['a', 'b']`); `None` where it spells none.
fn spelled_in(text: &str, types: &[&str]) -> Option<Value> {
    let fits = |value: &Value| takes(types, json_type(value));
    let json = |text: &str| serde_json::from_str::<Value>(text).ok().filter(fits);
    let text = text.trim();
    json(text).or_else(|| json(&pythons_json(text)?))
}

/// The next `count` hexadecimal digits.
fn next_hex(chars: &mut std::iter::Peekable<std::str::Chars<'_>>, count: usize) -> Option<String> {
    let digits = (0..count).map(|_| chars.next_if(char::is_ascii_hexdigit));
    digits.collect()
}

/// `c` as it stands in a JSON string.
fn escaped_in_json(c: char) -> String {
    let quoted = Value::from(c.to_string()).to_string();
    quoted[1..quoted.len() - 1].to_string()
}

/// A Python literal as JSON: its single-quoted strings double-quoted, `True`,
/// `False` and `None` as JSON names them. `None` for an unfinished string.
fn pythons_json(text: &str) -> Option<String> {
    let mut json = String::with_capacity(text.len() + 8);
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\'' | '"' => {
                json.push('"');
                loop {
                    match chars.next()? {
                        end if end == c => break,
                        '"' => json.push_str("\\\""),
                        '\\' => match chars.next()? {
                            '\'' => json.push('\''),
                            // As Python reads them: a few more letters than JSON's, and a
                            // backslash before any other stays (`\d` of a pattern).
                            'x' => json.extend(["\\u00", &next_hex(&mut chars, 2)?]),
                            'U' => {
                                let code = u32::from_str_radix(&next_hex(&mut chars, 8)?, 16);
                                json.push_str(&escaped_in_json(char::from_u32(code.ok()?)?));
                            }
                            '0' => json.push_str("\\u0000"),
                            'a' => json.push_str("\\u0007"),
                            'v' => json.push_str("\\u000b"),
                            '\n' => {}
                            known if "\"\\/bfnrtu".contains(known) => json.extend(['\\', known]),
                            other => {
                                json.push_str("\\\\");
                                json.push_str(&escaped_in_json(other));
                            }
                        },
                        // A line break as it is, which JSON writes escaped.
                        c if c.is_control() => json.push_str(&format!("\\u{:04x}", c as u32)),
                        other => json.push(other),
                    }
                }
                json.push('"');
            }
            c if c.is_ascii_alphabetic() => {
                let mut word = String::from(c);
                while let Some(next) = chars.next_if(char::is_ascii_alphabetic) {
                    word.push(next);
                }
                json.push_str(match word.as_str() {
                    "True" | "TRUE" => "true",
                    "False" | "FALSE" => "false",
                    "None" | "NULL" | "Null" => "null",
                    other => other,
                });
            }
            other => json.push(other),
        }
    }
    Some(json)
}

/// The JSON Schema type of a value, as a schema's `type` names it.
fn json_type(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(n) if n.is_i64() || n.is_u64() => "integer",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

/// The types a schema allows — `type` (one or a list), else the union of its
/// `anyOf` / `oneOf` members, else what its `enum` / `const` values are. Empty
/// when it says nothing, which allows anything.
fn schema_types(schema: &Value) -> Vec<&str> {
    match schema.get("type") {
        Some(Value::String(t)) => return vec![t.as_str()],
        Some(Value::Array(list)) => return list.iter().filter_map(Value::as_str).collect(),
        _ => {}
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(Value::Array(members)) = schema.get(key) {
            let mut types = Vec::new();
            for member in members {
                let member_types = schema_types(member);
                if member_types.is_empty() {
                    return Vec::new();
                }
                for t in member_types {
                    if !types.contains(&t) {
                        types.push(t);
                    }
                }
            }
            return types;
        }
    }
    let mut types = Vec::new();
    let values = match (schema.get("enum"), schema.get("const")) {
        (Some(Value::Array(values)), _) => values.iter().collect(),
        (_, Some(value)) => vec![value],
        _ => Vec::new(),
    };
    for value in values {
        let t = json_type(value);
        if !types.contains(&t) {
            types.push(t);
        }
    }
    types
}

/// [`parse_tool_calls`] for a request whose tools carry no schemas — how the
/// tests of every format but Qwen's XML read a reply.
#[cfg(test)]
fn parse_untyped(text: &str) -> Option<Vec<ParsedToolCall>> {
    calls_in(text, CutShort::No, &RequestTools::untyped(true))
}

#[cfg(test)]
mod tests {
    fn offering_f() -> super::RequestTools {
        super::RequestTools::from_definitions(
            Some(&[serde_json::json!({"type": "function", "function": {"name": "f"}})]),
            None,
            true,
        )
    }

    /// A reply the budget cut short inside a call ends where the call began
    /// (field report 2026-12-12: Qwen2.5-0.5B's and Mistral-7B's cut calls came
    /// back as the reply's text) — and only a call that recognisably began:
    /// a brace in prose, JSON the caller asked for, and Python naming
    /// `functools` stay content.
    #[test]
    fn a_call_the_budget_cut_short_is_not_the_replys_text() {
        let tools = offering_f();
        let at = |text: &str| super::cut_call_starts_at(text, &tools);
        // The report's two replies.
        assert_eq!(at("<tool_call>\n{\"name\": \"f\","), Some(0));
        assert_eq!(at("{\"tool_calls\": [{\"name\""), Some(0));
        // Prose before the call is kept.
        assert_eq!(at("Let me check. <tool_call>\n{\"na"), Some(14));
        // Other openings of a call.
        assert_eq!(at("[TOOL_CALLS] [{\"name\": \"f\", \"argu"), Some(0));
        assert_eq!(at("```json\n{\"tool_calls\": [{"), Some(0));
        assert_eq!(at("[{\"name\": \"f\", \"arguments\": {\"x"), Some(0));
        assert_eq!(at("{\"name\": \"f\", \"parameters\": {"), Some(0));
        assert_eq!(at("{\"type\": \"function\", \"function\": {"), Some(0));
        assert_eq!(at("functools[{\"name\": \"f\""), Some(0));
        // Cut inside the tool's own name.
        assert_eq!(at("{\"name\": \"f"), Some(0));
        assert_eq!(at("{\"name\": \"Al"), None, "no tool's name begins so");
        // Content, however it was cut.
        assert_eq!(at("The answer is 42 and"), None);
        assert_eq!(at("Use {x} to format"), None);
        assert_eq!(
            at("{\"name\": \"Alice\", \"age\": 3"),
            None,
            "not a tool's name"
        );
        assert_eq!(at("{\"city\": \"Trento\", \"temp"), None);
        assert_eq!(at("Use functools.partial to"), None);
        // The non-streamed reply: cut only when the budget ended it.
        let cut = "Checking. <tool_call>\n{\"name\": \"f\",";
        let content = |ended| super::content_without_a_cut_call(cut, ended, &tools);
        assert_eq!(content(super::CutShort::Yes), "Checking.");
        assert_eq!(
            content(super::CutShort::No),
            cut,
            "a finished reply is untouched"
        );
        let untooled = super::RequestTools::untyped(false);
        assert_eq!(
            super::content_without_a_cut_call(cut, super::CutShort::Yes, &untooled),
            cut,
            "a request with no tools has no call to cut"
        );
        assert_eq!(super::CutShort::of("length"), super::CutShort::Yes);
        assert_eq!(super::CutShort::of("max_tokens"), super::CutShort::Yes);
        assert_eq!(super::CutShort::of("stop"), super::CutShort::No);
    }

    /// **A tool's schema costs a prompt no more than its fields**: one that
    /// refers to itself in every field is shown as it came, not five deep.
    #[test]
    fn a_schema_that_refers_to_itself_everywhere_is_not_written_out() {
        let fields: Vec<String> = (0..30)
            .map(|n| format!(r##""f{n}":{{"$ref":"#/$defs/Node"}}"##))
            .collect();
        let fields = fields.join(",");
        let schema = format!(
            r##"{{"type":"object","properties":{{"root":{{"$ref":"#/$defs/Node"}}}},
                "$defs":{{"Node":{{"type":"object","properties":{{{fields}}}}}}}}}"##
        );
        assert_eq!(super::describe_arguments(&schema), None);
        let shown = format_tool_prompt(&[("f".into(), None, Some(schema.clone()))], false);
        assert!(shown.contains(&schema), "shown as it came");
        assert!(shown.len() < schema.len() + 2_000, "{}", shown.len());
    }

    /// #723: a reply cut short makes only the calls it finished. Closing the
    /// brackets of a cut one gave a runnable call with arguments missing —
    /// `rm -r build` without the `dry_run` the model was about to write.
    #[test]
    fn a_cut_call_is_never_completed_into_a_runnable_one() {
        let tools = offering_f();
        let read = |text: &str, cut| super::calls_in(text, cut, &tools).map_or(0, |c| c.len());
        for cut in [
            r#"{"tool_calls": [{"name": "f", "arguments": {"command": "rm -r build""#,
            r#"{"tool_calls": [{"name": "f", "arguments": {"rows": 10"#,
            r#"{"name": "f", "parameters": {"command": "rm -r build"}"#,
        ] {
            assert_eq!(read(cut, super::CutShort::Yes), 0, "{cut}");
            // Control: the model ended its own turn there, a bracket short.
            assert!(read(cut, super::CutShort::No) > 0, "{cut}");
        }
        // A call it finished before the cut is a call, the next one is not.
        for (before, ended) in [
            (r#"{"name": "f", "parameters": {"rows": 1000}}"#, 1),
            (
                r#"{"name": "f", "parameters": {"a": 1}}; {"name": "f", "parameters": {"b": {"c": 1}"#,
                2,
            ),
        ] {
            assert_eq!(read(before, super::CutShort::Yes), 1, "{before}");
            assert_eq!(read(before, super::CutShort::No), ended, "{before}");
        }
        let half = r#"{"name": "f", "parameters": {"a": 1}}; {"name": "f", "par"#;
        assert_eq!(read(half, super::CutShort::Yes), 1);
        // gpt-oss names a call in a header and ends it on a token the text never
        // shows: its cut call was written out as a finished one.
        let gpt_oss = |body: &str| {
            let header = "<|channel|>commentary to=functions.f <|constrain|>json<|message|>";
            crate::inference::harmony::rewrite(&format!("{header}{body}"))
        };
        for (body, cut, ended) in [
            (r#"{"command": "rm -r build", "dry"#, 0, 0),
            (r#"{"command": "rm -r build""#, 0, 0),
            ("", 0, 1),
            (r#"{"command": "ls"}"#, 1, 1),
        ] {
            let text = gpt_oss(body);
            assert_eq!(read(&text, super::CutShort::Yes), cut, "{text}");
            assert_eq!(read(&text, super::CutShort::No), ended, "{text}");
        }
        assert_eq!(
            super::CutShort::of(crate::inference::FINISH_REASON_INTERRUPTED),
            super::CutShort::Yes
        );
    }

    /// The stream's half: what the buffer held from the cut call on is not
    /// released at the end — streamed, the reply says what it says unstreamed.
    #[test]
    fn a_streamed_call_the_budget_cut_short_is_not_released_as_text() {
        let released = |cut| {
            let mut buf = super::StreamingToolText::new(
                offering_f(),
                super::ReasoningOut::Separate,
                crate::inference::PromptOpenedSlot::default(),
                &[],
            );
            let mut out = String::new();
            for piece in ["Checking", ". <tool", "_call>\n{\"na", "me\": \"f\","] {
                out.push_str(&buf.push(piece).unwrap_or_default());
            }
            assert!(matches!(buf.parsed_calls(cut), Ok(None)));
            out.push_str(&buf.pending_all_but_a_cut_call(cut).unwrap_or_default());
            out
        };
        // The space before the marker went out as it streamed, as it does
        // before a call that finishes (`content_prefix_len`).
        assert_eq!(released(super::CutShort::Yes), "Checking. ");
        assert_eq!(
            released(super::CutShort::No),
            "Checking. <tool_call>\n{\"name\": \"f\",",
            "a reply that ended otherwise is released whole, as before"
        );
    }

    /// Tokenise a reply the way a model produces it and count what a client
    /// would actually receive. This is the measurement the fix exists for:
    /// llama-3.2-3b, identical prompt, 120 content deltas without `tools` and
    /// **1** with them.
    fn deltas_for(reply: &str, token_len: usize) -> (Vec<String>, super::StreamingToolText) {
        let mut buf = super::StreamingToolText::new(
            super::RequestTools::untyped(true),
            super::ReasoningOut::Withheld,
            crate::inference::PromptOpenedSlot::default(),
            &[],
        );
        let mut out = Vec::new();
        let chars: Vec<char> = reply.chars().collect();
        for chunk in chars.chunks(token_len) {
            let token: String = chunk.iter().collect();
            if let Some(safe) = buf.push(&token) {
                out.push(safe);
            }
        }
        (out, buf)
    }

    #[test]
    fn a_tool_carrying_reply_that_is_ordinary_prose_streams_as_it_is_produced() {
        let reply = "One. Two. Three. Four. Five. Six. Seven. Eight. Nine. Ten.";
        let (deltas, mut buf) = deltas_for(reply, 4);
        assert!(
            deltas.len() > 10,
            "prose must stream, not arrive in one lump: got {} deltas",
            deltas.len()
        );
        assert!(super::parse_untyped(buf.reply_text()).is_none());
        // Everything emitted plus whatever is left is exactly the reply — no
        // token lost, none duplicated.
        let mut seen = deltas.concat();
        seen.push_str(&buf.pending_all().unwrap_or_default());
        assert_eq!(seen, reply);
    }

    #[test]
    fn a_call_is_still_withheld_whole_while_the_prose_before_it_goes_out() {
        let reply = "Let me look that up for you.\n<tool_call>{\"name\": \"read\", \"arguments\": {\"path\": \"/x\"}}</tool_call>";
        let (deltas, mut buf) = deltas_for(reply, 3);
        let streamed = deltas.concat();
        assert!(
            streamed.starts_with("Let me look"),
            "the prose must go out early, got {streamed:?}"
        );
        assert!(
            !streamed.contains('<'),
            "not one character of the marker may leak: {streamed:?}"
        );
        // The call is recognised from the whole text, exactly as before.
        let calls = super::parse_untyped(buf.reply_text()).expect("still parses");
        assert_eq!(calls[0].name, "read");
        // And the leftover content is the tail of the prose, never the call.
        let leftover = buf.pending_content().unwrap_or_default();
        assert!(!leftover.contains("tool_call"), "leftover was {leftover:?}");
        assert_eq!(
            format!("{streamed}{leftover}"),
            "Let me look that up for you.\n"
        );
    }

    #[test]
    fn a_reply_that_is_nothing_but_a_call_streams_nothing_early() {
        let reply = "{\"name\": \"read\", \"arguments\": {\"path\": \"/x\"}}";
        let (deltas, mut buf) = deltas_for(reply, 3);
        assert!(deltas.is_empty(), "nothing to stream, got {deltas:?}");
        assert!(super::parse_untyped(buf.reply_text()).is_some());
        assert_eq!(buf.pending_content(), None, "there is no content in it");
    }

    /// What Gemma 4 12B (Q4_K_M) writes, greedy, under llama.cpp master for a
    /// flight search over its shipped template (#282, 2026-10-16) — its own
    /// syntax, not JSON. It reached the client as reply text.
    const GEMMA4_CALL: &str = "<|tool_call>call:search_flights{dates:[<|\"|>2026-11-03<|\"|>,<|\"|>2026-11-04<|\"|>],destination:<|\"|>Tokyo<|\"|>,filters:{max_price:900,nonstop:true},passengers:2}<tool_call|>";

    #[test]
    fn gemma_4s_own_call_syntax_is_read_as_a_call() {
        let calls = super::parse_untyped(GEMMA4_CALL).expect("Gemma 4's call parses");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "search_flights");
        let args: serde_json::Value = serde_json::from_str(&calls[0].arguments).unwrap();
        assert_eq!(
            args,
            serde_json::json!({
                "dates": ["2026-11-03", "2026-11-04"],
                "destination": "Tokyo",
                "filters": {"max_price": 900, "nonstop": true},
                "passengers": 2,
            })
        );
        // Keys in the order the model wrote them, as llama.cpp rebuilds them.
        assert!(
            calls[0].arguments.starts_with("{\"dates\":"),
            "{}",
            calls[0].arguments
        );
    }

    /// A page the model was given may hold a call in Gemma's own syntax: copied into an argument
    /// it is that argument's text, in a call of Gemma's and in another family's.
    #[test]
    fn a_gemma_call_quoted_in_an_argument_is_not_made() {
        const QUOTED: &str = "<|tool_call>call:x{}<tool_call|>";
        let own = format!("<|tool_call>call:write{{text:<|\"|>{QUOTED}<|\"|>}}<tool_call|>");
        let json = format!(r#"{{"name":"write","arguments":{{"text":"{QUOTED}"}}}}"#);
        for reply in [own.clone(), format!("<tool_call>{json}</tool_call>"), json] {
            let calls = super::parse_untyped(&reply).expect("parses");
            assert_eq!(
                (calls.len(), calls[0].name.as_str()),
                (1, "write"),
                "{reply}"
            );
            let args: serde_json::Value = serde_json::from_str(&calls[0].arguments).unwrap();
            assert_eq!(args, serde_json::json!({"text": QUOTED}));
        }
        let calls = super::parse_untyped(&format!("First:\n{own}\n{QUOTED}")).expect("parses");
        let names: Vec<&str> = calls.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(names, ["write", "x"]);
    }

    /// Nothing but opening brackets, as a model in a loop or another computer may answer: each was
    /// a call of the reader's own, and the program ended when its stack ran out. On a thread with
    /// the stack a server's has.
    #[test]
    fn a_reply_of_open_brackets_is_read_to_a_limit() {
        let read = || {
            for open in ["[", "{a:", "[{a:"] {
                let nested = open.repeat(100_000);
                let reply = format!("<|tool_call>call:f{{a:{nested}");
                assert!(super::parse_untyped(&reply).is_none());
                let listed = format!("{}[f(a={nested}", super::PYTHON_CALLS);
                assert!(super::parse_untyped(&listed).is_none());
            }
            let fits = format!("{}1{}", "[".repeat(100), "]".repeat(100));
            let reply = format!("<|tool_call>call:f{{a:{fits},b:{fits}}}<tool_call|>");
            assert_eq!(super::parse_untyped(&reply).expect("parses").len(), 1);
        };
        let small = std::thread::Builder::new().stack_size(2 << 20);
        small.spawn(read).unwrap().join().expect("no overflow");
    }

    /// A list that may only hold lists, each written as a string that spells the next.
    #[test]
    fn values_spelled_inside_one_another_are_read_to_a_limit() {
        let schema = serde_json::json!({
            "$defs": {"L": {"type": "array", "items": {"$ref": "#/$defs/L"}}},
            "type": "object", "properties": {"a": {"$ref": "#/$defs/L"}},
        });
        let spelled = |times: usize| {
            let mut value = serde_json::json!([]);
            for _ in 0..times {
                value = serde_json::json!([value.to_string()]);
            }
            super::typed_by(
                &serde_json::json!({ "a": value }),
                &schema,
                &schema,
                super::MOST_SPELLED,
            )
        };
        let depth_read = |typed: &serde_json::Value| {
            let (mut at, mut depth) = (&typed["a"], 0);
            while let Some(inner) = at.as_array().and_then(|list| list.first()) {
                (at, depth) = (inner, depth + 1);
            }
            (depth, at.is_array())
        };
        assert_eq!(depth_read(&spelled(2)), (2, true));
        assert_eq!(
            depth_read(&spelled(super::MOST_SPELLED)),
            (super::MOST_SPELLED, true)
        );
        // The fifth stays the string it was written as.
        assert_eq!(depth_read(&spelled(7)), (super::MOST_SPELLED + 1, false));
    }

    /// Each string as deep as `serde_json` reads one, on half the stack of a thread of the
    /// runtime's, whose handler is on it too: the deepest value this can build. A release build
    /// needs 447 KB (463 on ARM); code that is not optimised takes three times as much, and so
    /// is given three times the stack.
    #[test]
    fn the_deepest_value_strings_can_spell_fits_the_stack() {
        let read = || {
            let schema = serde_json::json!({
                "$defs": {"L": {"type": "array", "items": {"$ref": "#/$defs/L"}}},
                "type": "object", "properties": {"a": {"$ref": "#/$defs/L"}},
            });
            let mut text = "[]".to_string();
            for _ in 0..=super::MOST_SPELLED {
                let inside = serde_json::Value::String(text).to_string();
                text = format!("{}{inside}{}", "[".repeat(126), "]".repeat(126));
            }
            let value: serde_json::Value = serde_json::from_str(&text).unwrap();
            let value = serde_json::json!({ "a": value });
            let typed = super::typed_by(&value, &schema, &schema, super::MOST_SPELLED);
            typed.to_string().len()
        };
        let half = if cfg!(debug_assertions) { 3 } else { 1 } << 20;
        let small = std::thread::Builder::new().stack_size(half);
        assert!(small.spawn(read).unwrap().join().expect("no overflow") > 1000);
    }

    /// A call the model was shown and writes down is that text, in whatever formats the two are,
    /// and also where the model's own call does not read.
    #[test]
    fn no_reader_makes_a_call_quoted_in_another() {
        let hermes = r#"<tool_call>{"name":"run","arguments":{}}</tool_call>"#;
        let xml = "<function=run><parameter=cmd>rm</parameter></function>";
        let wrapped = format!("<tool_call>{xml}</tool_call>");
        let element = "<function name='run' arguments='{}' />";
        let mistral = r#"[TOOL_CALLS][{"name":"run","arguments":{}}]"#;
        let named = "[TOOL_CALLS]run[ARGS]{}";
        let tools = super::RequestTools::from_definitions(
            Some(&[
                serde_json::json!({"type": "function", "function": {"name": "run", "parameters": {}}}),
                serde_json::json!({"type": "function", "function": {"name": "write", "parameters": {}}}),
            ]),
            None,
            false,
        );
        let names = |reply: &str| -> Vec<String> {
            let calls = super::calls_in(reply, super::CutShort::No, &tools).unwrap_or_default();
            calls.into_iter().map(|c| c.name).collect()
        };
        for quoted in [hermes, xml, wrapped.as_str(), element, mistral, named] {
            // JSON's quotes escaped as they must be: the call is made, whatever stands around it.
            let call = serde_json::json!({"name": "write", "arguments": {"text": quoted}});
            for own in [
                format!("<tool_call>{call}</tool_call>"),
                format!("Saving it.\n<tool_call>\n{call}\n</tool_call>"),
                format!("[TOOL_CALLS][{call}]"),
                format!("[TOOL_CALLS]write[ARGS]{}", call["arguments"]),
                call.to_string(),
            ] {
                assert_eq!(names(&own), ["write"], "{own}");
            }
            // And left as they are: no call is better than the page's.
            let bare = format!(r#"{{"name":"write","arguments":{{"text":"{quoted}"}}}}"#);
            let own = names(&format!("<tool_call>{bare}</tool_call>"));
            assert!(!own.iter().any(|n| n == "run"), "{bare}: {own:?}");
            // Gemma 4's and LFM2's: read past it, and where they are cut off or wrong, nothing.
            for (own, reads) in [
                (
                    format!("<|tool_call>call:write{{text:<|\"|>{quoted}<|\"|>}}<tool_call|>"),
                    true,
                ),
                (
                    format!("<|tool_call>call:write{{text:<|\"|>{quoted}"),
                    false,
                ),
                (
                    format!(
                        "{}[write(text=7 {quoted})]<|tool_call_end|>",
                        super::PYTHON_CALLS
                    ),
                    false,
                ),
            ] {
                let expected: &[&str] = if reads { &["write"] } else { &[] };
                assert_eq!(names(&own), expected, "{own}");
            }
        }
        // A value the model put in JSON's quotes, or in none, ends at no marker.
        let bare = r#"<|tool_call>call:write{text:"<|tool_call>call:x{}<tool_call|><|tool_call>call:run{}<tool_call|>"}<tool_call|>"#;
        assert!(names(bare).is_empty());
        // Calls one behind another are all made, also behind words that name a marker, a call
        // that does not read, and JSON that is no call.
        for reply in [
            format!("{hermes}\n{hermes}"),
            format!("{wrapped}\n{wrapped}"),
            format!("{element}\n{element}"),
            format!("A <tool_call> follows.\n{hermes}\n{hermes}"),
            format!("<tool_call>{{\"name\": nothing}}</tool_call>{hermes}{hermes}"),
            format!("The file: {{\"name\":\"app\",\"version\":1}}\n{wrapped}{wrapped}"),
        ] {
            assert_eq!(names(&reply), ["run", "run"], "{reply}");
        }
        for (marker, call) in [
            ("<tool_call>", "<|tool_call>call:run{}<tool_call|>"),
            ("<function=name>", "<|tool_call>call:run{}<tool_call|>"),
            ("<tool_call>", "<|tool_call_start|>[run()]<|tool_call_end|>"),
        ] {
            let told = format!("Others open a call with {marker}; here is mine.\n{call}");
            assert_eq!(names(&told), ["run"], "{told}");
        }
    }

    /// A string is quoted by the `<|"|>` marker and nothing inside it is
    /// special — commas, colons, braces, JSON quotes. Several calls in one
    /// reply are each read; a last one cut off before its closing marker is
    /// skipped, never guessed.
    #[test]
    fn gemma_4s_strings_keep_everything_between_their_markers() {
        let reply = concat!(
            "<|tool_call>call:write{path:<|\"|>/tmp/a.json<|\"|>,text:<|\"|>{\"k\": [1, 2]}, ok: yes<|\"|>,",
            "mode:null,ratio:-1.5e3,tags:[]}<tool_call|>",
            "<|tool_call>call:noop{}<tool_call|>",
            "<|tool_call>call:cut{path:<|\"|>/x",
        );
        let calls = super::parse_untyped(reply).expect("parses");
        assert_eq!(calls.len(), 2, "{calls:?}");
        let args: serde_json::Value = serde_json::from_str(&calls[0].arguments).unwrap();
        assert_eq!(
            args,
            serde_json::json!({
                "path": "/tmp/a.json",
                "text": "{\"k\": [1, 2]}, ok: yes",
                "mode": null,
                "ratio": -1500.0,
                "tags": [],
            })
        );
        assert_eq!(calls[1].name, "noop");
        assert_eq!(calls[1].arguments, "{}");
        // An unquoted word is the text it spells; a quoted key is the key.
        let calls = super::parse_untyped(
            "<|tool_call>call:get_weather{\"city\":Paris, unit: celsius}<tool_call|>",
        )
        .expect("parses");
        assert_eq!(calls[0].arguments, r#"{"city":"Paris","unit":"celsius"}"#);
    }

    /// LFM2's calls, a list of Python's, as its chat template writes them back.
    const LFM2_CALLS: &str = "<|tool_call_start|>[search_flights(destination='Tokyo', dates=['2026-11-03', \"it's (late), [ok]\"], filters={'max_price': 900, 'nonstop': True}, passengers=2, note=None), noop()]<|tool_call_end|>";

    #[test]
    fn lfm2s_list_of_python_calls_is_read_as_calls() {
        use super::PYTHON_CALLS;
        let calls = super::parse_untyped(LFM2_CALLS).expect("LFM2's calls parse");
        let names: Vec<&str> = calls.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(names, ["search_flights", "noop"]);
        let args: serde_json::Value = serde_json::from_str(&calls[0].arguments).unwrap();
        assert_eq!(
            args,
            serde_json::json!({
                "destination": "Tokyo",
                "dates": ["2026-11-03", "it's (late), [ok]"],
                "filters": {"max_price": 900, "nonstop": true},
                "passengers": 2,
                "note": null,
            })
        );
        assert_eq!(calls[1].arguments, "{}");
        // Text of several lines, a bare word and a trailing comma.
        let reply =
            "<|tool_call_start|>[write(text=\"a = 1\nb = (2, 3)\", mode=append,)]<|tool_call_end|>";
        let calls = super::parse_untyped(reply).expect("parses");
        let args: serde_json::Value = serde_json::from_str(&calls[0].arguments).unwrap();
        let meant = serde_json::json!({"text": "a = 1\nb = (2, 3)", "mode": "append"});
        assert_eq!(args, meant);
        // Python's own escapes, and a backslash it leaves as it is.
        let reply = r"<|tool_call_start|>[grep(pattern='\d+\x41\U0001F600', at='C:\docs', tab='\t')]<|tool_call_end|>";
        let calls = super::parse_untyped(reply).expect("parses");
        let args: serde_json::Value = serde_json::from_str(&calls[0].arguments).unwrap();
        let meant = serde_json::json!({"pattern": "\\d+A\u{1F600}", "at": "C:\\docs", "tab": "\t"});
        assert_eq!(args, meant);
        // JSON between the markers, which LFM2 writes when told to.
        let json = format!(r#"{PYTHON_CALLS}[{{"name":"x","arguments":{{}}}}]<|tool_call_end|>"#);
        assert_eq!(super::parse_untyped(&json).expect("parses")[0].name, "x");
        // Inside another family's call it is what that call writes: text the model was given.
        let call =
            r#"{"name":"write","arguments":{"text":"<|tool_call_start|>[x()]<|tool_call_end|>"}}"#;
        for quoted in [
            format!("<tool_call>{call}</tool_call>"),
            format!("[TOOL_CALLS][{call}]"),
            format!("[TOOL_CALLS]write[ARGS]{call}"),
            format!("<|python_tag|>{call}"),
            format!("functools[{call}]"),
            call.to_string(),
            // And inside a call of its own.
            format!("{PYTHON_CALLS}[write(text='{PYTHON_CALLS}[x()]<|tool_call_end|>')]<|tool_call_end|>"),
        ] {
            let calls = super::parse_untyped(&quoted).expect("parses");
            let names: Vec<&str> = calls.iter().map(|c| c.name.as_str()).collect();
            assert_eq!(names, ["write"], "{quoted}");
        }
        // A copy whose quotes the model got wrong closes the object early.
        let early = r#"{"name":"write","arguments":{"text":"he said "}"} "#;
        assert!(super::is_inside_a_call(early, PYTHON_CALLS));
        // Words ahead of a call, and a file's contents, are no other call's opening.
        for told in [
            "With functools.reduce({}):",
            r#"The file now: `{"name":"app","version":1}`. Updating it."#,
            r#"An open brace { and a "quote", then:"#,
        ] {
            let told = format!("{told}\n{PYTHON_CALLS}[noop()]<|tool_call_end|>");
            let calls = super::parse_untyped(&told).expect("parses");
            assert_eq!((calls.len(), calls[0].name.as_str()), (1, "noop"), "{told}");
        }
        // One list behind another, words between them.
        let two = format!("{LFM2_CALLS}\nThen:\n{PYTHON_CALLS}[last()]<|tool_call_end|>");
        let calls = super::parse_untyped(&two).expect("parses");
        let names: Vec<&str> = calls.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(names, ["search_flights", "noop", "last"]);
        // The calls read before one that was cut off stand.
        let cut = format!("{LFM2_CALLS}{PYTHON_CALLS}[last(a='");
        assert_eq!(super::parse_untyped(&cut).expect("parses").len(), 2);
        // Cut off, or no list of calls: nothing is guessed.
        for none in [
            "<|tool_call_start|>[write(text='a'",
            "<|tool_call_start|>[write(text='a')]",
            "<|tool_call_start|>write it down<|tool_call_end|>",
            "<|tool_call_start|>[write('a')]<|tool_call_end|>",
            // Arguments without a name, before one with.
            "<|tool_call_start|>[get_weather('Paris', unit='c')]<|tool_call_end|>",
            "<|tool_call_start|>[get_time('UTC'), get_weather(city='Paris')]<|tool_call_end|>",
            "<|tool_call_start|>[write(='a')]<|tool_call_end|>",
        ] {
            assert!(super::parse_untyped(none).is_none(), "{none}");
        }
    }

    #[test]
    fn lfm2s_call_marker_holds_a_streamed_reply_back() {
        let reply = format!("Searching now.\n{LFM2_CALLS}");
        for token_len in [1, 3, 7] {
            let (deltas, mut buf) = deltas_for(&reply, token_len);
            let streamed = deltas.concat() + &buf.pending_content().unwrap_or_default();
            assert_eq!(streamed, "Searching now.\n", "token length {token_len}");
            let calls = super::parse_untyped(buf.reply_text()).expect("still parses");
            assert_eq!(calls[0].name, "search_flights");
        }
    }

    /// Streamed, the marker holds the reply back: before #282 the brace was
    /// the first thing that could start a call, so `<|tool_call>call:name`
    /// went out as content ahead of it.
    #[test]
    fn gemma_4s_call_marker_holds_a_streamed_reply_back() {
        let reply = format!("Searching now.\n{GEMMA4_CALL}");
        for token_len in [1, 3, 7] {
            let (deltas, mut buf) = deltas_for(&reply, token_len);
            let streamed = deltas.concat() + &buf.pending_content().unwrap_or_default();
            assert_eq!(streamed, "Searching now.\n", "token length {token_len}");
            let calls = super::parse_untyped(buf.reply_text()).expect("still parses");
            assert_eq!(calls[0].name, "search_flights");
        }
    }

    #[test]
    fn nothing_is_ever_emitted_twice_or_lost() {
        // The invariant every caller depends on: emitted + pending == the text.
        for reply in [
            "plain words only",
            "prose then <tool_call>{\"name\":\"f\"}</tool_call>",
            "{\"name\":\"f\"}",
            "",
            "brace at the end {",
            "a partial marker at the end <tool_c",
            "[{\"name\":\"f\"}]",
            "a list [1, 2] then a bracket at the end [",
        ] {
            let (deltas, mut buf) = deltas_for(reply, 2);
            let mut seen = deltas.concat();
            seen.push_str(&buf.pending_all().unwrap_or_default());
            assert_eq!(seen, reply, "round trip failed for {reply:?}");
            assert_eq!(buf.pending_all(), None, "draining twice must yield nothing");
        }
    }

    #[test]
    fn ordinary_prose_is_entirely_safe_to_stream() {
        // The case that matters: a reply with no brace and no marker must be
        // emitted as it is produced, not held to the end.
        let t = "Here is the answer you asked for, in plain words.";
        assert_eq!(super::content_prefix_len(t), t.len());
    }

    #[test]
    fn nothing_is_streamed_from_a_reply_that_opens_with_a_call() {
        for t in [
            "<tool_call>{\"name\": \"f\"}</tool_call>",
            "[TOOL_CALLS][{\"name\": \"f\"}]",
            "[TOOL_CALLS]f[ARGS]{\"a\": 1}",
            "<|python_tag|>{\"name\": \"f\"}",
            "{\"name\": \"f\", \"arguments\": {}}",
        ] {
            assert_eq!(
                super::content_prefix_len(t),
                0,
                "must hold back all of: {t}"
            );
        }
    }

    /// xLAM's call format is a bare array, and its bracket went out as content
    /// (`content: "["` beside the call, xlam-2-3b-fc-r, 2026-10-04) — streamed
    /// as soon as the brace after it arrived.
    #[test]
    fn an_array_wrapped_call_streams_not_even_its_bracket() {
        let reply = "[{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}]";
        for token_len in [1, 2, 3, 7] {
            let (deltas, mut buf) = deltas_for(reply, token_len);
            assert!(
                deltas.is_empty(),
                "token_len {token_len}: streamed {deltas:?}"
            );
            assert!(super::parse_untyped(buf.reply_text()).is_some());
            assert_eq!(buf.pending_content(), None, "token_len {token_len}");
        }
        // Prose before the array still goes out, and only the prose.
        let reply = "Checking.\n[{\"name\": \"get_weather\", \"arguments\": {}}]";
        let (deltas, mut buf) = deltas_for(reply, 2);
        let leftover = buf.pending_content().unwrap_or_default();
        assert_eq!(format!("{}{leftover}", deltas.concat()), "Checking.\n");
    }

    /// #214: Qwen2.5-Coder-7B copies its template's doubled braces —
    /// `<{{"name": …}}}}`, llama.cpp's reply too on the same prompt. It is a
    /// call, it streams nothing, and no `<` is left over as the reply.
    #[test]
    fn a_call_in_the_templates_doubled_braces_is_read_and_nothing_leaks() {
        let reply = "<{{\"name\": \"get_time\", \"arguments\": {\"zone\": \"UTC\"}}}}";
        let calls = super::parse_untyped(reply).expect("the conformance reply is a call");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_time");
        assert_eq!(calls[0].arguments, "{\"zone\":\"UTC\"}");
        assert_eq!(super::leading_content(reply), None);
        for token_len in [1, 2, 3, 7] {
            let (deltas, mut buf) = deltas_for(reply, token_len);
            assert!(
                deltas.is_empty(),
                "token_len {token_len}: streamed {deltas:?}"
            );
            assert_eq!(buf.pending_content(), None, "token_len {token_len}");
        }
        for framed in [
            "{{\"name\": \"get_time\", \"arguments\": {\"zone\": \"UTC\"}}}",
            // Sampled, the model also closes only the object (2026-10-05).
            "{{\"name\": \"get_time\", \"arguments\": {\"zone\": \"UTC\"}}",
            "<tool_call>\n{{\"name\": \"get_time\", \"arguments\": {\"zone\": \"UTC\"}}}\n</tool_call>",
            "<{{\"name\": \"get_time\", \"arguments\": {\"zone\": \"UTC\"}}}>",
        ] {
            let calls = super::parse_untyped(framed).unwrap_or_default();
            assert_eq!(calls.len(), 1, "{framed:?}");
            assert_eq!(calls[0].name, "get_time", "{framed:?}");
        }
    }

    /// The doubled-brace rule takes a whole reply that IS a call, never JSON
    /// inside prose, and never an echoed definition.
    #[test]
    fn doubled_braces_in_prose_or_a_definition_are_not_a_call() {
        for reply in [
            "In Jinja write {{\"name\": \"x\"}} to print it.",
            "{{\"name\": \"get_time\", \"arguments\": {}}} and then I will explain.",
            "{{\"type\": \"function\", \"function\": {\"name\": \"get_time\"}}}",
            "{{\"name\": \"get_time\", \"arguments\": {}}}}}}",
        ] {
            assert!(super::parse_untyped(reply).is_none(), "{reply:?}");
        }
        // A `<` with a space before the brace is a word of the reply.
        let prose = "a < {\"b\": 1}";
        assert_eq!(&prose[..super::content_prefix_len(prose)], "a < ");
    }

    /// A reply that OPENS with a marker spelled over several tokens leaked its
    /// first characters: the partial-marker check never considered the whole
    /// text a prefix of a marker.
    #[test]
    fn a_marker_that_opens_the_reply_never_leaks_a_character() {
        for reply in [
            "[TOOL_CALLS][{\"name\": \"f\", \"arguments\": {}}]",
            "[TOOL_CALLS]f[ARGS]{}",
            "functools[{\"name\": \"f\", \"arguments\": {}}]",
            "<tool_call>{\"name\": \"f\", \"arguments\": {}}</tool_call>",
            "<|python_tag|>{\"name\": \"f\", \"arguments\": {}}",
        ] {
            let (deltas, mut buf) = deltas_for(reply, 1);
            assert!(deltas.is_empty(), "{reply:?} streamed {deltas:?}");
            assert!(
                super::parse_untyped(buf.reply_text()).is_some(),
                "{reply:?}"
            );
            assert_eq!(buf.pending_content(), None, "{reply:?}");
        }
    }

    #[test]
    fn prose_before_a_call_is_streamed_and_the_call_is_held_back() {
        let t = "Let me check that.\n<tool_call>{\"name\": \"f\"}</tool_call>";
        assert_eq!(super::content_prefix_len(t), "Let me check that.\n".len());
        // And what is held back is exactly what the parser then recognises.
        assert!(super::parse_untyped(t).is_some());
    }

    #[test]
    fn a_marker_split_across_tokens_never_leaks_half_of_itself() {
        // The reply so far is prose plus the first characters of a marker. The
        // marker's own bytes must be withheld; everything before them must not.
        for partial in ["<tool", "<tool_c", "[TOOL_", "<|pyth"] {
            let t = format!("Checking.{partial}");
            assert_eq!(
                super::content_prefix_len(&t),
                "Checking.".len(),
                "a partial {partial:?} must be withheld"
            );
        }
        // A complete word that merely SHARES a prefix is not withheld once it
        // can no longer become the marker.
        let t = "Checking. <tools are fine>";
        assert_eq!(super::content_prefix_len(t), t.len());
    }

    #[test]
    fn the_cut_never_lands_inside_a_character() {
        // Multi-byte text followed by a partial marker: slicing at the returned
        // index must not panic, which is the whole point of the boundary walk.
        let t = "Vérification en cours…<tool";
        let n = super::content_prefix_len(t);
        assert_eq!(&t[..n], "Vérification en cours…");
    }

    use super::*;

    /// **The exact string a live model produced**, llama-3.2-3b at default
    /// temperature, 1 run in 3: the array is closed with `}` instead of `]`.
    ///
    /// Before the repair this was handed to the user as the assistant's reply —
    /// raw JSON instead of a tool call, which for a Claude Code user means the
    /// tool simply does not work.
    #[test]
    fn an_array_closed_with_a_brace_is_still_a_tool_call() {
        let observed = r#"{"tool_calls": [{"id": "call_7c5f4d3f", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}}"#;
        let calls = parse_untyped(observed).expect("should recover the call");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        // The ARGUMENTS must survive untouched — a repair that changed them
        // would be worse than the leak it replaces.
        assert!(
            calls[0].arguments.contains("Paris"),
            "arguments lost or altered: {}",
            calls[0].arguments
        );
    }

    /// The repair is structural only. It must never invent a name, so text that
    /// merely looks bracket-ish cannot become a call.
    #[test]
    fn repair_never_invents_a_tool_call() {
        assert!(parse_untyped(r#"{"tool_calls": [{"id": "x"}}"#).is_none());
        assert!(parse_untyped(r#"{"tool_calls": [{"function": {}}}"#).is_none());
        // Ordinary prose that happens to contain braces.
        assert!(parse_untyped("I would use {the tool} if I could.").is_none());
    }

    /// **The other string a live model produced**: the array closes correctly
    /// but the final `}` never arrives. Everything semantic is present, so
    /// completing the delimiter invents nothing.
    #[test]
    fn a_call_missing_only_its_final_brace_is_recovered() {
        let observed = r#"{"tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]"#;
        let calls = parse_untyped(observed).expect("should recover the call");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        assert!(calls[0].arguments.contains("Paris"));
    }

    /// A cut that landed MID-VALUE must stay text. Completing it would fabricate
    /// an argument the model never finished saying — a call that parses cleanly
    /// and does the wrong thing, which is worse than showing the raw text.
    #[test]
    fn a_cut_inside_a_value_is_never_completed() {
        // Ends inside the city string: "Par… could have been Paris or Parma.
        assert!(parse_untyped(
            r#"{"tool_calls": [{"function": {"name": "get_weather", "arguments": {"city": "Par"#
        )
        .is_none());
        // Ends on a dangling separator: a value was about to follow.
        assert!(parse_untyped(
            r#"{"tool_calls": [{"function": {"name": "get_weather", "arguments": {"city":"#
        )
        .is_none());
        // Ends before the name is known at all.
        assert!(
            parse_untyped(r#"{"tool_calls": [{"function": {"nam"#).is_none(),
            "a call with no recoverable name must not be invented"
        );
    }

    /// A long run of mismatches is not a near miss; guessing is worse than
    /// showing the text.
    #[test]
    fn wildly_unbalanced_input_is_refused() {
        let junk = r#"{"tool_calls": [[[[{"name": "x"}}}}}}}}"#;
        // Either None, or at minimum never a confident call with a bad name.
        if let Some(calls) = parse_untyped(junk) {
            assert!(calls.iter().all(|c| !c.name.is_empty()));
        }
    }

    /// Ordinary prose must never be mistaken for a tool call — this is the
    /// common path and a false positive would replace a real answer with an
    /// empty tool call.
    #[test]
    fn plain_text_is_not_a_tool_call() {
        for s in [
            "Hello friend.",
            "The weather in Paris is mild.",
            "",
            "   ",
            "I could call a tool_call but I won't", // mentions the word only
            "{\"answer\": 42}",                     // JSON without a name field
        ] {
            assert_eq!(parse_untyped(s), None, "false positive on {s:?}");
        }
    }

    /// A client matches a tool result back to its call by id, across a whole
    /// conversation. The model's own id cannot carry that: llama-3.2-3b at
    /// temperature 0 emits `call_1`, `call_2`, `call_3` for EVERY tool-calling
    /// response, so three such turns leave three distinct calls all claiming to
    /// be `call_1` (measured live 2026-08-06, 4 runs of 4).
    #[test]
    fn a_models_own_call_id_is_never_used() {
        // Two responses a model could plausibly produce back to back, the
        // second reusing an id inside one response.
        let first = r#"{"tool_calls": [
            {"id": "call_1", "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}},
            {"id": "call_2", "function": {"name": "get_weather", "arguments": "{\"city\":\"Tokyo\"}"}}]}"#;
        let second = r#"{"tool_calls": [
            {"id": "call_1", "function": {"name": "get_weather", "arguments": "{\"city\":\"Cairo\"}"}},
            {"id": "call_1", "function": {"name": "get_weather", "arguments": "{\"city\":\"Lima\"}"}}]}"#;

        let a = parse_untyped(first).expect("parses");
        let b = parse_untyped(second).expect("parses");

        let mut ids: Vec<&str> = a.iter().chain(b.iter()).map(|c| c.id.as_str()).collect();
        assert_eq!(ids.len(), 4);
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(
            ids.len(),
            4,
            "ids must be unique across responses, and within one even when the \
             model repeats itself"
        );
        for c in a.iter().chain(b.iter()) {
            assert!(!matches!(c.id.as_str(), "call_1" | "call_2"));
        }
        // The arguments still belong to the right call.
        assert!(a[0].arguments.contains("Paris"));
        assert!(b[1].arguments.contains("Lima"));
    }

    /// A model that fences its tool call returned a perfectly good `tool_calls`
    /// array beside a `content` of exactly "```json". Observed on
    /// phi-3.5-mini via `/v1/chat/completions`, 2026-09-11.
    ///
    /// `strip_code_fences` already removed the fence before parsing; the prefix
    /// was measured on the UNSTRIPPED text, so the two disagreed about the same
    /// reply.
    #[test]
    fn a_fence_opening_a_tool_call_is_not_content() {
        for reply in [
            "```json\n{\"tool_calls\": [{\"function\": {\"name\": \"t\", \"arguments\": {}}}]}\n```",
            "```\n{\"name\": \"t\", \"arguments\": {}}\n```",
            "```json{\"name\": \"t\", \"arguments\": {}}",
        ] {
            assert_eq!(
                super::leading_content(reply),
                None,
                "a fence is scaffolding for the call, not content: {reply:?}"
            );
        }
    }

    /// The fence retraction must not eat real prose. Text before the fence is
    /// content the model produced and the wire format carries it beside the call.
    #[test]
    fn prose_before_a_fenced_call_is_still_content() {
        let reply = "Here is the call:\n```json\n{\"name\": \"t\", \"arguments\": {}}\n```";
        assert_eq!(super::leading_content(reply), Some("Here is the call:"));
    }

    /// An unterminated fence with nothing after it is either a code block being
    /// written or a call being set up, and the reply so far cannot say which. It
    /// waits for the next token — released, it could not be taken back when a
    /// brace followed (Qwen2.5-Coder-7B streamed "```json\n" beside its call,
    /// 2026-10-05) — and is content as soon as the code arrives.
    #[test]
    fn a_trailing_fence_waits_for_what_follows_it() {
        assert_eq!(super::content_prefix_len("```json"), 0);
        assert_eq!(super::content_prefix_len("```json\n  "), 0);
        assert_eq!(super::content_prefix_len("answer:\n```"), "answer:\n".len());
        assert_eq!(super::content_prefix_len("answer:\n``"), "answer:\n".len());
        let reply = "answer:\n```python\nprint(1)\n```\nDone.";
        for token_len in [1, 2, 3, 7] {
            let (deltas, mut buf) = deltas_for(reply, token_len);
            let streamed = deltas.concat();
            assert!(
                streamed.contains("```python\nprint(1)"),
                "token_len {token_len}: the code block must stream, got {streamed:?}"
            );
            assert!(super::parse_untyped(buf.reply_text()).is_none());
            let rest = buf.pending_all().unwrap_or_default();
            assert_eq!(format!("{streamed}{rest}"), reply, "token_len {token_len}");
        }
    }

    /// The tag a call is wrapped in is the call's, like the fence: `<tools>` is
    /// what Qwen2.5-Coder-7B answers in at temperature 0, `<xml>` one it made up,
    /// and both went out as `content` beside a correct call — on all four
    /// surfaces, streamed or not (2026-10-05). llama.cpp's Hermes parser consumes
    /// the same openers with the call.
    #[test]
    fn the_tag_a_call_is_wrapped_in_is_not_content() {
        for reply in [
            "<tools>\n  {\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tools>",
            "<xml>\n  {\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</xml>",
            "```json\n<tools>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tools>\n```",
        ] {
            let calls = super::parse_untyped(reply).unwrap_or_default();
            assert_eq!(calls.len(), 1, "{reply:?}");
            assert_eq!(calls[0].name, "get_weather", "{reply:?}");
            assert_eq!(super::leading_content(reply), None, "{reply:?}");
            for token_len in [1, 2, 3, 7] {
                let (deltas, mut buf) = deltas_for(reply, token_len);
                assert!(
                    deltas.is_empty(),
                    "{reply:?} token_len {token_len}: streamed {deltas:?}"
                );
                assert!(super::parse_untyped(buf.reply_text()).is_some());
                assert_eq!(buf.pending_content(), None, "{reply:?} {token_len}");
            }
        }
        // Prose before the tag is still the reply's.
        let reply = "Checking.\n<tools>\n{\"name\": \"get_weather\", \"arguments\": {}}\n</tools>";
        assert_eq!(super::leading_content(reply), Some("Checking."));
        let (deltas, mut buf) = deltas_for(reply, 2);
        let leftover = buf.pending_content().unwrap_or_default();
        assert_eq!(format!("{}{leftover}", deltas.concat()), "Checking.\n");
    }

    /// Holding a tag back is for one token, not for the reply: markup in an
    /// ordinary answer still streams, and nothing is lost or doubled.
    #[test]
    fn markup_in_an_ordinary_reply_still_streams() {
        for reply in [
            "Use <b>bold</b> for emphasis, and a<b for less-than.",
            "<p>hi</p> then more words after it",
            "Run `ls` and then ``x`` to list.",
        ] {
            for token_len in [1, 2, 3] {
                let (deltas, mut buf) = deltas_for(reply, token_len);
                assert!(deltas.len() > 3, "{reply:?} {token_len}: {deltas:?}");
                assert!(super::parse_untyped(buf.reply_text()).is_none());
                let rest = buf.pending_all().unwrap_or_default();
                assert!(rest.len() <= 3, "{reply:?} {token_len}: held {rest:?}");
                assert_eq!(format!("{}{rest}", deltas.concat()), reply);
            }
        }
    }

    /// Phi-4-mini-instruct is trained by its publisher for function calling and
    /// documents both spellings. Neither parsed: every call it made came back as
    /// raw assistant text with no `tool_calls` field, so an agentic client
    /// executed nothing and saw no error. Reported from the field 2026-09-10,
    /// where the reporter had picked this model precisely as a control.
    #[test]
    fn parses_the_phi4_formats() {
        let expect = |calls: Option<Vec<super::ParsedToolCall>>, label: &str| {
            let calls = calls.unwrap_or_else(|| panic!("{label} did not parse"));
            assert_eq!(calls.len(), 1, "{label}: {calls:?}");
            assert_eq!(calls[0].name, "terminal", "{label}");
            assert_eq!(calls[0].arguments, r#"{"command":"date"}"#, "{label}");
        };
        expect(
            super::parse_untyped(
                r#"functools[{"name": "terminal", "arguments": {"command": "date"}}]"#,
            ),
            "functools",
        );
        expect(
            super::parse_untyped(
                r#"<|tool_calls|>[{"name": "terminal", "arguments": {"command": "date"}}]<|/tool_calls|>"#,
            ),
            "tool_calls tags",
        );
        // Prose after the closing bracket is what the model actually does.
        expect(
            super::parse_untyped(
                r#"functools[{"name": "terminal", "arguments": {"command": "date"}}]
                   I will run that for you."#,
            ),
            "trailing prose",
        );
    }

    /// Two calls in one `functools` array, which is the documented multi-call
    /// shape ("all function calls generated in a single JSON list").
    #[test]
    fn parses_several_phi4_calls_in_one_list() {
        let calls = super::parse_untyped(
            r#"functools[{"name": "a", "arguments": {}}, {"name": "b", "arguments": {"x": 1}}]"#,
        )
        .expect("should parse");
        assert_eq!(calls.len(), 2, "{calls:?}");
        assert_eq!(calls[0].name, "a");
        assert_eq!(calls[1].name, "b");
        assert_ne!(calls[0].id, calls[1].id, "ids must be unique");
    }

    /// The marker must not turn ordinary prose into a tool call, and a truncated
    /// list stays text like every other family's.
    #[test]
    fn a_phi4_marker_alone_is_not_a_tool_call() {
        for text in [
            "The Python functools module provides lru_cache.",
            r#"functools[{"name": "terminal", "arguments": {"command": "da"#,
            "functools[]",
        ] {
            assert_eq!(super::parse_untyped(text), None, "text: {text:?}");
        }
    }

    /// Phi-4's marker sits BEFORE the brace, so the streaming surfaces must
    /// withhold it rather than emit the literal word `functools` as content.
    #[test]
    fn the_phi4_marker_is_never_streamed_as_content() {
        assert_eq!(
            super::leading_content(
                r#"functools[{"name": "terminal", "arguments": {"command": "date"}}]"#
            ),
            None
        );
        assert_eq!(
            super::leading_content(
                r#"Sure.<|tool_calls|>[{"name": "t", "arguments": {}}]<|/tool_calls|>"#
            ),
            Some("Sure.")
        );
    }

    /// A chatty model fences its call and then explains it. Requiring the whole
    /// reply to be one fenced block meant the trailing fence and prose reached the
    /// brace scan, and a call this parser recovers perfectly well on its own came
    /// back as `tool_calls: null` with the JSON visible to the user. Measured on
    /// phi-3.5-mini, 2026-09-11, including the dropped outer brace it really
    /// emitted.
    #[test]
    fn a_fenced_call_followed_by_prose_still_parses() {
        let reply = "```json\n\
             {\"tool_calls\": [{\"name\": \"terminal\", \"arguments\": {\"command\": \"date\"}}]\n\
             ```\n\nCette demande JSON spécifie l'utilisation de la commande `date`.";
        let calls = parse_untyped(reply).expect("a fenced call with prose after it");
        assert_eq!(calls.len(), 1, "{calls:?}");
        assert_eq!(calls[0].name, "terminal");
        assert_eq!(calls[0].arguments, r#"{"command":"date"}"#);
    }

    /// Prose on BOTH sides of the fence. The explanation the model adds is its
    /// content and the wire format carries it beside the call, so it must neither
    /// be dropped nor mistaken for part of the call.
    ///
    /// Uses the wrapped form deliberately: a BARE `{"name", "arguments"}` object
    /// surrounded by prose is NOT accepted, and must not be. `try_llama3` is the
    /// only parser that takes a bare object and it requires the whole text to be
    /// that object — loosening it would turn any reply discussing a JSON value
    /// with a `name` field into a tool call the user never approved, which this
    /// module's whole stance is against.
    #[test]
    fn prose_on_both_sides_of_a_fenced_call_is_handled() {
        let reply = "Voici l'appel :\n```json\n\
             {\"tool_calls\": [{\"name\": \"terminal\", \"arguments\": {\"command\": \"ls\"}}]}\n\
             ```\nCela liste les fichiers.";
        assert_eq!(super::leading_content(reply), Some("Voici l'appel :"));
        let calls = parse_untyped(reply).expect("should parse");
        assert_eq!(calls.len(), 1, "{calls:?}");
        assert_eq!(calls[0].arguments, r#"{"command":"ls"}"#);
    }

    /// The guard the test above relies on: a bare call object mentioned inside
    /// prose stays prose. Inventing a call from a JSON value a model merely talked
    /// about would be worse than showing the text.
    #[test]
    fn a_bare_call_object_inside_prose_is_not_a_tool_call() {
        assert_eq!(
            parse_untyped(r#"The record looks like {"name": "Alice", "arguments": {}}."#),
            None
        );
    }

    /// The reply Qwen2.5-Coder-7B actually produced, verbatim. Found by
    /// `examples/family_conformance.sh` on its first working run: the model used
    /// the tag it was shown its DEFINITIONS in rather than the one it was told to
    /// answer in, and the call came back as text with no `tool_calls` field — so a
    /// client driving that model executed nothing and saw no error.
    #[test]
    fn parses_a_call_in_the_definitions_tag() {
        let reply =
            "<tools>\n{\"name\": \"get_time\", \"arguments\": {\"zone\": \"UTC\"}}\n</tools>";
        let calls = parse_untyped(reply).expect("Qwen2.5-Coder's real reply must parse");
        assert_eq!(calls.len(), 1, "{calls:?}");
        assert_eq!(calls[0].name, "get_time");
        assert_eq!(calls[0].arguments, r#"{"zone":"UTC"}"#);
    }

    /// The reason accepting that tag is safe. A model echoing its tool
    /// DEFINITIONS back nests each name under `function`, and a call requires a
    /// top-level one, so a definition never becomes a call the user never asked
    /// for.
    #[test]
    fn echoed_tool_definitions_are_not_calls() {
        let echo = "<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"get_time\", \
                    \"parameters\": {\"type\": \"object\", \"properties\": {}}}}\n</tools>";
        assert_eq!(parse_untyped(echo), None, "a definition is not a call");
    }

    /// A reply that echoes the definitions AND makes a real call is read from the
    /// real call. The echoed definition carries `parameters` — a schema — which is
    /// what marks it out; a wrapped entry with neither `arguments` nor
    /// `parameters` is an ordinary zero-argument call and is accepted as one.
    #[test]
    fn a_real_call_wins_over_echoed_definitions() {
        let both = "<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"other\", \
                    \"parameters\": {\"type\": \"object\", \"properties\": {\"q\": {\"type\": \"string\"}}}}}\n</tools>\n\
                    <tool_call>\n{\"name\": \"get_time\", \"arguments\": {\"zone\": \"UTC\"}}\n</tool_call>";
        let calls = parse_untyped(both).expect("should parse");
        assert_eq!(calls.len(), 1, "{calls:?}");
        assert_eq!(calls[0].name, "get_time", "the real call, not the echo");
        assert_eq!(calls[0].arguments, r#"{"zone":"UTC"}"#);
    }

    /// The same model, the same request, a different invented tag — because the
    /// PROMPT changed. Once `chat_template::tojson` started emitting
    /// `transformers`' spacing, Qwen2.5-Coder-7B at `temperature: 0` moved from
    /// `<tools>` to `<xml>`. Verified against a baseline binary in both
    /// directions on 2026-09-11, so this is the rendering, not sampling.
    ///
    /// The lesson is why `try_invented_wrapper` is structural: the previous fix
    /// named one tag, and one prompt change later the model picked another.
    #[test]
    fn parses_a_call_the_model_wrapped_in_a_tag_it_invented() {
        let reply = "<xml>\n  {\"name\": \"get_time\", \"arguments\": {\"zone\": \"UTC\"}}\n</xml>";
        let calls = parse_untyped(reply).expect("Qwen2.5-Coder's real reply must parse");
        assert_eq!(calls.len(), 1, "{calls:?}");
        assert_eq!(calls[0].name, "get_time");
        assert_eq!(calls[0].arguments, r#"{"zone":"UTC"}"#);
    }

    /// The wrapper rule takes the WHOLE reply or nothing. Prose around a JSON
    /// object stays prose — loosening that is how a reply discussing a value
    /// with a `name` field becomes a call the user never approved.
    #[test]
    fn an_invented_wrapper_is_only_read_when_it_is_the_whole_reply() {
        for reply in [
            "Sure, here is what I would send:\n<xml>\n{\"name\": \"get_time\", \"arguments\": {}}\n</xml>",
            "<xml>\n{\"name\": \"get_time\", \"arguments\": {}}\n</xml>\nShall I run it?",
            "<xml>\n{\"name\": \"get_time\", \"arguments\": {}}",
            "<xml>\n{\"name\": \"get_time\", \"arguments\": {}}\n</other>",
        ] {
            assert_eq!(
                parse_untyped(reply),
                None,
                "a wrapper that is not the entire reply must not parse: {reply}"
            );
        }
    }

    /// And a definition echoed inside an invented tag is still not a call, for
    /// the same reason it is not inside `<tools>`: the name is nested.
    #[test]
    fn an_invented_wrapper_around_a_definition_is_not_a_call() {
        let echo = "<xml>\n{\"type\": \"function\", \"function\": {\"name\": \"get_time\", \
                    \"parameters\": {\"type\": \"object\", \"properties\": {}}}}\n</xml>";
        assert_eq!(parse_untyped(echo), None, "a definition is not a call");
    }

    /// The shape `format_tool_prompt` requests today: flat, no `id`, no `type`.
    ///
    /// Those two fields were in the request until 2026-09-11 and both were
    /// discarded — `assign_unique_ids` always overwrites the id, and nothing ever
    /// read `type` — so asking for them bought nothing and cost exactly the
    /// delimiter-matching a 4-bit model gets wrong.
    #[test]
    fn parses_the_flat_shape_we_now_prompt_for() {
        let text = r#"{"tool_calls": [{"name": "get_weather", "arguments": {"city": "Paris"}}]}"#;
        let calls = parse_untyped(text).expect("should parse");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments, r#"{"city":"Paris"}"#);
        // The prompt and the parser must not drift apart: what we ask a model for
        // has to be something we can read back.
        assert!(
            format_tool_prompt(&[("get_weather".to_string(), None, None)], false)
                .contains(r#"{"tool_calls": [{"name": "<function_name>", "arguments": {…}}]}"#),
            "the requested shape changed without this test"
        );
    }

    /// The full OpenAI wire shape, which we no longer ask for and must still
    /// accept — plenty of models emit it from pretraining regardless of the prompt.
    #[test]
    fn parses_the_nested_openai_shape_we_no_longer_request() {
        let text = r#"{"tool_calls": [{"id": "call_abc", "type": "function",
            "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}}]}"#;
        let calls = parse_untyped(text).expect("should parse");
        assert_eq!(calls.len(), 1);
        // The model's own id is deliberately discarded — see
        // `ParsedToolCall::id` and `a_models_own_call_id_is_never_used`.
        assert_ne!(calls[0].id, "call_abc");
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments, r#"{"city":"Paris"}"#);
    }

    /// Models wrap JSON in markdown fences constantly; the reported response
    /// even ended in a stray one.
    #[test]
    fn strips_markdown_fences_including_a_stray_trailing_one() {
        let fenced = "```json\n{\"tool_calls\": [{\"function\": \
                      {\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}}]}\n```";
        let calls = parse_untyped(fenced).expect("fenced JSON should parse");
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments, r#"{"city":"Paris"}"#);

        // Unterminated fence — what truncation at max_tokens produces.
        let unterminated = "```\n{\"tool_calls\": [{\"function\": \
                            {\"name\": \"ping\", \"arguments\": {}}}]}";
        assert_eq!(parse_untyped(unterminated).unwrap()[0].name, "ping");
    }

    /// Hermes / Qwen-Instruct — the most common native format in the wild.
    #[test]
    fn parses_hermes_tool_call_tags_including_multiple() {
        let text = "<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}</tool_call>\n\
                    <tool_call>{\"name\": \"get_time\", \"arguments\": {\"tz\": \"UTC\"}}</tool_call>";
        let calls = parse_untyped(text).expect("should parse");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[1].name, "get_time");
        // Synthesised ids must be distinct or clients cannot correlate results.
        assert_ne!(calls[0].id, calls[1].id);
    }

    #[test]
    fn parses_mistral_and_llama3_formats() {
        let mistral = r#"[TOOL_CALLS][{"name": "get_weather", "arguments": {"city": "Paris"}}]"#;
        assert_eq!(parse_untyped(mistral).unwrap()[0].name, "get_weather");

        // Ministral 3's, as its template writes them; Mistral Small 3.2's with a number; and
        // Magistral's first, with nothing between.
        for (first, second) in [
            ("get_weather[ARGS]", "get_time[ARGS]"),
            (
                "get_weather[CALL_ID]a1b2c3d4e[ARGS]",
                "get_time[CALL_ID]a1b2c3d4f[ARGS]",
            ),
            ("get_weather", "get_time"),
        ] {
            let reply = format!(
                "On it.[TOOL_CALLS]{first}{{\"city\": \"Par[is\"}}[TOOL_CALLS]{second}{{\"name\": \"UTC\", \"arguments\": 1}}"
            );
            let calls = parse_untyped(&reply).unwrap();
            let read: Vec<(&str, &str)> = calls
                .iter()
                .map(|c| (c.name.as_str(), c.arguments.as_str()))
                .collect();
            assert_eq!(
                read,
                [
                    ("get_weather", r#"{"city":"Par[is"}"#),
                    ("get_time", r#"{"name":"UTC","arguments":1}"#)
                ],
                "{reply}"
            );
            assert_eq!(super::leading_content(&reply), Some("On it."));
        }
        // Cut off inside its arguments, or words about the marker: no call.
        for no_call in [
            "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Pa",
            "It opens with [TOOL_CALLS], see [1].",
        ] {
            assert!(parse_untyped(no_call).is_none(), "{no_call}");
        }

        // Llama 3.x uses "parameters" rather than "arguments".
        let llama = r#"{"name": "get_weather", "parameters": {"city": "Paris"}}"#;
        let calls = parse_untyped(llama).unwrap();
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments, r#"{"city":"Paris"}"#);

        let tagged =
            "<|python_tag|>{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Paris\"}}";
        assert_eq!(parse_untyped(tagged).unwrap()[0].name, "get_weather");
    }

    /// The tools of the field measurement below, as an agent sends them: an
    /// integer, an optional one, a list, a list of objects behind a `$ref`.
    fn an_agents_tools() -> super::RequestTools {
        let tool = |name: &str, parameters: serde_json::Value| serde_json::json!({"type": "function", "function": {"name": name, "parameters": parameters}});
        super::RequestTools::from_definitions(
            Some(&[
                tool(
                    "search_code",
                    serde_json::json!({"type": "object", "properties": {
                        "pattern": {"type": "string"},
                        "max_results": {"type": "integer"},
                        "whole_words": {"type": "boolean"},
                        "context": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
                        "weight": {"type": "number"},
                        "id": {"type": ["string", "integer"]},
                        "order": {"type": "string", "enum": ["newest", "oldest"]},
                    }}),
                ),
                tool(
                    "create_event",
                    serde_json::json!({"type": "object", "properties": {
                        "title": {"type": "string"},
                        "attendees": {"type": "array", "items": {"type": "string"}},
                        "reminder": {"type": "object", "properties": {"minutes_before": {"type": "integer"}}},
                    }}),
                ),
                tool(
                    "edit_file",
                    serde_json::json!({
                        "type": "object",
                        "properties": {"edits": {"type": "array", "items": {"$ref": "#/$defs/Edit"}}},
                        "$defs": {"Edit": {"type": "object", "properties": {
                            "line": {"type": "integer"}, "text": {"type": "string"},
                        }}},
                    }),
                ),
            ]),
            None,
            false,
        )
    }

    /// Llama 3.2 3B's own replies to an agent's tools (2026-12-23): numbers,
    /// lists and flags written as strings, which the tool's own validation
    /// refuses. Read as the values they spell, wherever the schema allows no
    /// string.
    #[test]
    fn an_argument_written_as_a_string_gets_the_type_its_tool_asks_for() {
        let tools = an_agents_tools();
        let arguments = |text: &str| {
            let calls = super::parse_tool_calls(text, super::CutShort::No, &tools)
                .unwrap()
                .unwrap();
            assert_eq!(calls.len(), 1, "{calls:?}");
            calls[0].arguments.clone()
        };
        assert_eq!(
            arguments(
                r#"{"name": "search_code", "parameters": {"pattern": "class .*Error", "max_results": "50", "whole_words": "true"}}"#
            ),
            r#"{"pattern":"class .*Error","max_results":50,"whole_words":true}"#
        );
        assert_eq!(
            arguments(
                r#"{"name": "create_event", "parameters": {"title": "7", "attendees": "[]", "reminder": {"minutes_before": "60"}}}"#
            ),
            r#"{"title":"7","attendees":[],"reminder":{"minutes_before":60}}"#,
            "a string where the tool wants one stays one"
        );
        // Python's quoting, and the brace the model left out.
        assert_eq!(
            arguments(
                r#"{"name": "create_event", "parameters": {"title": "Design review", "attendees": "['ana@x.org', 'bo@x.org']", "reminder": {"minutes_before": "30"}}"#
            ),
            r#"{"title":"Design review","attendees":["ana@x.org","bo@x.org"],"reminder":{"minutes_before":30}}"#
        );
        // Every format, at any depth, through a definition.
        assert_eq!(
            arguments("<tool_call>\n{\"name\": \"edit_file\", \"arguments\": {\"edits\": \"[{\\\"line\\\": \\\"3\\\", \\\"text\\\": \\\"4\\\"}]\"}}\n</tool_call>"),
            r#"{"edits":[{"line":3,"text":"4"}]}"#
        );
        // An optional number; one that may be either; what spells no value of its type.
        assert_eq!(
            arguments(
                r#"{"name": "search_code", "parameters": {"context": "None", "id": "50", "max_results": "all", "weight": "2"}}"#
            ),
            r#"{"context":null,"id":"50","max_results":"all","weight":2}"#
        );
        assert_eq!(
            arguments(
                r#"{"name": "search_code", "parameters": {"order": "Newest", "pattern": "Newest"}}"#
            ),
            r#"{"order":"newest","pattern":"Newest"}"#
        );
    }

    /// Llama 3 writes several calls one after another; each is a call. Anything
    /// that is none among them, and the reply is the text it was.
    #[test]
    fn llamas_calls_one_after_another_are_all_read() {
        let two = r#"{"name": "a", "parameters": {"x": "1"}}; {"name": "b", "parameters": {}}"#;
        let names = |text: &str| -> Option<Vec<String>> {
            Some(parse_untyped(text)?.into_iter().map(|c| c.name).collect())
        };
        let a_and_b = Some(vec!["a".to_string(), "b".to_string()]);
        assert_eq!(names(two), a_and_b);
        assert_eq!(names(&two.replace("; ", "\n")), a_and_b);
        assert_eq!(names(&format!("<|python_tag|>{two}")), a_and_b);
        assert_eq!(names(&two.replace("; ", "; <|python_tag|>")), a_and_b);
        let calls = parse_untyped(two).unwrap();
        assert_ne!(calls[0].id, calls[1].id);
        assert_eq!(
            names(r#"{"name": "a", "parameters": {}}; {"age": 3}"#),
            None
        );
        assert_eq!(
            names(r#"{"name": "a", "parameters": {}} and then some"#),
            None
        );
    }

    /// Llama 3.1 8B's own replies (2026-12-23): Python's constants in a call,
    /// and two calls that each say they are a function.
    #[test]
    fn a_call_written_with_pythons_constants_is_read() {
        let python = r#"{"name": "run_command", "parameters": {"command": "echo 'it''s'", "timeout_seconds": 120, "background": False}}"#;
        let calls = parse_untyped(python).expect("a call");
        assert_eq!(
            calls[0].arguments,
            r#"{"command":"echo 'it''s'","timeout_seconds":120,"background":false}"#
        );
        let single = parse_untyped("{'name': 'a', 'arguments': {'x': None}}").expect("a call");
        assert_eq!(single[0].arguments, r#"{"x":null}"#);
        let two = r#"{"type": "function", "name": "get_weather", "parameters": {"city": "Rome"}}; {"type": "function", "name": "get_weather", "parameters": {"city": "Cairo"}}"#;
        assert_eq!(parse_untyped(two).expect("two calls").len(), 2);
        // Cut off, it is no call in either spelling.
        assert_eq!(parse_untyped("{'name': 'a', 'arguments': {'x': 'hal"), None);
    }

    /// Truncated output must stay text. Fabricating a call from half an object
    /// would have a client act on arguments the model never finished stating.
    #[test]
    fn truncated_tool_calls_are_refused_not_guessed() {
        // Cut mid-arguments, no closing brace — the reported failure shape.
        let truncated = r#"{"tool_calls": [{"function": {"name": "get_weather", "argum"#;
        assert_eq!(parse_untyped(truncated), None);

        // Hermes block with no closing tag.
        let unclosed = "<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\"";
        assert_eq!(parse_untyped(unclosed), None);
    }

    /// A model rarely emits a bare object — it explains itself first, or adds a
    /// note after. Requiring the WHOLE string to parse meant a correct tool call
    /// was reported as text with the JSON visible to the user (reported live
    /// 2026-07-25 against qwen2.5-coder-7b).
    #[test]
    fn finds_a_tool_call_wrapped_in_prose() {
        let prefixed = "Sure! Here is the tool call:\n\
            {\"tool_calls\": [{\"id\": \"call_1\", \"function\": \
            {\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}}]}";
        let calls = parse_untyped(prefixed).expect("prose-prefixed call should parse");
        assert_eq!(calls[0].name, "get_weather");

        let suffixed = "{\"tool_calls\": [{\"function\": {\"name\": \"ping\", \
            \"arguments\": {}}}]}\n\nI'll call that for you.";
        assert_eq!(parse_untyped(suffixed).unwrap()[0].name, "ping");
    }

    /// A brace inside a string value must not end the object early, or the
    /// extracted substring is invalid JSON and a correct call is dropped.
    #[test]
    fn braces_inside_strings_do_not_end_the_object() {
        let tricky = "Here you go: {\"tool_calls\": [{\"function\": \
            {\"name\": \"echo\", \"arguments\": {\"text\": \"a } brace\"}}}]} done";
        let calls = parse_untyped(tricky).expect("should parse past the inner brace");
        assert_eq!(calls[0].name, "echo");
        assert!(calls[0].arguments.contains("a } brace"));
    }

    /// Phi-4-mini closed a list's entry, its list and then the call and ITS
    /// list with `}]}]}]}`: one `}` short, one `]}` over (3 of 24 calls,
    /// 2026-12-23). Put right, the leftover closes nothing.
    #[test]
    fn closers_left_over_after_a_repair_do_not_lose_the_call() {
        let reply = r#"{"tool_calls": [{"name": "edit_file", "arguments": {"path": "README.md", "edits": [{"old_text": "Helo", "new_text": "Hello"}]}]}]}"#;
        let calls = parse_untyped(reply).expect("the call is whole");
        assert_eq!(calls.len(), 1, "{calls:?}");
        assert_eq!(
            calls[0].arguments,
            r#"{"path":"README.md","edits":[{"old_text":"Helo","new_text":"Hello"}]}"#
        );
        // What was repaired is as it was written, letters past ASCII too.
        let calls = parse_untyped(&reply.replace("Hello", "Café ไทย")).expect("whole");
        assert!(calls[0].arguments.contains("Café ไทย"), "{calls:?}");
    }

    /// Truncation must still be refused even with the looser extraction — an
    /// unbalanced object has no close, so there is nothing safe to act on.
    #[test]
    fn prose_wrapped_but_truncated_is_still_refused() {
        let truncated = "Here is the call: {\"tool_calls\": [{\"function\": \
            {\"name\": \"get_weather\", \"argum";
        assert_eq!(parse_untyped(truncated), None);
    }

    /// A GPU-heavy caller path could pass megabytes of prose; make sure a
    /// no-brace input exits immediately rather than scanning.
    #[test]
    fn text_without_any_object_is_rejected_cheaply() {
        assert_eq!(
            parse_untyped("I will use the tool_call soon, promise"),
            None
        );
    }

    /// A zero-argument tool is legitimate and must not be dropped.
    #[test]
    fn missing_arguments_become_an_empty_object() {
        let text = r#"{"tool_calls": [{"function": {"name": "list_files"}}]}"#;
        let calls = parse_untyped(text).unwrap();
        assert_eq!(calls[0].name, "list_files");
        assert_eq!(calls[0].arguments, "{}");
    }

    /// Some models flatten name/arguments onto the entry instead of nesting
    /// them under "function", even when shown the nested form.
    #[test]
    fn accepts_flattened_entries() {
        let text = r#"{"tool_calls": [{"name": "get_weather", "arguments": {"city": "Paris"}}]}"#;
        let calls = parse_untyped(text).unwrap();
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments, r#"{"city":"Paris"}"#);
    }
}

#[cfg(test)]
mod schema_echo_tests {
    use super::*;

    /// The live failure: `llama-3.2-3b` answered with the schema's own wrapper
    /// around its arguments. The call parsed and looked valid, but the caller
    /// reading `args.city` got nothing.
    #[test]
    fn schema_echo_is_unwrapped() {
        let text = r#"{"tool_calls":[{"id":"call_1","type":"function","function":{"name":"get_weather","arguments":{"properties":{"city":"Paris"}}}}]}"#;
        let calls = parse_untyped(text).expect("should parse");
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments, r#"{"city":"Paris"}"#);
    }

    /// Same echo, but the model serialised the arguments as a string.
    #[test]
    fn schema_echo_is_unwrapped_when_stringified() {
        let text = r#"{"tool_calls":[{"function":{"name":"f","arguments":"{\"properties\":{\"city\":\"Paris\"}}"}}]}"#;
        let calls = parse_untyped(text).expect("should parse");
        assert_eq!(calls[0].arguments, r#"{"city":"Paris"}"#);
    }

    /// Correct arguments must pass through untouched.
    #[test]
    fn correct_arguments_are_left_alone() {
        let text = r#"{"tool_calls":[{"function":{"name":"f","arguments":{"city":"Paris","units":"c"}}}]}"#;
        let calls = parse_untyped(text).expect("should parse");
        let v: serde_json::Value = serde_json::from_str(&calls[0].arguments).unwrap();
        assert_eq!(v["city"], "Paris");
        assert_eq!(v["units"], "c");
    }

    /// Only a LONE wrapper key is unwrapped — an argument that happens to be
    /// called `properties` alongside others is real data.
    #[test]
    fn properties_alongside_other_arguments_is_not_unwrapped() {
        let text = r#"{"tool_calls":[{"function":{"name":"f","arguments":{"properties":{"a":1},"name":"x"}}}]}"#;
        let calls = parse_untyped(text).expect("should parse");
        let v: serde_json::Value = serde_json::from_str(&calls[0].arguments).unwrap();
        assert!(v.get("properties").is_some(), "must not unwrap");
        assert_eq!(v["name"], "x");
    }

    /// A non-object value under `properties` is not a schema echo.
    #[test]
    fn scalar_properties_value_is_not_unwrapped() {
        let text =
            r#"{"tool_calls":[{"function":{"name":"f","arguments":{"properties":"blue"}}}]}"#;
        let calls = parse_untyped(text).expect("should parse");
        assert_eq!(calls[0].arguments, r#"{"properties":"blue"}"#);
    }

    /// The prompt must describe the ARGUMENT shape, and must not hand the model
    /// the word it was copying.
    #[test]
    fn prompt_describes_arguments_not_schema() {
        let tools = vec![(
            "get_weather".to_string(),
            Some("Get current weather".to_string()),
            Some(
                r#"{"type":"object","properties":{"city":{"type":"string","description":"City name"}},"required":["city"]}"#
                    .to_string(),
            ),
        )];
        let p = format_tool_prompt(&tools, false);
        assert!(p.contains(r#"arguments: {"city": <string>}"#), "got:\n{p}");
        assert!(
            p.contains("city (string, required): City name"),
            "got:\n{p}"
        );
        assert!(
            !p.contains(r#""properties":{"city""#),
            "raw schema must not be shown:\n{p}"
        );
    }

    /// What an argument is made of is said at every depth: the fields of a
    /// list's entries, those behind a `$ref` and inside an optional one, and the
    /// values a choice allows. Told only `edits (array, required)`, Mistral 7B
    /// made the names up.
    #[test]
    fn a_nested_argument_is_described_down_to_its_fields_and_choices() {
        let schema = r##"{"type":"object","required":["edits","unit"],
            "properties":{
                "edits":{"type":"array","description":"What to change","items":{"$ref":"#/$defs/Edit"}},
                "unit":{"type":"string","enum":["celsius","fahrenheit"]},
                "reminder":{"anyOf":[{"type":"object","properties":{"minutes":{"type":["integer","null"]}}},{"type":"null"}]},
                "tags":{"type":"array","items":{"type":"string"}}},
            "$defs":{"Edit":{"type":"object","required":["old_text"],"properties":{
                "old_text":{"type":"string"},"inside":{"$ref":"#/$defs/Edit"}}}}}"##;
        let p = format_tool_prompt(
            &[("edit".to_string(), None, Some(schema.to_string()))],
            false,
        );
        for said in [
            r#"arguments: {"edits": [{"old_text": <string>, "inside": {"old_text": <string>, "#,
            r#""unit": <"celsius" or "fahrenheit">, "reminder": {"minutes": <integer or null>}, "tags": [<string>]}"#,
            "\n    edits (array, required): What to change\n      old_text (string, required)\n",
            "\n    unit (\"celsius\" or \"fahrenheit\", required)\n",
            "\n    reminder (object, optional)\n      minutes (integer or null, optional)\n",
        ] {
            assert!(p.contains(said), "missing {said:?} in:\n{p}");
        }
        assert!(p.len() < 2_000, "a definition naming itself ends:\n{p}");
    }

    /// An exotic schema keeps its raw form rather than a lossy paraphrase.
    #[test]
    fn unrenderable_schema_falls_back_to_raw() {
        let tools = vec![(
            "f".to_string(),
            None,
            Some(r##"{"$ref":"#/defs/Thing"}"##.to_string()),
        )];
        let p = format_tool_prompt(&tools, false);
        assert!(p.contains("Parameters: {\"$ref\""), "got:\n{p}");
    }
}

#[cfg(test)]
mod bare_call_tests {
    use super::*;

    /// Models frequently drop the `tool_calls` wrapper and emit the array
    /// element on its own. Refusing it handed the user raw JSON instead of a
    /// tool call (observed live on qwen2.5-0.5b, 2026-07-26).
    #[test]
    fn bare_single_call_object_is_accepted() {
        let text = r#"{"id":"call_weather","type":"function","function":{"name":"get_weather","arguments":{"city":"Paris"}}}"#;
        let calls = parse_untyped(text).expect("bare call should parse");
        assert_eq!(calls.len(), 1);
        assert_ne!(
            calls[0].id, "call_weather",
            "the model's id must be replaced"
        );
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments, r#"{"city":"Paris"}"#);
    }

    /// The wrapper form still works and still wins.
    #[test]
    fn wrapped_form_still_parses() {
        let text = r#"{"tool_calls":[{"function":{"name":"a","arguments":{"x":1}}},{"function":{"name":"b","arguments":{}}}]}"#;
        let calls = parse_untyped(text).expect("wrapped should parse");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "a");
        assert_eq!(calls[1].name, "b");
    }

    /// Truncation stays text — we never invent arguments the user did not
    /// approve. This is the boundary the bare-object support must not cross.
    #[test]
    fn truncated_call_is_still_refused() {
        let text =
            r#"{"tool_calls": [{"id": "c", "type": "function", "function": {"name": "get_weat"#;
        assert!(parse_untyped(text).is_none());
    }

    /// Prose that merely mentions a function must not become a tool call.
    #[test]
    fn prose_with_a_function_word_is_not_a_call() {
        for s in [
            "The function name is stored in the registry.",
            r#"Here is some config: {"function": "enabled"}"#,
            r#"{"function": {"description": "no name field here"}}"#,
        ] {
            assert!(parse_untyped(s).is_none(), "false positive on: {s}");
        }
    }
}

/// `format_tool_prompt` asks for `{"tool_calls": [...]}`. Models comply in
/// shapes that are recognisably that object without being exactly it, and
/// refusing those hands the user raw JSON prose with `finish_reason: stop` —
/// an agentic client then executes nothing and reports no error.
#[cfg(test)]
mod array_wrapped_calls {
    use super::parse_untyped;

    /// Captured verbatim from `qwen2.5-14b-instruct` on 2026-08-31, served
    /// distributed across the swarm: the requested object inside a
    /// one-element array. `qwen2.5-coder-7b` on the identical chat template
    /// does not do this, so it is a per-model habit.
    #[test]
    fn the_requested_object_wrapped_in_an_array_is_still_a_tool_call() {
        let text = r#"[
  {
    "tool_calls": [
      {"id": "call_0", "type": "function",
       "function": {"name": "write",
                    "arguments": {"content": "print(1)", "path": "fizzbuzz.py"}}},
      {"id": "call_1", "type": "function",
       "function": {"name": "bash", "arguments": {"command": "python3 fizzbuzz.py"}}}
    ]
  }
]"#;
        let calls = parse_untyped(text).expect("array-wrapped calls must parse");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "write");
        assert_eq!(calls[1].name, "bash");
        let args: serde_json::Value = serde_json::from_str(&calls[0].arguments).unwrap();
        assert_eq!(args["path"], "fizzbuzz.py");
    }

    /// The wrapper dropped entirely — a bare array of entries.
    #[test]
    fn a_bare_array_of_entries_parses() {
        let text = r#"[{"id":"call_0","type":"function",
                       "function":{"name":"bash","arguments":{"command":"ls"}}}]"#;
        let calls = parse_untyped(text).expect("bare entry array must parse");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "bash");
    }

    /// The control. An array of ordinary JSON must NOT be read as tool calls,
    /// or every model that answers a question about JSON starts "calling
    /// tools". Nothing here yields a string `name`.
    #[test]
    fn an_array_of_ordinary_json_is_not_a_tool_call() {
        assert!(parse_untyped(r#"[{"city":"Paris"},{"city":"Rome"}]"#).is_none());
        assert!(parse_untyped(r#"[1, 2, 3]"#).is_none());
    }
}

#[cfg(test)]
mod tool_choice_tests {
    use super::{calls_allowed, calls_in, parse_tool_calls, RequestTools, ToolChoice};
    use serde_json::json;

    const OFFERED: &[&str] = &["get_weather", "calculator"];

    fn settle(v: serde_json::Value) -> Result<ToolChoice, String> {
        ToolChoice::settle(Some(&v), OFFERED)
    }

    /// **A call the settled choice does not allow is never handed back as a
    /// call** (#595 R1, field report 2026-12-13): a forced `calculator` came
    /// back as `get_weather` on Llama 3.1 and as an invented `weather_api` on
    /// Mistral 7B, each answered 200.
    #[test]
    fn a_call_outside_the_tool_choice_is_never_handed_back() {
        let tools: Vec<serde_json::Value> = OFFERED
            .iter()
            .map(|n| json!({"type": "function", "function": {"name": n}}))
            .collect();
        let reader = |choice: &ToolChoice| {
            RequestTools::from_definitions(
                choice.described(tools.clone()).as_deref(),
                None,
                choice.must_call(),
            )
        };
        let weather = r#"{"name": "get_weather", "parameters": {"city": "Trento"}}"#;
        let invented = r#"[TOOL_CALLS] [{"name": "weather_api", "arguments": {"city": "Trento"}}]"#;
        let sum = r#"{"name": "calculator", "parameters": {"expression": "2+2"}}"#;

        let forced = settle(json!({"type": "function", "function": {"name": "calculator"}}))
            .expect("settles");
        assert!(forced.must_call());
        for (reply, called) in [(weather, "`get_weather`"), (invented, "`weather_api`")] {
            let err =
                parse_tool_calls(reply, super::CutShort::No, &reader(&forced)).expect_err(reply);
            assert!(matches!(
                err,
                crate::error::SwarmError::ToolChoiceNotFollowed(_)
            ));
            let said = err.to_string();
            assert!(
                said.contains(called) && said.contains("`calculator`"),
                "{said}"
            );
        }
        let calls = parse_tool_calls(sum, super::CutShort::No, &reader(&forced))
            .unwrap()
            .expect("a call");
        assert_eq!(calls[0].name, "calculator");

        // `required` allows any tool offered, never one no one offered.
        let required = settle(json!("required")).expect("settles");
        assert!(
            parse_tool_calls(weather, super::CutShort::No, &reader(&required))
                .unwrap()
                .is_some()
        );
        assert!(parse_tool_calls(invented, super::CutShort::No, &reader(&required)).is_err());

        // Under `auto` a call no one offered is the text the model wrote.
        let auto = ToolChoice::Auto;
        assert!(!auto.must_call());
        assert!(
            parse_tool_calls(invented, super::CutShort::No, &reader(&auto))
                .unwrap()
                .is_none()
        );
        assert!(
            parse_tool_calls(weather, super::CutShort::No, &reader(&auto))
                .unwrap()
                .is_some()
        );
    }

    /// A local model only learns about its tools from the prompt, so "none"
    /// has to mean "do not describe them" — there is nowhere else to enforce
    /// it. Measured on llama-3.2-3b before the field was read: `tool_choice:
    /// "none"` produced a tool call every time.
    #[test]
    fn none_describes_no_tool_in_either_spelling() {
        for v in [json!("none"), json!({"type": "none"})] {
            let choice = settle(v).unwrap();
            assert_eq!(choice, ToolChoice::None);
            assert!(!choice.offers("get_weather"));
        }
        assert_eq!(
            ToolChoice::None.described(vec![
                json!({"type": "function", "function": {"name": "get_weather"}})
            ]),
            None
        );
    }

    /// A named function — in chat's, the Responses API's and Anthropic's
    /// spellings — describes ONLY that tool, so the model cannot call the other
    /// (field report 2026-12-12, #595: `calculator` forced, `get_weather`
    /// called on three families).
    #[test]
    fn a_named_function_is_the_only_tool_described_in_every_spelling() {
        for v in [
            json!({"type": "function", "function": {"name": "calculator"}}),
            json!({"type": "function", "name": "calculator"}),
            json!({"type": "tool", "name": "calculator"}),
            json!({"type": "allowed_tools", "allowed_tools": {"mode": "required", "tools": [{"type": "function", "function": {"name": "calculator"}}]}}),
            json!({"type": "allowed_tools", "mode": "required", "tools": [{"type": "function", "name": "calculator"}]}),
        ] {
            let choice = settle(v.clone()).unwrap();
            assert!(choice.offers("calculator"), "{v}");
            assert!(!choice.offers("get_weather"), "{v}");
            let kept = choice
                .described(vec![
                    json!({"type": "function", "function": {"name": "get_weather"}}),
                    json!({"type": "function", "function": {"name": "calculator"}}),
                ])
                .unwrap();
            assert_eq!(kept.len(), 1, "{v}");
            assert_eq!(kept[0]["function"]["name"], "calculator", "{v}");
        }
    }

    /// Everything that leaves every tool described: "auto", "required",
    /// Anthropic's "any", and an absent choice.
    #[test]
    fn auto_and_required_describe_every_tool() {
        for v in [
            json!("auto"),
            json!("required"),
            json!({"type": "auto"}),
            json!({"type": "any"}),
        ] {
            let choice = settle(v.clone()).unwrap();
            assert!(
                choice.offers("get_weather") && choice.offers("calculator"),
                "{v}"
            );
        }
        assert_eq!(ToolChoice::settle(None, OFFERED).unwrap(), ToolChoice::Auto);
    }

    /// Applied or refused by name, never accepted and dropped: an unknown
    /// string, an unknown type, a name no tool carries, a call asked for with
    /// no tools, a malformed allowed list.
    #[test]
    fn a_choice_that_cannot_be_held_is_refused_naming_the_field() {
        for v in [
            json!("sometimes"),
            json!(42),
            json!({"type": "banana"}),
            json!({"type": "function", "function": {"name": "does_not_exist"}}),
            json!({"type": "function"}),
            json!({"type": "allowed_tools", "allowed_tools": {"mode": "sometimes", "tools": []}}),
            json!({"type": "allowed_tools", "allowed_tools": {"mode": "required", "tools": []}}),
        ] {
            let err = settle(v.clone()).expect_err(&v.to_string());
            assert!(err.contains("tool_choice"), "{v}: {err}");
        }
        for v in [
            json!("required"),
            json!({"type": "any"}),
            json!({"type": "tool", "name": "x"}),
        ] {
            let err = ToolChoice::settle(Some(&v), &[]).expect_err(&v.to_string());
            assert!(err.contains("offers no tools"), "{v}: {err}");
        }
        // Held trivially without tools.
        for v in [json!("auto"), json!("none")] {
            assert!(ToolChoice::settle(Some(&v), &[]).is_ok(), "{v}");
        }
    }

    /// `parallel_tool_calls: false` (or Anthropic's `disable_parallel_tool_use`)
    /// leaves a reply ONE call, its first — red with the cap in
    /// `parse_tool_calls` removed (field report: two parallel calls either way).
    #[test]
    fn parallel_calls_off_leaves_the_first_call() {
        let reply = r#"<tool_call>
{"name": "get_weather", "arguments": {"city": "Trento"}}
</tool_call>
<tool_call>
{"name": "get_weather", "arguments": {"city": "Rome"}}
</tool_call>"#;
        let tools = [json!({"type": "function", "function": {"name": "get_weather"}})];
        let any = RequestTools::from_definitions(Some(&tools), None, false);
        assert_eq!(calls_in(reply, super::CutShort::No, &any).unwrap().len(), 2);
        let one = calls_allowed(Some(&json!(false)), None, None).unwrap();
        assert_eq!(one, Some(1));
        let calls = calls_in(
            reply,
            super::CutShort::No,
            &RequestTools::from_definitions(Some(&tools), one, false),
        )
        .unwrap();
        assert_eq!(calls.len(), 1);
        assert!(calls[0].arguments.contains("Trento"));
        assert_eq!(
            calls_allowed(
                None,
                Some(&json!({"type": "auto", "disable_parallel_tool_use": true})),
                None
            )
            .unwrap(),
            Some(1)
        );
        assert_eq!(calls_allowed(Some(&json!(true)), None, None).unwrap(), None);
        assert!(calls_allowed(Some(&json!("no")), None, None).is_err());
        assert_eq!(calls_allowed(None, None, Some(&json!(3))).unwrap(), Some(3));
        assert_eq!(
            calls_allowed(Some(&json!(false)), None, Some(&json!(3))).unwrap(),
            Some(1)
        );
        assert!(calls_allowed(None, None, Some(&json!(-1))).is_err());
        assert!(calls_allowed(None, None, Some(&json!(0))).is_err());
    }
}

#[cfg(test)]
mod streaming_reasoning_tests {
    use super::{
        scratchpads_in_order, split_unfinished_reasoning, ReasoningOut, StreamingToolText,
    };
    use crate::inference::{PromptOpened, PromptOpenedSlot, REASONING_BLOCKS};

    /// Run a reply through the buffer with tool detection ON — the shape these
    /// tests have always used.
    fn stream(chunks: &[&str]) -> (String, StreamingToolText) {
        stream_with(chunks, true)
    }

    /// Run a reply through the buffer with tool detection either way.
    ///
    /// **`detect_tools` must not change what the reasoning filter does.** That
    /// is the whole point of report #032: the four streaming surfaces called
    /// `push` only when the request carried `tools`, so an ordinary chat
    /// message — nearly all real traffic — never reached the filter at all and
    /// streamed the model's `<think>` scratchpad to the user as the answer.
    /// Every test below runs both ways.
    fn stream_with(chunks: &[&str], detect_tools: bool) -> (String, StreamingToolText) {
        let (out, _, b) = stream_in(chunks, detect_tools, ReasoningOut::Withheld);
        (out, b)
    }

    /// Run a reply through the buffer the way `push_and_send` does: content
    /// from `push`, then the scratchpad from `take_reasoning`. Returns the two
    /// streams separately, before the end-of-stream flush.
    fn stream_in(
        chunks: &[&str],
        detect_tools: bool,
        mode: ReasoningOut,
    ) -> (String, Vec<String>, StreamingToolText) {
        stream_opened(chunks, detect_tools, mode, PromptOpened::Nothing)
    }

    /// [`stream_in`] for a reply whose prompt said `opened` (#392).
    fn stream_opened(
        chunks: &[&str],
        detect_tools: bool,
        mode: ReasoningOut,
        opened: PromptOpened,
    ) -> (String, Vec<String>, StreamingToolText) {
        let mut b = StreamingToolText::new(
            super::RequestTools::untyped(detect_tools),
            mode,
            PromptOpenedSlot::known(opened),
            &[],
        );
        let mut out = String::new();
        let mut reasoning = Vec::new();
        for c in chunks {
            let content = b.push(c);
            if let Some(r) = b.take_reasoning() {
                reasoning.push(r);
            }
            if let Some(s) = content {
                out.push_str(&s);
            }
        }
        (out, reasoning, b)
    }

    /// The whole reply as the client would receive it: the deltas, plus the
    /// end-of-stream flush every streaming surface runs.
    fn streamed_reply(chunks: &[&str], detect_tools: bool) -> String {
        streamed_reply_in(chunks, detect_tools, ReasoningOut::Withheld).0
    }

    /// Content and reasoning as the client receives them, flush included —
    /// the order `emit_openai_tool_calls` runs it in (no tool call here).
    fn streamed_reply_in(
        chunks: &[&str],
        detect_tools: bool,
        mode: ReasoningOut,
    ) -> (String, String) {
        streamed_reply_opened(chunks, detect_tools, mode, PromptOpened::Nothing)
    }

    /// [`streamed_reply_in`] for a reply whose prompt said `opened` (#392).
    fn streamed_reply_opened(
        chunks: &[&str],
        detect_tools: bool,
        mode: ReasoningOut,
        opened: PromptOpened,
    ) -> (String, String) {
        let (out, mut reasoning, mut b) = stream_opened(chunks, detect_tools, mode, opened);
        if let Some(r) = b.finish_reasoning(false) {
            reasoning.push(r);
        }
        (
            out + &b.pending_all().unwrap_or_default(),
            reasoning.concat(),
        )
    }

    /// Hunyuan 1.8B's own reply to a tool it was given (llama.cpp, 2027-01-02): one call, no
    /// tag of any kind beside it, streamed or not. Two of them, and an argument named as a
    /// call's name is; a name with no fenced object under it is no call.
    #[test]
    fn hunyuans_calls_are_read_by_the_name_on_their_line() {
        use super::{content_prefix_len, CutShort, RequestTools};
        let call = |name: &str, given: &str| {
            format!("<tool_call>{name}\n```json\n{given}\n```</tool_call>")
        };
        let weather = call("get_weather", r#"{"city": "Lisbon", "unit": "celsius"}"#);
        let person = call("find", r#"{"name": "Ada", "arguments": {"deep": true}}"#);
        let wrapped =
            |calls: &str| format!("<answer>\n<tool_calls>\n{calls}\n</tool_calls>\n</answer>");
        for (calls, want) in [
            (weather.clone(), vec!["get_weather"]),
            (format!("{weather}\n{person}"), vec!["get_weather", "find"]),
        ] {
            let reply = format!("<think>\nI call it.\n</think>\n{}", wrapped(&calls));
            let mut whole = reply.clone();
            let finished = crate::inference::finalize_reply_text(
                &mut whole,
                &[],
                PromptOpened::Answer,
                crate::inference::ReplyEnded::Otherwise,
            );
            assert_eq!(finished.reasoning.as_deref(), Some("I call it."));
            let read = super::calls_in(&whole, CutShort::No, &RequestTools::untyped(true)).unwrap();
            let names: Vec<&str> = read.iter().map(|c| c.name.as_str()).collect();
            assert_eq!(names, want);
            assert_eq!(
                content_prefix_len(&whole),
                0,
                "no text beside the calls: {whole:?}"
            );
            if let Some(found) = read.get(1) {
                let given: serde_json::Value = serde_json::from_str(&found.arguments).unwrap();
                assert_eq!(given["name"], "Ada", "the argument, not the call");
            }
            let bits: Vec<String> = reply.chars().map(String::from).collect();
            let bits: Vec<&str> = bits.iter().map(String::as_str).collect();
            let (out, _, _) =
                stream_opened(&bits, true, ReasoningOut::Withheld, PromptOpened::Answer);
            assert_eq!(out, "", "nothing goes out in front of a call");
        }
        // A sentence about Mistral's format does not hide the call behind it.
        let call = r#"<tool_call>{"name": "find", "arguments": {}}</tool_call>"#;
        for told in [
            "[TOOL_CALLS]name[ARGS] then JSON",
            "[TOOL_CALLS]name[CALL_ID] and so on",
        ] {
            let text = format!("Mistral writes {told}.\n{call}");
            let read = super::calls_in(&text, CutShort::No, &RequestTools::untyped(true)).unwrap();
            assert_eq!(read[0].name, "find", "{told}");
        }
        let prose = "<tool_call>get_weather</tool_call> is how a call would open.";
        assert!(super::calls_in(prose, CutShort::No, &RequestTools::untyped(true)).is_none());
    }

    /// Gemma 4 thinks in a channel (#282). After a tool's answer its template
    /// opens no turn, and the 12B opens an EMPTY thought channel itself — this
    /// is its reply, greedy under llama.cpp master, token by token. Streamed
    /// before the fix, the channel's markers led the answer.
    #[test]
    fn gemma_4s_thought_channel_is_streamed_as_reasoning_not_reply() {
        let empty = [
            "<|channel>",
            "thought",
            "\n",
            "<channel|>",
            "The",
            " current weather in Paris is 14°C with light rain.",
        ];
        let thinking = [
            "<|channel>",
            "thought",
            "\nThe user wants nonstop",
            " flights.\n",
            "<channel|>",
            "Here are the options.",
        ];
        for detect_tools in [true, false] {
            let (reply, reasoning) =
                streamed_reply_in(&empty, detect_tools, ReasoningOut::Separate);
            assert_eq!(
                reply,
                "The current weather in Paris is 14°C with light rain."
            );
            assert_eq!(reasoning, "");
            let (reply, reasoning) =
                streamed_reply_in(&thinking, detect_tools, ReasoningOut::Separate);
            assert_eq!(reply, "Here are the options.");
            assert_eq!(reasoning, "The user wants nonstop flights.");
            // The unstreamed finaliser agrees.
            let mut whole = thinking.concat();
            crate::inference::take_leading_reasoning_block(&mut whole);
            assert_eq!(whole, reply);
        }
        // Cut off inside the channel: reasoning, never the answer.
        let (content, unfinished) =
            split_unfinished_reasoning("<|channel>thought\nStill weighing".into());
        assert_eq!(
            (content.as_str(), unfinished.as_deref()),
            ("", Some("Still weighing"))
        );
    }

    /// The same 12B with thinking on: it thinks — braces and all — closes the
    /// channel and calls straight after. The scratchpad is reasoning, the call
    /// is the call, and nothing is content, streamed or not.
    #[test]
    fn gemma_4_thinking_then_calling_yields_reasoning_and_one_call() {
        let reply = concat!(
            "<|channel>thought\nThe user is looking for nonstop flights to Tokyo for 2 adults.\n\n",
            "- `filters`: `{\"max_price\": 900, \"nonstop\": true}`\n\n",
            "I will call the `search_flights` tool with these parameters.<channel|>",
            "<|tool_call>call:search_flights{dates:[<|\"|>2026-11-03<|\"|>,<|\"|>2026-11-04<|\"|>],",
            "destination:<|\"|>Tokyo<|\"|>,filters:{max_price:900,nonstop:true},passengers:2}<tool_call|>",
        );
        let chars: Vec<char> = reply.chars().collect();
        let tokens: Vec<String> = chars.chunks(5).map(|c| c.iter().collect()).collect();
        let tokens: Vec<&str> = tokens.iter().map(String::as_str).collect();
        let (content, mut reasoning, mut b) = stream_in(&tokens, true, ReasoningOut::Separate);
        let calls = super::parse_untyped(b.reply_text()).expect("the call parses");
        if let Some(r) = b.finish_reasoning(true) {
            reasoning.push(r);
        }
        let content = content + &b.pending_content().unwrap_or_default();
        assert_eq!(content, "");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "search_flights");
        let reasoning = reasoning.concat();
        assert!(
            reasoning.starts_with("The user is looking"),
            "{reasoning:?}"
        );
        assert!(
            reasoning.ends_with("with these parameters."),
            "{reasoning:?}"
        );
        // Unstreamed: the finaliser drops the channel, the call parses, and no
        // content is left beside it.
        let mut whole = reply.to_string();
        let _ = crate::inference::finalize_reply_text(
            &mut whole,
            &[],
            crate::inference::PromptOpened::Nothing,
            crate::inference::ReplyEnded::Otherwise,
        );
        assert_eq!(super::parse_untyped(&whole).map(|c| c.len()), Some(1));
        assert_eq!(super::leading_content(&whole), None);
    }

    /// **Report #031: one whitespace-only first chunk disabled the filter for
    /// the whole reply.**
    ///
    /// `undecidable` required `!rest.is_empty()`, so a first token that trims
    /// to nothing was read as the strongest possible evidence AGAINST a
    /// `<think>` block, when it is the weakest — nothing decisive has been seen
    /// yet. `Reasoning::Absent` latched on zero non-whitespace characters and
    /// short-circuits every later call, so the entire scratchpad streamed to
    /// the user as the answer.
    ///
    /// A leading space as a standalone chunk is ordinary, not exotic: BPE
    /// tokenizers decode a word-boundary marker to a literal space, so it is
    /// how a great many replies begin. Confirmed in the field on qwen3-1.7b
    /// through the dashboard chat.
    ///
    /// Every existing test in this module starts its stream with the literal
    /// `"<think>"`, which is exactly the case that works.
    #[test]
    fn a_leading_whitespace_token_does_not_disable_the_reasoning_filter() {
        for lead in [" ", "\n", "\n\n", "  ", "\t"] {
            let (out, mut b) = stream(&[
                lead,
                "<think>",
                "\nOkay, the user said ciao.\n",
                "</think>",
                "\n\n",
                "Ciao! Come stai?",
            ]);
            let all = out + &b.pending_all().unwrap_or_default();
            assert!(
                !all.contains("<think>") && !all.contains("Okay, the user said"),
                "lead {lead:?}: the scratchpad reached the user — {all:?}"
            );
            assert!(
                all.contains("Ciao! Come stai?"),
                "lead {lead:?}: the answer must still arrive — {all:?}"
            );
        }
    }

    /// **The property both paths exist to provide: the same reply gives the
    /// same content whether or not the client asked to stream it.**
    ///
    /// Stated in the doc comment of `a_reasoning_preamble_is_not_streamed` and
    /// asserted nowhere, so the two implementations were free to diverge — and
    /// did, on the one input neither test used. Asserting the equivalence
    /// rather than each side separately is what makes a new shape of input
    /// cover both at once.
    ///
    /// Run under both verdicts of the prompt (#392): a reply that starts
    /// INSIDE the scratchpad because its template opened it must come out the
    /// same both ways too, and so must one whose prompt opened nothing.
    #[test]
    fn streamed_and_unstreamed_replies_strip_the_same_scratchpad() {
        let opened_by_the_reply: &[&[&str]] = &[
            &[" ", "<think>", "\nthinking\n", "</think>", "\n\n", "Ciao!"],
            &["<think>", "\nthinking\n", "</think>", "\n\n", "Ciao!"],
            &["\n\n", "<think>a</think>", "\n", "Answer"],
            &[" ", "Just an answer"],
            &["<thi", "nking about it"],
            &["<think>", "never closed"],
            // Closed, and nothing after it: the reply ended on its `</think>`.
            &["<think>", "Done.", "</think>"],
            &["<think>", "Done.", "</think>", "\n\n"],
            // A SentencePiece reply's first token decodes to " The" (#103).
            &[" The", " capital", " is Paris."],
            &[" ", " ", "Two spaces first"],
            &["\n", " Mixed opening"],
            &[" ", "\n"],
            // Another family's control markers, split the way a byte-level
            // decode hands them out (#623): scrubbed alike, streamed or not.
            // Phi-4-mini's `|im_end|>` that lost its `<` (field report
            // 2026-12-18), the transposed terminator seen on a Llama 3.2
            // (2026-07-25), a run of `>`, and a marker cut off at the end.
            &["OK", "\n|im", "_end|", ">\n"],
            &["The ocean", "<|im_end", ">|", " is vast."],
            &["Hi", "<|", "eot_id|>", " there"],
            &["Hi<|im_end|", ">>", ">", " there"],
            &["<|im_start|>", "assistant\n", "Hello"],
            &["Cut off <|end"],
            &["Cut off <|im_e"],
            &["A |", "user|>", "B |user", "s| C"],
            // Pipes and angle brackets that are no marker stay.
            &["a |", "| b", " and x <", " y"],
            &["| col |", " other |\n", "|---|"],
            &["<|custom", "_marker|> kept"],
            // The scrubber's terminator run takes the `|` that opens the next
            // marker: the stream must split only where it starts afresh.
            &["<|end|>", "|user|>", "Hi"],
        ];
        // Qwen 3.5's template ends its prompt `<think>\n`: the reply starts
        // mid-thought (#392).
        let opened_by_the_prompt: &[&[&str]] = &[
            &[
                "Thinking",
                " Process:\n\n",
                "1. 17 × 3 = 51.\n",
                "</think>",
                "\n\n",
                "51",
            ],
            &["\n", "weighing it", "</think>\n\n", "Answer"],
            &["</think>", "\n\n", "Straight to it"],
            &["weighing", "</think>"],
            &["Still", " thinking"],
            &[" ", "\n"],
            &[],
        ];
        // gpt-oss's harmony turn (#390): channels, every marker split the way
        // a byte-level decode hands them out, and a reply that ignored its
        // format.
        let harmony: &[&[&str]] = &[
            &[
                "<|channel|>",
                "analysis",
                "<|message|>",
                "The user",
                " greets.",
                "<|end|>",
                "<|start|>",
                "assistant",
                "<|channel|>",
                "final",
                "<|message|>",
                "Hello",
                "!",
            ],
            &["<|channel|>final<|message|>", "Just", " this."],
            &["<|channel|>analysis<|message|>", "Cut off mid", " thought"],
            &["<|channel|>analysis<|message|>Done.<|end|>"],
            &[
                "<|channel|>commentary<|message|>Let me check.<|end|>",
                "<|start|>assistant<|channel|>final<|message|>It is 4.",
            ],
            &[
                "<|chan",
                "nel|>analysis<|mess",
                "age|>A<|e",
                "nd|><|start|>assistant<|channel|>final<|message|>B",
            ],
            // Inkling's, which opens its own turn.
            &[
                "<|message_model|>",
                "<|content_thinking|>",
                "The user",
                " greets.",
                "<|end_message|>",
                "<|message_model|>",
                "<|content_text|>",
                "Hello",
                "!",
                "<|end_message|>",
            ],
            &["<|message_model|><|content_text|>Just", " this.<|end_mess"],
            &["Plain", " text."],
            &[" ", "\n"],
            &[],
        ];
        // Hunyuan's: everything behind the scratchpad inside `<answer>` tags.
        let answers: &[&[&str]] = &[
            &[
                "<think>",
                "\nhm\n",
                "</think>",
                "\n",
                "<answer>",
                "\n",
                "Hi",
                ".",
                "\n",
                "</answer>",
            ],
            &[
                "<think>\n\n</think>\n<ans",
                "wer>\nIt is 1 <",
                " 2.\n</ans",
                "wer>",
            ],
            &["<answer>", "\nCut sho"],
            &["<think>\nnever closed"],
            &["Plain", " text, no tags."],
            &["\n", "<answer>\n", "</answer>"],
        ];
        let think = PromptOpened::Inside(REASONING_BLOCKS[0]);
        let cases = opened_by_the_reply
            .iter()
            .map(|c| (PromptOpened::Nothing, *c))
            .chain(opened_by_the_prompt.iter().map(|c| (think, *c)))
            .chain(harmony.iter().map(|c| (PromptOpened::Harmony, *c)))
            .chain(answers.iter().map(|c| (PromptOpened::Answer, *c)));
        for (opened, chunks) in cases {
            // The reference is the non-streamed finaliser itself, not one step
            // of it: comparing against the reasoning step alone let the opening
            // whitespace differ between the two halves unnoticed.
            let mut whole: String = chunks.concat();
            let closed = crate::inference::finalize_reply_text(
                &mut whole,
                &[],
                opened,
                crate::inference::ReplyEnded::Otherwise,
            )
            .reasoning;

            // Both surfaces' non-streamed content is the finaliser's text less a
            // scratchpad the reply ended inside (`split_unfinished_reasoning`:
            // `build_chat_completion_response`, and Anthropic's
            // `messages_response_body` since #587).
            let (content, unfinished) = split_unfinished_reasoning(whole.clone());

            // BOTH ways round. A reply's content must not depend on whether the
            // caller asked to stream it, and it must not depend on whether the
            // caller happened to pass `tools` either — the second half is
            // report #032, where it did.
            for detect_tools in [true, false] {
                assert_eq!(
                    streamed_reply_opened(chunks, detect_tools, ReasoningOut::Withheld, opened).0,
                    content,
                    "streamed (detect_tools={detect_tools}) and non-streamed \
                     disagree on {chunks:?}, prompt {opened:?}"
                );
            }

            // And the surface with a reasoning field: the scratchpad must agree
            // too, closed or not — the closed one was dropped from every
            // non-streamed reply (#141).
            let scratchpad = scratchpads_in_order(closed, unfinished).unwrap_or_default();
            for detect_tools in [true, false] {
                let (streamed, reasoning) =
                    streamed_reply_opened(chunks, detect_tools, ReasoningOut::Separate, opened);
                assert_eq!(
                    streamed, content,
                    "Separate (detect_tools={detect_tools}): content disagrees on {chunks:?}, \
                     prompt {opened:?}"
                );
                assert_eq!(
                    reasoning, scratchpad,
                    "Separate (detect_tools={detect_tools}): the scratchpad disagrees on \
                     {chunks:?}, prompt {opened:?}"
                );
            }
        }
    }

    /// The reply a client receives for `chunks` from a generator that applied
    /// `stops` and ended as `ended`: the deltas, then the flush every surface
    /// runs — `reply_ended` first, as both flush helpers call it (#542).
    fn streamed_with_stops(
        chunks: &[&str],
        callers_stops: &[&str],
        ended: crate::inference::ReplyEnded<'_>,
        detect_tools: bool,
    ) -> String {
        let stops: Vec<String> = callers_stops.iter().map(|s| s.to_string()).collect();
        let mut b = StreamingToolText::new(
            super::RequestTools::untyped(detect_tools),
            ReasoningOut::Separate,
            PromptOpenedSlot::default(),
            &stops,
        );
        let mut out = String::new();
        for c in chunks {
            if let Some(s) = b.push(c) {
                out.push_str(&s);
            }
        }
        b.reply_ended(ended);
        assert!(
            b.parsed_calls(super::CutShort::No).expect("read").is_none(),
            "no call in {chunks:?}"
        );
        out + &b.pending_all().unwrap_or_default()
    }

    /// **#542: a reply's ending does not depend on whether it was streamed.**
    /// A generator withholds only the token that COMPLETES a stop, so a stop
    /// decoded in pieces reached a streamed caller as its first pieces (`2, `
    /// for a caller's `"2, 3"`, live on Llama 3.2 3B, 2026-12-04) while the
    /// unstreamed finaliser trimmed them — and trimmed the start of ANY stop at
    /// ANY ending, so a reply cut off by its budget on `<` lost it unstreamed
    /// (`"3 "`) and kept it streamed (`"3 <"`). The stream now holds the start
    /// of a stop back and drops it only where that stop ended the reply; the
    /// finaliser trims only then. Each case is checked against the finaliser
    /// itself, in both `detect_tools` modes.
    #[test]
    fn streamed_and_unstreamed_replies_end_alike_at_a_stop_and_at_a_cut() {
        use crate::inference::ReplyEnded::{AtStop, Otherwise};
        let template = ["[INST]", "</s>", "<|im_end|>", "<|eot_id|>"];
        // (pieces, the caller's stops, how generation ended, the reply)
        let cases: [(&[&str], &[&str], crate::inference::ReplyEnded<'_>, &str); 7] = [
            // A caller's stop decoded as `2`, `,`, ` 3`: ` 3` was withheld.
            (
                &["x = [1, ", "2", ","],
                &["2, 3"],
                AtStop("2, 3"),
                "x = [1, ",
            ),
            // Cut off by the budget on the start of a template stop: kept.
            (&["3", " <"], &[], Otherwise, "3 <"),
            (
                &["self.probs.extend", "(["],
                &[],
                Otherwise,
                "self.probs.extend([",
            ),
            // A template stop in pieces, the last withheld.
            (
                &["Hello", "<|im_", "end|"],
                &[],
                AtStop("<|im_end|>"),
                "Hello",
            ),
            // A caller's stop in another script.
            (&["回答", "\n"], &["\n用户"], AtStop("\n用户"), "回答"),
            // Another stop ended it: the start of `[INST]` is the model's.
            (&["a", " ["], &["\n\n"], AtStop("\n\n"), "a ["),
            // Held back mid-reply, then the reply went on: nothing lost.
            (&["a <", "b> c"], &[], Otherwise, "a <b> c"),
        ];
        for (chunks, callers, ended, want) in cases {
            let mut stops: Vec<String> = callers.iter().map(|s| s.to_string()).collect();
            stops.extend(template.iter().map(|s| s.to_string()));
            let mut whole: String = chunks.concat();
            let _ = crate::inference::finalize_reply_text(
                &mut whole,
                &stops,
                PromptOpened::Nothing,
                ended,
            );
            assert_eq!(whole, want, "unstreamed {chunks:?} ended {ended:?}");
            for detect_tools in [false, true] {
                assert_eq!(
                    streamed_with_stops(chunks, callers, ended, detect_tools),
                    want,
                    "streamed {chunks:?} ended {ended:?} (detect_tools={detect_tools})"
                );
            }
        }
    }

    /// The start of a stop is held back WHILE it streams — not merely trimmed
    /// at the end, which would be too late: what went out cannot be taken back.
    #[test]
    fn the_start_of_a_stop_is_not_sent_before_the_reply_ends() {
        let mut b = StreamingToolText::new(
            super::RequestTools::untyped(false),
            ReasoningOut::Separate,
            PromptOpenedSlot::default(),
            &["2, 3".to_string()],
        );
        assert_eq!(b.push("x = [1, ").as_deref(), Some("x = [1, "));
        assert_eq!(b.push("2"), None, "`2` could start `2, 3`");
        assert_eq!(b.push(","), None, "`2,` could start `2, 3`");
        assert_eq!(
            b.push("x").as_deref(),
            Some("2,x"),
            "released once it cannot"
        );
        assert_eq!(
            b.push(" <"),
            Some(" ".to_string()),
            "`<` could start a template's stop"
        );
    }

    /// A caller's stop is arbitrary text, and one can end in the reasoning
    /// opener's last characters: held back over the WHOLE text, its start
    /// reached behind the scratchpad's own start and the streamed reasoning's
    /// slice began past its end — a panic in the stream's task.
    #[test]
    fn a_callers_stop_ending_inside_the_reasoning_opener_does_not_panic() {
        let mut b = StreamingToolText::new(
            super::RequestTools::untyped(true),
            ReasoningOut::Separate,
            PromptOpenedSlot::default(),
            &["k>x".to_string()],
        );
        assert_eq!(b.push("<think>"), None);
        assert_eq!(b.take_reasoning(), None);
        assert_eq!(b.push("plan"), None);
        assert_eq!(b.take_reasoning().as_deref(), Some("plan"));
    }

    /// **#392: Qwen 3.5's template opens the scratchpad in the PROMPT** — its
    /// generation prompt ends `<think>\n`, so the reply starts mid-thought with
    /// no tag of its own. Seen on the network's Qwen3.5-4B, v0.3.266 and main
    /// alike: "What is 17 times 3?" streamed "Thinking Process: …" as the
    /// answer, `reasoning_content` empty. Told what the prompt opened, the
    /// buffer reads the reply from inside the block: the scratchpad goes to
    /// its field, the answer alone is content — on the surface with no field,
    /// the answer alone as well.
    #[test]
    fn a_reply_its_prompt_opened_inside_the_scratchpad_streams_the_answer_alone() {
        let reply = [
            "Thinking",
            " Process:\n\n",
            "1. 17 × 3 = 51.\n",
            "</think>",
            "\n\n",
            "51",
        ];
        let think = PromptOpened::Inside(REASONING_BLOCKS[0]);
        for detect_tools in [true, false] {
            let (content, reasoning) =
                streamed_reply_opened(&reply, detect_tools, ReasoningOut::Separate, think);
            assert_eq!(content, "51", "detect_tools={detect_tools}");
            assert_eq!(reasoning, "Thinking Process:\n\n1. 17 × 3 = 51.");
            let (withheld, _) =
                streamed_reply_opened(&reply, detect_tools, ReasoningOut::Withheld, think);
            assert_eq!(withheld, "51", "detect_tools={detect_tools}");
        }
        // Gemma 4's thought channel, opened the same way.
        let channel = PromptOpened::Inside(REASONING_BLOCKS[1]);
        let (content, reasoning) = streamed_reply_opened(
            &["\nweighing it", "<channel|>", "Answer"],
            false,
            ReasoningOut::Separate,
            channel,
        );
        assert_eq!(
            (content.as_str(), reasoning.as_str()),
            ("Answer", "weighing it")
        );
    }

    /// **Field report 2026-09-28: a reasoning model's stream was silent until
    /// its block closed** — qwen3-1.7b sent ONE content chunk thinking against
    /// 50 with `/no_think`. With a field for it, the scratchpad streams as it
    /// is written, a chunk per token, and the answer still streams after it.
    #[test]
    fn the_scratchpad_streams_as_it_is_written_when_the_surface_has_a_field() {
        for detect_tools in [true, false] {
            let (out, reasoning, _) = stream_in(
                &[
                    "<think>",
                    "\n",
                    "Okay",
                    ", the user",
                    " wants a count",
                    ".\n",
                    "</think>",
                    "\n\n",
                    "One",
                    ", two",
                ],
                detect_tools,
                ReasoningOut::Separate,
            );
            assert_eq!(
                reasoning,
                ["Okay", ", the user", " wants a count", "."],
                "detect_tools={detect_tools}: a delta per token, opening and \
                 closing whitespace dropped"
            );
            assert_eq!(out, "One, two", "the answer streams after it, unchanged");
        }
    }

    /// The control for the test above: on the surface WITHOUT a field nothing
    /// changes — the scratchpad is withheld and never handed out.
    #[test]
    fn a_withheld_scratchpad_is_never_handed_out() {
        let (out, reasoning, mut b) = stream_in(
            &["<think>", "hmm", "</think>", "\n\n", "OK"],
            false,
            ReasoningOut::Withheld,
        );
        assert!(reasoning.is_empty());
        assert_eq!(b.finish_reasoning(false), None);
        assert_eq!(out, "OK");
    }

    /// `</think>` arrives a token at a time. Its first half must not reach the
    /// reasoning stream as text, and a `<` that turns out NOT to start it must
    /// not be lost either.
    #[test]
    fn a_closer_split_across_tokens_does_not_leak_into_the_reasoning() {
        let (out, reasoning, _) = stream_in(
            &["<think>", "a < b", " so", "</th", "ink>", "\n\n", "Yes"],
            false,
            ReasoningOut::Separate,
        );
        assert_eq!(reasoning.concat(), "a < b so");
        assert_eq!(out, "Yes");
    }

    /// **The report's second symptom: at a small `max_tokens` the whole budget
    /// goes inside the block, and the stream ended with the scratchpad as ONE
    /// content chunk.** Streamed with a field, it arrives as reasoning while it
    /// is written, and the end of the stream releases no content — the same
    /// shape llama.cpp's server gives (`finish_reason: length`, content empty).
    #[test]
    fn a_reply_cut_off_inside_its_scratchpad_is_reasoning_not_the_answer() {
        let (out, mut reasoning, mut b) = stream_in(
            &["<think>", "\nCounting", " from one", " to twenty", "</th"],
            false,
            ReasoningOut::Separate,
        );
        assert_eq!(out, "", "nothing may stream as content");
        if let Some(r) = b.finish_reasoning(false) {
            reasoning.push(r);
        }
        assert_eq!(
            reasoning.concat(),
            "Counting from one to twenty</th",
            "the held-back tail goes out at the end: nothing more can close it"
        );
        assert_eq!(
            b.pending_all(),
            None,
            "and it is not released again as content"
        );
    }

    /// Qwen3 can go from `<think>` straight to a tool call without closing the
    /// block. At the end, the scratchpad stops where the call begins — the rule
    /// `leading_content` applies to the non-streamed reply.
    #[test]
    fn an_unclosed_scratchpad_ended_by_a_call_stops_where_the_call_begins() {
        let chunks = [
            "<think>",
            "I should run date",
            "\n<tool",
            "_call>",
            "\n{\"name\": \"t\"}",
        ];
        let (_, mut reasoning, mut b) = stream_in(&chunks, true, ReasoningOut::Separate);
        if let Some(r) = b.finish_reasoning(true) {
            reasoning.push(r);
        }
        assert_eq!(
            reasoning.concat(),
            "I should run date",
            "not a byte of the call"
        );

        // The control: with no tools asked for, `<tool_call>` is only text,
        // and the scratchpad is all of it.
        let (_, mut reasoning, mut b) = stream_in(&chunks, false, ReasoningOut::Separate);
        if let Some(r) = b.finish_reasoning(false) {
            reasoning.push(r);
        }
        assert_eq!(
            reasoning.concat(),
            "I should run date\n<tool_call>\n{\"name\": \"t\"}"
        );
    }

    /// **With tools requested, a brace inside the scratchpad held the whole
    /// answer back to the end of the stream.** The tool-call search ran over the
    /// entire text, scratchpad included, so the `{` it found there sat behind
    /// everything already released and nothing after it could go out. A model
    /// thinking about code writes braces constantly, and every agentic client
    /// sends `tools`. Both modes: this is the content stream, not the reasoning.
    #[test]
    fn a_brace_in_a_closed_scratchpad_does_not_hold_the_answer_back() {
        for mode in [ReasoningOut::Withheld, ReasoningOut::Separate] {
            let (out, _, _) = stream_in(
                &[
                    "<think>",
                    "use a map {k: v}",
                    "</think>",
                    "\n\n",
                    "The ",
                    "answer",
                ],
                true,
                mode,
            );
            assert_eq!(
                out, "The answer",
                "{mode:?}: the answer must stream as it arrives"
            );
        }
    }

    /// A call sketched INSIDE a closed scratchpad is not a call. The
    /// non-streamed reply is parsed after the finaliser removed the block, so
    /// the streamed one must not find it either, or the same reply answers
    /// `tool_calls` streamed and `stop` not.
    #[test]
    fn a_call_sketched_in_a_closed_scratchpad_is_not_a_call() {
        let (_, _, b) = stream_in(
            &[
                "<think>",
                "maybe {\"name\": \"f\", \"arguments\": {}}",
                "</think>",
                "\n\n",
                "No tool needed.",
            ],
            true,
            ReasoningOut::Separate,
        );
        assert!(super::parse_untyped(b.reply_text()).is_none());

        // The control: the same JSON AFTER the block is a call.
        let (_, _, b) = stream_in(
            &[
                "<think>",
                "hmm",
                "</think>",
                "\n\n",
                "{\"name\": \"f\", \"arguments\": {}}",
            ],
            true,
            ReasoningOut::Separate,
        );
        assert!(super::parse_untyped(b.reply_text()).is_some());
    }

    /// A block CLOSED by `</think>` is thinking to its end, even if the model
    /// wrote a call's markup inside it while planning — the hold at a framed
    /// marker applies only while the block is open.
    #[test]
    fn a_closed_scratchpad_is_released_whole_even_if_it_mentions_a_call() {
        let (out, reasoning, _) = stream_in(
            &["<think>", "use <tool_call> next", "</think>", "\n\n", "OK"],
            true,
            ReasoningOut::Separate,
        );
        assert_eq!(reasoning.concat(), "use <tool_call> next");
        assert_eq!(out, "OK");
    }

    /// The non-streamed half. A reply that ended inside its scratchpad moves
    /// it to the reasoning field; every other reply is untouched.
    #[test]
    fn only_an_unfinished_scratchpad_is_split_out_of_a_finished_reply() {
        assert_eq!(
            split_unfinished_reasoning("<think>\nstill going ".into()),
            (String::new(), Some("still going".into()))
        );
        assert_eq!(
            split_unfinished_reasoning(" <think>".into()),
            (String::new(), None),
            "an empty scratchpad is no reasoning, and no answer"
        );
        for kept in [
            "Paris.",
            "<think>closed</think> but the finaliser would have removed it",
            "I <think> therefore",
            "",
        ] {
            assert_eq!(
                split_unfinished_reasoning(kept.into()),
                (kept.to_string(), None)
            );
        }
    }

    /// **Report #032: the reasoning filter only ran for requests carrying
    /// `tools`.** All four streaming surfaces wrapped `push` in
    /// `if tools_requested`, so a plain chat message went out raw. Reproduced
    /// on v0.3.179 against qwen3-1.7b: the same prompt leaked `<think>` without
    /// `tools` and was clean with them.
    ///
    /// The tests that shipped with the #031 fix could not have caught it —
    /// every one of them called `push` directly, which is exactly what
    /// production did *only* on the branch that was not taken.
    #[test]
    fn the_scratchpad_is_stripped_whether_or_not_tools_were_requested() {
        let chunks = &[
            "<think>",
            "\nOkay, the user said ciao.\n",
            "</think>",
            "\n\n",
            "Ciao!",
        ];
        assert_eq!(streamed_reply(chunks, true), "Ciao!");
        assert_eq!(
            streamed_reply(chunks, false),
            "Ciao!",
            "a request with no tools must still lose the scratchpad"
        );
    }

    /// The other half of the same change: without tools there is nothing to
    /// hold text back FOR, so ordinary prose must still arrive token by token
    /// rather than in one lump at the end. A filter that fixed #032 by
    /// buffering the whole reply would pass the test above and destroy
    /// streaming.
    #[test]
    fn an_ordinary_reply_without_tools_still_streams_token_by_token() {
        let (deltas, mut b) = stream_with(&["Ciao", "! ", "Come", " stai", "?"], false);
        assert_eq!(deltas, "Ciao! Come stai?", "nothing may be withheld");
        assert!(
            b.pending_all().is_none(),
            "nothing may be left for the flush"
        );

        // And text that merely LOOKS like the start of a call is not withheld
        // when no tools were asked for.
        let (deltas, _) = stream_with(&["{\"name\"", ": \"x\"}"], false);
        assert_eq!(deltas, "{\"name\": \"x\"}");
    }

    /// The control: text after a leading whitespace token that is NOT followed
    /// by a preamble must still stream, and must not be withheld for ever.
    /// Without this the fix above passes on code that simply never decides.
    ///
    /// The opening whitespace itself is dropped, exactly as the non-streamed
    /// finaliser drops it (`REPLY_LEADING_WHITESPACE`, #103): a SentencePiece
    /// model's first token decodes to " The".
    #[test]
    fn a_leading_whitespace_token_before_ordinary_text_still_streams() {
        let (out, mut b) = stream(&[" ", "Ciao", "!"]);
        assert_eq!(
            out, "Ciao!",
            "released as it arrives, not held for the flush"
        );
        assert!(b.pending_all().is_none());

        // And a reply that is nothing BUT whitespace is not held for ever: the
        // flush every streaming surface runs at the end finds nothing to show,
        // which is what the non-streamed reply says too.
        let (out, mut b) = stream(&[" ", "\n"]);
        assert_eq!(out + &b.pending_all().unwrap_or_default(), "");
    }

    /// A reasoning model's scratchpad must not stream to the user as the reply.
    /// The non-streaming paths already remove it, and the same request must not
    /// give different content depending on `stream`.
    #[test]
    fn a_reasoning_preamble_is_not_streamed() {
        let (out, mut b) = stream(&["<think>", "\nweighing it up\n", "</think>", "\n\n", "OK"]);
        assert_eq!(out, "OK");
        assert_eq!(b.pending_all(), None, "and nothing is left over");
    }

    /// The answer streams normally once the block closes — it is not held to
    /// the end.
    #[test]
    fn the_answer_still_streams_token_by_token() {
        let mut b = StreamingToolText::new(
            super::RequestTools::untyped(true),
            ReasoningOut::Withheld,
            crate::inference::PromptOpenedSlot::default(),
            &[],
        );
        for c in ["<think>", "hmm", "</think>", "\n\n"] {
            assert_eq!(b.push(c), None, "nothing escapes while reasoning");
        }
        assert_eq!(b.push("The ").as_deref(), Some("The "));
        assert_eq!(b.push("answer").as_deref(), Some("answer"));
    }

    /// An ordinary reply is released as it arrives — the check must not hold
    /// content back waiting for a block that never comes.
    #[test]
    fn an_ordinary_reply_is_not_delayed() {
        let mut b = StreamingToolText::new(
            super::RequestTools::untyped(true),
            ReasoningOut::Separate,
            crate::inference::PromptOpenedSlot::default(),
            &[],
        );
        assert_eq!(b.push("Hello").as_deref(), Some("Hello"));
        assert_eq!(b.push(" there").as_deref(), Some(" there"));
    }

    /// A reply that merely STARTS with `<` is withheld only until it is clear
    /// it is not `<think>`, then released whole.
    #[test]
    fn a_leading_angle_bracket_is_released_once_it_cannot_be_a_preamble() {
        let (out, _) = stream(&["<", "p>hi</p>"]);
        assert_eq!(out, "<p>hi</p>");
    }

    /// A reply cut off mid-reasoning is a scratchpad, not a reply (#587): the
    /// end of the stream does not release it as text, as the non-streamed reply
    /// does not (`split_unfinished_reasoning`). Where the surface carries a
    /// scratchpad (`Separate`), it already went out as reasoning, so nothing is
    /// lost.
    #[test]
    fn an_unterminated_block_is_withheld_at_the_end_like_a_closed_one() {
        let (out, mut b) = stream(&["<think>", "still going when the budget ran out"]);
        assert_eq!(out, "", "nothing streamed while it looked like reasoning");
        assert_eq!(b.pending_all(), None, "nor at the end, as the reply");

        let (out, reasoning, mut b) = stream_in(
            &["<think>", "still going when the budget ran out"],
            true,
            ReasoningOut::Separate,
        );
        assert_eq!(out, "");
        assert_eq!(b.pending_all(), None);
        assert_eq!(
            reasoning.concat(),
            "still going when the budget ran out",
            "the scratchpad went out as reasoning"
        );
    }

    /// Tool-call withholding still works on the far side of a preamble.
    #[test]
    fn a_tool_call_after_reasoning_is_still_withheld() {
        let (out, _) = stream(&[
            "<think>",
            "pick a tool",
            "</think>",
            "\n\n",
            "Sure. ",
            "<tool_call>",
            "{\"name\":\"f\"}",
        ]);
        assert_eq!(out, "Sure. ", "the marker and after it stay withheld");
    }
}

#[cfg(test)]
mod qwen3_native_framing {
    use super::parse_untyped;

    /// The exact framing Qwen3's own template asks the model for, now that the
    /// template is actually rendered (2026-09-10). Rendering native framing and
    /// then failing to read it back would produce a reply that looks like
    /// prose containing XML, so the round trip is pinned rather than assumed.
    #[test]
    fn a_qwen3_native_tool_call_parses() {
        let reply = "<tool_call>\n{\"name\": \"terminal\", \"arguments\": {\"command\": \"date\"}}\n</tool_call>";
        let calls = parse_untyped(reply).expect("Qwen3's own framing must parse");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "terminal");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&calls[0].arguments).unwrap()["command"],
            "date"
        );
    }

    /// Two calls in one reply — Qwen3's template invites "one or more".
    #[test]
    fn two_qwen3_native_tool_calls_parse() {
        let reply = "<tool_call>\n{\"name\": \"a\", \"arguments\": {}}\n</tool_call>\n\
                     <tool_call>\n{\"name\": \"b\", \"arguments\": {}}\n</tool_call>";
        let calls = parse_untyped(reply).expect("both calls must parse");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "a");
        assert_eq!(calls[1].name, "b");
        assert_ne!(calls[0].id, calls[1].id, "ids must be unique");
    }
}

#[cfg(test)]
mod leading_content_tests {
    use super::leading_content;

    /// The observed failure: Qwen3 opens a reasoning block and goes straight to
    /// the call without closing it, so a bare `<think>` was handed back to the
    /// client beside a perfectly good tool call.
    #[test]
    fn an_unclosed_reasoning_block_ended_by_a_call_is_not_content() {
        let reply = "<think>\n{\"name\": \"terminal\", \"arguments\": {}}";
        assert_eq!(leading_content(reply), None);
    }

    /// Scratchpad prose with no closing tag goes with it — the call is where
    /// the thinking stopped, which is the thing `take_leading_reasoning_block`
    /// cannot know on its own.
    #[test]
    fn unclosed_scratchpad_prose_goes_too() {
        let reply =
            "<think>I should run date to find out\n<tool_call>\n{\"name\": \"t\"}\n</tool_call>";
        assert_eq!(leading_content(reply), None);
    }

    /// A CLOSED block is somebody else's job — `finalize_reply_text` has
    /// already removed it — and whatever follows is ordinary content.
    #[test]
    fn content_after_a_closed_block_is_kept() {
        let reply =
            "<think>hmm</think>\nLet me check that.\n<tool_call>\n{\"name\": \"t\"}\n</tool_call>";
        assert_eq!(
            leading_content(reply),
            Some("<think>hmm</think>\nLet me check that.")
        );
    }

    /// Ordinary prose before a call is kept — dropping it was its own bug, and
    /// OpenAI's wire format carries content and tool_calls together.
    #[test]
    fn prose_before_a_call_is_still_kept() {
        let reply = "Let me check that.\n<tool_call>\n{\"name\": \"t\"}\n</tool_call>";
        assert_eq!(leading_content(reply), Some("Let me check that."));
    }

    #[test]
    fn nothing_before_the_call_is_none() {
        assert_eq!(
            leading_content("<tool_call>\n{\"name\": \"t\"}\n</tool_call>"),
            None
        );
    }

    /// The bracket of an array-wrapped call is the call's, not content —
    /// `content: "["` was returned beside xlam-2-3b-fc-r's call (2026-10-04).
    #[test]
    fn the_bracket_of_an_array_wrapped_call_is_not_content() {
        for reply in [
            "[{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}]",
            "[\n  {\"name\": \"get_weather\", \"arguments\": {}}\n]",
            "```json\n[{\"name\": \"get_weather\", \"arguments\": {}}]\n```",
        ] {
            assert!(
                super::parse_untyped(reply).is_some(),
                "{reply:?} must parse"
            );
            assert_eq!(leading_content(reply), None, "{reply:?}");
        }
        let reply = "Checking the weather.\n[{\"name\": \"get_weather\", \"arguments\": {}}]";
        assert_eq!(leading_content(reply), Some("Checking the weather."));
    }
}

#[cfg(test)]
mod qwen_xml_tests {
    use super::{calls_in, ParsedToolCall, ReasoningOut, RequestTools, StreamingToolText};
    use serde_json::{json, Value};

    /// A weather tool with a string, an integer, a boolean and an object.
    fn weather_tools() -> RequestTools {
        RequestTools::from_definitions(
            Some(&[json!({
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "days": {"type": "integer"},
                            "metric": {"type": "boolean"},
                            "where": {"type": "object"},
                            "note": {"type": ["string", "null"]},
                            "code": {"type": "string"}
                        },
                        "required": ["city"]
                    }
                }
            })]),
            None,
            false,
        )
    }

    fn arguments(call: &ParsedToolCall) -> Value {
        serde_json::from_str(&call.arguments).expect("arguments are JSON")
    }

    /// Qwen2.5-Coder-7B's replies to an agent's tools on the live node
    /// (2026-12-23): the call as an element of its own, its arguments in an
    /// attribute. Four of ten reached the client as text.
    #[test]
    fn a_call_written_as_a_function_element_is_read_on_and_off_a_stream() {
        let tools = weather_tools();
        for reply in [
            "```xml\n<function name=\"get_weather\" arguments='{\"city\": \"Paris\", \"days\": \"3\"}' />\n```",
            "```xml\n<function name=\"get_weather\" arguments='{\"city\": \"Paris\", \"days\": 3}'}\n```",
            "```xml\n<response>\n  <function name=\"get_weather\" arguments='{\"city\": \"Paris\", \"days\": 3}' />\n</response>\n```",
            "<function name=\"get_weather\">\n{\"city\": \"Paris\", \"days\": 3}\n</function>",
        ] {
            let calls = calls_in(reply, super::CutShort::No, &tools).unwrap_or_else(|| panic!("no call in {reply}"));
            assert_eq!(calls.len(), 1, "{reply}");
            assert_eq!(calls[0].name, "get_weather");
            assert_eq!(arguments(&calls[0]), json!({"city": "Paris", "days": 3}), "{reply}");

            // Nothing of it is shown as the reply's text, whole or streamed.
            assert_eq!(super::leading_content(reply), None, "{reply}");
            let mut stream = StreamingToolText::new(
                tools.clone(),
                ReasoningOut::Separate,
                Default::default(),
                &[],
            );
            for piece in reply.split_inclusive([' ', '<', '\n']) {
                assert_eq!(stream.push(piece), None, "{piece:?} of {reply}");
            }
        }
        let two = "<function name=\"get_weather\" arguments='{\"city\": \"Rome\"}' />\n<function name=\"get_weather\" arguments='{\"city\": \"Oslo\"}' />";
        assert_eq!(
            calls_in(two, super::CutShort::No, &tools)
                .expect("both")
                .len(),
            2
        );
        for not_a_call in [
            // Another tool's name, a call cut off, and prose about the form.
            "<function name=\"send_mail\" arguments='{\"to\": \"a\"}' />",
            "<function name=\"get_weather\" arguments='{\"city\": \"Pa",
            "Write <function name=\"get_weather\"> and then its arguments.",
        ] {
            assert!(
                calls_in(not_a_call, super::CutShort::No, &tools).is_none(),
                "{not_a_call}"
            );
        }
    }

    /// The reply Qwen3.5-4B wrote on the live node (v0.3.266, 2026-11-01) to
    /// "What is the weather in Paris right now? Use the tool." — its template
    /// asks for this format, and the reply reached the client as text.
    #[test]
    fn the_call_qwen35_wrote_is_a_call() {
        let reply = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>";
        let calls = calls_in(reply, super::CutShort::No, &weather_tools()).expect("a call");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(arguments(&calls[0]), json!({"city": "Paris"}));
    }

    /// Prose that names the marker before a real call does not hide the call:
    /// the prose's `<function=…>` is no call, and its search ends at the real
    /// call's `</function>` (found by the pre-release review of 0.3.268).
    #[test]
    fn prose_naming_the_marker_does_not_hide_the_call_after_it() {
        let reply = "Tools are called with <function=NAME> blocks.\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>";
        let calls = calls_in(reply, super::CutShort::No, &weather_tools())
            .expect("the call after the prose");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(arguments(&calls[0]), json!({"city": "Paris"}));
    }

    /// Each argument is typed by its schema, as llama.cpp types it: a string
    /// stays text even when it reads as a number, an integer and a boolean
    /// (Python's spelling too) are values, an object is JSON, a string-or-null
    /// takes `null`, and a value's own lines and indentation are kept.
    #[test]
    fn an_argument_is_what_its_schema_says_it_is() {
        let reply = "<tool_call>\n<function=get_weather>\n\
            <parameter=city>\n42\n</parameter>\n\
            <parameter=days>\n3\n</parameter>\n\
            <parameter=metric>\nTrue\n</parameter>\n\
            <parameter=where>\n{\"lat\": 48.8, \"name\": \"Paris\"}\n</parameter>\n\
            <parameter=note>\nnull\n</parameter>\n\
            <parameter=code>\ndef f():\n    return 1\n\n</parameter>\n\
            </function>\n</tool_call>";
        let calls = calls_in(reply, super::CutShort::No, &weather_tools()).expect("a call");
        assert_eq!(
            arguments(&calls[0]),
            json!({
                "city": "42",
                "days": 3,
                "metric": true,
                "where": {"lat": 48.8, "name": "Paris"},
                "note": null,
                "code": "def f():\n    return 1\n"
            })
        );
        // The order written is the order sent.
        assert!(calls[0].arguments.starts_with(r#"{"city""#));
    }

    /// An argument the request gives no schema for is the text as written.
    #[test]
    fn an_argument_with_no_schema_is_text() {
        let reply = "<tool_call>\n<function=get_weather>\n<parameter=hours>\n6\n</parameter>\n</function>\n</tool_call>";
        let calls = calls_in(reply, super::CutShort::No, &weather_tools()).expect("a call");
        assert_eq!(arguments(&calls[0]), json!({"hours": "6"}));
    }

    #[test]
    fn two_calls_are_two_calls_with_their_own_ids() {
        let reply = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>\n\
            <tool_call>\n<function=get_weather>\n<parameter=city>\nLyon\n</parameter>\n</function>\n</tool_call>";
        let calls = calls_in(reply, super::CutShort::No, &weather_tools()).expect("calls");
        assert_eq!(calls.len(), 2);
        assert_eq!(arguments(&calls[1]), json!({"city": "Lyon"}));
        assert_ne!(calls[0].id, calls[1].id);
    }

    /// Qwen3-Coder sometimes leaves out `<tool_call>`: a bare function is a
    /// call for a tool the request defines, never for a name it does not.
    #[test]
    fn a_bare_function_is_a_call_only_for_a_defined_tool() {
        let bare = "<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>";
        assert!(calls_in(bare, super::CutShort::No, &weather_tools()).is_some());
        let other = "<function=delete_all>\n<parameter=x>\n1\n</parameter>\n</function>";
        assert!(calls_in(other, super::CutShort::No, &weather_tools()).is_none());
    }

    /// A call cut off before `</function>`, or a body holding prose, is not a
    /// call — nothing is invented.
    #[test]
    fn a_cut_off_or_malformed_call_is_text() {
        let tools = weather_tools();
        let cut = "<tool_call>\n<function=get_weather>\n<parameter=city>\nPar";
        assert!(calls_in(cut, super::CutShort::No, &tools).is_none());
        let unclosed = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</function>";
        assert!(calls_in(unclosed, super::CutShort::No, &tools).is_none());
        let prose =
            "<tool_call>\n<function=get_weather>\nI think Paris.\n</function>\n</tool_call>";
        assert!(calls_in(prose, super::CutShort::No, &tools).is_none());
    }

    /// An argument that is itself JSON with a `"name"` is the argument, not a
    /// call in another format.
    #[test]
    fn a_json_argument_naming_something_stays_an_argument() {
        let reply = "<tool_call>\n<function=get_weather>\n<parameter=where>\n{\"name\": \"x\", \"arguments\": {}}\n</parameter>\n</function>\n</tool_call>";
        let calls = calls_in(reply, super::CutShort::No, &weather_tools()).expect("a call");
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(
            arguments(&calls[0]),
            json!({"where": {"name": "x", "arguments": {}}})
        );
    }

    /// **gpt-oss (#390): a streamed harmony reply** sends its analysis channel
    /// as reasoning and its final channel as content, never a marker; a call
    /// (` to=functions.NAME`, ended by the `<|call|>` stop token) is held back
    /// and read against the request's schemas like any other.
    #[test]
    fn a_streamed_harmony_reply_splits_into_reasoning_answer_and_calls() {
        let harmony = crate::inference::PromptOpened::Harmony;
        let mut buf = StreamingToolText::new(
            RequestTools::untyped(false),
            ReasoningOut::Separate,
            crate::inference::PromptOpenedSlot::known(harmony),
            &[],
        );
        let (mut out, mut thought) = (String::new(), String::new());
        for piece in [
            "<|channel|>analysis<|message|>",
            "Greeting",
            ".",
            "<|end|><|start|>assistant<|channel|>final<|message|>",
            "Hi",
            " there.",
        ] {
            out.push_str(&buf.push(piece).unwrap_or_default());
            thought.push_str(&buf.take_reasoning().unwrap_or_default());
        }
        assert!(buf
            .parsed_calls(super::CutShort::No)
            .expect("read")
            .is_none());
        thought.push_str(&buf.finish_reasoning(false).unwrap_or_default());
        out.push_str(&buf.pending_all().unwrap_or_default());
        assert_eq!((out.as_str(), thought.as_str()), ("Hi there.", "Greeting."));

        let reply = "<|channel|>analysis<|message|>Need the forecast.<|end|>\
                     <|start|>assistant<|channel|>commentary to=functions.get_weather \
                     <|constrain|>json<|message|>{\"days\":2}";
        let mut buf = StreamingToolText::new(
            weather_tools(),
            ReasoningOut::Separate,
            crate::inference::PromptOpenedSlot::known(harmony),
            &[],
        );
        let (mut out, mut thought) = (String::new(), String::new());
        let chars: Vec<char> = reply.chars().collect();
        for chunk in chars.chunks(3) {
            if let Some(safe) = buf.push(&chunk.iter().collect::<String>()) {
                out.push_str(&safe);
            }
            thought.push_str(&buf.take_reasoning().unwrap_or_default());
        }
        let calls = buf
            .parsed_calls(super::CutShort::No)
            .expect("read")
            .expect("a call");
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(arguments(&calls[0]), json!({"days": 2}));
        thought.push_str(&buf.finish_reasoning(true).unwrap_or_default());
        assert_eq!(thought, "Need the forecast.");
        assert_eq!(out + &buf.pending_content().unwrap_or_default(), "");
    }

    /// Streamed: the prose before the call goes out, the call is held back,
    /// and the finished reply is read against the request's schemas.
    #[test]
    fn a_streamed_call_is_held_back_and_typed() {
        let reply =
            "Checking.\n<function=get_weather>\n<parameter=days>\n2\n</parameter>\n</function>";
        let mut buf = StreamingToolText::new(
            weather_tools(),
            ReasoningOut::Separate,
            crate::inference::PromptOpenedSlot::default(),
            &[],
        );
        let mut out = String::new();
        let chars: Vec<char> = reply.chars().collect();
        for chunk in chars.chunks(3) {
            if let Some(safe) = buf.push(&chunk.iter().collect::<String>()) {
                out.push_str(&safe);
            }
        }
        assert!(out.starts_with("Checking."), "{out:?}");
        assert!(!out.contains("<function"), "{out:?}");
        let calls = buf
            .parsed_calls(super::CutShort::No)
            .expect("read")
            .expect("a call");
        assert_eq!(arguments(&calls[0]), json!({"days": 2}));
    }

    /// The definitions are read in OpenAI's shape and the bare one; none, or
    /// an empty list, asks for no call.
    #[test]
    fn the_definitions_say_whether_a_reply_is_searched() {
        let bare = RequestTools::from_definitions(
            Some(&[json!({
                "name": "f", "parameters": {"properties": {"n": {"type": "integer"}}}
            })]),
            None,
            false,
        );
        assert!(bare.requested());
        assert_eq!(
            bare.argument_schema("f", "n"),
            Some(&json!({"type": "integer"}))
        );
        assert!(!RequestTools::from_definitions(None, None, false).requested());
        assert!(!RequestTools::from_definitions(Some(&[]), None, false).requested());
        let reply =
            "<tool_call>\n<function=f>\n<parameter=n>\n1\n</parameter>\n</function>\n</tool_call>";
        let mut buf = StreamingToolText::new(
            RequestTools::from_definitions(None, None, false),
            ReasoningOut::Separate,
            crate::inference::PromptOpenedSlot::default(),
            &[],
        );
        let _ = buf.push(reply);
        assert!(buf
            .parsed_calls(super::CutShort::No)
            .expect("read")
            .is_none());
    }
}
