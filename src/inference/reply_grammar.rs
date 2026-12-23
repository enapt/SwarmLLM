//! A reply held to the JSON its caller asked for (#336) — OpenAI's
//! `response_format` (`json_object`, `json_schema`) and the Responses API's
//! `text.format`.
//!
//! Before every draw the tokens that cannot continue the reply as JSON the
//! schema accepts are set to −∞, so the reply is that JSON by construction,
//! not by asking nicely. The engine is llguidance (MIT), the one behind vLLM's
//! `guidance` backend, SGLang's `llguidance` grammar backend and llama.cpp's
//! `%llguidance` grammars: an Earley parser over a lexer of derivative-based
//! regexes, which computes a 128k-token mask in tens of microseconds and needs
//! no per-schema precompilation step.
//!
//! Three parts, one for each place a decision is made:
//! - [`settle_json_object`] / [`settle_json_schema`], at the API door: the
//!   caller's format → the exact schema a worker compiles, or a 400. It is
//!   compiled there, against a one-byte-per-token vocabulary, so a schema the
//!   engine refuses is refused before the reply starts — a compile error is a
//!   property of the grammar, never of the vocabulary.
//! - [`GrammarVocab`], once per loaded model (`SplitModel::grammar_vocab`):
//!   each vocabulary entry as the bytes a reply would show for it, control
//!   tokens marked as never text.
//! - [`HeldReply`], once per request: asked before every draw
//!   ([`HeldReply::mask`]), told every token drawn ([`HeldReply::took`]).
//!
//! Where it is held (this first step): every draw a worker on THIS node makes
//! for a reply it runs whole — the API's fast path and the router's local
//! segment, streamed or not, batched or not (`model_worker`). A split, a whole
//! model handed to a peer and the in-process executor still only ASK for JSON
//! (`ChatCompletionRequest::to_internal_messages`), as everything did before;
//! FUTURE_WORK #336 carries what remains.

use std::sync::{Arc, LazyLock};

use llguidance::api::TopLevelGrammar;
use llguidance::toktrie::{ApproximateTokEnv, TokEnv, TokRxInfo, TokTrie};
use llguidance::{Matcher, ParserFactory};
use serde_json::{json, Value};

use crate::error::SwarmError;
pub use crate::types::ReplyGrammar;

/// The layout a held reply is written in: one line, `", "` between items and
/// `": "` after a key — the layout Python's `json.dumps` writes.
///
/// Not "any whitespace": a grammar that lets whitespace through lets a model
/// write newlines inside a reply that is still a valid prefix, for ever — the
/// whitespace runaway that made xgrammar add `any_whitespace=False` and vLLM
/// `disable_any_whitespace`. A JSON reply means the same in either layout.
/// `coerce_one_of`: a `oneOf` is held as an `anyOf` — no token-by-token
/// grammar can rule out a reply matching two branches, and refusing every
/// schema that uses one would refuse what the caller's own validator accepts
/// for nearly every reply.
fn compile_options(lenient: bool) -> Value {
    json!({
        "whitespace_flexible": false,
        "item_separator": ", ",
        "key_separator": ": ",
        "coerce_one_of": true,
        "lenient": lenient,
    })
}

/// A schema with OUR compiler options written in, replacing any the caller
/// sent: `x-guidance` replaces the options wholesale, and a caller's layout or
/// escape rules are not theirs to change on this node.
fn with_options(schema: &Value, lenient: bool) -> Value {
    let mut schema = schema.clone();
    if let Some(members) = schema.as_object_mut() {
        members.insert("x-guidance".into(), compile_options(lenient));
    }
    schema
}

/// `json_object`: the reply is one JSON object.
pub fn settle_json_object() -> Arc<ReplyGrammar> {
    Arc::new(ReplyGrammar {
        schema: with_options(&json!({"type": "object"}), false),
        written: String::new(),
    })
}

/// `json_schema`: the reply matches `schema`.
///
/// `strict` is the caller asking for exactly this schema: one the engine
/// cannot hold is refused (400) with the engine's reason. Without it the
/// caller asked for a best effort, so a keyword the engine does not know is
/// compiled as no constraint (`lenient`), and a schema that still will not
/// compile holds the reply to JSON of any shape — never less than it got
/// before #336, when nothing was held at all.
pub fn settle_json_schema(schema: &Value, strict: bool) -> Result<Arc<ReplyGrammar>, SwarmError> {
    if !schema.is_object() {
        return Err(SwarmError::Validation(
            "the reply format's schema must be a JSON object".into(),
        ));
    }
    // Not a schema at all is refused whether or not `strict` was asked: a
    // lenient compile would hold the reply to JSON of any shape and answer
    // 200, and the caller's mistake would never surface (#594, `{"type":
    // "nonsense"}`). OpenAI refuses it the same way.
    if let Some(why) = malformed(schema, "schema") {
        return Err(SwarmError::Validation(format!(
            "the reply format's schema is not a valid JSON Schema: {why}"
        )));
    }
    let settled = with_options(schema, !strict);
    match compile_error(&settled) {
        None => Ok(Arc::new(ReplyGrammar {
            schema: settled,
            written: String::new(),
        })),
        Some(why) if strict => Err(SwarmError::Validation(format!(
            "the reply format's schema cannot be enforced: {why}"
        ))),
        Some(why) => {
            tracing::info!(
                target: "swarmllm::inference::reply_grammar",
                reason = %why,
                "a reply format's schema cannot be enforced; holding the reply to JSON of any shape",
            );
            Ok(Arc::new(ReplyGrammar {
                schema: with_options(&json!({}), true),
                written: String::new(),
            }))
        }
    }
}

/// The most calls a reply that may make several is held to: enough for any
/// request seen, and an end for a model that would go on listing them.
const MOST_FORCED_CALLS: usize = 8;

/// A reply that must call a tool, held to the call (#710): `tool_choice` names
/// one, or asks for any of those offered. `definitions` are the ones the prompt
/// describes (already cut to the choice); `most_calls` is the request's own
/// bound (`tool_parse::calls_allowed`). `None` where no tool has a name.
///
/// One call allowed (a choice that NAMES a tool asks for one:
/// `OfferedTools::held_call`): the reply is `{"name": …, "arguments": …}`;
/// otherwise the same objects under
/// `tool_calls` — both read by `tool_parse::parse_tool_calls`, and both open
/// with the brace a stream holds back.
///
/// Prior art: vLLM holds a named choice to the tool's schema and `required` to
/// an array of any of them (`minItems: 1`); llama.cpp makes its call grammar
/// eager for a required call (lazy only for `auto`) — a lazy one waits for a
/// marker the model may never write. Unheld, a Mistral 7B asked for one named
/// tool invented another five times of five.
///
/// A tool whose own schema the engine will not take is held to an object of any
/// shape: the call's name is what the caller dispatches by.
pub fn settle_forced_call(
    definitions: &[Value],
    most_calls: Option<usize>,
) -> Option<Arc<ReplyGrammar>> {
    let tools: Vec<(&str, Option<&Value>)> = definitions
        .iter()
        .filter_map(|tool| {
            let function = tool.get("function").unwrap_or(tool);
            Some((function.get("name")?.as_str()?, function.get("parameters")))
        })
        .collect();
    if tools.is_empty() {
        return None;
    }
    // Every tool's definitions are written at the top, one of a name: a tool
    // that means something else by a name an earlier one took (`Item` in two
    // generated schemas), or refers to anywhere but its definitions (`#`, its
    // own root), would be held to another shape than its own.
    let mut definitions_of_all = std::collections::BTreeMap::<(&str, &str), &Value>::new();
    let keeps_its_shape: Vec<bool> = tools
        .iter()
        .map(|(_, parameters)| {
            let Some(p) = parameters.filter(|p| {
                p.is_object()
                    && malformed(p, "parameters").is_none()
                    && refers_only_to_its_definitions(p)
            }) else {
                return false;
            };
            let theirs: Vec<((&str, &str), &Value)> = DEFINITIONS
                .into_iter()
                .filter_map(|defs| Some((defs, p.get(defs)?.as_object()?)))
                .flat_map(|(defs, named)| named.iter().map(move |(n, d)| ((defs, n.as_str()), d)))
                .collect();
            let clash = |(name, theirs): &((&str, &str), &Value)| {
                definitions_of_all
                    .get(name)
                    .is_some_and(|ours| ours != theirs)
            };
            if theirs.iter().any(clash) {
                return false;
            }
            definitions_of_all.extend(theirs);
            true
        })
        .collect();
    let schema_with = |arguments: &dyn Fn(usize, Option<&Value>) -> Value| {
        let mut calls: Vec<Value> = tools
            .iter()
            .enumerate()
            .map(|(i, (name, parameters))| {
                json!({
                    "type": "object",
                    "properties": {
                        "name": {"const": name},
                        "arguments": arguments(i, *parameters),
                    },
                    "required": ["name", "arguments"],
                    "additionalProperties": false,
                })
            })
            .collect();
        let call = if calls.len() == 1 {
            calls.remove(0)
        } else {
            json!({ "anyOf": calls })
        };
        if most_calls == Some(1) {
            return call;
        }
        json!({
            "type": "object",
            "properties": {"tool_calls": {
                "type": "array",
                "items": call,
                "minItems": 1,
                "maxItems": most_calls.unwrap_or(MOST_FORCED_CALLS).min(MOST_FORCED_CALLS),
            }},
            "required": ["tool_calls"],
            "additionalProperties": false,
        })
    };
    let any_object = || json!({"type": "object"});
    let mut schema = schema_with(&|i, parameters| match parameters {
        Some(p) if keeps_its_shape[i] => {
            let mut p = p.clone();
            // A call's arguments are an object, whatever the schema leaves out.
            if let Some(members) = p.as_object_mut() {
                members.entry("type").or_insert_with(|| json!("object"));
                // Written at the top below, where a `#/$defs/…` looks.
                for defs in DEFINITIONS {
                    members.remove(defs);
                }
            }
            p
        }
        _ => any_object(),
    });
    for ((defs, name), definition) in &definitions_of_all {
        schema
            .as_object_mut()?
            .entry(*defs)
            .or_insert_with(|| json!({}))
            .as_object_mut()?
            .insert(name.to_string(), (*definition).clone());
    }
    let settled = with_options(&schema, true);
    let small_enough =
        serde_json::to_vec(&settled).is_ok_and(|bytes| bytes.len() <= MOST_SCHEMA_BYTES);
    let settled = if small_enough && compile_error(&settled).is_none() {
        settled
    } else {
        let names_only = with_options(&schema_with(&|_, _| any_object()), true);
        compile_error(&names_only).is_none().then_some(names_only)?
    };
    Some(Arc::new(ReplyGrammar {
        schema: settled,
        written: String::new(),
    }))
}

/// Where a schema keeps the definitions its `$ref`s name.
const DEFINITIONS: [&str; 2] = ["$defs", "definitions"];

/// Does every `$ref` in `schema` name one of its own top-level definitions, so
/// that the schema means the same with those written somewhere else?
fn refers_only_to_its_definitions(schema: &Value) -> bool {
    match schema {
        Value::Object(members) => members
            .iter()
            .all(|(key, value)| match (key.as_str(), value) {
                ("$ref", Value::String(to)) => DEFINITIONS.iter().any(|defs| {
                    to.strip_prefix("#/")
                        .and_then(|to| to.strip_prefix(defs)?.strip_prefix('/'))
                        .is_some_and(|name| !name.contains('/'))
                }),
                // A schema with an address of its own: its `#` is itself.
                ("$id", Value::String(_)) => false,
                _ => refers_only_to_its_definitions(value),
            }),
        Value::Array(items) => items.iter().all(refers_only_to_its_definitions),
        _ => true,
    }
}

/// The most reply text a peer may say the reader already has, for a continued
/// reply (`ReplyGrammar::written`): eight bytes for every token of a reply's
/// default budget, twice a typical piece. The worker walks the grammar over
/// every byte of it before the prompt is read, so a peer is held to what a
/// reply can be (security review, 2026-12-13); past it the rest of the reply is
/// let go, never refused.
pub const MOST_WRITTEN_BYTES_FROM_A_PEER: usize = crate::types::DEFAULT_REPLY_BUDGET as usize * 8;

/// A grammar a PEER handed this node with a request (#587), settled again
/// here as the door settles a caller's: a peer is not a caller this node
/// validated (gotcha #96). Its compiler options are replaced with ours (as
/// [`with_options`] replaces a caller's); it is compiled leniently — the
/// asker's door already refused a strict schema it could not hold, and a
/// schema that compiled strictly compiles to the same grammar leniently — and
/// one that is not a schema, will not compile or is larger than a caller may
/// send ([`MOST_SCHEMA_BYTES`]) is held to JSON of any shape — never less than
/// the reply got before a peer was told the grammar. `None`
/// where its `written` text is past [`MOST_WRITTEN_BYTES_FROM_A_PEER`]: the
/// rest of that reply is let go, as [`HeldReply::new`] lets go a continued
/// reply whose text is not the start of its JSON.
pub fn settle_from_a_peer(carried: ReplyGrammar) -> Option<Arc<ReplyGrammar>> {
    if carried.written.len() > MOST_WRITTEN_BYTES_FROM_A_PEER {
        return None;
    }
    let small_enough =
        serde_json::to_vec(&carried.schema).is_ok_and(|bytes| bytes.len() <= MOST_SCHEMA_BYTES);
    let settled = small_enough
        .then(|| settle_json_schema(&carried.schema, false).ok())
        .flatten()
        .map_or_else(|| with_options(&json!({}), true), |s| s.schema.clone());
    Some(Arc::new(ReplyGrammar {
        schema: settled,
        written: carried.written,
    }))
}

/// Where `schema` is not a JSON Schema at all, the first place and why — the
/// keywords whose shape the standard fixes (`type`'s seven names, the
/// subschema keywords, `required`, `enum`), walked through every subschema. A
/// keyword the standard does not define is left alone: a schema may carry its
/// own annotations, and the lenient compile treats an unknown one as none.
fn malformed(schema: &Value, at: &str) -> Option<String> {
    const TYPES: &[&str] = &[
        "string", "number", "integer", "boolean", "object", "array", "null",
    ];
    let Some(members) = schema.as_object() else {
        // `true` / `false` are schemas too (any value, no value).
        return (!schema.is_boolean()).then(|| format!("{at} is neither an object nor a boolean"));
    };
    if let Some(kind) = members.get("type") {
        let known = |v: &Value| v.as_str().is_some_and(|t| TYPES.contains(&t));
        let fine = match kind {
            Value::Array(kinds) => !kinds.is_empty() && kinds.iter().all(known),
            other => known(other),
        };
        if !fine {
            return Some(format!(
                "{at}.type must be one of {} (or a list of them), got {kind}",
                TYPES.join(", ")
            ));
        }
    }
    if let Some(required) = members.get("required") {
        if !required
            .as_array()
            .is_some_and(|r| r.iter().all(Value::is_string))
        {
            return Some(format!("{at}.required must be a list of property names"));
        }
    }
    if let Some(values) = members.get("enum") {
        if !values.is_array() {
            return Some(format!("{at}.enum must be a list"));
        }
    }
    for keyword in ["properties", "patternProperties", "$defs", "definitions"] {
        if let Some(map) = members.get(keyword) {
            let Some(map) = map.as_object() else {
                return Some(format!("{at}.{keyword} must be an object of schemas"));
            };
            for (name, sub) in map {
                if let Some(why) = malformed(sub, &format!("{at}.{keyword}.{name}")) {
                    return Some(why);
                }
            }
        }
    }
    for keyword in ["anyOf", "oneOf", "allOf", "prefixItems"] {
        if let Some(list) = members.get(keyword) {
            let Some(list) = list.as_array() else {
                return Some(format!("{at}.{keyword} must be a list of schemas"));
            };
            for (i, sub) in list.iter().enumerate() {
                if let Some(why) = malformed(sub, &format!("{at}.{keyword}[{i}]")) {
                    return Some(why);
                }
            }
        }
    }
    for keyword in [
        "items",
        "additionalProperties",
        "not",
        "contains",
        "propertyNames",
    ] {
        if let Some(sub) = members.get(keyword) {
            if let Some(why) = malformed(sub, &format!("{at}.{keyword}")) {
                return Some(why);
            }
        }
    }
    None
}

/// Whether a FINISHED reply is JSON `grammar`'s schema accepts — for a reply
/// no draw held (a split, a whole model on a peer, the in-process executor:
/// FUTURE_WORK #336), checked where the caller asked for `strict` (#594: a
/// strict schema's violations were answered 200). The reply is read as JSON
/// and written in the held layout, its members in the schema's order
/// ([`in_schema_order`]), then walked through the same grammar a worker would
/// have held it to; `Err` says why it does not match.
pub fn reply_matches(grammar: &ReplyGrammar, text: &str) -> Result<(), String> {
    let parsed: Value =
        serde_json::from_str(text.trim()).map_err(|e| format!("the reply is not JSON ({e})"))?;
    let parsed = in_schema_order(&parsed, &grammar.schema, &grammar.schema);
    let mut laid_out = Vec::new();
    let mut writer = serde_json::Serializer::with_formatter(&mut laid_out, HeldLayout);
    serde::Serialize::serialize(&parsed, &mut writer).map_err(|e| e.to_string())?;
    let factory = DOOR
        .as_ref()
        .map_err(|e| format!("the grammar engine did not start: {e}"))?;
    let mut matcher = compile(factory, &grammar.schema)?;
    let env = matcher.tok_env().map_err(|e| e.to_string())?;
    let tokens = env.tokenize_bytes(&laid_out);
    let consumed = matcher.consume_tokens(&tokens).is_ok() && !matcher.is_error();
    if consumed && matcher.is_accepting().unwrap_or(false) {
        Ok(())
    } else {
        // The engine's error carries its whole parser state after the first
        // line; the caller is told the first.
        Err(matcher.get_error().map_or_else(
            || "the reply is not a value the schema accepts".into(),
            |e| e.lines().next().unwrap_or_default().trim().to_string(),
        ))
    }
}

/// A schema that says nothing, for a member or item no schema names.
static ANY: Value = Value::Bool(true);

/// How many `$ref`s in a row are followed: a reference naming itself would
/// otherwise loop.
const MOST_REFS_IN_A_ROW: usize = 32;

/// `value` with each object's members in the order its schema names them, and
/// members it does not name after them as they came — the order the held
/// grammar writes. llguidance compiles an object as its `properties`, then its
/// other `required` names, in the schema's order, with no option to relax it
/// (`json::compiler::gen_json_object`, 1.9.1), so a reply walked as written
/// failed on the order of its keys alone (the v0.3.342 pre-release review: a
/// cloud provider's or a split's `{"temp": 150, "city": "Rome"}` against
/// `properties: {city, temp}`). JSON objects are unordered (RFC 8259 § 4) and
/// OpenAI's strict mode only promises the schema's order for what it writes,
/// so the order is the grammar's to impose, never the reply's fault. Follows
/// local `$ref`s, `allOf` parts, the `anyOf`/`oneOf` branch that names every
/// member, `items` and `prefixItems`; anything else keeps its order.
fn in_schema_order(value: &Value, schema: &Value, root: &Value) -> Value {
    let schema = resolved(schema, root);
    match value {
        Value::Object(members) => {
            let shapes = shapes_of(schema, root, members);
            let member_schema = |name: &str| -> &Value {
                shapes
                    .iter()
                    .find_map(|s| s.get("properties").and_then(|p| p.get(name)))
                    .or_else(|| {
                        shapes
                            .iter()
                            .find_map(|s| s.get("additionalProperties").filter(|a| a.is_object()))
                    })
                    .unwrap_or(&ANY)
            };
            let mut ordered = serde_json::Map::with_capacity(members.len());
            for name in names_in_order(&shapes) {
                if let Some(member) = members.get(name) {
                    ordered.insert(
                        name.to_string(),
                        in_schema_order(member, member_schema(name), root),
                    );
                }
            }
            for (name, member) in members {
                if !ordered.contains_key(name) {
                    let member = in_schema_order(member, member_schema(name), root);
                    ordered.insert(name.clone(), member);
                }
            }
            Value::Object(ordered)
        }
        Value::Array(items) => Value::Array(
            items
                .iter()
                .enumerate()
                .map(|(i, item)| {
                    let item_schema = schema
                        .get("prefixItems")
                        .and_then(|p| p.get(i))
                        .or_else(|| schema.get("items").filter(|s| s.is_object()))
                        .unwrap_or(&ANY);
                    in_schema_order(item, item_schema, root)
                })
                .collect(),
        ),
        _ => value.clone(),
    }
}

/// `schema` with its local `$ref`s followed (`#` and a JSON pointer).
fn resolved<'a>(mut schema: &'a Value, root: &'a Value) -> &'a Value {
    for _ in 0..MOST_REFS_IN_A_ROW {
        let Some(target) = schema
            .get("$ref")
            .and_then(Value::as_str)
            .and_then(|r| r.strip_prefix('#'))
            .and_then(|pointer| root.pointer(pointer))
        else {
            break;
        };
        schema = target;
    }
    schema
}

/// The schemas naming an object's members: `schema` with its `allOf` parts,
/// or, where it names none itself, the first `anyOf`/`oneOf` branch naming
/// every member (the branch whose grammar could write them all).
fn shapes_of<'a>(
    schema: &'a Value,
    root: &'a Value,
    members: &serde_json::Map<String, Value>,
) -> Vec<&'a Value> {
    let with_parts = |s: &'a Value| -> Vec<&'a Value> {
        std::iter::once(s)
            .chain(
                s.get("allOf")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                    .map(|part| resolved(part, root)),
            )
            .collect()
    };
    if ["properties", "required", "allOf"]
        .iter()
        .any(|k| schema.get(k).is_some())
    {
        return with_parts(schema);
    }
    for key in ["anyOf", "oneOf"] {
        for branch in schema
            .get(key)
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            let shapes = with_parts(resolved(branch, root));
            let named = names_in_order(&shapes);
            if members.keys().all(|k| named.contains(&k.as_str())) {
                return shapes;
            }
        }
    }
    vec![schema]
}

/// The member names `shapes` list, in the grammar's order: each one's
/// `properties`, then its `required` names, the first mention kept.
fn names_in_order<'a>(shapes: &[&'a Value]) -> Vec<&'a str> {
    let mut names: Vec<&'a str> = Vec::new();
    for shape in shapes {
        let listed = shape
            .get("properties")
            .and_then(Value::as_object)
            .into_iter()
            .flat_map(|p| p.keys().map(String::as_str));
        let required = shape
            .get("required")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_str);
        for name in listed.chain(required) {
            if !names.contains(&name) {
                names.push(name);
            }
        }
    }
    names
}

/// [`compile_options`]' layout as a serializer writes it: `", "` between
/// items, `": "` after a key, nothing else.
struct HeldLayout;

impl serde_json::ser::Formatter for HeldLayout {
    fn begin_array_value<W: ?Sized + std::io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        if first {
            Ok(())
        } else {
            writer.write_all(b", ")
        }
    }

    fn begin_object_key<W: ?Sized + std::io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        if first {
            Ok(())
        } else {
            writer.write_all(b", ")
        }
    }

    fn begin_object_value<W: ?Sized + std::io::Write>(
        &mut self,
        writer: &mut W,
    ) -> std::io::Result<()> {
        writer.write_all(b": ")
    }
}

/// The door's compiler: a vocabulary of one token per byte, built once.
static DOOR: LazyLock<Result<ParserFactory, String>> = LazyLock::new(|| {
    let mut factory = ParserFactory::new_simple(&ApproximateTokEnv::single_byte_env())
        .map_err(|e| e.to_string())?;
    factory.quiet();
    Ok(factory)
});

/// Why `schema` will not compile, or `None` when it does.
fn compile_error(schema: &Value) -> Option<String> {
    let factory = match DOOR.as_ref() {
        Ok(factory) => factory,
        Err(e) => return Some(format!("the grammar engine did not start: {e}")),
    };
    compile(factory, schema).err()
}

/// The largest schema, written out, that a caller or a peer may hand this node
/// to hold a reply to. A path that takes a schema from outside checks it here
/// FIRST: the compile's time grows with the square of an object's width (60 ms
/// at 1,000 properties, 0.8 s at 4,000, 2.6 s at 8,000, 15.8 s at 32,000; debug
/// build, 2026-12-13). The door's cap since before #336.
pub const MOST_SCHEMA_BYTES: usize = 64 * 1024;

/// The most JSON values a schema may hold to be compiled — every object,
/// array, string, number, `true`, `false` and `null` in it, keys aside: the
/// backstop for a path that did not check [`MOST_SCHEMA_BYTES`]. It refuses no
/// schema within those bytes (a value takes two of them with its separator).
/// Past it the schema is one the engine cannot hold: a `strict` caller's 400,
/// a best effort's JSON of any shape.
pub const MOST_SCHEMA_VALUES: usize = 32_768;

/// The stack a grammar is compiled on. The compile recurses once per property
/// of an object: a 2 MiB stack (a tokio worker's, a test thread's) overflowed
/// between 4,000 and 8,000 properties in a debug build, and a stack overflow
/// ends the whole PROCESS. On 64 MiB a schema at [`MOST_SCHEMA_VALUES`] (32,000
/// properties) compiled without one (2026-12-13); only the pages the compile
/// touches are committed.
const COMPILE_STACK_BYTES: usize = 64 * 1024 * 1024;

/// How many JSON values `schema` holds, counted without recursion and only up
/// to `most + 1` (the caller asks only whether it is past `most`).
fn values_in(schema: &Value, most: usize) -> usize {
    let mut seen = 0usize;
    let mut left = vec![schema];
    while let Some(value) = left.pop() {
        seen += 1;
        if seen > most {
            break;
        }
        match value {
            Value::Array(items) => left.extend(items),
            Value::Object(members) => left.extend(members.values()),
            _ => {}
        }
    }
    seen
}

/// Compile `schema` into a matcher on `factory`'s vocabulary — the one compile,
/// at the door ([`compile_error`]) and in the worker ([`HeldReply::new`]): a
/// schema past [`MOST_SCHEMA_VALUES`] is refused before the engine sees it, and
/// the engine runs on a stack of [`COMPILE_STACK_BYTES`], never the caller's.
/// The caller waits on it as a generation loop waits
/// (`without_starving_the_runtime`): a 64 KiB schema can take a second to
/// compile, and an async caller (the door, a peer's hand-off) would otherwise
/// hold a runtime thread for it.
fn compile(factory: &ParserFactory, schema: &Value) -> Result<Matcher, String> {
    if values_in(schema, MOST_SCHEMA_VALUES) > MOST_SCHEMA_VALUES {
        return Err(format!(
            "the schema is larger than this server holds a reply to (more than {MOST_SCHEMA_VALUES} \
             JSON values)"
        ));
    }
    crate::inference::executor::without_starving_the_runtime(|| {
        std::thread::scope(|scope| {
            std::thread::Builder::new()
                .name("reply-grammar".into())
                .stack_size(COMPILE_STACK_BYTES)
                .spawn_scoped(scope, || compile_here(factory, schema))
                .map_err(|e| format!("the grammar compiler could not start: {e}"))?
                .join()
                .map_err(|_| "the grammar compiler failed on this schema".to_string())?
        })
    })
}

/// [`compile`]'s work, on the stack it chose. The engine catches its own
/// panics inside a matcher's calls, not inside the compile; a panic here is
/// turned into the request's error, never the worker's end.
fn compile_here(factory: &ParserFactory, schema: &Value) -> Result<Matcher, String> {
    let grammar = TopLevelGrammar::from_json_schema(schema.clone());
    let parser = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        factory.create_parser(grammar)
    }))
    .map_err(|_| "the grammar compiler failed on this schema".to_string())?;
    let matcher = Matcher::new(parser);
    match matcher.get_error() {
        Some(e) => Err(e),
        None => Ok(matcher),
    }
}

/// One model's vocabulary as a held reply reads it: each entry's bytes, every
/// entry that is never text written `0xFF` + its name (the engine's marker for
/// a special token — no UTF-8 text contains the byte), and the model's
/// end-of-reply tokens, which the mask allows exactly where the JSON is whole.
pub struct GrammarVocab {
    factory: ParserFactory,
    eos: Vec<u32>,
}

impl GrammarVocab {
    /// From a loaded model's vocabulary, tokenizer and end-of-reply tokens.
    pub fn new(
        vocab: &[String],
        tokenizer: &crate::inference::split::SplitTokenizer,
        eos: &[u32],
    ) -> Result<Self, SwarmError> {
        let pieces = vocab
            .iter()
            .enumerate()
            .map(|(id, entry)| tokenizer.grammar_piece(id as u32, entry))
            .collect::<Vec<_>>();
        Self::from_pieces(&pieces, vocab, eos)
    }

    /// The vocabulary given as each entry's text bytes (`None`: never text)
    /// beside its spelling, which names a special entry.
    pub fn from_pieces(
        pieces: &[Option<Vec<u8>>],
        names: &[String],
        eos: &[u32],
    ) -> Result<Self, SwarmError> {
        // An end-of-reply id past the vocabulary (a declared id the
        // vocabulary array does not reach) can never be drawn as a word.
        let eos = eos
            .iter()
            .copied()
            .filter(|&id| (id as usize) < pieces.len())
            .collect::<Vec<_>>();
        let eos = eos.as_slice();
        let Some(&first_eos) = eos.first() else {
            return Err(SwarmError::Validation(
                "this model declares no token that ends a reply, so its reply cannot be held to JSON"
                    .into(),
            ));
        };
        let words = pieces
            .iter()
            .enumerate()
            .map(|(id, piece)| match piece {
                Some(bytes) if !eos.contains(&(id as u32)) => bytes.clone(),
                _ => {
                    let mut special = vec![0xFF];
                    special.extend_from_slice(names.get(id).map_or("", |n| n.as_str()).as_bytes());
                    special
                }
            })
            .collect::<Vec<_>>();
        let info = TokRxInfo {
            vocab_size: words.len() as u32,
            tok_eos: first_eos,
            tok_bos: None,
            tok_pad: None,
            tok_unk: None,
            tok_end_of_turn: None,
        };
        let trie = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            TokTrie::from(&info, &words).with_eos_tokens(eos)
        }))
        .map_err(|_| {
            SwarmError::Inference("this model's vocabulary could not be read as a grammar's".into())
        })?;
        let env: TokEnv = Arc::new(ApproximateTokEnv::new(trie));
        let mut factory = ParserFactory::new_simple(&env)
            .map_err(|e| SwarmError::Inference(format!("the grammar engine did not start: {e}")))?;
        factory.quiet();
        Ok(Self {
            factory,
            eos: eos.to_vec(),
        })
    }
}

/// One reply held at its draws — to its grammar (#336), or to its scratchpad
/// budget (#587, `scratchpad_budget::ScratchpadBudget`): asked before every
/// draw, told every token drawn. The worker's n-gram checks draw each row through it and stop at the
/// first miss, so it is only ever told the reply's own tokens (llama.cpp's
/// `common_sampler_sample_and_accept_n`; `model_worker::ngram_spec_round`),
/// and a check carries only the guesses it allows ([`Self::guesses_it_allows`]).
/// SWIFT's gate still refuses a held reply: its drafts are drawn without it.
pub struct HeldReply {
    /// `None`: let go — a continued reply whose text so far is not the start
    /// of the JSON its format asks for ([`HeldReply::new`]).
    matcher: Option<Matcher>,
    eos: Vec<u32>,
    /// The reply's scratchpad budget. A reply held to JSON opens no scratchpad
    /// of its own; one whose PROMPT opened it is held to its JSON once the
    /// block has closed ([`Self::after_its_scratchpad`]).
    budget: Option<crate::inference::scratchpad_budget::ScratchpadBudget>,
}

impl HeldReply {
    /// Compile `grammar` for `vocab`'s model. The door compiled the same
    /// schema, so a refusal here is a fault of this vocabulary, not of the
    /// caller's request — but it is still the caller's request that cannot be
    /// answered as asked, so it fails as one (400), before the prompt is read.
    ///
    /// A continued reply (`ReplyGrammar::written`, #236) is held from where its
    /// text left off, so it finishes the JSON it began — compiled fresh, the
    /// grammar opened a second object after the first's opening (pre-release
    /// review of v0.3.262). Where that text cannot be the start of the JSON —
    /// a split or a peer, which do not hold the format, wrote something else,
    /// and it has already reached the reader — the rest is let go, as every
    /// reply was before #336; holding it could only add a second document.
    pub fn new(vocab: &GrammarVocab, grammar: &ReplyGrammar) -> Result<Self, SwarmError> {
        let mut matcher = compile(&vocab.factory, &grammar.schema).map_err(|why| {
            SwarmError::Validation(format!(
                "the reply format cannot be held on this model: {why}"
            ))
        })?;
        let eos = vocab.eos.clone();
        if !grammar.written.is_empty() && !went_on_from(&mut matcher, grammar.written.as_bytes()) {
            tracing::warn!(
                target: "swarmllm::inference::reply_grammar",
                written_bytes = grammar.written.len(),
                "a continued reply's text so far is not the start of the JSON its format asks \
                 for, so the rest of it is not held to the format",
            );
            return Ok(Self {
                matcher: None,
                eos,
                budget: None,
            });
        }
        Ok(Self {
            matcher: Some(matcher),
            eos,
            budget: None,
        })
    }

    /// A reply held only to its scratchpad budget (#587).
    pub fn to_a_budget(budget: crate::inference::scratchpad_budget::ScratchpadBudget) -> Self {
        Self {
            matcher: None,
            eos: Vec::new(),
            budget: Some(budget),
        }
    }

    /// The same reply, its JSON starting after the scratchpad its prompt
    /// opened (Qwen3.5-4B's ends `<think>\n`): until the block closes the draws
    /// are the budget's, which bounds the thinking so the JSON is reached, and
    /// no end-of-reply token is taken. Held from its first token, such a reply
    /// wrote its JSON INTO the scratchpad, where no reader looks for the answer.
    ///
    /// Prior art: vLLM starts a structured output after the reasoning parser's
    /// end marker (`enable_in_reasoning` is false by default); llama.cpp puts
    /// the reasoning block in front of the grammar's root.
    pub fn after_its_scratchpad(
        self,
        budget: crate::inference::scratchpad_budget::ScratchpadBudget,
    ) -> Self {
        Self {
            budget: Some(budget),
            ..self
        }
    }

    /// Is the reply still in the scratchpad its JSON comes after?
    fn still_thinking(&self) -> bool {
        self.budget.as_ref().is_some_and(|b| !b.is_past())
    }

    /// Set every token that cannot come next to −∞: what continues the JSON,
    /// and the end-of-reply tokens once it is whole (only those, once nothing
    /// can follow). Entries past the vocabulary (a padded output head) are
    /// never allowed. A mask that leaves no finite score is an error — a draw
    /// from it would pick an arbitrary token.
    pub fn mask(&mut self, logits: &mut [f32]) -> Result<(), SwarmError> {
        if self.budget.as_ref().is_some_and(|b| b.mask(logits)) {
            return Ok(());
        }
        let still_thinking = self.still_thinking();
        let Some(matcher) = self.matcher.as_mut() else {
            return Ok(());
        };
        if still_thinking {
            for &id in &self.eos {
                if let Some(score) = logits.get_mut(id as usize) {
                    *score = f32::NEG_INFINITY;
                }
            }
            return Ok(());
        }
        let allowed = matcher
            .compute_mask_or_eos()
            .map_err(|e| SwarmError::Inference(format!("the reply's JSON could not go on: {e}")))?;
        let mut any = false;
        for (id, score) in logits.iter_mut().enumerate() {
            if id < allowed.len() && allowed.is_allowed(id as u32) {
                any |= score.is_finite();
            } else {
                *score = f32::NEG_INFINITY;
            }
        }
        if any {
            Ok(())
        } else {
            Err(SwarmError::Inference(
                "no token the model can write continues the reply's JSON".into(),
            ))
        }
    }

    /// Advance past the token just drawn. An end-of-reply token ends the
    /// reply — the mask allowed it only where the JSON is whole — so there is
    /// nothing to advance past.
    pub fn took(&mut self, token: u32) -> Result<(), SwarmError> {
        let was_thinking = self.still_thinking();
        if let Some(budget) = self.budget.as_mut() {
            budget.took(token);
        }
        if was_thinking {
            return Ok(());
        }
        let Some(matcher) = self.matcher.as_mut() else {
            return Ok(());
        };
        if self.eos.contains(&token) {
            return Ok(());
        }
        matcher
            .consume_token(token)
            .map_err(|e| SwarmError::Inference(format!("the reply's JSON could not go on: {e}")))
    }

    /// How many of `guesses`, in order, the reply could take next — a
    /// speculative check is handed only those (#336). A guess the mask rules
    /// out can never be drawn, so checking it and every guess after it buys
    /// positions for nothing; vLLM trims a structured request's draft the same
    /// way (`StructuredOutputManager::trim_spec_tokens`). The matcher does not
    /// move. The count ends at an end-of-reply token, which a check draws
    /// rather than guesses, and at an id past the grammar's vocabulary, which
    /// `validate_tokens` would answer by stopping the matcher for good.
    pub fn guesses_it_allows(&mut self, guesses: &[u32]) -> usize {
        let guesses = match self.budget.as_ref() {
            Some(budget) => &guesses[..budget.guesses_it_allows(guesses)],
            None => guesses,
        };
        // Of guesses that run past the scratchpad's end, the JSON's are read
        // through the grammar; those inside it are the budget's alone.
        let thought = match self.budget.as_ref() {
            Some(budget) if !budget.is_past() => {
                budget.guesses_to_its_end(guesses).unwrap_or(guesses.len())
            }
            _ => 0,
        };
        let Some(matcher) = self.matcher.as_mut() else {
            return guesses.len();
        };
        let guesses = &guesses[thought..];
        if guesses.is_empty() {
            return thought;
        }
        let Ok(env) = matcher.tok_env() else {
            return thought;
        };
        let vocab_size = env.tok_trie().vocab_size();
        let plain = guesses
            .iter()
            .take_while(|&&t| (t as usize) < vocab_size && !self.eos.contains(&t))
            .count();
        thought + matcher.validate_tokens(&guesses[..plain]).unwrap_or(0)
    }
}

/// Advance `matcher` past `written`, a continued reply's text so far, spelled
/// in the grammar's own vocabulary: the grammar reads BYTES, so any spelling of
/// the same text leaves it in the same place. Only an exact spelling counts —
/// the approximate tokenizer skips a byte its vocabulary lacks
/// (llguidance #138) — and only text the grammar accepts as a start.
fn went_on_from(matcher: &mut Matcher, written: &[u8]) -> bool {
    let Ok(env) = matcher.tok_env() else {
        return false;
    };
    let tokens = env.tokenize_bytes(written);
    env.tok_trie().decode_raw(&tokens) == written
        && matcher.consume_tokens(&tokens).is_ok()
        && !matcher.is_error()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small vocabulary: every printable ASCII byte, a few merged pieces,
    /// a control token and an end-of-reply token.
    fn vocab() -> (Vec<Option<Vec<u8>>>, Vec<String>, Vec<u32>) {
        let mut names: Vec<String> = (0x20u8..0x7F).map(|b| (b as char).to_string()).collect();
        names.extend(
            [
                "{\"",
                "\": ",
                "\"}",
                "red",
                "blue",
                "color",
                "```json",
                "<|im_start|>",
                "<|im_end|>",
            ]
            .map(String::from),
        );
        let start = names.iter().position(|n| n == "<|im_start|>").unwrap();
        let end = names.iter().position(|n| n == "<|im_end|>").unwrap();
        let pieces = names
            .iter()
            .enumerate()
            .map(|(id, n)| (id != start && id != end).then(|| n.as_bytes().to_vec()))
            .collect();
        (pieces, names, vec![end as u32])
    }

    fn tool(name: &str, parameters: Value) -> Value {
        json!({"type": "function", "function": {"name": name, "parameters": parameters}})
    }

    /// A forced call is held to the tool it names and that tool's arguments:
    /// the invented tool of #710's report cannot be written, nor an argument of
    /// the wrong type.
    #[test]
    fn a_forced_call_can_only_be_the_tool_the_request_names() {
        let weather = tool(
            "get_weather",
            json!({"type": "object", "properties": {"city": {"type": "string"}},
                   "required": ["city"], "additionalProperties": false}),
        );
        let one = settle_forced_call(std::slice::from_ref(&weather), Some(1)).unwrap();
        for (reply, held) in [
            (
                r#"{"name": "get_weather", "arguments": {"city": "Paris"}}"#,
                true,
            ),
            (
                r#"{"name": "weather_api", "arguments": {"city": "Paris"}}"#,
                false,
            ),
            (
                r#"{"name": "get_weather", "arguments": {"city": 3}}"#,
                false,
            ),
            (r#"{"name": "get_weather", "arguments": {}}"#, false),
        ] {
            assert_eq!(reply_matches(&one, reply).is_ok(), held, "{reply}");
        }

        // `required` over two tools: one call or several, each to one of them.
        let clock = tool("get_time", Value::Null);
        let any = settle_forced_call(&[weather.clone(), clock.clone()], None).unwrap();
        let both = r#"{"tool_calls": [{"name": "get_time", "arguments": {}}, {"name": "get_weather", "arguments": {"city": "Rome"}}]}"#;
        assert!(reply_matches(&any, both).is_ok());
        assert!(reply_matches(&any, r#"{"tool_calls": []}"#).is_err());
        // One tool offered and several calls allowed: two cities, two calls.
        let two = r#"{"tool_calls": [{"name": "get_weather", "arguments": {"city": "Paris"}}, {"name": "get_weather", "arguments": {"city": "Rome"}}]}"#;
        let only = settle_forced_call(std::slice::from_ref(&weather), None).unwrap();
        assert!(reply_matches(&only, two).is_ok());
        // One call allowed: the bare object, to either.
        let single = settle_forced_call(&[weather, clock], Some(1)).unwrap();
        assert!(reply_matches(&single, r#"{"name": "get_time", "arguments": {}}"#).is_ok());
        assert!(reply_matches(&single, both).is_err());
    }

    /// Two tools that mean different things by one definition's name, or one
    /// that refers to its own root, are never held to each other's shape: the
    /// one that cannot keep its own is held to an object of any.
    #[test]
    fn a_forced_call_is_never_held_to_another_tools_definition() {
        let holding = |name: &str, item: Value| {
            tool(
                name,
                json!({"type": "object", "properties": {"item": {"$ref": "#/$defs/Item"}},
                       "required": ["item"], "additionalProperties": false,
                       "$defs": {"Item": item}}),
            )
        };
        let by_number = holding("by_number", json!({"type": "integer"}));
        let by_name = holding("by_name", json!({"type": "string"}));
        let tree = tool(
            "tree",
            json!({"type": "object", "properties": {"child": {"$ref": "#"}},
                   "additionalProperties": false}),
        );
        let any = settle_forced_call(&[by_number, by_name, tree], Some(1)).unwrap();
        for (reply, held) in [
            (r#"{"name": "by_number", "arguments": {"item": 3}}"#, true),
            (
                r#"{"name": "by_number", "arguments": {"item": "x"}}"#,
                false,
            ),
            (r#"{"name": "by_name", "arguments": {"item": "x"}}"#, true),
            (
                r#"{"name": "tree", "arguments": {"child": {"child": {}}}}"#,
                true,
            ),
            (r#"{"name": "other", "arguments": {}}"#, false),
        ] {
            assert_eq!(reply_matches(&any, reply).is_ok(), held, "{reply}");
        }
    }

    /// A reply whose prompt opened the scratchpad thinks first and is held to
    /// its JSON from the closer on: held from the first token, the JSON was
    /// written into the scratchpad and the answer was empty.
    #[test]
    fn a_reply_that_opens_thinking_is_held_after_it_closes() {
        use crate::inference::scratchpad_budget::ScratchpadBudget;
        let (pieces, names, eos) = vocab();
        let vocab = GrammarVocab::from_pieces(&pieces, &names, &eos).unwrap();
        let id = |name: &str| names.iter().position(|n| n == name).unwrap() as u32;
        // The block's markers as this vocabulary spells them: a byte each.
        let spell = |text: &str| -> Vec<u32> {
            text.chars()
                .filter(|c| *c != '\n')
                .map(|c| id(&c.to_string()))
                .collect()
        };
        let opened = crate::inference::PromptOpened::Inside(crate::inference::REASONING_BLOCKS[0]);
        let held = |budget: u32| {
            HeldReply::new(&vocab, &settle_json_object())
                .unwrap()
                .after_its_scratchpad(ScratchpadBudget::new(budget, opened, spell))
        };
        let allows = |reply: &mut HeldReply, token: u32| {
            let mut logits = vec![0.0f32; names.len()];
            reply.mask(&mut logits).unwrap();
            logits[token as usize].is_finite()
        };

        let mut reply = held(100);
        assert!(allows(&mut reply, id("r")), "thinking is not JSON");
        assert!(!allows(&mut reply, eos[0]), "nor the end of the reply");
        // A check's guesses: the closer and what the JSON allows after it.
        let mut guesses = spell("ok</think>");
        guesses.extend([id("{"), id("}"), id("r")]);
        assert_eq!(reply.guesses_it_allows(&guesses), guesses.len() - 1);
        for token in spell("ok</think>") {
            reply.took(token).unwrap();
        }
        assert!(!allows(&mut reply, id("r")), "held once the block closed");
        assert!(allows(&mut reply, id("{")));
        for token in [id("{"), id("}")] {
            reply.took(token).unwrap();
        }
        assert!(allows(&mut reply, eos[0]), "whole: it may end");

        // The budget closes the block for a model that would think on.
        let mut long = held(2);
        for token in spell("ok") {
            long.took(token).unwrap();
        }
        assert!(!allows(&mut long, id("r")), "the closing line is written");
    }

    /// Every shape a forced call is held to is one the reply reader takes for a
    /// call — held to any other, the call would reach the caller as text.
    #[test]
    fn a_held_call_is_read_as_the_call_it_is() {
        use crate::api::tool_parse::{parse_tool_calls, RequestTools};
        let offered = [
            tool("get_weather", Value::Null),
            tool("get_time", Value::Null),
        ];
        let reader = RequestTools::from_definitions(Some(&offered), None, true);
        for (reply, names) in [
            (r#"{"name": "get_time", "arguments": {}}"#, vec!["get_time"]),
            (
                r#"{"tool_calls": [{"name": "get_weather", "arguments": {"city": "Rome"}}, {"name": "get_time", "arguments": {}}]}"#,
                vec!["get_weather", "get_time"],
            ),
        ] {
            let calls = parse_tool_calls(reply, crate::api::tool_parse::CutShort::No, &reader)
                .unwrap()
                .expect(reply);
            let got: Vec<&str> = calls.iter().map(|c| c.name.as_str()).collect();
            assert_eq!(got, names, "{reply}");
        }
    }

    /// A schema that names its own definitions still finds them, and one the
    /// engine cannot take leaves the name held.
    #[test]
    fn a_forced_calls_arguments_keep_their_definitions_or_any_shape() {
        let point = tool(
            "go_to",
            json!({"type": "object", "properties": {"at": {"$ref": "#/$defs/point"}},
                   "required": ["at"], "$defs": {"point": {"type": "object",
                   "properties": {"x": {"type": "integer"}}, "required": ["x"]}}}),
        );
        let held = settle_forced_call(&[point], Some(1)).unwrap();
        assert!(
            reply_matches(&held, r#"{"name": "go_to", "arguments": {"at": {"x": 1}}}"#).is_ok()
        );
        assert!(reply_matches(
            &held,
            r#"{"name": "go_to", "arguments": {"at": {"x": "1"}}}"#
        )
        .is_err());

        let nonsense = tool("go_to", json!({"type": "nonsense"}));
        let held = settle_forced_call(&[nonsense], Some(1)).unwrap();
        assert!(reply_matches(&held, r#"{"name": "go_to", "arguments": {"x": 1}}"#).is_ok());
        assert!(reply_matches(&held, r#"{"name": "elsewhere", "arguments": {}}"#).is_err());
        assert!(settle_forced_call(&[json!({"type": "function"})], None).is_none());
    }

    /// A schema eight thousand properties wide overflowed a 2 MiB stack — a
    /// tokio worker's, so the daemon's — while it compiled, and a stack
    /// overflow ends the PROCESS (2026-12-13). The compile runs on a stack of
    /// its own: this test thread's 2 MiB is the stack that overflowed.
    #[test]
    fn a_wide_schema_compiles_on_a_stack_of_its_own() {
        let wide: serde_json::Map<String, Value> = (0..8_000)
            .map(|i| (format!("k{i:05}"), json!({"type": "string"})))
            .collect();
        let schema = json!({"type": "object", "properties": wide, "required": ["k00000"]});
        assert!(values_in(&schema, MOST_SCHEMA_VALUES) <= MOST_SCHEMA_VALUES);
        let settled = settle_json_schema(&schema, true).expect("held");
        assert_eq!(settled.schema["required"], json!(["k00000"]));
    }

    /// A schema past `MOST_SCHEMA_VALUES` is never handed to the engine: a
    /// `strict` caller is refused, saying why; a best effort is held to JSON
    /// of any shape.
    #[test]
    fn a_schema_past_the_most_values_is_not_compiled() {
        let names: Vec<Value> = (0..MOST_SCHEMA_VALUES)
            .map(|i| json!(format!("v{i}")))
            .collect();
        let schema = json!({"type": "string", "enum": names});
        assert!(values_in(&schema, MOST_SCHEMA_VALUES) > MOST_SCHEMA_VALUES);
        let refused = settle_json_schema(&schema, true).unwrap_err().to_string();
        assert!(
            refused.contains("larger than this server holds"),
            "{refused}"
        );
        let best = settle_json_schema(&schema, false).expect("held to any JSON");
        let mut any = best.schema.clone();
        any.as_object_mut().unwrap().remove("x-guidance");
        assert_eq!(any, json!({}));
    }

    /// Draw greedily from scores that prefer anything BUT valid JSON, under
    /// the mask, until the reply ends.
    fn held_reply_text(grammar: &ReplyGrammar, prefer: &[&str]) -> String {
        let (pieces, names, eos) = vocab();
        let gv = GrammarVocab::from_pieces(&pieces, &names, &eos).unwrap();
        let mut held = HeldReply::new(&gv, grammar).unwrap();
        let mut out = String::new();
        for _ in 0..64 {
            // The model's own preference: the listed pieces first, then
            // markdown, then the control token, then everything else.
            let mut scores = vec![0.0f32; names.len() + 3];
            for (rank, p) in prefer.iter().enumerate() {
                let id = names.iter().position(|n| n == p).unwrap();
                scores[id] = 100.0 - rank as f32;
            }
            scores[names.iter().position(|n| n == "```json").unwrap()] = 200.0;
            scores[names.iter().position(|n| n == "<|im_start|>").unwrap()] = 300.0;
            scores[names.len() + 1] = 400.0; // past the vocabulary
            held.mask(&mut scores).unwrap();
            let (tok, _) = scores
                .iter()
                .enumerate()
                .fold(
                    (0, f32::NEG_INFINITY),
                    |b, (i, &s)| if s > b.1 { (i, s) } else { b },
                );
            held.took(tok as u32).unwrap();
            if eos.contains(&(tok as u32)) {
                return out;
            }
            out.push_str(&names[tok]);
        }
        panic!("the reply never ended: {out}");
    }

    #[test]
    fn a_json_object_reply_is_json_whatever_the_model_prefers() {
        let text = held_reply_text(&settle_json_object(), &["a", "}", "{"]);
        let parsed: Value = serde_json::from_str(&text).unwrap();
        assert!(parsed.is_object(), "{text}");
    }

    #[test]
    fn a_schema_reply_takes_one_of_the_values_it_allows() {
        let schema = json!({
            "type": "object",
            "properties": {"color": {"enum": ["red", "blue"]}},
            "required": ["color"],
            "additionalProperties": false,
        });
        let grammar = settle_json_schema(&schema, true).unwrap();
        let text = held_reply_text(&grammar, &["x", "blue", "red", "\""]);
        assert_eq!(text, r#"{"color": "blue"}"#);
    }

    /// A continued reply finishes the JSON it began (pre-release review of
    /// v0.3.262): compiled fresh, the grammar opened a second object after the
    /// text the reader already had.
    #[test]
    fn a_continued_reply_finishes_the_json_it_began() {
        let schema = json!({
            "type": "object",
            "properties": {"color": {"enum": ["red", "blue"]}},
            "required": ["color"],
            "additionalProperties": false,
        });
        let settled = settle_json_schema(&schema, true).unwrap();
        let written = r#"{"color": "bl"#;
        let continued = ReplyGrammar {
            written: written.into(),
            ..(*settled).clone()
        };
        let rest = held_reply_text(&continued, &["{", "{\"", "red", "x", "u", "e", "\"}"]);
        assert_eq!(
            format!("{written}{rest}"),
            r#"{"color": "blue"}"#,
            "rest: {rest}"
        );
    }

    /// Text the format cannot continue — written where nothing held it, and
    /// already with the reader — lets the rest go: held, it could only add a
    /// second document.
    #[test]
    fn a_continued_reply_that_is_not_json_so_far_is_let_go() {
        let (pieces, names, eos) = vocab();
        let gv = GrammarVocab::from_pieces(&pieces, &names, &eos).unwrap();
        let masked = |grammar: &ReplyGrammar| {
            let mut held = HeldReply::new(&gv, grammar).unwrap();
            let mut scores = vec![1.0f32; names.len()];
            held.mask(&mut scores).unwrap();
            scores.iter().filter(|s| s.is_infinite()).count()
        };
        assert!(
            masked(&settle_json_object()) > 0,
            "control: a fresh reply is held"
        );
        let continued = ReplyGrammar {
            written: "Sure! Here is".into(),
            ..(*settle_json_object()).clone()
        };
        assert_eq!(masked(&continued), 0, "let go: nothing is ruled out");
    }

    #[test]
    fn the_end_of_reply_token_is_allowed_only_once_the_json_is_whole() {
        let (pieces, names, eos) = vocab();
        let gv = GrammarVocab::from_pieces(&pieces, &names, &eos).unwrap();
        let mut held = HeldReply::new(&gv, &settle_json_object()).unwrap();
        let end = eos[0] as usize;
        let mut scores = vec![0.0f32; names.len()];
        held.mask(&mut scores).unwrap();
        assert_eq!(scores[end], f32::NEG_INFINITY, "an empty reply is not JSON");
        for piece in ["{", "}"] {
            held.took(names.iter().position(|n| n == piece).unwrap() as u32)
                .unwrap();
        }
        let mut scores = vec![0.0f32; names.len()];
        held.mask(&mut scores).unwrap();
        assert!(scores[end].is_finite(), "`{{}}` is whole");
        let still_open = scores
            .iter()
            .enumerate()
            .filter(|(_, s)| s.is_finite())
            .count();
        assert_eq!(
            still_open, 1,
            "nothing may follow a whole object but the end"
        );
    }

    /// A check is handed the guesses the JSON could take next and no more —
    /// and asking moves nothing, so the reply still goes on from where it was.
    /// Red without the vocabulary bound: an id past it stops the matcher, and
    /// the next draw fails the reply.
    #[test]
    fn a_check_carries_only_the_guesses_the_json_allows() {
        let (pieces, names, eos) = vocab();
        let gv = GrammarVocab::from_pieces(&pieces, &names, &eos).unwrap();
        let mut held = HeldReply::new(&gv, &settle_json_object()).unwrap();
        let ids = |text: &[&str]| -> Vec<u32> {
            text.iter()
                .map(|p| names.iter().position(|n| n == p).unwrap() as u32)
                .collect()
        };
        let whole = ["{\"", "color", "\": ", "\"", "red", "\"}"];
        let mut past_the_object = ids(&whole);
        past_the_object.extend(ids(&["x"]));
        assert_eq!(held.guesses_it_allows(&past_the_object), whole.len());
        assert_eq!(
            held.guesses_it_allows(&ids(&["a", "{\""])),
            0,
            "JSON opens with `{{`"
        );
        let mut then_the_end = ids(&whole);
        then_the_end.push(eos[0]);
        assert_eq!(
            held.guesses_it_allows(&then_the_end),
            whole.len(),
            "the end is drawn, never guessed"
        );
        let past_the_vocabulary = names.len() as u32 + 1;
        assert_eq!(held.guesses_it_allows(&[past_the_vocabulary]), 0);
        // Nothing moved: the reply still opens, and still goes on.
        assert_eq!(held.guesses_it_allows(&ids(&whole)), whole.len());
        for id in ids(&whole) {
            let mut scores = vec![0.0f32; names.len()];
            held.mask(&mut scores).unwrap();
            assert!(scores[id as usize].is_finite());
            held.took(id).unwrap();
        }
    }

    #[test]
    fn a_mask_that_leaves_nothing_drawable_is_an_error() {
        let (pieces, names, eos) = vocab();
        let gv = GrammarVocab::from_pieces(&pieces, &names, &eos).unwrap();
        let mut held = HeldReply::new(&gv, &settle_json_object()).unwrap();
        let mut scores = vec![f32::NEG_INFINITY; names.len()];
        assert!(held.mask(&mut scores).is_err());
    }

    #[test]
    fn a_strict_schema_the_engine_cannot_hold_is_refused_at_the_door() {
        // A reference this node will never fetch.
        let schema =
            json!({"type": "object", "properties": {"a": {"$ref": "https://example.com/a.json"}}});
        assert!(matches!(
            settle_json_schema(&schema, true),
            Err(SwarmError::Validation(_))
        ));
        // Without `strict` the reply is still held to JSON.
        let loose = settle_json_schema(&schema, false).unwrap();
        assert_eq!(loose.schema["x-guidance"]["lenient"], json!(true));
        let text = held_reply_text(&loose, &["a", "{", "}"]);
        assert!(serde_json::from_str::<Value>(&text).is_ok(), "{text}");
    }

    /// Not a schema at all is a 400 whether or not `strict` was asked (#594:
    /// `{"type": "nonsense"}` was answered 200 with free text).
    #[test]
    fn a_schema_that_is_not_a_json_schema_is_refused_strict_or_not() {
        for bad in [
            json!({"type": "nonsense"}),
            json!({"type": "object", "properties": {"a": {"type": ["string", "banana"]}}}),
            json!({"type": "object", "required": "a"}),
            json!({"type": "object", "properties": []}),
            json!({"anyOf": [{"type": "string"}, 3]}),
        ] {
            for strict in [true, false] {
                let err = settle_json_schema(&bad, strict).expect_err(&bad.to_string());
                assert!(
                    err.to_string().contains("not a valid JSON Schema"),
                    "{bad}: {err}"
                );
            }
        }
        assert!(
            settle_json_schema(&json!({"type": ["string", "null"], "x-mine": 1}), true).is_ok()
        );
    }

    /// A reply no draw held is checked against a strict schema (#594's three
    /// violations: below a minimum, outside an enum, an extra property).
    #[test]
    fn a_finished_reply_is_checked_against_the_schema() {
        let schema = json!({
            "type": "object",
            "properties": {
                "city": {"type": "string", "enum": ["Trento", "Rome"]},
                "temp": {"type": "integer", "minimum": 100}
            },
            "required": ["city", "temp"],
            "additionalProperties": false
        });
        let grammar = settle_json_schema(&schema, true).unwrap();
        for bad in [
            r#"{"city": "Trento", "temp": 7}"#,
            r#"{"city": "Paris", "temp": 150}"#,
            r#"{"city": "Trento", "temp": 150, "country": "Italy"}"#,
            "The city is Trento.",
        ] {
            assert!(reply_matches(&grammar, bad).is_err(), "{bad}");
        }
        for good in [
            r#"{"city": "Trento", "temp": 150}"#,
            "{\n  \"city\":\"Rome\",\n  \"temp\": 120\n}\n",
        ] {
            assert_eq!(reply_matches(&grammar, good), Ok(()), "{good}");
        }
    }

    /// A reply whose members come in another order than the schema's is the
    /// same value (RFC 8259 § 4): a cloud provider's, a peer's or a split's
    /// reply is never refused for its order, nested or behind a `$ref` or an
    /// `anyOf` branch — and a wrong value in another order is still refused.
    #[test]
    fn a_reply_in_another_order_is_the_same_value() {
        let flat = settle_json_schema(
            &json!({
                "type": "object",
                "properties": {
                    "city": {"type": "string", "enum": ["Trento", "Rome"]},
                    "temp": {"type": "integer", "minimum": 100}
                },
                "required": ["city", "temp"],
                "additionalProperties": false
            }),
            true,
        )
        .unwrap();
        assert_eq!(
            reply_matches(&flat, r#"{"temp": 150, "city": "Rome"}"#),
            Ok(())
        );
        assert!(reply_matches(&flat, r#"{"temp": 7, "city": "Rome"}"#).is_err());
        let nested = settle_json_schema(
            &json!({
                "type": "object",
                "properties": {
                    "route": {"type": "string"},
                    "stops": {"type": "array", "items": {"$ref": "#/$defs/stop"}}
                },
                "required": ["route", "stops"],
                "additionalProperties": false,
                "$defs": {"stop": {
                    "type": "object",
                    "properties": {"name": {"type": "string"}, "minutes": {"type": "integer"}},
                    "required": ["name", "minutes"],
                    "additionalProperties": false
                }}
            }),
            true,
        )
        .unwrap();
        assert_eq!(
            reply_matches(
                &nested,
                r#"{"stops": [{"minutes": 5, "name": "A"}, {"name": "B", "minutes": 9}], "route": "7"}"#
            ),
            Ok(())
        );
        let branches = settle_json_schema(
            &json!({"anyOf": [
                {"type": "object", "properties": {"a": {"type": "integer"}},
                 "required": ["a"], "additionalProperties": false},
                {"type": "object", "properties": {"x": {"type": "string"}, "y": {"type": "string"}},
                 "required": ["x", "y"], "additionalProperties": false}
            ]}),
            true,
        )
        .unwrap();
        assert_eq!(reply_matches(&branches, r#"{"y": "1", "x": "2"}"#), Ok(()));
    }

    #[test]
    fn a_schema_that_is_not_an_object_is_refused() {
        assert!(matches!(
            settle_json_schema(&json!(true), false),
            Err(SwarmError::Validation(_))
        ));
    }

    #[test]
    fn the_callers_compiler_options_are_replaced_by_ours() {
        let schema = json!({"type": "object", "x-guidance": {"whitespace_flexible": true}});
        let settled = settle_json_schema(&schema, false).unwrap();
        assert_eq!(settled.schema["x-guidance"], compile_options(true));
    }

    /// The draw every worker reply goes through holds the reply — and refuses
    /// a draw whose grammar a call site forgot.
    #[test]
    fn the_worker_draw_holds_the_reply_and_refuses_a_forgotten_grammar() {
        let (pieces, names, eos) = vocab();
        let gv = GrammarVocab::from_pieces(&pieces, &names, &eos).unwrap();
        let grammar = settle_json_object();
        let params = crate::types::SamplingParams {
            temperature: 0.0,
            reply_grammar: Some(grammar.clone()),
            ..Default::default()
        };
        // The model's favourite is a markdown fence.
        let mut scores = vec![0.0f32; names.len()];
        scores[names.iter().position(|n| n == "```json").unwrap()] = 10.0;
        let logits = candle_core::Tensor::new(scores.as_slice(), &candle_core::Device::Cpu)
            .unwrap()
            .unsqueeze(0)
            .unwrap();
        let draw = crate::inference::tensor_util::sample_token_with_logprob_history;
        assert!(draw(&logits, &params, &[], None).is_err());
        let mut held = HeldReply::new(&gv, &grammar).unwrap();
        let (tok, _) = draw(&logits, &params, &[], Some(&mut held)).unwrap();
        assert!(
            names[tok as usize].starts_with('{'),
            "{}",
            names[tok as usize]
        );
    }

    #[test]
    fn a_model_with_no_end_of_reply_token_cannot_hold_a_reply() {
        let (pieces, names, _) = vocab();
        assert!(GrammarVocab::from_pieces(&pieces, &names, &[]).is_err());
    }
}
