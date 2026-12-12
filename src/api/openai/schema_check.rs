//! A strict schema's reply is checked where no draw held it (#594).
//!
//! `response_format: {type: "json_schema", strict: true}` promises a reply the
//! schema accepts. A worker on this node that runs the model whole HOLDS it
//! (`inference::reply_grammar`, every draw masked); a split, a whole model
//! handed to a peer and the in-process executor only ASK for it in the prompt
//! (FUTURE_WORK #336), and a field report showed what asking gets from a small
//! model: a value under the minimum, one outside the enum, a property the
//! schema forbids — each answered 200. Prior art: OpenAI's strict mode never
//! answers a non-conforming reply; vLLM and llama.cpp hold it with a grammar
//! and have no unheld route to check. Ours checks the FINISHED reply against
//! the same grammar a worker holds it to (`reply_grammar::reply_matches`) and
//! answers a mismatch as a failure, never as the caller's data.
//!
//! Applied at the one door every chat route passes ([`super::chat_completions`]),
//! after the route answered: a held reply passes by construction, a cloud
//! provider's and a forwarding peer's were held or checked where they were
//! made, so the check is the same for every route and needs no route to say
//! whether it held. A reply that stopped for its length, or that is a tool
//! call, is not a finished value and is not checked — OpenAI's own strict
//! mode answers those as they are.

use std::collections::HashMap;
use std::sync::Arc;

use axum::body::{Body, Bytes};
use axum::response::Response;
use futures::StreamExt;
use serde_json::Value;

use crate::api::openai::types::{ChatCompletionRequest, ResponseFormat};
use crate::error::ApiError;
use crate::error::SwarmError;
use crate::inference::reply_grammar::{reply_matches, ReplyGrammar};

/// The most of a non-streamed reply read back to check it: far above any
/// reply a schema-bound request writes, and a bound on what a broken route
/// could make this hold.
const MOST_REPLY_BYTES: usize = 64 * 1024 * 1024;

/// The schema a request's reply must match, where the caller asked `strict`.
pub(super) struct StrictSchema(Arc<ReplyGrammar>);

impl StrictSchema {
    /// `Some` only for a `json_schema` asked `strict`, read from the grammar
    /// the door settled (`validate_chat_request`): a best-effort schema and
    /// `json_object` are held where they can be and asked elsewhere, as they
    /// always were.
    pub(super) fn of(req: &ChatCompletionRequest) -> Option<Self> {
        match (&req.response_format, &req.reply_grammar) {
            (Some(ResponseFormat::JsonSchema { json_schema }), Some(grammar))
                if json_schema.strict =>
            {
                Some(Self(grammar.clone()))
            }
            _ => None,
        }
    }

    /// The route's answer, checked: a non-streamed reply read whole, a stream
    /// read as it passes. Anything but a successful reply passes untouched.
    pub(super) async fn applied_to(self, response: Response) -> Result<Response, ApiError> {
        if !response.status().is_success() {
            return Ok(response);
        }
        let streamed = response
            .headers()
            .get(axum::http::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|t| t.starts_with("text/event-stream"));
        let (parts, body) = response.into_parts();
        if streamed {
            let mut reader = StreamCheck::new(self.0);
            let input = body
                .into_data_stream()
                .map(Some)
                .chain(futures::stream::iter([None]));
            let output = input.flat_map(move |chunk| {
                let out: Vec<Result<Bytes, axum::Error>> = match chunk {
                    Some(Ok(bytes)) => reader.read(&bytes).into_iter().map(Ok).collect(),
                    Some(Err(e)) => vec![Err(e)],
                    None => reader.rest().into_iter().map(Ok).collect(),
                };
                futures::stream::iter(out)
            });
            return Ok(Response::from_parts(parts, Body::from_stream(output)));
        }
        let bytes = axum::body::to_bytes(body, MOST_REPLY_BYTES)
            .await
            .map_err(|e| ApiError(SwarmError::Internal(format!("reading the reply back: {e}"))))?;
        if let Ok(reply) = serde_json::from_slice::<Value>(&bytes) {
            for choice in reply["choices"].as_array().into_iter().flatten() {
                let finished = choice["finish_reason"] == "stop";
                let calls = choice["message"]["tool_calls"]
                    .as_array()
                    .is_some_and(|c| !c.is_empty());
                if let (true, false, Some(text)) =
                    (finished, calls, choice["message"]["content"].as_str())
                {
                    reply_matches(&self.0, text).map_err(|why| ApiError(mismatch(&why)))?;
                }
            }
        }
        Ok(Response::from_parts(parts, Body::from(bytes)))
    }
}

/// The failure a reply that does not match is answered with.
fn mismatch(why: &str) -> SwarmError {
    SwarmError::Inference(format!(
        "the reply does not match the response_format schema asked with strict: {why}. \
         It was written on a route that only asks the model for the schema (a model \
         split across computers, or one another computer runs whole); retry, or \
         leave out strict to accept a best-effort reply"
    ))
}

/// A stream's events read as they pass: each choice's content gathered, and
/// the finish of a choice whose reply does not match replaced by a failure
/// frame (`api-surfaces` § "A stream that fails must say so": a failure carries
/// no finish delta).
struct StreamCheck {
    grammar: Arc<ReplyGrammar>,
    /// Bytes of an event not yet ended by its blank line.
    partial: Vec<u8>,
    /// Each choice's content so far, and whether it made a tool call.
    written: HashMap<u64, (String, bool)>,
}

impl StreamCheck {
    fn new(grammar: Arc<ReplyGrammar>) -> Self {
        Self {
            grammar,
            partial: Vec::new(),
            written: HashMap::new(),
        }
    }

    /// Every event `bytes` ends, each passed on or replaced.
    fn read(&mut self, bytes: &[u8]) -> Vec<Bytes> {
        self.partial.extend_from_slice(bytes);
        let mut out = Vec::new();
        while let Some(end) = self.partial.windows(2).position(|w| w == b"\n\n") {
            let event: Vec<u8> = self.partial.drain(..end + 2).collect();
            out.push(self.passed_on(event));
        }
        out
    }

    /// What is left at the stream's end, passed on as it came.
    fn rest(&mut self) -> Option<Bytes> {
        (!self.partial.is_empty()).then(|| Bytes::from(std::mem::take(&mut self.partial)))
    }

    fn passed_on(&mut self, event: Vec<u8>) -> Bytes {
        let data: String = String::from_utf8_lossy(&event)
            .lines()
            .filter_map(|l| l.strip_prefix("data:"))
            .map(|l| l.strip_prefix(' ').unwrap_or(l))
            .collect();
        let Ok(chunk) = serde_json::from_str::<Value>(&data) else {
            return Bytes::from(event);
        };
        for choice in chunk["choices"].as_array().into_iter().flatten() {
            let index = choice["index"].as_u64().unwrap_or(0);
            let (text, called) = self.written.entry(index).or_default();
            if let Some(piece) = choice["delta"]["content"].as_str() {
                text.push_str(piece);
            }
            *called |= choice["delta"]["tool_calls"].is_array();
            if choice["finish_reason"] == "stop" && !*called {
                if let Err(why) = reply_matches(&self.grammar, text) {
                    let frame = super::streaming::error_frame(
                        &crate::api::sse::StreamEvent::from_error(&mismatch(&why)),
                    );
                    return Bytes::from(format!("data: {frame}\n\n"));
                }
            }
        }
        Bytes::from(event)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn grammar() -> Arc<ReplyGrammar> {
        crate::inference::reply_grammar::settle_json_schema(
            &json!({
                "type": "object",
                "properties": {"city": {"type": "string", "enum": ["Trento", "Rome"]}},
                "required": ["city"],
                "additionalProperties": false
            }),
            true,
        )
        .unwrap()
    }

    fn chunk(content: Option<&str>, finish: Option<&str>) -> String {
        let delta = match content {
            Some(c) => json!({"content": c}),
            None => json!({}),
        };
        format!(
            "data: {}\n\n",
            json!({"object": "chat.completion.chunk",
                   "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})
        )
    }

    fn streamed(pieces: &[String]) -> String {
        let mut check = StreamCheck::new(grammar());
        // Fed in uneven slices: an event split across reads is read whole.
        let all: String = pieces.concat();
        let mut out = Vec::new();
        for slice in all.as_bytes().chunks(7) {
            out.extend(check.read(slice));
        }
        out.extend(check.rest());
        out.iter()
            .map(|b| String::from_utf8_lossy(b).into_owned())
            .collect()
    }

    #[test]
    fn a_streamed_reply_that_does_not_match_ends_in_a_failure_not_a_finish() {
        let out = streamed(&[
            chunk(Some("{\"city\": "), None),
            chunk(Some("\"Paris\"}"), None),
            chunk(None, Some("stop")),
            "data: [DONE]\n\n".into(),
        ]);
        assert!(
            out.contains("Paris"),
            "what was written still streams: {out}"
        );
        assert!(!out.contains("\"finish_reason\":\"stop\""), "{out}");
        assert!(out.contains("\"error\"") && out.contains("strict"), "{out}");
        assert!(
            !out.contains("<state>"),
            "the parser's state is not the caller's: {out}"
        );
        assert!(out.ends_with("data: [DONE]\n\n"), "{out}");
    }

    fn reply(content: &str, finish: &str) -> Response {
        let body = json!({"object": "chat.completion",
            "choices": [{"index": 0, "finish_reason": finish,
                         "message": {"role": "assistant", "content": content}}]});
        axum::response::IntoResponse::into_response(axum::Json(body))
    }

    #[tokio::test]
    async fn a_reply_that_does_not_match_is_answered_as_a_failure() {
        let err = StrictSchema(grammar())
            .applied_to(reply("{\"city\": \"Paris\"}", "stop"))
            .await
            .expect_err("Paris is outside the enum");
        assert!(matches!(err.0, SwarmError::Inference(_)), "{}", err.0);
        for (content, finish) in [
            ("{\"city\": \"Rome\"}", "stop"),
            ("{\"city\": \"Pa", "length"),
        ] {
            let ok = StrictSchema(grammar())
                .applied_to(reply(content, finish))
                .await
                .unwrap_or_else(|e| panic!("{content} passes: {}", e.0));
            let bytes = axum::body::to_bytes(ok.into_body(), 1 << 20).await.unwrap();
            let back: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(back["choices"][0]["message"]["content"], content);
        }
    }

    #[test]
    fn a_streamed_reply_that_matches_passes_untouched() {
        let pieces = [
            chunk(Some("{\"city\": "), None),
            chunk(Some("\"Rome\"}"), None),
            chunk(None, Some("stop")),
            ": keep-alive\n\n".into(),
            "data: [DONE]\n\n".into(),
        ];
        assert_eq!(streamed(&pieces), pieces.concat());
        // A reply cut by its length is not a finished value.
        let cut = [
            chunk(Some("{\"city\": \"Ro"), None),
            chunk(None, Some("length")),
        ];
        assert_eq!(streamed(&cut), cut.concat());
    }
}
