//! `truncation: "auto"` on the Responses API (#592): a conversation too long
//! for the window loses its OLDEST turns until it fits, instead of failing.
//!
//! Prior art: OpenAI's Responses API — "auto": "if the input to this Response
//! exceeds the model's context window size, the model will truncate the
//! response to fit the context window by dropping items from the beginning of
//! the conversation"; "disabled" (the default) fails the request. Only this
//! server knows the window when it refuses, so the refusal itself is the
//! measure: [`crate::error::served_context_refusal`] reads its numbers (the
//! wording is wire format, a peer's refusal reads the same), the oldest turns
//! worth at least the excess go, and the request is asked again — a few times
//! at most, since a turn's size is only estimated here.

use axum::extract::State;
use axum::response::Response;
use bytes::{Bytes, BytesMut};
use futures::StreamExt;

use crate::api::openai::types::{
    ApiChatMessage, ChatCompletionRequest, ContentPart, MessageContent,
};
use crate::api::server::{AppState, JsonBody};
use crate::error::{ApiError, SwarmError};
use crate::types::Role;

/// What the Responses API's `truncation` asks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Truncation {
    /// Drop the oldest turns of a conversation the window cannot hold.
    Auto,
    /// Refuse it, naming how much to shorten — OpenAI's default.
    Disabled,
}

impl Truncation {
    /// The request's `truncation`. One that does not settle was refused by
    /// `translate::request_to_chat`, which every local path calls first.
    pub fn of(req: &super::types::ResponsesRequest) -> Self {
        Self::settle(req.truncation.as_deref()).unwrap_or(Self::Disabled)
    }

    /// `truncation` as sent: `"auto"`, `"disabled"` or absent; anything else
    /// is refused naming the field (#592: `"banana"` was answered 200).
    pub fn settle(sent: Option<&str>) -> Result<Self, SwarmError> {
        match sent {
            None | Some("disabled") => Ok(Self::Disabled),
            Some("auto") => Ok(Self::Auto),
            Some(other) => Err(SwarmError::Validation(format!(
                "truncation must be \"auto\" or \"disabled\", got {other:?}"
            ))),
        }
    }
}

/// How many times a conversation is asked again, shorter each time.
const MOST_RETRIES: usize = 8;

/// The ONE way the Responses API asks the chat door for its reply: with
/// `truncation: "auto"`, a refusal for length drops the oldest turns and asks
/// again. A streamed reply's refusal before its first token is an HTTP failure
/// (the chat door holds its head for it, #597), or — past that hold — inside
/// the stream, which is read up to its first generated text and handed on
/// whole, nothing of it lost or repeated.
pub async fn chat_in_the_window(
    state: AppState,
    headers: axum::http::HeaderMap,
    mut chat_req: ChatCompletionRequest,
    truncation: Truncation,
) -> Result<Response, ApiError> {
    let mut retries = 0;
    loop {
        let keep =
            (truncation == Truncation::Auto && retries < MOST_RETRIES).then(|| chat_req.clone());
        let answer = crate::api::openai::chat_completions(
            State(state.clone()),
            headers.clone(),
            JsonBody(chat_req),
        )
        .await;
        let Some(again) = keep else {
            return answer;
        };
        chat_req = again;
        let (answer, refusal) = match answer {
            Err(ApiError(e)) => {
                let refusal = crate::error::served_context_refusal(&e.to_string());
                (Err(ApiError(e)), refusal)
            }
            Ok(response) if chat_req.stream => refusal_at_the_start(response).await,
            Ok(response) => (Ok(response), None),
        };
        let Some(refusal) = refusal else {
            return answer;
        };
        let over = refusal.tokens.saturating_sub(refusal.limit).max(1);
        if !drop_oldest_turns(&mut chat_req.messages, over) {
            return answer.map_err(|ApiError(e)| ApiError(nothing_left_to_drop(e, retries > 0)));
        }
        retries += 1;
        tracing::info!(
            target: "swarmllm::api::openai::responses",
            tokens = refusal.tokens,
            limit = refusal.limit,
            turns_left = chat_req.messages.len(),
            "truncation auto: dropped the oldest turns of a conversation too long for the window"
        );
    }
}

/// A refusal for length that `auto` could not cure, saying so — in the
/// refusal's own class (`reclassify_flattened_error` over its text, so no class
/// is chosen here), or unchanged where that class is not one it reads.
///
/// A field report (2026-12-13) sent one 40,000-token turn with `auto` and with
/// `disabled` and got the same 400 word for word, so `auto` read as ignored.
/// It was not: OpenAI's `auto` drops items from the conversation to fit, and a
/// lone turn leaves nothing to drop — a refusal is the answer either way, and
/// what was missing is the sentence saying why `auto` did not help.
fn nothing_left_to_drop(refusal: SwarmError, dropped_some: bool) -> SwarmError {
    let said = if dropped_some {
        "truncation \"auto\" dropped every older turn it could; the system turns and the \
         last turn alone are still past the limit."
    } else {
        "truncation \"auto\" drops older turns to fit, and this input has none it can drop: \
         the last turn alone is past the limit."
    };
    crate::error::reclassify_flattened_error(&format!("{refusal} {said}")).unwrap_or(refusal)
}

/// A streamed chat reply read up to its first generated text: a refusal for
/// length before it is returned with the reply's numbers; otherwise the reply
/// is handed back with what was read put in front of the rest.
async fn refusal_at_the_start(
    response: Response,
) -> (
    Result<Response, ApiError>,
    Option<crate::error::ServedContextRefusal>,
) {
    let (parts, body) = response.into_parts();
    // Refused before its first word: the chat door answered the HTTP failure
    // its unstreamed sibling is (#597), the error object as the whole body.
    if !parts.status.is_success() {
        let bytes = axum::body::to_bytes(body, super::MAX_UPSTREAM_BODY_BYTES)
            .await
            .unwrap_or_default();
        let refusal = match StartOfStream::of(&String::from_utf8_lossy(&bytes)) {
            StartOfStream::Refused(message) => crate::error::served_context_refusal(&message),
            _ => None,
        };
        return (
            Ok(Response::from_parts(parts, axum::body::Body::from(bytes))),
            refusal,
        );
    }
    let mut rest = body.into_data_stream();
    let mut read: Vec<Bytes> = Vec::new();
    let mut pending = BytesMut::new();
    let mut refusal = None;
    'reading: while let Some(piece) = rest.next().await {
        let Ok(piece) = piece else {
            break;
        };
        pending.extend_from_slice(&piece);
        read.push(piece);
        for payload in super::stream::drain_sse_data_payloads(&mut pending) {
            match StartOfStream::of(&payload) {
                StartOfStream::Refused(message) => {
                    refusal = crate::error::served_context_refusal(&message);
                    break 'reading;
                }
                StartOfStream::Generating => break 'reading,
                StartOfStream::NotYet => {}
            }
        }
    }
    let read = futures::stream::iter(read.into_iter().map(Ok::<_, axum::Error>));
    let body = axum::body::Body::from_stream(read.chain(rest));
    (Ok(Response::from_parts(parts, body)), refusal)
}

/// What one `data:` payload of a chat stream says about its start.
#[derive(Debug, PartialEq, Eq)]
enum StartOfStream {
    /// The stream failed, with this message.
    Refused(String),
    /// Text, a call or a finish: the conversation fit.
    Generating,
    /// A role chunk, a status: keep reading.
    NotYet,
}

impl StartOfStream {
    fn of(payload: &str) -> Self {
        if payload.trim() == "[DONE]" {
            return Self::Generating;
        }
        let Ok(v) = serde_json::from_str::<serde_json::Value>(payload) else {
            return Self::NotYet;
        };
        if let Some(error) = v.get("error") {
            let message = error
                .get("message")
                .and_then(|m| m.as_str())
                .unwrap_or_default();
            return Self::Refused(message.to_string());
        }
        let started = v
            .get("choices")
            .and_then(|c| c.as_array())
            .is_some_and(|choices| {
                choices.iter().any(|c| {
                    let delta = c.get("delta");
                    let says = |k: &str| {
                        delta
                            .and_then(|d| d.get(k))
                            .is_some_and(|x| !x.is_null() && x.as_str() != Some(""))
                    };
                    says("content")
                        || says("reasoning_content")
                        || says("tool_calls")
                        || c.get("finish_reason").is_some_and(|f| !f.is_null())
                })
            });
        if started {
            Self::Generating
        } else {
            Self::NotYet
        }
    }
}

/// Drops the oldest turns — never a system turn, never the last turn — until
/// those dropped are estimated at `tokens_over` or more, then any turn left
/// before the first user turn, so the conversation still opens on one (Mistral's
/// and Gemma's templates refuse one that does not). `false` where nothing
/// could go.
pub fn drop_oldest_turns(messages: &mut Vec<ApiChatMessage>, tokens_over: usize) -> bool {
    let first = messages
        .iter()
        .position(|m| !matches!(m.role, Role::System))
        .unwrap_or(messages.len());
    let before = messages.len();
    let mut dropped_tokens = 0;
    while first + 1 < messages.len() && dropped_tokens < tokens_over {
        dropped_tokens += rough_tokens(&messages[first]);
        messages.remove(first);
    }
    while first + 1 < messages.len() && !matches!(messages[first].role, Role::User) {
        messages.remove(first);
    }
    messages.len() < before
}

/// A turn's size in tokens, estimated from its bytes (about four to a token in
/// English; a short estimate costs one more ask, never a wrong reply).
fn rough_tokens(m: &ApiChatMessage) -> usize {
    let text = match &m.content {
        MessageContent::Text(s) => s.len(),
        MessageContent::Parts(parts) => parts
            .iter()
            .map(|p| match p {
                ContentPart::Text { text } => text.len(),
                ContentPart::ImageUrl { .. } => 0,
            })
            .sum(),
    };
    let calls = m
        .tool_calls
        .as_ref()
        .map(|c| serde_json::to_string(c).map(|s| s.len()).unwrap_or(0))
        .unwrap_or(0);
    (text + calls) / 4 + 4
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One turn past the window under `auto` is still refused, in the same
    /// class (a 400) and with the same numbers — and now says `auto` had
    /// nothing to drop, rather than reading exactly as `disabled` does.
    #[test]
    fn a_lone_turn_past_the_window_says_auto_had_nothing_to_drop() {
        let refused = nothing_left_to_drop(crate::error::longer_than_served(40_011, 8_192), false);
        let SwarmError::Validation(said) = &refused else {
            panic!("the class changed: {refused:?}");
        };
        assert!(
            said.starts_with("This conversation is 40011 tokens"),
            "{said}"
        );
        assert!(
            said.ends_with(
                "this input has none it can drop: the last turn alone is past the limit."
            ),
            "{said}"
        );
        let refusal =
            crate::error::served_context_refusal(said).expect("still read for its numbers");
        assert_eq!((refusal.tokens, refusal.limit), (40_011, 8_192));
        let after_drops =
            nothing_left_to_drop(crate::error::longer_than_served(9_000, 8_192), true);
        assert!(after_drops
            .to_string()
            .contains("dropped every older turn it could"));
        // A class the reclassifier does not read is handed on untouched.
        let other = SwarmError::Internal("boom".into());
        assert_eq!(
            nothing_left_to_drop(other, false).to_string(),
            "Internal error: boom"
        );
    }

    fn turn(role: Role, text: &str) -> ApiChatMessage {
        ApiChatMessage {
            role,
            content: MessageContent::Text(text.to_string()),
            tool_calls: None,
            tool_call_id: None,
            name: None,
            cache_control: None,
        }
    }

    #[test]
    fn truncation_is_auto_disabled_or_refused_by_name() {
        assert_eq!(Truncation::settle(None).unwrap(), Truncation::Disabled);
        assert_eq!(
            Truncation::settle(Some("disabled")).unwrap(),
            Truncation::Disabled
        );
        assert_eq!(Truncation::settle(Some("auto")).unwrap(), Truncation::Auto);
        let err = Truncation::settle(Some("banana")).unwrap_err();
        assert!(err.to_string().contains("truncation"), "{err}");
    }

    /// The oldest turns go, the system turn and the question stay, and the
    /// conversation still opens on a user turn.
    #[test]
    fn the_oldest_turns_go_first_and_the_question_stays() {
        let long = "word ".repeat(400); // ~500 tokens by the estimate
        let mut m = vec![
            turn(Role::System, "be brief"),
            turn(Role::User, &long),
            turn(Role::Assistant, &long),
            turn(Role::User, "second question"),
            turn(Role::Assistant, "second answer"),
            turn(Role::User, "the question"),
        ];
        assert!(drop_oldest_turns(&mut m, 400));
        let roles: Vec<String> = m.iter().map(|t| format!("{:?}", t.role)).collect();
        assert_eq!(roles, ["System", "User", "Assistant", "User"]);
        assert!(matches!(&m[1].content, MessageContent::Text(t) if t == "second question"));
        // Only the question left: nothing more can go.
        let mut alone = vec![turn(Role::System, "s"), turn(Role::User, &long)];
        assert!(!drop_oldest_turns(&mut alone, 10_000));
        assert_eq!(alone.len(), 2);
    }

    /// A streamed chat request refused before its first token is now the HTTP
    /// failure (#597): `truncation: "auto"` still reads its numbers off it,
    /// and the failure is handed on whole.
    #[tokio::test]
    async fn a_streamed_refusal_answered_as_a_failure_is_read_for_its_numbers() {
        let message = "Validation error: This conversation is too long for m: 19613 tokens of \
                       prompt against a limit of 8192, which leaves no room for a reply.";
        let failure = crate::error::failure_response(
            axum::http::StatusCode::BAD_REQUEST,
            crate::error::error_object(message, "invalid_request_error", None),
        );
        let (answer, refusal) = refusal_at_the_start(failure).await;
        let refusal = refusal.expect("the refusal's numbers are read");
        assert_eq!((refusal.tokens, refusal.limit), (19613, 8192));
        let answer = answer.unwrap_or_else(|e| panic!("{}", e.0));
        assert_eq!(answer.status(), axum::http::StatusCode::BAD_REQUEST);
        let bytes = axum::body::to_bytes(answer.into_body(), usize::MAX)
            .await
            .unwrap();
        let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["error"]["message"], message);
    }

    #[test]
    fn a_streams_start_is_read_as_refused_generating_or_not_yet() {
        assert_eq!(
            StartOfStream::of(r#"{"error":{"message":"This conversation is too long"}}"#),
            StartOfStream::Refused("This conversation is too long".into())
        );
        assert_eq!(
            StartOfStream::of(r#"{"choices":[{"delta":{"role":"assistant","content":""}}]}"#),
            StartOfStream::NotYet
        );
        assert_eq!(
            StartOfStream::of(r#"{"choices":[{"delta":{"content":"Hi"}}]}"#),
            StartOfStream::Generating
        );
        assert_eq!(
            StartOfStream::of(r#"{"choices":[{"delta":{},"finish_reason":"stop"}]}"#),
            StartOfStream::Generating
        );
    }
}
