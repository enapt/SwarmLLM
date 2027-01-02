//! gpt-oss's "harmony" replies, rewritten into the shapes every reply reader
//! here already takes (#390 item 2, step 6).
//!
//! A gpt-oss reply is a run of messages, each a header and a body:
//! `<|channel|>analysis<|message|>…<|end|><|start|>assistant<|channel|>final<|message|>…`.
//! The prompt's own `<|start|>assistant` opens the first header, and the reply
//! ends on `<|return|>` or `<|call|>` — stop tokens, never in the text. Every
//! marker is a CONTROL token that a byte-level decode writes out as its text.
//!
//! llama.cpp master (`common/parsers/gpt-oss.cpp`, read 2026-11-02) parses
//! `<|start|>assistant` + the reply: an `analysis` body is reasoning; a
//! `commentary` body with no recipient (a preamble) and the `final` body are
//! content; a header naming ` to=functions.NAME` — in the role part or after
//! the channel — is a call whose body is its JSON arguments; a message to any
//! other recipient (a built-in browser or python tool) is consumed unseen; a
//! stray `<|channel|>commentary` before the real channel is tolerated.
//!
//! [`Reply`] rewrites that ONCE into what the readers already understand: the
//! reasoning as one leading `<think>…</think>` block (`REASONING_BLOCKS[0]`),
//! content as it is, a call as Hermes' `<tool_call>{"name": …, "arguments":
//! …}</tool_call>`. It is a choke point, not a reader of its own:
//! `finalize_reply_text` and `api::tool_parse::StreamingToolText` both pass a
//! reply through it when the prompt handed the model a harmony turn
//! ([`PromptOpened::Harmony`](super::PromptOpened::Harmony)), so a streamed and
//! an unstreamed reply split the same way on every surface. Text that does not
//! open with a harmony header passes untouched — a model that ignored its
//! format, or text this already rewrote — so a second pass changes nothing.
//!
//! **Muse Glimmer's replies are read here too**: the same
//! `<|start|>assistant` turn, but a message names only WHOM it is for —
//! ` to=self<|message|>…<|eom|><|start|>assistant to=user<|message|>…<|eot|>`
//! — with no channel. llama.cpp master (`common/parsers/muse-glimmer.cpp`,
//! read 2026-12-27): `self` is reasoning, `user` the answer, a tool's name a
//! call written in its ATEM markup ([`atem_call`]); the model's own template
//! adds `commentary`, said to the person between calls. `<|eom|>` ends a
//! message, `<|eot|>` the turn (a stop token).
//!
//! **And Inkling's**, 1 and 2, whose prompt hands the model no opening at all:
//! it ends on the last message's `<|end_message|>`, and the model writes every
//! header itself — `<|message_model|><|content_thinking|>…<|end_message|>
//! <|message_model|><|content_text|>…<|end_message|>`, a call
//! `<|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{…}}
//! <|end_message|>` ([`json_call`]) — until `<|content_model_end_sampling|>`,
//! its stop token. llama.cpp master (`common/parsers/inkling.cpp`, read
//! 2027-01-01) takes the call's name from the JSON; so does this.

/// The turn a harmony prompt hands the model: what [`super::PromptOpened::of`]
/// recognises at a rendered prompt's end.
pub(crate) const TURN: &str = "<|start|>assistant";

/// What an Inkling prompt ends on: the last message's own end. The model opens
/// its turn itself.
pub(crate) const INKLING_TURN: &str = "<|end_message|>";

/// Such a reply's scratchpad as `scratchpad_budget` holds it (#587): the
/// reasoning message's header, the marker that closes it, and the header of
/// the answer written after it when the budget is spent — so the model answers
/// rather than opening a second reasoning message. gpt-oss's, Muse's, then
/// Inkling's.
pub(crate) const SCRATCHPADS: [(&str, &str, &str); 3] = [
    (
        "<|channel|>analysis<|message|>",
        END,
        "<|start|>assistant<|channel|>final<|message|>",
    ),
    (
        " to=self<|message|>",
        EOM,
        "<|start|>assistant to=user<|message|>",
    ),
    (
        "<|message_model|><|content_thinking|>",
        END_MESSAGE,
        "<|message_model|><|content_text|>",
    ),
];

const START: &str = "<|start|>";
const END: &str = "<|end|>";
const MESSAGE: &str = "<|message|>";
const CHANNEL: &str = "<|channel|>";
const CONSTRAIN: &str = "<|constrain|>";
const RETURN: &str = "<|return|>";
const CALL: &str = "<|call|>";
/// Muse's end of a message, and of its turn.
const EOM: &str = "<|eom|>";
const EOT: &str = "<|eot|>";
/// Inkling's start of a message, its end, what ends its turn, and what kind of
/// body follows — which also ends the header.
const MODEL: &str = "<|message_model|>";
const END_MESSAGE: &str = INKLING_TURN;
const END_SAMPLING: &str = "<|content_model_end_sampling|>";
const THINKING: &str = "<|content_thinking|>";
const TEXT: &str = "<|content_text|>";
const INVOKE: &str = "<|content_invoke_tool_json|>";

/// What ends a message's body. `<|start|>` without an `<|end|>` before it
/// opens the next header all the same.
const BODY_ENDS: &[&str] = &[END, START, RETURN, CALL, EOM, EOT];

/// The same in an Inkling reply. A list each, so that an answer may quote the
/// other's markers.
const INKLING_BODY_ENDS: &[&str] = &[END_MESSAGE, MODEL, END_SAMPLING];

/// What ends a header and begins its body.
const HEADER_ENDS: [&str; 4] = [MESSAGE, THINKING, TEXT, INVOKE];

/// What a header can open with: after the prompt's `<|start|>assistant`, a
/// channel or a recipient; after an `<|end|>`, the next `<|start|>`. An
/// Inkling reply opens with a header of its own.
const HEADER_OPENERS: [&str; 9] = [
    CHANNEL, START, " to=", CONSTRAIN, MESSAGE, MODEL, THINKING, TEXT, INVOKE,
];

/// A "header" longer than this with no `<|message|>` is not one. Real headers
/// are a few dozen characters (`<|start|>assistant to=functions.get_weather
/// <|channel|>commentary <|constrain|>json`); this only stops a reply that
/// lost its format from being held back to its end.
const HEADER_LIMIT: usize = 256;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Body {
    /// `analysis`: the scratchpad.
    Reasoning,
    /// `final`, or a preamble on `commentary`: the answer.
    Content,
    /// A call's arguments — JSON, or Muse's markup — gathered until it ends.
    Call,
    /// A message to a recipient that is not a function the caller offered, or
    /// reasoning after the answer began: consumed, as llama.cpp does.
    Unseen,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum State {
    /// Reading a header, up to its `<|message|>`.
    Header,
    Body(Body),
    /// The reply did not open as harmony: everything passes as it is.
    Plain,
}

/// One harmony reply, rewritten as it arrives — see the module docs.
pub(crate) struct Reply {
    state: State,
    /// Text not yet rewritten: a header being read, or a body's tail that
    /// may be the start of a marker.
    held: String,
    /// Still before the first header: whether the reply is harmony at all is
    /// decided there.
    first: bool,
    /// What ends a body here: the reply's own family's markers, known from
    /// its first header.
    ends: &'static [&'static str],
    /// The call being read: its function's name and its arguments so far.
    call: Option<(String, String)>,
    /// `<think>` written, `</think>` not yet.
    thinking: bool,
    /// The last reasoning message ended with `<|end|>` — the scratchpad is
    /// whole, so the reply's end may close it.
    reasoning_ended: bool,
    /// Content or a call has begun: later reasoning is not shown, since the
    /// readers take one leading block, and an answer never carries it.
    answered: bool,
    /// Any content written: a later content message is set apart from it.
    wrote_content: bool,
    /// The current message has written nothing yet.
    fresh: bool,
    finished: bool,
}

impl Reply {
    pub(crate) fn new() -> Self {
        Self {
            state: State::Header,
            held: String::new(),
            first: true,
            ends: BODY_ENDS,
            call: None,
            thinking: false,
            reasoning_ended: false,
            answered: false,
            wrote_content: false,
            fresh: true,
            finished: false,
        }
    }

    /// Take the next piece of the reply; returns the rewritten text it made
    /// ready (possibly none — a header, or what may begin a marker, waits).
    pub(crate) fn push(&mut self, raw: &str) -> String {
        let mut out = String::new();
        self.held.push_str(raw);
        loop {
            match self.state {
                State::Plain => {
                    out.push_str(&std::mem::take(&mut self.held));
                    return out;
                }
                State::Header => {
                    let end = HEADER_ENDS
                        .iter()
                        .filter_map(|m| self.held.find(m).map(|at| (at, *m)))
                        .min();
                    if let Some((at, marker)) = end {
                        let header = self.held[..at].to_string();
                        self.held.drain(..at + marker.len());
                        if std::mem::replace(&mut self.first, false) && marker != MESSAGE {
                            self.ends = INKLING_BODY_ENDS;
                        }
                        self.open(read_header(&header, marker), &mut out);
                        continue;
                    }
                    // As written (` to=` opens with its space) and past any
                    // whitespace before a header.
                    let raw = self.held.as_str();
                    let h = raw.trim_start_matches(['\n', '\r', ' ']);
                    let opens = HEADER_OPENERS
                        .iter()
                        .any(|o| raw.starts_with(o) || h.starts_with(o));
                    let may_open = HEADER_OPENERS
                        .iter()
                        .any(|o| o.starts_with(raw) || o.starts_with(h));
                    if (opens && self.held.len() <= HEADER_LIMIT) || may_open {
                        return out; // wait for the rest of the header
                    }
                    if self.first {
                        self.state = State::Plain;
                    } else {
                        // Text after an `<|end|>` with no header: the model
                        // went on writing — read it as content.
                        self.open(Header::Content, &mut out);
                    }
                }
                State::Body(kind) => {
                    let end = self
                        .ends
                        .iter()
                        .filter_map(|m| self.held.find(m).map(|at| (at, *m)))
                        .min();
                    match end {
                        Some((at, marker)) => {
                            let body = self.held[..at].to_string();
                            // `<|start|>` stays: it opens the next header.
                            let consumed = if marker == START || marker == MODEL {
                                at
                            } else {
                                at + marker.len()
                            };
                            self.held.drain(..consumed);
                            self.write(kind, &body, &mut out);
                            self.close(kind, matches!(marker, END | EOM | END_MESSAGE), &mut out);
                            self.state = State::Header;
                        }
                        None => {
                            let keep = marker_prefix_len(&self.held, self.ends);
                            let ready = self.held.len() - keep;
                            let body = self.held[..ready].to_string();
                            self.held.drain(..ready);
                            self.write(kind, &body, &mut out);
                            return out;
                        }
                    }
                }
            }
        }
    }

    /// The reply has ended: everything still held, rewritten. A call is
    /// closed — it ended on `<|call|>`, which never reaches the text — and a
    /// scratchpad its own `<|end|>` closed is closed; one the reply was cut
    /// off inside stays open, as every reader expects of an unfinished block.
    /// A second call returns nothing.
    pub(crate) fn finish(&mut self) -> String {
        let mut out = String::new();
        if std::mem::replace(&mut self.finished, true) {
            return out;
        }
        match self.state {
            State::Plain => out.push_str(&std::mem::take(&mut self.held)),
            // Never decided: what is held is whitespace or the start of a
            // marker, and the reply is not harmony after all.
            State::Header if self.first => out.push_str(&std::mem::take(&mut self.held)),
            // An unfinished header is markup.
            State::Header => self.held.clear(),
            State::Body(kind) => {
                let rest = std::mem::take(&mut self.held);
                self.write(kind, &rest, &mut out);
                match kind {
                    Body::Call => self.write_call(true, &mut out),
                    _ => self.close(kind, false, &mut out),
                }
            }
        }
        if self.thinking && self.reasoning_ended {
            out.push_str("</think>");
            self.thinking = false;
        }
        out
    }

    /// A header has ended, at its `<|message|>` or its like: begin its body.
    fn open(&mut self, header: Header, out: &mut String) {
        self.fresh = true;
        let kind = match header {
            Header::Reasoning if self.answered => Body::Unseen,
            Header::Reasoning => {
                self.reasoning_ended = false;
                Body::Reasoning
            }
            Header::Content => {
                self.end_thinking(out);
                self.answered = true;
                Body::Content
            }
            Header::Call(name) => {
                self.end_thinking(out);
                self.answered = true;
                self.call = Some((name, String::new()));
                Body::Call
            }
            Header::Unseen => Body::Unseen,
        };
        self.state = State::Body(kind);
    }

    fn write(&mut self, kind: Body, text: &str, out: &mut String) {
        if text.is_empty() {
            return;
        }
        match kind {
            Body::Reasoning => {
                if !self.thinking {
                    out.push_str("<think>");
                    self.thinking = true;
                } else if self.fresh {
                    out.push_str("\n\n");
                }
                out.push_str(text);
            }
            Body::Content => {
                if self.fresh && self.wrote_content {
                    out.push_str("\n\n");
                }
                out.push_str(text);
                self.wrote_content = true;
            }
            Body::Call => {
                if let Some((_, args)) = self.call.as_mut() {
                    args.push_str(text);
                }
            }
            Body::Unseen => {}
        }
        self.fresh = false;
    }

    /// A body has ended — at `<|end|>` when `ended` says so.
    fn close(&mut self, kind: Body, ended: bool, out: &mut String) {
        match kind {
            Body::Reasoning => self.reasoning_ended = ended,
            Body::Call => self.write_call(false, out),
            Body::Content | Body::Unseen => {}
        }
    }

    fn end_thinking(&mut self, out: &mut String) {
        if self.thinking {
            out.push_str("</think>\n\n");
            self.thinking = false;
        }
    }

    /// The call as Hermes writes one. Arguments that are not JSON (the
    /// header's `<|constrain|>json` makes them JSON) are passed as a string,
    /// so the call still reaches the caller rather than its markup.
    ///
    /// Arguments the REPLY ended inside of (`reply_ended`) are left open, as a
    /// model writing Hermes itself leaves them: whether that is a call its
    /// writer finished a bracket short or one cut off is `tool_parse::CutShort`'s
    /// question, and a closed one never reached it (pre-release review,
    /// 2026-12-24).
    fn write_call(&mut self, reply_ended: bool, out: &mut String) {
        let Some((name, args)) = self.call.take() else {
            return;
        };
        let args = args.trim();
        if args.starts_with(ATEM_OPEN) {
            atem_call(args, &name, out);
            return;
        }
        if self.ends == INKLING_BODY_ENDS {
            json_call(args, &name, reply_ended, out);
            return;
        }
        let name = serde_json::Value::String(name).to_string();
        let arguments = match serde_json::from_str::<serde_json::Value>(args) {
            Ok(_) => args.to_string(),
            // A call without arguments, or cut before its first: one bracket
            // short, which is closed only where the model ended its own turn.
            Err(_) if reply_ended && args.is_empty() => {
                out.push_str(&format!("{{\"name\": {name}, \"arguments\": {{}}"));
                return;
            }
            Err(_) if reply_ended && args.starts_with('{') => {
                out.push_str(&format!(
                    "<tool_call>\n{{\"name\": {name}, \"arguments\": {args}"
                ));
                return;
            }
            Err(_) => serde_json::Value::String(args.to_string()).to_string(),
        };
        out.push_str(&format!(
            "<tool_call>\n{{\"name\": {name}, \"arguments\": {arguments}}}\n</tool_call>"
        ));
    }
}

/// What a header says its body is.
#[derive(Debug, PartialEq, Eq)]
enum Header {
    Reasoning,
    Content,
    Call(String),
    Unseen,
}

/// Read one header — everything between the previous body's end and
/// `<|message|>`: an optional `<|start|>ROLE`, a recipient (` to=…`) in the
/// role part or after the channel, the channel (the LAST `<|channel|>`, past a
/// stray `<|channel|>commentary`), an optional `<|constrain|>TYPE`. An Inkling
/// header says what it is with the marker that ended it, and holds a name at
/// most.
fn read_header(header: &str, ended_by: &str) -> Header {
    match ended_by {
        THINKING => return Header::Reasoning,
        TEXT => return Header::Content,
        INVOKE => return Header::Call(header.trim().trim_start_matches(MODEL).trim().to_string()),
        _ => {}
    }
    if let Some(after) = header.strip_prefix(START) {
        let role_end = after
            .find(|c: char| c.is_whitespace() || c == '<')
            .unwrap_or(after.len());
        if &after[..role_end] != "assistant" {
            return Header::Unseen;
        }
    }
    let word = |s: &str| -> String {
        let end = s
            .find(|c: char| c.is_whitespace() || c == '<')
            .unwrap_or(s.len());
        s[..end].to_string()
    };
    // `to=assistant` is a stray commentary's, addressed back to the model.
    let recipient = header
        .match_indices("to=")
        .map(|(at, _)| word(&header[at + 3..]))
        .filter(|r| !r.is_empty() && r != "assistant")
        .last();
    if let Some(recipient) = recipient {
        // Muse names whom a message is for, and no channel.
        if !header.contains(CHANNEL) && !recipient.starts_with("functions.") {
            return match recipient.as_str() {
                "self" => Header::Reasoning,
                "user" | "commentary" => Header::Content,
                _ => Header::Call(recipient),
            };
        }
        return match recipient.strip_prefix("functions.") {
            Some(name) if !name.is_empty() => Header::Call(name.to_string()),
            _ => Header::Unseen,
        };
    }
    let channel = header
        .rfind(CHANNEL)
        .map(|at| word(&header[at + CHANNEL.len()..]))
        .unwrap_or_default();
    if channel == "analysis" {
        Header::Reasoning
    } else {
        Header::Content
    }
}

/// Inkling's call, `{"name":"get_weather","args":{…}}`, rewritten as Hermes' into
/// `out`. `named` is the header's, for a body that gives none. A call the reply
/// was cut off inside (`reply_ended`) is left as open as it was, like a harmony
/// one ([`Reply::write_call`]).
fn json_call(body: &str, named: &str, reply_ended: bool, out: &mut String) {
    use serde_json::{Map, Value};
    const ARGS: &str = "\"args\":";
    let quoted = |s: &str| Value::String(s.to_string()).to_string();
    let call = |name: &str, arguments: &str| {
        format!(
            "<tool_call>\n{{\"name\": {}, \"arguments\": {arguments}",
            quoted(name)
        )
    };
    if let Ok(whole) = serde_json::from_str::<Map<String, Value>>(body) {
        let name = whole.get("name").and_then(Value::as_str).unwrap_or(named);
        let arguments = whole
            .get("args")
            .map_or_else(|| "{}".to_string(), Value::to_string);
        out.push_str(&call(name, &arguments));
        out.push_str("}\n</tool_call>");
        return;
    }
    let (head, arguments) = body.split_once(ARGS).unwrap_or((body, ""));
    let name = head
        .split_once("\"name\":")
        .and_then(|(_, rest)| rest.trim_start().strip_prefix('"')?.split_once('"'))
        .map_or(named, |(name, _)| name);
    let arguments = arguments.trim();
    if !reply_ended {
        out.push_str(&call(name, &quoted(arguments)));
        out.push_str("}\n</tool_call>");
    } else if arguments.is_empty() {
        out.push_str(&call(name, "{"));
    } else {
        out.push_str(&call(name, arguments));
    }
}

const ATEM_OPEN: &str = "<atem:";

/// Muse's call markup, rewritten as Hermes' calls into `out`:
///
/// ```text
/// <atem:function_calls>
/// <atem:invoke name="get_weather">
/// <atem:parameter name="city">Paris</atem:parameter>
/// </atem:invoke>
/// </atem:function_calls>
/// ```
///
/// Every value is written as the text it is, "spaces are not stripped"; the
/// request's schema types it afterwards, as it does any call's
/// (`tool_parse::RequestTools::type_the_arguments`). A call the reply was cut
/// off inside is left as open as it was, like a JSON one
/// ([`Reply::write_call`]). `named` is the header's recipient, for an invoke
/// with no name of its own.
fn atem_call(body: &str, named: &str, out: &mut String) {
    const INVOKE: &str = "<atem:invoke";
    const INVOKE_END: &str = "</atem:invoke>";
    const PARAMETER: &str = "<atem:parameter";
    const PARAMETER_END: &str = "</atem:parameter>";
    let json = |s: &str| serde_json::Value::String(s.to_string()).to_string();
    // A tag's `name` and what follows its `>`; `None` where it never closed.
    let tag = |after: &str| -> Option<(String, usize)> {
        let end = after.find('>')?;
        let name = after[..end]
            .split_once("name=\"")
            .and_then(|(_, rest)| rest.split_once('"'))
            .map(|(name, _)| unescaped(name))
            .unwrap_or_default();
        Some((name, end + 1))
    };
    let mut rest = body;
    let mut invokes = 0;
    while let Some(at) = rest.find(INVOKE) {
        let after = &rest[at + INVOKE.len()..];
        let Some((name, from)) = tag(after) else {
            break;
        };
        invokes += 1;
        let name = if name.is_empty() { named } else { &name };
        out.push_str(&format!(
            "<tool_call>\n{{\"name\": {}, \"arguments\": {{",
            json(name)
        ));
        rest = &after[from..];
        let mut arguments = 0;
        loop {
            let next = rest.find(PARAMETER);
            let end = rest.find(INVOKE_END);
            match (next, end) {
                (Some(next), end) if end.is_none_or(|end| next < end) => {
                    let after = &rest[next + PARAMETER.len()..];
                    let Some((key, from)) = tag(after) else {
                        return;
                    };
                    let comma = if arguments == 0 { "" } else { ", " };
                    arguments += 1;
                    out.push_str(&format!("{comma}{}: ", json(&key)));
                    let value = &after[from..];
                    let Some(to) = value.find(PARAMETER_END) else {
                        // Cut inside the value: its closing quote with it.
                        let open = json(value);
                        out.push_str(&open[..open.len() - 1]);
                        return;
                    };
                    out.push_str(&json(&value[..to]));
                    rest = &value[to + PARAMETER_END.len()..];
                }
                (_, Some(end)) => {
                    out.push_str("}}\n</tool_call>");
                    rest = &rest[end + INVOKE_END.len()..];
                    break;
                }
                _ => return,
            }
        }
    }
    if invokes == 0 {
        // Cut before its first invoke: a call to the one it was written to.
        out.push_str(&format!(
            "<tool_call>\n{{\"name\": {}, \"arguments\": {{",
            json(named)
        ));
    }
}

/// An attribute as Muse's template escapes it (`esc_attr`), read back.
fn unescaped(name: &str) -> String {
    name.replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}

/// How much of `text`'s end may be the start of one of the markers that end a
/// body, `ends`.
fn marker_prefix_len(text: &str, ends: &[&str]) -> usize {
    let longest = ends.iter().map(|m| m.len()).max().unwrap_or(0);
    (1..longest.min(text.len() + 1))
        .rev()
        .find(|&k| {
            let at = text.len() - k;
            text.is_char_boundary(at) && ends.iter().any(|m| m.starts_with(&text[at..]))
        })
        .unwrap_or(0)
}

/// A whole reply, rewritten.
#[cfg(test)]
pub(crate) fn rewrite(raw: &str) -> String {
    let mut reply = Reply::new();
    let mut out = reply.push(raw);
    out.push_str(&reply.finish());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every reply, fed whole and fed one character at a time, rewrites the
    /// same — a stream splits a reply where it likes.
    fn both_ways(raw: &str) -> String {
        let whole = rewrite(raw);
        let mut reply = Reply::new();
        let mut bits = String::new();
        for c in raw.chars() {
            bits.push_str(&reply.push(&c.to_string()));
        }
        bits.push_str(&reply.finish());
        assert_eq!(whole, bits, "chunking changed the rewrite of {raw:?}");
        whole
    }

    #[test]
    fn reasoning_then_an_answer() {
        assert_eq!(
            both_ways(
                "<|channel|>analysis<|message|>The user greets.<|end|>\
                 <|start|>assistant<|channel|>final<|message|>Hello!"
            ),
            "<think>The user greets.</think>\n\nHello!"
        );
        // No reasoning at all.
        assert_eq!(both_ways("<|channel|>final<|message|>Hi."), "Hi.");
        // The real gpt-oss-20b's greedy reply (`gpt-oss-20b-MXFP4.gguf`, this
        // engine and llama.cpp master alike, 2026-11-02) to "What is the capital
        // of France? Answer in one sentence.", its closing `<|return|>` a stop.
        assert_eq!(
            both_ways(
                "<|channel|>analysis<|message|>The user asks: \"What is the capital of France? \
                 Answer in one sentence.\" So answer: \"The capital of France is Paris.\" That's \
                 one sentence.<|end|><|start|>assistant<|channel|>final<|message|>The capital of \
                 France is Paris."
            ),
            "<think>The user asks: \"What is the capital of France? Answer in one sentence.\" So \
             answer: \"The capital of France is Paris.\" That's one sentence.</think>\n\nThe \
             capital of France is Paris."
        );
    }

    /// A call, in either place gpt-oss names its recipient, ends on
    /// `<|call|>` — a stop token, so the text just ends — and becomes the
    /// Hermes call the readers parse.
    #[test]
    fn a_call_in_either_header_shape() {
        let call = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\":\"Paris\"}}\n</tool_call>";
        assert_eq!(
            both_ways(
                "<|channel|>analysis<|message|>Need weather.<|end|><|start|>assistant\
                 <|channel|>commentary to=functions.get_weather <|constrain|>json\
                 <|message|>{\"city\":\"Paris\"}"
            ),
            format!("<think>Need weather.</think>\n\n{call}")
        );
        assert_eq!(
            both_ways(
                " to=functions.get_weather<|channel|>commentary json<|message|>{\"city\":\"Paris\"}"
            ),
            call
        );
        // Arguments that are not JSON still make a call, as a string.
        assert_eq!(
            both_ways("<|channel|>commentary to=functions.run<|message|>ls -la"),
            "<tool_call>\n{\"name\": \"run\", \"arguments\": \"ls -la\"}\n</tool_call>"
        );
        // Cut off inside its arguments, a call stays as open as it was left.
        assert_eq!(
            both_ways("<|channel|>commentary to=functions.run<|message|>{\"dir\": \"/tm"),
            "<tool_call>\n{\"name\": \"run\", \"arguments\": {\"dir\": \"/tm"
        );
    }

    /// A preamble on the commentary channel is content, set apart from the
    /// answer after it; a stray `<|channel|>commentary` before the real
    /// channel is passed over; a built-in tool's message is not shown.
    #[test]
    fn preambles_strays_and_built_in_tools() {
        assert_eq!(
            both_ways(
                "<|channel|>commentary<|message|>Let me check.<|end|>\
                 <|start|>assistant<|channel|>final<|message|>It is 4."
            ),
            "Let me check.\n\nIt is 4."
        );
        assert_eq!(
            both_ways(
                "<|channel|>commentary to=assistant<|channel|>analysis<|message|>Hmm.<|end|>\
                 <|start|>assistant<|channel|>final<|message|>Yes."
            ),
            "<think>Hmm.</think>\n\nYes."
        );
        assert_eq!(
            both_ways(
                "<|channel|>analysis<|message|>Search.<|end|><|start|>assistant to=browser.search\
                 <|channel|>commentary json<|message|>{\"query\":\"x\"}<|end|>\
                 <|start|>assistant<|channel|>final<|message|>Done."
            ),
            "<think>Search.</think>\n\nDone."
        );
    }

    /// Two analysis messages are one scratchpad; reasoning after the answer
    /// began is never shown as the answer.
    #[test]
    fn reasoning_is_one_leading_block() {
        assert_eq!(
            both_ways(
                "<|channel|>analysis<|message|>One.<|end|><|start|>assistant<|channel|>analysis\
                 <|message|>Two.<|end|><|start|>assistant<|channel|>final<|message|>Three."
            ),
            "<think>One.\n\nTwo.</think>\n\nThree."
        );
        assert_eq!(
            both_ways(
                "<|channel|>final<|message|>Answer.<|end|><|start|>assistant<|channel|>analysis\
                 <|message|>Afterthought."
            ),
            "Answer."
        );
    }

    /// A reply cut off inside its reasoning leaves the block open, as every
    /// reader expects of an unfinished scratchpad; one whose reasoning ended
    /// and nothing followed closes it.
    #[test]
    fn where_a_reply_ends() {
        assert_eq!(
            both_ways("<|channel|>analysis<|message|>Still thinking"),
            "<think>Still thinking"
        );
        assert_eq!(
            both_ways("<|channel|>analysis<|message|>Done thinking.<|end|>"),
            "<think>Done thinking.</think>"
        );
        // Cut off inside the next header: the header is markup.
        assert_eq!(
            both_ways("<|channel|>analysis<|message|>A.<|end|><|start|>assistant<|chan"),
            "<think>A.</think>"
        );
    }

    /// Text that does not open as harmony passes untouched — a model that
    /// ignored its format, a reply this already rewrote — so a second pass
    /// changes nothing.
    #[test]
    fn what_is_not_harmony_passes() {
        for text in [
            "Plain answer.",
            "<think>x</think>\n\nAnswer",
            "<|im_end|>odd",
            "",
            "  ",
        ] {
            assert_eq!(both_ways(text), text);
        }
        let once = rewrite(
            "<|channel|>analysis<|message|>R.<|end|><|start|>assistant<|channel|>final<|message|>A.",
        );
        assert_eq!(rewrite(&once), once);
        // Text after an `<|end|>` with no header is still the answer's.
        assert_eq!(
            both_ways("<|channel|>final<|message|>A.<|end|>B."),
            "A.\n\nB."
        );
        // A body keeps what only looks like the start of a marker.
        assert_eq!(both_ways("<|channel|>final<|message|>a <| b"), "a <| b");
    }

    /// Muse Glimmer names whom a message is for and no channel: `self` is the
    /// scratchpad, `user` the answer, `commentary` a word to the person before
    /// a call, and a tool's name a call in its own markup.
    #[test]
    fn muse_names_a_recipient_for_every_message() {
        assert_eq!(
            both_ways(
                " to=self<|message|>The user greets.<|eom|>\
                 <|start|>assistant to=user<|message|>Hello!"
            ),
            "<think>The user greets.</think>\n\nHello!"
        );
        assert_eq!(both_ways(" to=user<|message|>Hi.<|eot|>"), "Hi.");
        assert_eq!(
            both_ways(" to=self<|message|>Still thinking"),
            "<think>Still thinking"
        );
        assert_eq!(
            both_ways(
                " to=self<|message|>Look it up.<|eom|><|start|>assistant to=commentary<|message|>\
                 One moment.<|eom|><|start|>assistant to=get_weather<|message|>\
                 <atem:function_calls>\n<atem:invoke name=\"get_weather\">\n\
                 <atem:parameter name=\"city\">Paris</atem:parameter>\n\
                 <atem:parameter name=\"days\">3</atem:parameter>\n\
                 </atem:invoke>\n</atem:function_calls>"
            ),
            "<think>Look it up.</think>\n\nOne moment.<tool_call>\n{\"name\": \"get_weather\", \
             \"arguments\": {\"city\": \"Paris\", \"days\": \"3\"}}\n</tool_call>"
        );
    }

    /// Two calls are two messages; a value keeps its lines, quotes and spaces;
    /// a call without arguments is one; a cut call stays as open as it was.
    #[test]
    fn muse_calls_become_hermes_calls() {
        let call = |name: &str, inside: &str| {
            format!(
                " to={name}<|message|><atem:function_calls>\n<atem:invoke name=\"{name}\">\n{inside}"
            )
        };
        let done = "</atem:invoke>\n</atem:function_calls>";
        let two = format!(
            "{}{done}<|eom|><|start|>assistant{}{done}",
            call(
                "write",
                "<atem:parameter name=\"text\"> a \"b\"\n\tc </atem:parameter>\n"
            ),
            call("now", "")
        );
        assert_eq!(
            both_ways(&two),
            "<tool_call>\n{\"name\": \"write\", \"arguments\": {\"text\": \" a \\\"b\\\"\\n\\tc \"}}\n</tool_call>\
             <tool_call>\n{\"name\": \"now\", \"arguments\": {}}\n</tool_call>"
        );
        assert_eq!(
            both_ways(&call("write", "<atem:parameter name=\"text\">half a lin")),
            "<tool_call>\n{\"name\": \"write\", \"arguments\": {\"text\": \"half a lin"
        );
        assert_eq!(
            both_ways(" to=write<|message|><atem:function_calls>"),
            "<tool_call>\n{\"name\": \"write\", \"arguments\": {"
        );
        // gpt-oss's own tools keep their channel, and stay unseen.
        assert_eq!(
            both_ways("<|channel|>commentary to=browser.search<|message|>{\"q\":1}"),
            ""
        );
    }

    /// Inkling opens every message itself, its first too, and names its kind
    /// with the marker its header ends on.
    #[test]
    fn inkling_opens_its_own_turn() {
        assert_eq!(
            both_ways(
                "<|message_model|><|content_thinking|>The user greets.<|end_message|>\
                 <|message_model|><|content_text|>Hello!<|end_message|>"
            ),
            "<think>The user greets.</think>\n\nHello!"
        );
        assert_eq!(
            both_ways(
                "<|message_model|><|content_text|>Hi.<|end_message|><|content_model_end_sampling|>"
            ),
            "Hi."
        );
        assert_eq!(
            both_ways("<|message_model|><|content_thinking|>Still thinking"),
            "<think>Still thinking"
        );
        // Cut between the two, in the next header.
        assert_eq!(
            both_ways("<|message_model|><|content_thinking|>A.<|end_message|><|message_mo"),
            "<think>A.</think>"
        );
        // An answer in two messages, and one that quotes another family's marker.
        assert_eq!(
            both_ways(
                "<|message_model|><|content_text|>One <|end|> two.<|end_message|>\
                 <|message_model|><|content_text|>Three."
            ),
            "One <|end|> two.\n\nThree."
        );
    }

    /// Its calls carry their name twice, and the JSON's is the one that counts.
    #[test]
    fn inkling_calls_become_hermes_calls() {
        let call =
            |body: &str| format!("<|message_model|>get_weather<|content_invoke_tool_json|>{body}");
        let one = r#"{"name":"get_weather","args":{"city":"Paris","days":3}}"#;
        let hermes = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": \
                      {\"city\":\"Paris\",\"days\":3}}\n</tool_call>";
        assert_eq!(
            both_ways(&format!(
                "<|message_model|><|content_thinking|>Look.<|end_message|>{}<|end_message|>{}<|end_message|>",
                call(one),
                call(one)
            )),
            format!("<think>Look.</think>\n\n{hermes}{hermes}")
        );
        // The turn ended on its stop token, which never reaches the text.
        assert_eq!(both_ways(&call(one)), hermes);
        assert_eq!(
            both_ways(
                "<|message_model|><|content_invoke_tool_json|>{\"name\":\"now\",\"args\":{}}"
            ),
            "<tool_call>\n{\"name\": \"now\", \"arguments\": {}}\n</tool_call>"
        );
        // Cut inside its arguments, and before them.
        assert_eq!(
            both_ways(&call(r#"{"name":"get_weather","args":{"city":"Par"#)),
            "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\":\"Par"
        );
        assert_eq!(
            both_ways(&call(r#"{"na"#)),
            "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {"
        );
        // Closed by its marker but not JSON: a call all the same.
        assert_eq!(
            both_ways(&call(r#"{"name":"run","args":ls -la<|end_message|>"#)),
            "<tool_call>\n{\"name\": \"run\", \"arguments\": \"ls -la\"}\n</tool_call>"
        );
    }
}
