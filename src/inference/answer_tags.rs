//! Replies that come inside `<answer>` tags: Hunyuan's.
//!
//! Hunyuan Instruct writes its scratchpad, then everything else between two tags:
//! `<think>…</think>\n<answer>\n…\n</answer>`, a tool call included, and its template takes the
//! tags off again when it renders an earlier turn. vLLM's `hunyuan_a13b` reasoning parser reads
//! them the same way; llama.cpp prints them. Nobody is to see them, and nothing behind this
//! has to know of them.
//!
//! Read only where the prompt handed the model one of that family's turns
//! ([`PromptOpened::Answer`](super::PromptOpened::Answer)): asked for `<answer>` tags, any other
//! model's are the caller's own. [`Reply`] works on the raw stream, as [`super::harmony`] does, so
//! a streamed and a whole reply cannot differ.

/// The ends of the prompts that hand the model its turn: the 0.5B-4B files' and the 7B files'.
pub(crate) const TURNS: [&str; 2] = ["<｜hy_Assistant｜>", "<|extra_0|>"];

const THINK: &str = "<think>";
const END_OF_THINKING: &str = "</think>";
const OPEN: &str = "<answer>";
const CLOSE: &str = "</answer>";

/// One reply, its tags taken off as it arrives.
pub(crate) struct Reply {
    at: At,
    /// Read, and not yet known to be text or a tag.
    held: String,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum At {
    /// In front of the answer: nothing but whitespace since the reply, or its scratchpad's end.
    Before,
    Scratchpad,
    /// Behind `<answer>`.
    Inside,
    /// The reply opened with neither tag: it is text.
    Untagged,
}

impl Reply {
    pub(crate) fn new() -> Self {
        Self {
            at: At::Before,
            held: String::new(),
        }
    }

    /// The next piece of the raw reply; what it lets go of.
    pub(crate) fn push(&mut self, raw: &str) -> String {
        self.held.push_str(raw);
        let mut out = String::new();
        loop {
            match self.at {
                At::Before => {
                    let text = self.held.trim_start();
                    if text.starts_with(THINK) {
                        self.at = At::Scratchpad;
                    } else if let Some(answer) = text.strip_prefix(OPEN) {
                        self.held = answer.to_string();
                        self.at = At::Inside;
                    } else if THINK.starts_with(text) || OPEN.starts_with(text) {
                        return out;
                    } else {
                        self.at = At::Untagged;
                    }
                }
                At::Scratchpad => {
                    let Some(end) = self.held.find(END_OF_THINKING) else {
                        let sure = self.held.len() - unfinished(&self.held, END_OF_THINKING);
                        out.extend(self.held.drain(..sure));
                        return out;
                    };
                    out.extend(self.held.drain(..end + END_OF_THINKING.len()));
                    self.at = At::Before;
                }
                At::Inside => {
                    out.extend(self.held.drain(..before_the_close(&self.held)));
                    return out;
                }
                At::Untagged => {
                    out.push_str(&std::mem::take(&mut self.held));
                    return out;
                }
            }
        }
    }

    /// The reply has ended: what was held and is no tag.
    pub(crate) fn finish(&mut self) -> String {
        let held = std::mem::take(&mut self.held);
        // `</answer>`, whole or cut off in its name; a lone `<` may be the text's own.
        let tag = held.trim();
        if self.at == At::Inside && tag.starts_with("</") && CLOSE.starts_with(tag) {
            return String::new();
        }
        held
    }
}

/// How much of `text` stands before what may be the reply's closing tag and the whitespace round it.
fn before_the_close(text: &str) -> usize {
    let text_ends = text.trim_end();
    let tag = match text_ends.ends_with(CLOSE) {
        true => CLOSE.len(),
        // Cut in its name only where nothing stands behind it yet.
        false if text_ends.len() == text.len() => unfinished(text, CLOSE),
        false => 0,
    };
    text_ends[..text_ends.len() - tag].trim_end().len()
}

/// How many bytes at the end of `text` begin `tag` without finishing it.
fn unfinished(text: &str, tag: &str) -> usize {
    (1..tag.len())
        .rev()
        .find(|&n| text.ends_with(&tag[..n]))
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whole and a character at a time, the same.
    fn read(raw: &str) -> String {
        let of = |pieces: Vec<String>| {
            let mut reply = Reply::new();
            let mut out: String = pieces.iter().map(|p| reply.push(p)).collect();
            out.push_str(&reply.finish());
            out
        };
        let whole = of(vec![raw.to_string()]);
        let bits = of(raw.chars().map(String::from).collect());
        assert_eq!(whole, bits, "chunking changed the reading of {raw:?}");
        whole
    }

    /// Hunyuan 1.8B Instruct's own replies (llama.cpp, 2027-01-02), and what is no such reply.
    #[test]
    fn an_answer_loses_its_tags_and_nothing_else() {
        for (raw, want) in [
            (
                "<think>\n\n</think>\n<answer>\nCanberra.\n</answer>",
                "<think>\n\n</think>\nCanberra.",
            ),
            ("<answer>\nCanberra.\n</answer>\n", "\nCanberra."),
            // No tags: as it was written.
            ("Canberra.\n", "Canberra.\n"),
            (
                "<think>\nhm\n</think>\nCanberra.",
                "<think>\nhm\n</think>\nCanberra.",
            ),
            ("<b>Canberra</b>", "<b>Canberra</b>"),
            // Cut short: in the scratchpad, in the answer, in its closing tag.
            ("<think>\nIs <answer> it?", "<think>\nIs <answer> it?"),
            ("<answer>\nCanb", "\nCanb"),
            ("<answer>\nCanberra.\n</ans", "\nCanberra."),
            // A tag inside the answer is the answer's own.
            (
                "<answer>\nWrite <answer>x</answer> there, 1 < 2.\n</answer>",
                "\nWrite <answer>x</answer> there, 1 < 2.",
            ),
            ("<answer>\n1 <", "\n1 <"),
            ("", ""),
        ] {
            // The line break behind a tag is dropped with the reply's other leading whitespace.
            assert_eq!(
                read(raw).replacen("</think>\n\n", "</think>\n", 1),
                want,
                "{raw:?}"
            );
        }
    }

    /// A word goes out as soon as it cannot be a tag.
    #[test]
    fn an_answer_streams() {
        let mut reply = Reply::new();
        for (piece, out) in [
            ("<answer>", ""),
            ("\n", ""),
            ("The", "\nThe"),
            (" capital", " capital"),
            (" ", ""),
            ("is <", " is"),
            ("/b>", " </b>"),
            (".\n", "."),
            ("</", ""),
            ("answer>", ""),
        ] {
            assert_eq!(reply.push(piece), out, "{piece:?}");
        }
        assert_eq!(reply.finish(), "");
    }
}
