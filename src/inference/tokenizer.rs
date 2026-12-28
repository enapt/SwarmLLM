//! BPE and SentencePiece tokenizers from GGUF metadata.

use std::collections::{HashMap, HashSet};

// ── BPE Tokenizer from GGUF merges ──

/// The GPT-2 pre-tokenizer pattern. Also the fallback for an unrecognised
/// `tokenizer.ggml.pre`: it is a sane general byte-level BPE splitter, unlike a
/// plain whitespace split, which strands every leading space as its own token.
const PRE_GPT2: &str = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)";

/// The Llama-3 pattern. Shared verbatim by DBRX / SMAUG / CHATGLM4 in
/// llama.cpp, which is why those names map here too.
const PRE_LLAMA3: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Qwen2. Identical to [`PRE_LLAMA3`] except numbers are split one digit at a
/// time (`\p{N}`) rather than in groups of up to three.
const PRE_QWEN2: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Qwen3.5 — like Qwen2 but combining marks stay attached to their base letter.
const PRE_QWEN35: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// GPT-4o, Llama-4 and Muse Glimmer. Splits runs of case so `SCREAMINGCase`
/// breaks sensibly. A combining mark stays with its letter (`\p{M}`), as in the
/// models' own `tokenizer.json`: without it every Thai, Hindi, Bengali or
/// vocalised Arabic word was cut at each vowel sign (llama.cpp #30845).
const PRE_GPT4O: &str = r"[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))*((?=[\p{L}\p{M}])([^A-Z]))+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))+((?=[\p{L}\p{M}])([^A-Z]))*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Tekken: every Mistral model since Nemo (Small 3.x, Ministral, Devstral).
/// GPT-4o's runs of case, no contractions, one digit at a time.
const PRE_TEKKEN: &str = r"[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))*((?=[\p{L}\p{M}])([^A-Z]))+|[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))+((?=[\p{L}\p{M}])([^A-Z]))*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Tekken with digits in groups of three, counted from the right: a run of them
/// is cut in [`in_threes_from_the_right`]. The model's own rule looks ahead to
/// the run's end at every group, 4 s for 30,000 digits (2026-12-27).
const PRE_TEKKEN_NUM3: &str = r"[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))*((?=[\p{L}\p{M}])([^A-Z]))+|[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))+((?=[\p{L}\p{M}])([^A-Z]))*|\p{N}+| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// DeepSeek-V3's, last of its three passes; Hunyuan's and JoyAI's too.
const PRE_DEEPSEEK3: &str = r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"##;

/// Is `pre_type`'s run of digits one piece until it is cut in threes?
fn digits_in_threes(pre_type: &str) -> bool {
    pre_type == "tekken-num3"
}

/// `digits`, one or two (or three) first and then threes.
fn in_threes_from_the_right(digits: &str) -> Vec<&str> {
    let starts: Vec<usize> = digits.char_indices().map(|(at, _)| at).collect();
    let first = (starts.len() + 2) % 3 + 1;
    let cuts = std::iter::once(0).chain((first..starts.len()).step_by(3).map(|n| starts[n]));
    let ends = (first..starts.len())
        .step_by(3)
        .map(|n| starts[n])
        .chain(std::iter::once(digits.len()));
    cuts.zip(ends).map(|(from, to)| &digits[from..to]).collect()
}

/// Seed-Coder: Llama-3's with one digit at a time, and a newline never joined
/// to the punctuation before it.
const PRE_SEED_CODER: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}\r\n]+|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Pre-tokenizer regex patterns for a GGUF `tokenizer.ggml.pre` value.
///
/// Mirrors the `regex_exprs` table in llama.cpp's `llm_tokenizer_bpe`
/// constructor (`src/llama-vocab.cpp`) and its `tokenizer_pre` string → enum
/// mapping. Several pre-types apply a LIST of patterns *in sequence*, each pass
/// re-splitting the fragments produced by the previous one — hence the slice.
///
/// Returns `None` for an unrecognised name so the caller can say so out loud;
/// llama.cpp refuses to load the model in that case, which is too harsh for a
/// node that would otherwise serve the rest of the swarm.
///
/// **Adding a model family means adding its name here.** Getting this wrong is
/// not a hard failure — it silently inflates every prompt and feeds the model
/// token sequences it was never trained on, which is why the fallback warns.
fn pre_tokenizer_patterns(pre_type: &str) -> Option<&'static [&'static str]> {
    Some(match pre_type {
        // The Llama-3 pattern and everything llama.cpp routes to it.
        "llama3" | "llama-v3" | "llama-bpe" | "falcon3" | "falcon-h1" | "pixtral" | "midm-2.0"
        | "lfm2" | "jina-v5-nano" | "dbrx" | "smaug-bpe" | "glm4" | "glm5" | "chatglm-bpe"
        | "jais-2" => &[PRE_LLAMA3],
        "qwen2" | "deepseek-r1-qwen" | "kormo" | "f2llmv2" | "megrez" | "stablelm2" | "hunyuan"
        | "solar-open" => &[PRE_QWEN2],
        "qwen35" | "qwen4" => &[PRE_QWEN35],
        "gpt-4o" | "llama4" | "kanana2" | "talkie" | "minimax-m2" | "inkling2" => &[PRE_GPT4O],
        "tekken" => &[PRE_TEKKEN],
        "tekken-num3" => &[PRE_TEKKEN_NUM3],
        "deepseek-v3" | "hunyuan-dense" | "joyai-llm" => {
            &[r"\p{N}{1,3}", r"[一-龥぀-ゟ゠-ヿ]+", PRE_DEEPSEEK3]
        }
        "seed-coder" => &[PRE_SEED_CODER],
        "gpt-2" | "gpt2" | "phi-2" | "jina-es" | "jina-de" | "gigachat" | "jina-v2-es"
        | "jina-v2-de" | "a.x-4.0" | "mellum" | "modern-bert" | "exaone4" | "jina-v1-en"
        | "jina-v2-code" | "roberta-bpe" | "mpt" | "olmo" | "jais" | "trillion"
        | "granite-docling" => &[PRE_GPT2],
        // Sequential lists: each entry re-splits the previous pass's fragments.
        "default" => &[
            r"[\p{P}\$\+<=>\^~\|]+",
            PRE_GPT2,
            r"\p{N}+",
            r"[0-9][0-9][0-9]",
        ],
        "falcon" => &[r"[\p{P}\$\+<=>\^~\|`]+", PRE_GPT2, r"[0-9][0-9][0-9]"],
        "starcoder" | "refact" | "command-r" | "smollm" | "codeshell" | "exaone" | "minerva-7b"
        | "mellum2" => &[r"\p{N}", PRE_GPT2],
        "deepseek-coder" => &[
            r"[\r\n]",
            r"\s?\p{L}+",
            r"\s?\p{P}+",
            r"[一-龥ࠀ-一가-퟿]+",
            r"\p{N}",
        ],
        "whitespace" => &[r"\S+|\s+"],
        _ => return None,
    })
}

/// Is a word (one fragment of [`pre_tokenizer_patterns`]) that is itself an
/// entry taken as that entry, whatever the merges would make of it? llama.cpp's
/// `ignore_merges`, for the families whose `tokenizer.json` sets it: some of
/// their entries are reached by no order of merges.
fn whole_words_before_merges(pre_type: &str) -> bool {
    matches!(
        pre_type,
        "llama3"
            | "llama-v3"
            | "llama-bpe"
            | "falcon3"
            | "falcon-h1"
            | "midm-2.0"
            | "jina-v5-nano"
            | "lfm2"
            | "pixtral"
            | "tekken"
            | "tekken-num3"
            | "qwen4"
            | "glm4"
            | "glm5"
            | "inkling2"
    )
}

/// Does the vocabulary itself declare token `id` special — a CONTROL (3) or
/// USER_DEFINED (4) entry in `tokenizer.ggml.token_type`?
///
/// **llama.cpp's rule, and the one to trust** (`llama_vocab::impl`'s
/// `cache_special_tokens` and `tokenizer_st_partition`): such tokens are matched
/// whole in the text before the merge algorithm ever sees it, so a chat
/// template's markers become the ids the model was trained on. Guessing from the
/// token's SHAPE (`<…>`, `<|…|>`) is what the two constructors did alone, and it
/// cannot see a marker spelled otherwise — GLM-4's `[gMASK]`, Mistral v0.3's
/// `[INST]` — which was then spelled out as three ordinary tokens in every
/// prompt. User-defined entries are literal text (Gemma's runs of spaces and
/// newlines), which is why the raw vocabulary string is what gets matched.
///
/// UNKNOWN (2) counts too: llama.cpp's cache takes CONTROL, USER_DEFINED and
/// UNKNOWN, so a prompt's `<unk>` is the unknown token, not three pieces.
///
/// An absent array (older converters) answers false, leaving the name shapes as
/// the whole rule ([`matched_whole`]).
pub(crate) fn declared_special(token_types: &[i32], id: u32) -> bool {
    matches!(token_types.get(id as usize), Some(2..=4))
}

/// Is vocabulary entry `token` (id `id`) matched whole in a prompt, before the
/// merges ever see the text? **The one rule, for both encoders** (#334 (3)):
/// what the vocabulary declares ([`declared_special`]) — llama.cpp's
/// `cache_special_tokens`, and what the model's own tokenizer matches.
///
/// A `<…>` SHAPE counts only for a vocabulary that declares no types at all
/// (older converters), where it is the only signal there is. Beside a declared
/// type, a shape matched ordinary entries no tokenizer matches whole: the `<>`
/// of `Vec::<>::new()` in every Llama 3, Qwen, Phi-4 and GLM-4 vocabulary,
/// Qwen's ordinary `<s>` and `<unk>`, and a SentencePiece vocabulary's byte
/// entries — the text `<0x0A>` read as a newline. The two encoders' shapes
/// had also differed (20 characters for BPE, 30 for SentencePiece).
///
/// llama.cpp's end-of-generation NAMES are not part of it, though llama.cpp
/// master promotes them to CONTROL before it matches: on every file here the
/// only entry that promotion reaches is an ORDINARY `</s>` (Qwen's 128247,
/// Gemma 4's 212), which Qwen's own `tokenizer.json` splits `</`, `s`, `>` —
/// as llama-cpp-python 0.3.16 does. A reply still hides those names
/// ([`shown_markup`]).
///
/// An empty entry is never matched: it would match at every position.
pub(crate) fn matched_whole(token: &str, id: u32, token_types: &[i32]) -> bool {
    !token.is_empty()
        && (declared_special(token_types, id) || (token_types.is_empty() && marker_shaped(token)))
}

/// The entries a prompt matches whole ([`matched_whole`]), and what finds them.
///
/// **One pass over the prompt for all of them.** Until 2026-12-28 each cut
/// searched the rest of the prompt once per entry. Gemma 3 declares 6,414 and a
/// line break is one, so an 8 KB prompt took 0.95 s to tokenize and a 32 KB one
/// over 25 s, in the node and again in the worker; Llama 3 (256 entries) took
/// 5 s over a 400 KB conversation. Hugging Face's `added_vocabulary.rs` uses
/// the same automaton under the same rule, leftmost then longest.
struct WholeEntries {
    /// Longest first, which is what [`Self::cut_by_scanning`] relies on.
    entries: Vec<(String, u32)>,
    /// `None` past [`Self::MOST_BYTES_IN_ONE_PASS`], or where it cannot be built.
    one_pass: Option<aho_corasick::AhoCorasick>,
}

impl WholeEntries {
    /// The automaton takes some 30 bytes for each byte of its entries, and a
    /// vocabulary can come from another computer. Gemma 3's are 70 KB.
    const MOST_BYTES_IN_ONE_PASS: usize = 4 << 20;

    fn new(mut entries: Vec<(String, u32)>) -> Self {
        entries.sort_by_key(|(t, _)| std::cmp::Reverse(t.len()));
        let bytes: usize = entries.iter().map(|(t, _)| t.len()).sum();
        let one_pass = (bytes <= Self::MOST_BYTES_IN_ONE_PASS)
            .then(|| {
                aho_corasick::AhoCorasick::builder()
                    .match_kind(aho_corasick::MatchKind::LeftmostLongest)
                    .build(entries.iter().map(|(t, _)| t))
            })
            .and_then(Result::ok);
        if one_pass.is_none() {
            tracing::warn!(
                entries = entries.len(),
                bytes,
                "This vocabulary's special tokens are searched one by one; a long prompt is slow to read"
            );
        }
        Self { entries, one_pass }
    }

    /// The same cut without the automaton: a search per entry after every match.
    fn cut_by_scanning<'a>(&self, text: &'a str) -> Vec<(&'a str, bool)> {
        let mut result = Vec::new();
        let mut remaining = text;
        while !remaining.is_empty() {
            let earliest = self
                .entries
                .iter()
                .filter_map(|(tok, _)| remaining.find(tok.as_str()).map(|pos| (pos, tok.len())))
                .min_by_key(|&(pos, _)| pos);
            let Some((pos, len)) = earliest else {
                result.push((remaining, false));
                break;
            };
            if pos > 0 {
                result.push((&remaining[..pos], false));
            }
            result.push((&remaining[pos..pos + len], true));
            remaining = &remaining[pos + len..];
        }
        result
    }
}

/// A prompt cut at the entries matched whole ([`matched_whole`]): `(entry,
/// true)` for each, `(text, false)` for the text between. **The one splitter,
/// for both encoders** (#334 (3)). The earliest match wins, and of those
/// starting there the longest.
fn split_at_special_tokens<'a>(text: &'a str, special: &WholeEntries) -> Vec<(&'a str, bool)> {
    let Some(one_pass) = &special.one_pass else {
        return special.cut_by_scanning(text);
    };
    let mut result = Vec::new();
    let mut at = 0;
    for found in one_pass.find_iter(text) {
        if found.start() > at {
            result.push((&text[at..found.start()], false));
        }
        result.push((&text[found.range()], true));
        at = found.end();
    }
    if at < text.len() {
        result.push((&text[at..], false));
    }
    result
}

/// The name shape of a marker, for a vocabulary that declares no types:
/// `<|…|>`, or `<…>` of at most 30 characters with no space.
fn marker_shaped(token: &str) -> bool {
    (token.starts_with("<|") && token.ends_with("|>"))
        || (is_markup_shaped(token) && !token.contains(' ') && token.len() <= 30)
}

/// BPE tokenizer built from GGUF metadata.
/// Supports both GPT-2/Qwen2 byte-level BPE and SentencePiece BPE (LLaMA).
pub struct BpeTokenizer {
    /// token string → token ID
    token_to_id: HashMap<String, u32>,
    /// Merge pair "left\0right" → merge rank (lower = higher priority).
    /// Uses concatenated string key with \0 separator for zero-allocation lookups.
    merge_ranks: HashMap<String, usize>,
    /// Byte → GPT-2 unicode character mapping
    byte_encoder: [char; 256],
    /// How an entry becomes reply bytes — see [`PieceDecoder`].
    decoder: PieceDecoder,
    /// Pre-tokenization regex patterns, applied in sequence: each pass
    /// re-splits the fragments the previous pass produced.
    pre_tok_res: Vec<fancy_regex::Regex>,
    /// [`whole_words_before_merges`].
    whole_words: bool,
    /// [`digits_in_threes`].
    digits_in_threes: bool,
    special_tokens: WholeEntries,
    /// Whether this is a SentencePiece tokenizer (uses ▁ for spaces, no byte encoding)
    is_sentencepiece: bool,
    /// Gemma 4's vocabulary (`tokenizer.ggml.model = "gemma4"`) — see
    /// [`BpeTokenizer::encode_gemma4`].
    gemma4: bool,
}

impl BpeTokenizer {
    /// Number of entries in the vocabulary. See
    /// `SplitTokenizer::vocab_size` for why this is a network-cost figure.
    pub fn vocab_size(&self) -> usize {
        self.token_to_id.len()
    }

    /// Build a BPE tokenizer from GGUF vocabulary tokens, merge rules,
    /// pre-tokenizer type, and tokenizer model type.
    pub(crate) fn from_gguf(
        tokens: &[String],
        merges_raw: &[String],
        pre_type: &str,
        tokenizer_model: &str,
        // `tokenizer.ggml.token_type`, or empty — see `declared_special`.
        token_types: &[i32],
    ) -> Self {
        let gemma4 = tokenizer_model == "gemma4";
        let is_sentencepiece = spells_spaces_as_blocks(tokenizer_model);
        let mut token_to_id = HashMap::with_capacity(tokens.len());
        for (i, tok) in tokens.iter().enumerate() {
            token_to_id.insert(tok.clone(), i as u32);
        }

        // Build merge rank lookup: "left\0right" → rank (zero-alloc lookups via reusable buffer)
        let mut merge_ranks = HashMap::with_capacity(merges_raw.len());
        for (rank, line) in merges_raw.iter().enumerate() {
            let parts: Vec<&str> = line.splitn(2, ' ').collect();
            if parts.len() == 2 {
                let mut key = String::with_capacity(parts[0].len() + 1 + parts[1].len());
                key.push_str(parts[0]);
                key.push('\0');
                key.push_str(parts[1]);
                merge_ranks.insert(key, rank);
            }
        }

        // Build GPT-2 byte encoder
        let (byte_encoder, _) = build_gpt2_byte_encoder();

        // Pre-tokenization patterns for this model family. An unrecognised name
        // is reported rather than silently mis-tokenising every prompt: the
        // wrong splitter still produces valid-looking tokens, just far more of
        // them, and none of the space-prefixed ones the model was trained on.
        let patterns = pre_tokenizer_patterns(pre_type).unwrap_or_else(|| {
            if !is_sentencepiece {
                tracing::warn!(
                    pre_tokenizer = %pre_type,
                    "Unknown GGUF pre-tokenizer; falling back to the GPT-2 splitter. \
                     Prompts for this model may use more tokens than they should. \
                     Please report this pre-tokenizer name so it can be added."
                );
            }
            &[PRE_GPT2]
        });
        let pre_tok_res: Vec<fancy_regex::Regex> = patterns
            .iter()
            .filter_map(|p| match fancy_regex::Regex::new(p) {
                Ok(re) => Some(re),
                Err(e) => {
                    tracing::error!(
                        pre_tokenizer = %pre_type,
                        error = %e,
                        "Pre-tokenizer pattern failed to compile; skipping it"
                    );
                    None
                }
            })
            .collect();

        // Collect the entries a prompt matches whole (`<|im_start|>`, `<eos>`,
        // `[gMASK]`, …) by the one rule both encoders share: what the
        // vocabulary declares, plus llama.cpp's end-of-generation names
        // (`matched_whole`, #334 (3)). A declared type is what saw `[gMASK]`,
        // the first token of every GLM-4 prompt, which no shape does
        // (FUTURE_WORK #97).
        let special_tokens: Vec<(String, u32)> = token_to_id
            .iter()
            .filter(|(t, &id)| matched_whole(t, id, token_types))
            .map(|(t, &id)| (t.clone(), id))
            .collect();

        Self {
            decoder: PieceDecoder::of_vocabulary(tokens, tokenizer_model, token_types),
            token_to_id,
            merge_ranks,
            byte_encoder,
            pre_tok_res,
            whole_words: !is_sentencepiece && whole_words_before_merges(pre_type),
            digits_in_threes: digits_in_threes(pre_type),
            special_tokens: WholeEntries::new(special_tokens),
            is_sentencepiece,
            gemma4,
        }
    }

    /// Encode a string into token IDs.
    pub fn encode(&self, text: &str) -> Vec<i64> {
        if text.is_empty() {
            return vec![];
        }

        // 1. Split on special tokens first
        let segments = split_at_special_tokens(text, &self.special_tokens);
        let mut all_ids = Vec::new();

        for (segment, is_special) in &segments {
            if *is_special {
                if let Some(&id) = self.token_to_id.get(*segment) {
                    all_ids.push(id as i64);
                }
            } else if self.gemma4 {
                self.encode_gemma4(segment, &mut all_ids);
            } else if self.is_sentencepiece {
                // SentencePiece: replace spaces with ▁, then BPE encode
                // SentencePiece convention: leading space becomes ▁
                let normalized = format!("\u{2581}{}", segment.replace(' ', "\u{2581}"));
                all_ids.extend(self.bpe_encode_word(&normalized));
            } else {
                // GPT-2: pre-tokenize with regex, then BPE encode each piece
                let pre_tokens = self.pre_tokenize(segment);
                for pre_tok in &pre_tokens {
                    all_ids.extend(self.bpe_encode_word(pre_tok));
                }
            }
        }

        all_ids
    }

    /// Gemma 4's encoding of the text between special tokens, as llama.cpp
    /// master runs it (`LLAMA_VOCAB_PRE_TYPE_GEMMA4`): every space becomes `▁`
    /// with no `▁` in front of the text, the text is cut into runs of newlines
    /// and runs of anything else (`[^\n]+|[\n]+`), a run of newlines that is
    /// itself an entry is that entry (31 of them are; llama.cpp PR #21343), and
    /// BPE merges each run over its raw UTF-8 characters, falling back to the
    /// `<0xNN>` byte entries.
    fn encode_gemma4(&self, text: &str, out: &mut Vec<i64>) {
        let escaped = text.replace(' ', "\u{2581}");
        let mut rest = escaped.as_str();
        while let Some(first) = rest.chars().next() {
            let newlines = first == '\n';
            let end = rest
                .find(|c: char| (c == '\n') != newlines)
                .unwrap_or(rest.len());
            let (run, tail) = rest.split_at(end);
            rest = tail;
            match self.token_to_id.get(run) {
                Some(&id) if newlines => out.push(id as i64),
                _ => out.extend(self.bpe_encode_word(run)),
            }
        }
    }

    /// Pre-tokenize text using the model's regex patterns.
    ///
    /// Patterns are applied in sequence: each pass re-splits the fragments the
    /// previous pass produced, matching llama.cpp's `unicode_regex_split`.
    ///
    /// Text that a pattern does NOT match is kept as its own fragment rather
    /// than dropped. Several of these patterns cover only part of their input
    /// by design (the GPT-2 one does not match interior whitespace runs), so
    /// discarding the gaps would delete characters from the prompt outright.
    fn pre_tokenize<'a>(&self, text: &'a str) -> Vec<&'a str> {
        let mut fragments: Vec<&'a str> = vec![text];
        for re in &self.pre_tok_res {
            let mut next: Vec<&'a str> = Vec::with_capacity(fragments.len());
            for frag in fragments.drain(..) {
                let mut cursor = 0;
                while cursor < frag.len() {
                    match re.find_from_pos(frag, cursor) {
                        Ok(Some(m)) if m.end() > m.start() => {
                            if m.start() > cursor {
                                next.push(&frag[cursor..m.start()]);
                            }
                            next.push(&frag[m.start()..m.end()]);
                            cursor = m.end();
                        }
                        // No further match, or a zero-width one that would not
                        // advance the cursor: keep the remainder intact.
                        _ => break,
                    }
                }
                if cursor < frag.len() {
                    next.push(&frag[cursor..]);
                }
            }
            fragments = next;
        }
        if self.digits_in_threes {
            let a_run = |f: &str| f.starts_with(char::is_numeric);
            return fragments
                .into_iter()
                .flat_map(|f| {
                    if a_run(f) {
                        in_threes_from_the_right(f)
                    } else {
                        vec![f]
                    }
                })
                .collect();
        }
        fragments
    }

    /// Resolve one merged piece to token ids, falling back to the vocabulary's
    /// `<0xNN>` byte tokens when the piece itself is not a vocabulary entry.
    ///
    /// **A SentencePiece vocabulary does not contain a bare tab or newline.**
    /// It carries `<0x09>` and `<0x0A>` instead, and `spm_encode` next door has
    /// always fallen back to them. This path did not — it resolved a miss to
    /// `<unk>` — so on a GGUF taking the BPE branch (`tokenizer_model =
    /// "llama"` that also ships merges: TinyLlama, Llama-2, Mistral, Vicuna)
    /// **every newline in every prompt became `<unk>`**, chat-template newlines
    /// included. Verified against HuggingFace `tokenizers` on TinyLlama's own
    /// vocabulary: `"line one\nline two"` gave `[1196, 697, 0, 1220, 1023]`
    /// where the reference gives `13` — `<0x0A>` — in place of that `0`.
    ///
    /// Byte fallback is applied ONLY for SentencePiece-style vocabularies. A
    /// GPT-2 vocabulary maps every byte through `byte_encoder` into a character
    /// it does contain, so a miss there is a genuine vocabulary problem and
    /// `<0xNN>` tokens do not exist to fall back to.
    fn push_piece_ids(&self, piece: &str, out: &mut Vec<i64>) {
        if let Some(&id) = self.token_to_id.get(piece) {
            out.push(id as i64);
            return;
        }
        let unk = self.token_to_id.get("<unk>").copied().unwrap_or(0) as i64;
        if !self.is_sentencepiece {
            out.push(unk);
            return;
        }
        for byte in piece.as_bytes() {
            let byte_tok = format!("<0x{byte:02X}>");
            match self.token_to_id.get(&byte_tok) {
                Some(&id) => out.push(id as i64),
                None => out.push(unk),
            }
        }
    }

    /// Apply BPE merges to one pre-token, lowest merge rank first and, among
    /// equal ranks, leftmost first.
    ///
    /// That ordering is exactly what the previous implementation produced by
    /// re-scanning every adjacent pair to apply a single merge, so this is a
    /// pure speed change; `bpe_merges_match_the_full_scan` pins the two
    /// against each other over a corpus so it stays one.
    ///
    /// **The word handed in is not always short.** A GPT-2-style vocabulary
    /// reaches here through `pre_tokenize`, so a "word" really is a word and
    /// the quadratic scan never showed. A SentencePiece-style vocabulary —
    /// `tokenizer_model == "llama"` that also ships merges, which is what
    /// TinyLlama and the Llama-2/Mistral GGUF family convert to — has no
    /// pre-tokenizer step at all: `encode` hands the WHOLE prompt in as one
    /// word. Re-scanning it per merge is O(len²) on the length of the prompt.
    ///
    /// Measured before this change (`examples/tokenizer_scaling`): doubling the
    /// prompt quadrupled the time four times running, 90 KB of text taking
    /// **141 s** to tokenize. Because a distributed request tokenizes its
    /// prompt before it sends it, an over-long prompt to a peer-held TinyLlama
    /// took **201 s** to come back as the 400 it was always going to be.
    fn bpe_encode_word(&self, word: &str) -> Vec<i64> {
        use std::cmp::Ordering;
        use std::collections::BinaryHeap;

        let chars: Vec<String> = if self.is_sentencepiece {
            // SentencePiece: each character is used as-is (▁ already inserted above)
            word.chars().map(|c| c.to_string()).collect()
        } else {
            // GPT-2: convert each byte to its GPT-2 unicode character
            word.bytes()
                .map(|b| self.byte_encoder[b as usize].to_string())
                .collect()
        };

        if chars.is_empty() {
            return vec![];
        }
        if self.whole_words {
            if let Some(&id) = self.token_to_id.get(chars.concat().as_str()) {
                return vec![id as i64];
            }
        }

        // Single char: direct lookup
        if chars.len() == 1 {
            let mut out = Vec::new();
            self.push_piece_ids(&chars[0], &mut out);
            return out;
        }

        // Symbols live in a doubly-linked list, so applying a merge is O(1) and
        // never shifts the tail. `next < 0` ends the list; a symbol absorbed
        // into its left neighbour is marked dead and unlinked.
        struct Symbol {
            text: String,
            prev: i32,
            next: i32,
            alive: bool,
        }
        let n = chars.len();
        let mut symbols: Vec<Symbol> = chars
            .into_iter()
            .enumerate()
            .map(|(i, text)| Symbol {
                text,
                prev: if i > 0 { i as i32 - 1 } else { -1 },
                next: if i + 1 < n { i as i32 + 1 } else { -1 },
                alive: true,
            })
            .collect();

        struct Candidate {
            rank: usize,
            left: usize,
            /// Combined length of the pair **when it was ranked**. The queue is
            /// not invalidated when a symbol grows, so this is what proves the
            /// entry still describes the same text. Symbols only ever get
            /// longer, so a changed pair can never match by coincidence. Same
            /// guard `spm_encode` carries, for the same reason.
            size: usize,
        }
        impl PartialEq for Candidate {
            fn eq(&self, other: &Self) -> bool {
                self.rank == other.rank && self.left == other.left
            }
        }
        impl Eq for Candidate {}
        impl PartialOrd for Candidate {
            fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                Some(self.cmp(other))
            }
        }
        impl Ord for Candidate {
            // BinaryHeap is a max-heap; invert so the lowest rank pops first,
            // and among equal ranks the leftmost. Symbol indices are assigned
            // left to right and a merge keeps the LEFT index, so comparing
            // indices compares text position — which is how the scan this
            // replaces broke its ties.
            fn cmp(&self, other: &Self) -> Ordering {
                other
                    .rank
                    .cmp(&self.rank)
                    .then_with(|| other.left.cmp(&self.left))
            }
        }

        let merge_ranks = &self.merge_ranks;
        let try_push = |heap: &mut BinaryHeap<Candidate>,
                        symbols: &[Symbol],
                        buf: &mut String,
                        left: usize,
                        right: usize| {
            buf.clear();
            buf.push_str(&symbols[left].text);
            buf.push('\0');
            buf.push_str(&symbols[right].text);
            if let Some(&rank) = merge_ranks.get(buf.as_str()) {
                heap.push(Candidate {
                    rank,
                    left,
                    size: symbols[left].text.len() + symbols[right].text.len(),
                });
            }
        };

        let mut heap: BinaryHeap<Candidate> = BinaryHeap::new();
        let mut lookup_buf = String::new();
        for i in 0..n - 1 {
            try_push(&mut heap, &symbols, &mut lookup_buf, i, i + 1);
        }

        while let Some(cand) = heap.pop() {
            let left = cand.left;
            if !symbols[left].alive {
                continue;
            }
            // Read the right-hand side from the list rather than from the
            // entry, so a pair that has since been re-formed is judged on what
            // is actually adjacent now; the size check below rejects it if the
            // text has moved on.
            let right = symbols[left].next;
            if right < 0 {
                continue;
            }
            let right = right as usize;
            if !symbols[right].alive
                || symbols[left].text.len() + symbols[right].text.len() != cand.size
            {
                continue;
            }

            let right_text = std::mem::take(&mut symbols[right].text);
            symbols[left].text.push_str(&right_text);
            symbols[right].alive = false;
            let right_next = symbols[right].next;
            symbols[left].next = right_next;
            if right_next >= 0 {
                symbols[right_next as usize].prev = left as i32;
            }

            if symbols[left].prev >= 0 {
                let prev = symbols[left].prev as usize;
                try_push(&mut heap, &symbols, &mut lookup_buf, prev, left);
            }
            if symbols[left].next >= 0 {
                let next = symbols[left].next as usize;
                try_push(&mut heap, &symbols, &mut lookup_buf, left, next);
            }
        }

        // Convert BPE tokens to IDs, walking the list so they come out in text
        // order. Symbol 0 is never absorbed — a merge only ever removes a right
        // neighbour — so the walk always has a live head to start from.
        let mut out = Vec::new();
        let mut idx: i32 = 0;
        while idx >= 0 && (idx as usize) < symbols.len() {
            let symbol = &symbols[idx as usize];
            if symbol.alive {
                self.push_piece_ids(&symbol.text, &mut out);
            }
            idx = symbol.next;
        }
        out
    }

    /// Decode a BPE token string back to UTF-8 bytes — [`PieceDecoder::decode`].
    pub fn decode_token(&self, token_str: &str) -> Vec<u8> {
        self.decoder.decode(token_str)
    }
}

/// Unified tokenizer that wraps either our BPE tokenizer or a SentencePiece
/// merge-based tokenizer built from GGUF vocab + scores.
pub struct SplitTokenizer {
    kind: TokenizerKind,
    /// BOS token id from the GGUF's `tokenizer.ggml.bos_token_id`.
    bos_id: Option<u32>,
    /// Whether to prepend BOS at position 0.
    add_bos_token: bool,
    /// The BOS token's own text, so `encode` can see a prompt that already
    /// opens with it — see there.
    bos_text: Option<String>,
    /// The entries a reply never writes as text, sorted — see
    /// [`never_text_ids`].
    never_text: Vec<u32>,
}

/// The vocabulary entries a reply can never write as text (#336): UNKNOWN,
/// CONTROL and UNUSED by their declared type, a marker SHAPE where no types
/// are declared at all (the prompt rule's fallback, [`matched_whole`]), and
/// llama.cpp's end-of-generation names, which it treats as control whatever
/// the declared type.
///
/// The bytes alone cannot say it: a byte-level BPE vocabulary spells
/// `<|im_end|>` in printable characters its decode turns into exactly the
/// bytes `<|im_end|>`, which a JSON string would accept. USER_DEFINED entries
/// are text (Gemma's runs of spaces, Qwen's `<tool_call>`), as llama.cpp
/// renders them.
fn never_text_ids(tokens: &[String], token_types: &[i32]) -> Vec<u32> {
    tokens
        .iter()
        .enumerate()
        .filter(|(id, t)| {
            matches!(token_types.get(*id), Some(2 | 3 | 5))
                || (token_types.is_empty() && marker_shaped(t))
                || LLAMA_CPP_END_OF_GENERATION_NAMES.contains(&t.as_str())
        })
        .map(|(id, _)| id as u32)
        .collect()
}

enum TokenizerKind {
    Bpe(Box<BpeTokenizer>),
    SentencePiece(Box<SpmTokenizer>),
}

/// Emit the longest complete UTF-8 prefix of `carry`, keeping any incomplete
/// trailing sequence for the next token.
///
/// The ONE streaming detokenizer step: the worker's `decode_token` and the
/// coordinator's `CachedDecoder::decode_tokens_streaming` both go through it,
/// because the coordinator went on decoding each token on its own — every
/// split character streamed as U+FFFD — after the worker was fixed (2026-08-05).
///
/// **A codepoint can span several tokens.** Emoji and most non-Latin scripts are
/// emitted as byte-fallback tokens — one token per BYTE — so converting each
/// token to text on its own turns every one of those bytes into U+FFFD. Asking
/// llama-3.2-3b for three emoji returned nine replacement characters,
/// deterministically, 3 runs out of 3 (2026-08-05).
///
/// Buffering the tail is what every streaming detokenizer does for this reason
/// (llama.cpp's examples accumulate bytes; HuggingFace `tokenizers` ships a
/// `DecodeStream` for it).
pub(crate) fn take_complete_utf8(carry: &mut Vec<u8>) -> String {
    let mut out = String::new();
    loop {
        match std::str::from_utf8(carry) {
            Ok(s) => {
                out.push_str(s);
                carry.clear();
                return out;
            }
            Err(e) => {
                let good = e.valid_up_to();
                if good > 0 {
                    // Valid by construction — `valid_up_to` is a UTF-8 boundary.
                    out.push_str(std::str::from_utf8(&carry[..good]).unwrap_or_default());
                }
                match e.error_len() {
                    // Truncated at the end: the rest of this codepoint is in the
                    // next token. Keep it rather than corrupting it.
                    None => {
                        carry.drain(..good);
                        return out;
                    }
                    // Genuinely invalid bytes. Emit one replacement and skip
                    // them, or we would spin on the same bytes forever.
                    Some(bad) => {
                        out.push('\u{FFFD}');
                        carry.drain(..good + bad);
                    }
                }
            }
        }
    }
}

/// Whatever is left in `carry` when a reply ends, as text: an incomplete
/// character becomes U+FFFD, exactly as a whole-reply decode renders it, so a
/// reply cut part-way through a character by `max_tokens` reads the same
/// streamed or not.
pub(crate) fn flush_utf8_carry(carry: &mut Vec<u8>) -> String {
    let out = String::from_utf8_lossy(carry).into_owned();
    carry.clear();
    out
}

/// How a vocabulary entry becomes reply bytes: the ONE decode rule, built once
/// with the tokenizer ([`SplitTokenizer::piece_decoder`]) and carried whole by
/// every decoder — the worker's `SplitTokenizer::decode_token` and the
/// coordinator's `CachedDecoder` — so no path decodes with half of it.
#[derive(Debug, Clone, Default)]
pub struct PieceDecoder {
    /// SentencePiece-style entries — `▁` for a space, `<0xNN>` for a byte —
    /// rather than GPT-2's byte-to-character map.
    pub(crate) is_sentencepiece: bool,
    /// GPT-2 unicode character → byte.
    pub(crate) byte_decoder: HashMap<char, u8>,
    /// The `<…>` entries shown as text — see [`shown_markup`].
    pub(crate) shown_markup: HashSet<String>,
}

impl PieceDecoder {
    /// The rule for a vocabulary of `tokenizer.ggml.model` `tokenizer_model`:
    /// its entries, and `tokenizer.ggml.token_type` or nothing.
    pub(crate) fn of_vocabulary(
        tokens: &[String],
        tokenizer_model: &str,
        token_types: &[i32],
    ) -> Self {
        Self {
            is_sentencepiece: spells_spaces_as_blocks(tokenizer_model),
            byte_decoder: build_gpt2_byte_encoder().1,
            shown_markup: shown_markup(tokens, token_types),
        }
    }

    /// The byte a SentencePiece fallback entry stands for (`<0x0A>`, a newline).
    fn raw_byte(&self, token_str: &str) -> Option<u8> {
        let hex = token_str.strip_prefix("<0x")?.strip_suffix('>')?;
        (self.is_sentencepiece && hex.len() == 2)
            .then(|| u8::from_str_radix(hex, 16).ok())
            .flatten()
    }

    /// Is this entry a raw byte ([`Self::raw_byte`]) rather than a word?
    pub(crate) fn is_a_raw_byte(&self, token_str: &str) -> bool {
        self.raw_byte(token_str).is_some()
    }

    /// One vocabulary entry as UTF-8 bytes. GPT-2: the byte encoding reversed.
    /// SentencePiece: `<0xNN>` is its byte, `▁` a space, and a `<…>` entry is
    /// shown only when the vocabulary declares it text ([`shown_markup`]) —
    /// `<s>`, `<start_of_turn>` and `<unused0>` never reach a reply.
    pub fn decode(&self, token_str: &str) -> Vec<u8> {
        if self.is_sentencepiece {
            if let Some(byte) = self.raw_byte(token_str) {
                return vec![byte];
            }
            if is_markup_shaped(token_str) && !self.shown_markup.contains(token_str) {
                return vec![];
            }
            // SentencePiece: ▁ (U+2581) → space, everything else is raw UTF-8
            token_str.replace('\u{2581}', " ").into_bytes()
        } else {
            // GPT-2: reverse byte encoding
            token_str
                .chars()
                .map(|ch| self.byte_decoder.get(&ch).copied().unwrap_or(b'?'))
                .collect()
        }
    }
}

/// Does a vocabulary of this `tokenizer.ggml.model` spell a space `▁` and a
/// byte `<0xNN>` (SentencePiece's way) rather than by GPT-2's byte map?
fn spells_spaces_as_blocks(tokenizer_model: &str) -> bool {
    matches!(tokenizer_model, "llama" | "gemma4")
}

fn is_markup_shaped(token_str: &str) -> bool {
    token_str.starts_with('<') && token_str.ends_with('>')
}

/// llama.cpp's end-of-generation names (`llama_vocab::impl::load`) that are
/// `<…>`-shaped. It overrides each one's declared type to CONTROL, so none is
/// ever rendered, whatever the vocabulary declares — Phi-3.5's user-defined
/// `</s>`, Gemma 4's normal `<eos>`. Its list, not ours: what ENDS a reply here
/// is the narrower `split::gguf_meta::END_OF_GENERATION_TOKENS`.
const LLAMA_CPP_END_OF_GENERATION_NAMES: &[&str] = &[
    "<|eot_id|>",
    "<|im_end|>",
    "<|end|>",
    "<|return|>",
    "<|call|>",
    "<|flush|>",
    "<|calls|>",
    "<end_of_turn>",
    "<|endoftext|>",
    "</s>",
    "<|eom_id|>",
    "<EOT>",
    "<|end_of_text|>",
    "<end_of_utterance>",
    "<eos>",
    "<turn|>",
    "<|tool_response>",
    "<\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}>",
];

/// The `<…>` entries a SentencePiece-style vocabulary shows as text: those it
/// declares NORMAL (1) or USER_DEFINED (4) in `tokenizer.ggml.token_type`, as
/// llama.cpp's `token_to_piece` renders them, less its end-of-generation names
/// ([`LLAMA_CPP_END_OF_GENERATION_NAMES`]).
///
/// The decode once hid EVERY `<…>` entry. Gemma 2 and 3 keep HTML tags whole
/// as user-defined tokens — `<table>`, `<tr>`, `<td>`, `<h1>`, `<blockquote>`,
/// 48 in Gemma 2's vocabulary and 70 in Gemma 3's — so every reply that wrote
/// HTML lost its tags, and the normal `<>` of Java's `new ArrayList<>()` went
/// with them; Gemma 4 has 75 normal ones and its tool-call markers. A
/// vocabulary with no type array (older converters) shows none, as before.
fn shown_markup(tokens: &[String], token_types: &[i32]) -> HashSet<String> {
    tokens
        .iter()
        .zip(token_types)
        .filter(|(t, &ty)| {
            matches!(ty, 1 | 4)
                && is_markup_shaped(t)
                && !LLAMA_CPP_END_OF_GENERATION_NAMES.contains(&t.as_str())
        })
        .map(|(t, _)| t.clone())
        .collect()
}

/// SentencePiece merge-based tokenizer matching llama.cpp's SPM algorithm.
///
/// Uses greedy best-first merge: start with character-level segmentation,
/// iteratively merge adjacent pairs whose concatenation exists in the vocab,
/// ordered by score (highest first). This matches llama.cpp's behavior and
/// produces correct tokenization for GGUF SentencePiece models.
pub struct SpmTokenizer {
    /// Token string → (token_id, score)
    piece_to_id: HashMap<String, (u32, f32)>,
    /// Whether to prepend ▁ to the input
    add_space_prefix: bool,
    /// UNK token ID
    unk_id: Option<u32>,
    /// Special tokens sorted by length (longest first) for greedy matching
    special_tokens: WholeEntries,
    /// How the text beside a special token is treated — see
    /// [`SpecialTokenSpacing`]. Chosen by the model's architecture in
    /// `GgufTokenizerMeta::build_tokenizer`; the default is what this encoder
    /// always did.
    spacing: SpecialTokenSpacing,
    /// The special tokens whose following whitespace is removed, resolved from
    /// `spacing` when it is set. Empty unless `spacing` strips.
    rstrip_ids: std::collections::HashSet<u32>,
    /// How an entry becomes reply bytes — see [`PieceDecoder`].
    decoder: PieceDecoder,
}

/// How a SentencePiece vocabulary treats the text around a special token.
///
/// **Not recorded in the GGUF**: Hugging Face keeps it in `tokenizer.json` —
/// per-token `AddedToken::rstrip`, and whether the dummy-prefix `▁` is a
/// per-segment normalizer or a first-segment-only pre-tokenizer — and the GGUF
/// conversion drops both. llama.cpp restores the one family that needs it by
/// matching `general.name` against "phi-3"/"phi3" (`llama-vocab.cpp`), which
/// silently misses a file named "Phi 3.5 Mini Instruct" — the one on this
/// fleet. So it is chosen here by ARCHITECTURE instead (FUTURE_WORK #97
/// follow-up, 2026-09-24).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum SpecialTokenSpacing {
    /// Only the prompt's first text segment gets the dummy-prefix `▁`, and
    /// whitespace after a special token is kept. Hugging Face's
    /// `Metaspace(prepend_scheme: "first")`, which is Mistral v0.3's — checked
    /// against its own `tokenizer.json`: 6 of 7 cases identical, the seventh a
    /// text OPENING with spaces, where HF skips the prefix and SentencePiece
    /// itself (Mistral's own tokenizer) does not.
    #[default]
    FirstSegmentOnly,
    /// Phi-3 / Phi-3.5 (SentencePiece): whitespace to the RIGHT of every special
    /// token except `<unk>`, `<s>` and `<|endoftext|>` is removed — HF's
    /// `rstrip: true` on exactly those `added_tokens` — and every text segment
    /// after a special token gets the `▁` prefix, because HF's normalizer is a
    /// per-segment `Prepend("▁")`. So `<|user|>\nWrite` is `<|user|> ▁Write`,
    /// not `<|user|> \n Write`: the newline the chat template writes is one the
    /// model's own tokenizer never gave it. llama.cpp's rule for this family
    /// is the same set, applied only when the name matches.
    StripAfterSpecialAndPrefixEach,
}

impl SpmTokenizer {
    /// Number of entries in the vocabulary. See
    /// `SplitTokenizer::vocab_size` for why this is a network-cost figure.
    pub fn vocab_size(&self) -> usize {
        self.piece_to_id.len()
    }

    pub fn new(
        tokens: &[String],
        scores: &[f32],
        add_space_prefix: bool,
        // `tokenizer.ggml.token_type`, or empty — see `declared_special`.
        token_types: &[i32],
    ) -> Self {
        let mut piece_to_id = HashMap::new();
        for (i, (tok, &score)) in tokens.iter().zip(scores.iter()).enumerate() {
            piece_to_id.insert(tok.clone(), (i as u32, score));
        }
        let unk_id = tokens.iter().position(|t| t == "<unk>").map(|i| i as u32);
        // Trust the GGUF's declared id; only fall back to a vocab search when
        // the file does not declare one. The fallback covers BOTH families'
        // literals — `<s>` (Llama/Mistral/Phi) and `<bos>` (Gemma) — because
        // searching for one family's spelling silently disables BOS for the
        // other, which is exactly the bug this parameter exists to prevent.

        // Collect the entries a prompt matches whole by the one rule both
        // encoders share (`matched_whole`, #334 (3)). A declared type is what
        // sees Mistral v0.3's `[INST]` / `[/INST]`, which open and close every
        // turn, and Gemma's user-defined whitespace runs, which SentencePiece
        // always matches whole (FUTURE_WORK #97); no name shape does.
        let special_tokens: Vec<(String, u32)> = tokens
            .iter()
            .enumerate()
            .filter(|(i, t)| matched_whole(t, *i as u32, token_types))
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();

        tracing::info!(
            vocab_size = tokens.len(),
            special_tokens = special_tokens.len(),
            add_space_prefix,
            unk_id = ?unk_id,
            "Built SPM tokenizer from GGUF vocab"
        );

        Self {
            piece_to_id,
            add_space_prefix,
            unk_id,
            special_tokens: WholeEntries::new(special_tokens),
            spacing: SpecialTokenSpacing::FirstSegmentOnly,
            rstrip_ids: std::collections::HashSet::new(),
            decoder: PieceDecoder {
                is_sentencepiece: true,
                byte_decoder: HashMap::new(),
                shown_markup: shown_markup(tokens, token_types),
            },
        }
    }

    /// Apply a family's special-token spacing — see [`SpecialTokenSpacing`].
    fn set_spacing(&mut self, spacing: SpecialTokenSpacing) {
        self.spacing = spacing;
        self.rstrip_ids = match spacing {
            SpecialTokenSpacing::FirstSegmentOnly => Default::default(),
            SpecialTokenSpacing::StripAfterSpecialAndPrefixEach => self
                .special_tokens
                .entries
                .iter()
                .filter(|(t, _)| !matches!(t.as_str(), "<unk>" | "<s>" | "<|endoftext|>"))
                .map(|&(_, id)| id)
                .collect(),
        };
    }

    /// Encode text to token IDs using SPM merge algorithm.
    pub fn encode(&self, text: &str) -> Vec<i64> {
        let mut result = Vec::new();
        let prefix_each = self.spacing == SpecialTokenSpacing::StripAfterSpecialAndPrefixEach;
        // The special token this segment follows, if it directly follows one.
        let mut after_special: Option<u32> = None;

        // Split text around special tokens first
        let segments = split_at_special_tokens(text, &self.special_tokens);
        for (segment, is_special) in segments {
            if is_special {
                if let Some(&(id, _)) = self.piece_to_id.get(segment) {
                    result.push(id as i64);
                    after_special = Some(id);
                }
            } else {
                let mut segment = segment;
                if after_special.is_some_and(|id| self.rstrip_ids.contains(&id)) {
                    // ASCII whitespace, as llama.cpp's `isspace` strips; the
                    // segment may vanish entirely (`<|end|>\n<|assistant|>`).
                    segment = segment.trim_start_matches(|c: char| {
                        matches!(c, ' ' | '\t' | '\n' | '\x0B' | '\x0C' | '\r')
                    });
                    if segment.is_empty() {
                        after_special = None;
                        continue;
                    }
                }
                // Normalize: replace spaces with ▁, optionally prepend ▁ —
                // to the first segment, or (per `spacing`) to every segment a
                // special token precedes.
                let prefix = self.add_space_prefix
                    && (result.is_empty() || (prefix_each && after_special.is_some()));
                let normalized = if prefix {
                    format!("\u{2581}{}", segment.replace(' ', "\u{2581}"))
                } else {
                    segment.replace(' ', "\u{2581}")
                };
                result.extend(self.spm_encode(&normalized));
                after_special = None;
            }
        }
        result
    }

    /// Core SPM merge algorithm (matches llama.cpp's llm_tokenizer_spm).
    ///
    /// 1. Initialize each UTF-8 character as a separate symbol
    /// 2. Build priority queue of all valid bigrams (adjacent pairs in vocab)
    /// 3. Pop highest-score bigram, merge symbols
    /// 4. Add new bigrams with neighbors
    /// 5. Repeat until no more merges
    fn spm_encode(&self, text: &str) -> Vec<i64> {
        if text.is_empty() {
            return vec![];
        }

        // Initialize: each character is a symbol
        let chars: Vec<char> = text.chars().collect();
        let n = chars.len();

        // Symbols: (start_byte, len_bytes, prev, next)
        // Use byte offsets for correct string slicing
        struct Symbol {
            start: usize,
            len: usize,
            prev: i32,
            next: i32,
        }

        let text_bytes = text.as_bytes();
        let mut symbols: Vec<Symbol> = Vec::with_capacity(n);
        let mut byte_pos = 0;
        for (i, ch) in chars.iter().enumerate() {
            let ch_len = ch.len_utf8();
            symbols.push(Symbol {
                start: byte_pos,
                len: ch_len,
                prev: if i > 0 { i as i32 - 1 } else { -1 },
                next: if i + 1 < n { i as i32 + 1 } else { -1 },
            });
            byte_pos += ch_len;
        }

        // Priority queue: (score, left_idx, right_idx, merged_token_id)
        // Use Reverse for max-heap (BinaryHeap is max by default, we want highest score first)
        use std::cmp::Ordering;
        use std::collections::BinaryHeap;

        #[derive(PartialEq)]
        struct Merge {
            score: f32,
            left: usize,
            right: usize,
            token_id: u32,
            /// Combined byte length of `left` + `right` **at the moment this
            /// bigram was scored**. The queue is not invalidated when a symbol
            /// grows, so this is what proves the entry still describes the same
            /// text — see the check in the merge loop.
            size: usize,
        }
        impl Eq for Merge {}
        impl PartialOrd for Merge {
            fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                Some(self.cmp(other))
            }
        }
        impl Ord for Merge {
            fn cmp(&self, other: &Self) -> Ordering {
                // Higher score first, break ties by position (lower left first)
                self.score
                    .partial_cmp(&other.score)
                    .unwrap_or(Ordering::Equal)
                    .then_with(|| other.left.cmp(&self.left))
            }
        }

        let mut heap: BinaryHeap<Merge> = BinaryHeap::new();

        let try_add_bigram = |heap: &mut BinaryHeap<Merge>,
                              symbols: &[Symbol],
                              left: usize,
                              right: usize,
                              text_bytes: &[u8]| {
            let merged = std::str::from_utf8(
                &text_bytes[symbols[left].start..symbols[right].start + symbols[right].len],
            )
            .unwrap_or("");
            if let Some(&(id, score)) = self.piece_to_id.get(merged) {
                heap.push(Merge {
                    score,
                    left,
                    right,
                    token_id: id,
                    size: symbols[left].len + symbols[right].len,
                });
            }
        };

        // Initialize bigrams
        for i in 0..n.saturating_sub(1) {
            try_add_bigram(&mut heap, &symbols, i, i + 1, text_bytes);
        }

        // Merge loop
        while let Some(merge) = heap.pop() {
            let left = merge.left;
            let right = merge.right;

            // Check if symbols are still valid (not already merged)
            if symbols[left].len == 0 || symbols[right].len == 0 {
                continue;
            }

            // Verify the merge is still valid (symbols are still adjacent)
            if symbols[left].next != right as i32 {
                continue;
            }

            // …and that neither side has GROWN since this bigram was scored.
            //
            // Merging extends `left` to cover `right`, so any queued bigram
            // naming `left` still names a live, adjacent symbol — but one whose
            // text is now longer than the piece we looked up. Applying it built
            // a symbol for text nobody had checked against the vocabulary, and
            // the final lookup then missed and dumped the whole span through
            // byte fallback. Measured on Phi-3.5's real vocabulary: `banana`
            // came out as `▁banan` in raw `<0xNN>` bytes plus a stray `a`, and
            // 5 of 16 ordinary English words failed the same way. The model
            // receives gibberish and says so, which reads as the model being
            // stupid rather than as a tokenizer bug.
            //
            // llama.cpp's `llm_tokenizer_spm` carries the same guard
            // (`left_sym.n + right_sym.n != bigram.size`); it is what makes the
            // lazy queue sound, not an optimisation.
            if symbols[left].len + symbols[right].len != merge.size {
                continue;
            }

            // Merge: extend left symbol to cover right
            symbols[left].len = (symbols[right].start + symbols[right].len) - symbols[left].start;
            symbols[right].len = 0; // mark as deleted

            // Update linked list
            let right_next = symbols[right].next;
            symbols[left].next = right_next;
            if right_next >= 0 {
                symbols[right_next as usize].prev = left as i32;
            }

            // Try new bigrams with neighbors
            if symbols[left].prev >= 0 {
                try_add_bigram(
                    &mut heap,
                    &symbols,
                    symbols[left].prev as usize,
                    left,
                    text_bytes,
                );
            }
            if symbols[left].next >= 0 {
                try_add_bigram(
                    &mut heap,
                    &symbols,
                    left,
                    symbols[left].next as usize,
                    text_bytes,
                );
            }
        }

        // Collect remaining symbols as token IDs
        let mut result = Vec::new();
        let mut idx = 0i32;
        // Find the first symbol
        while idx >= 0 && idx < symbols.len() as i32 {
            if symbols[idx as usize].len == 0 {
                idx += 1;
                continue;
            }
            break;
        }
        // Walk the linked list
        while idx >= 0 && (idx as usize) < symbols.len() {
            let sym = &symbols[idx as usize];
            if sym.len == 0 {
                idx = sym.next;
                continue;
            }
            let piece =
                std::str::from_utf8(&text_bytes[sym.start..sym.start + sym.len]).unwrap_or("");
            if let Some(&(id, _)) = self.piece_to_id.get(piece) {
                result.push(id as i64);
            } else {
                // Byte fallback: encode unknown characters as <0xNN> tokens
                for byte in text_bytes[sym.start..sym.start + sym.len].iter() {
                    let byte_tok = format!("<0x{:02X}>", byte);
                    if let Some(&(id, _)) = self.piece_to_id.get(&byte_tok) {
                        result.push(id as i64);
                    } else if let Some(unk) = self.unk_id {
                        result.push(unk as i64);
                    }
                }
            }
            idx = sym.next;
        }

        result
    }
}

impl SplitTokenizer {
    /// How many distinct tokens this model's vocabulary holds.
    ///
    /// Used to price what a speculative verify round drags back over the
    /// network — `spec_logits` is one f32 per vocabulary entry per position,
    /// so the vocabulary size IS the payload size, and on a 128k-vocab model
    /// that is ~513 KB for a single token
    /// (`ngram_only_spec::required_tokens_per_round_x100`).
    pub fn vocab_size(&self) -> usize {
        match &self.kind {
            TokenizerKind::Bpe(b) => b.vocab_size(),
            TokenizerKind::SentencePiece(s) => s.vocab_size(),
        }
    }

    /// Resolve the BOS id to use, preferring the GGUF's declared value.
    ///
    /// The fallback covers BOTH families' literals — `<s>` (Llama/Mistral/Phi)
    /// and `<bos>` (Gemma). Searching for only one family's spelling is how
    /// every Llama-family model silently lost its BOS token.
    fn resolve_bos(tokens: &[String], declared: Option<u32>) -> Option<u32> {
        declared.or_else(|| {
            tokens
                .iter()
                .position(|t| t == "<s>" || t == "<bos>")
                .map(|i| i as u32)
        })
    }

    /// Build from GGUF BPE merges (existing path).
    pub fn from_bpe(
        tokens: &[String],
        merges: &[String],
        pre_type: &str,
        model: &str,
        add_bos_token: bool,
        bos_id: Option<u32>,
        token_types: &[i32],
    ) -> Self {
        let bos_id = Self::resolve_bos(tokens, bos_id);
        Self {
            kind: TokenizerKind::Bpe(Box::new(BpeTokenizer::from_gguf(
                tokens,
                merges,
                pre_type,
                model,
                token_types,
            ))),
            bos_text: bos_id.and_then(|id| tokens.get(id as usize).cloned()),
            bos_id,
            add_bos_token,
            never_text: never_text_ids(tokens, token_types),
        }
    }

    /// Build a SentencePiece tokenizer from GGUF vocab + scores.
    pub fn from_sentencepiece(
        tokens: &[String],
        scores: &[f32],
        add_space_prefix: bool,
        add_bos_token: bool,
        bos_id: Option<u32>,
        token_types: &[i32],
    ) -> Self {
        let bos_id = Self::resolve_bos(tokens, bos_id);
        Self {
            kind: TokenizerKind::SentencePiece(Box::new(SpmTokenizer::new(
                tokens,
                scores,
                add_space_prefix,
                token_types,
            ))),
            bos_text: bos_id.and_then(|id| tokens.get(id as usize).cloned()),
            bos_id,
            add_bos_token,
            never_text: never_text_ids(tokens, token_types),
        }
    }

    /// Apply a family's special-token spacing to the SentencePiece path (a no-op
    /// for BPE) — see [`SpecialTokenSpacing`].
    pub(crate) fn with_special_token_spacing(mut self, spacing: SpecialTokenSpacing) -> Self {
        if let TokenizerKind::SentencePiece(spm) = &mut self.kind {
            spm.set_spacing(spacing);
        }
        self
    }

    /// Encode text to token IDs.
    ///
    /// BOS is prepended HERE, at the single entry point every variant shares,
    /// rather than inside each variant's own `encode`. It previously lived in
    /// the SentencePiece variant alone, so every model that took the BPE path
    /// — which is any GGUF shipping merges, TinyLlama included — was prefilled
    /// with no BOS at position 0 and produced degenerate replies. Adding a
    /// third variant cannot reintroduce that gap.
    ///
    /// **Once, never twice.** Llama-3, Gemma and Mistral chat templates render
    /// `{{ bos_token }}` themselves, and the rendered prompt was then given a
    /// SECOND one here — measured 48 prompt tokens against llama.cpp's 47 on
    /// Llama-3.2-3B, 22 against 21 on Gemma-2 (FUTURE_WORK #97). llama.cpp
    /// strips the template's copy when its tokenizer will add one
    /// (`common/chat.cpp`), and llama-cpp-python tokenizes a rendered chat with
    /// no BOS of its own; both leave exactly one. So a text that already opens
    /// with the BOS token's text is not given another — the template's is
    /// matched as the special token it is.
    pub fn encode(&self, text: &str) -> Vec<i64> {
        let mut out = Vec::new();
        let already_opens_with_bos = self
            .bos_text
            .as_deref()
            .is_some_and(|bos| !bos.is_empty() && text.starts_with(bos));
        if self.add_bos_token && !already_opens_with_bos {
            if let Some(bos) = self.bos_id {
                out.push(bos as i64);
            }
        }
        out.extend(self.encode_continuation(text));
        out
    }

    /// Encode text that CONTINUES a prompt already opened — never a BOS. The
    /// pieces of a prompt after its first image (`vision::encode_prompt_with_images`;
    /// llama.cpp's `mtmd_tokenize` passes `add_special` for the first piece only).
    pub fn encode_continuation(&self, text: &str) -> Vec<i64> {
        match &self.kind {
            TokenizerKind::Bpe(bpe) => bpe.encode(text),
            TokenizerKind::SentencePiece(spm) => spm.encode(text),
        }
    }

    /// Vocabulary entry `id` (spelled `token_str`) as a reply held to a
    /// grammar may write it (#336): the bytes [`Self::decode_token`] gives, or
    /// `None` for an entry that is never text — [`never_text_ids`], or one
    /// whose decode is empty (markup a reply hides).
    pub fn grammar_piece(&self, id: u32, token_str: &str) -> Option<Vec<u8>> {
        if self.never_text.binary_search(&id).is_ok() {
            return None;
        }
        let bytes = self.decode_token(token_str);
        (!bytes.is_empty()).then_some(bytes)
    }

    /// Decode a single token string back to UTF-8 bytes.
    pub fn decode_token(&self, token_str: &str) -> Vec<u8> {
        self.piece_decoder().decode(token_str)
    }

    /// This vocabulary's decode rule, for a decoder kept outside the model's
    /// lock (`CachedDecoder`).
    pub fn piece_decoder(&self) -> &PieceDecoder {
        match &self.kind {
            TokenizerKind::Bpe(bpe) => &bpe.decoder,
            TokenizerKind::SentencePiece(spm) => &spm.decoder,
        }
    }
}

/// Build the GPT-2 byte encoder mapping.
/// Maps each byte (0-255) to a unicode character such that:
/// - Printable bytes map to themselves (as unicode chars)
/// - Non-printable bytes map to U+0100, U+0101, etc.
fn build_gpt2_byte_encoder() -> ([char; 256], HashMap<char, u8>) {
    let mut encoder = ['\0'; 256];
    let mut decoder = HashMap::new();
    let mut offset = 0u32;

    for b in 0u16..=255 {
        let is_printable =
            (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        if is_printable {
            let ch = char::from_u32(b as u32).unwrap();
            encoder[b as usize] = ch;
            decoder.insert(ch, b as u8);
        } else {
            let ch = char::from_u32(256 + offset).unwrap();
            encoder[b as usize] = ch;
            decoder.insert(ch, b as u8);
            offset += 1;
        }
    }

    (encoder, decoder)
}

#[cfg(test)]
mod pre_tokenizer_tests {
    use super::*;

    /// A tiny GPT-2-style byte-level vocab carrying the space-prefixed word
    /// tokens a real Llama-3 vocab has. `Ġ` is byte 0x20 under the GPT-2 byte
    /// encoding, so `Ġworld` is the token for " world".
    /// Every single-byte token (so nothing ever falls back to the unknown id),
    /// plus the multi-character tokens these tests exercise.
    fn bpe_vocab() -> Vec<String> {
        let (encoder, _) = build_gpt2_byte_encoder();
        let mut v: Vec<String> = encoder.iter().map(|c| c.to_string()).collect();
        for extra in [
            "he", "hel", "hell", "hello", "wo", "wor", "worl", "world", "Ġw", "Ġwo", "Ġwor",
            "Ġworl", "Ġworld", "Ġh", "Ġhe", "Ġhel", "Ġhell", "Ġhello", "ĠĠ", "12", "123",
        ] {
            v.push(extra.to_string());
        }
        v
    }

    /// Merge rank is list order, and a real merge file ranks the
    /// space-prefixed pairs above the bare ones — so `Ġ w` must outrank `w o`,
    /// or the space never gets absorbed regardless of the pre-tokenizer.
    fn merges() -> Vec<String> {
        [
            "Ġ w", "Ġw o", "Ġwo r", "Ġwor l", "Ġworl d", "Ġ h", "Ġh e", "Ġhe l", "Ġhel l",
            "Ġhell o", "Ġ Ġ", "h e", "he l", "hel l", "hell o", "w o", "wo r", "wor l", "worl d",
            "1 2", "12 3",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect()
    }

    fn encode_with(pre: &str, text: &str) -> Vec<String> {
        let vocab = bpe_vocab();
        let tok = BpeTokenizer::from_gguf(&vocab, &merges(), pre, "gpt2", &[]);
        tok.encode(text)
            .into_iter()
            .map(|id| vocab[id as usize].clone())
            .collect()
    }

    /// The defect this guards: `llama-bpe` — the pre-tokenizer name on every
    /// Llama-3/3.1/3.2 GGUF — was absent from the match and fell through to a
    /// naive whitespace split. That stranded each space as its own `Ġ` token
    /// instead of attaching it to the following word, roughly doubling the
    /// prompt and handing the model sequences it was never trained on.
    /// Measured before the fix: "The quick brown fox jumps over the lazy dog"
    /// took 19 tokens against the reference tokenizer's 9.
    #[test]
    fn llama3_attaches_a_leading_space_to_the_following_word() {
        assert_eq!(
            encode_with("llama-bpe", "hello world"),
            vec!["hello", "Ġworld"],
            "a space must merge into the word after it, not stand alone"
        );
    }

    /// Every alias llama.cpp routes to the Llama-3 pattern must behave the same
    /// — a node that recognises `llama-bpe` but not `llama3` still mis-tokenises.
    #[test]
    fn every_llama3_alias_maps_to_the_same_pattern() {
        for alias in [
            "llama3",
            "llama-v3",
            "llama-bpe",
            "falcon3",
            "falcon-h1",
            "pixtral",
            "dbrx",
            "smaug-bpe",
            "glm4",
        ] {
            assert_eq!(
                encode_with(alias, "hello world"),
                vec!["hello", "Ġworld"],
                "pre-tokenizer alias {alias} did not get the Llama-3 pattern"
            );
        }
    }

    /// An unrecognised name must still attach leading spaces. The old fallback
    /// was a whitespace split, so ANY model family not explicitly listed was
    /// silently mis-tokenised; the GPT-2 splitter is the sane general default.
    #[test]
    fn an_unknown_pre_tokenizer_falls_back_to_gpt2_not_a_whitespace_split() {
        assert!(pre_tokenizer_patterns("some-future-model").is_none());
        assert_eq!(
            encode_with("some-future-model", "hello world"),
            vec!["hello", "Ġworld"],
            "the fallback must not strand the space as its own token"
        );
    }

    /// Qwen2 splits numbers one digit at a time; Llama-3 groups up to three.
    /// The Qwen arm previously held the Llama-3 pattern, so Qwen models were
    /// given three-digit number tokens they were not trained on.
    #[test]
    fn qwen2_splits_digits_singly_and_llama3_groups_them() {
        assert_eq!(encode_with("qwen2", "123"), vec!["1", "2", "3"]);
        assert_eq!(encode_with("llama-bpe", "123"), vec!["123"]);
    }

    /// How Mistral's own tokenizer cuts text: a newline stays with the
    /// punctuation before it, a digit stands alone, runs of case part. Every
    /// Mistral since Nemo names this rule, which was missing here, so code and
    /// lists reached the model in pieces it was not trained on (2026-12-27; 11
    /// of 20 texts as llama.cpp cuts them, 20 of 20 since).
    #[test]
    fn tekken_cuts_text_as_mistrals_tokenizer_does() {
        let words = |pre: &str, text: &str| -> Vec<String> {
            BpeTokenizer::from_gguf(&bpe_vocab(), &merges(), pre, "gpt2", &[])
                .pre_tokenize(text)
                .into_iter()
                .map(String::from)
                .collect()
        };
        assert_eq!(
            words("tekken", "x: 12;\n\nHTTPServer it's"),
            ["x", ":", " ", "1", "2", ";\n\n", "HTTPServer", " it", "'s"]
        );
        assert_eq!(words("tekken-num3", "1234567"), ["1", "234", "567"]);
        // Cut as the model's own rule cuts, whatever is around the digits.
        let own_rule = fancy_regex::Regex::new(&PRE_TEKKEN_NUM3.replace(
            r"\p{N}+|",
            r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}|",
        ))
        .unwrap();
        for text in [
            "",
            "1",
            "12",
            "123",
            "1234",
            "a12345678 b",
            "  90123\n4",
            "x1y22z4444",
            "٣٤٥٦٧ और १२३४",
            "3.14159265, 1,000,000 and v0.3.363-alpha",
            "²³¼ 10½",
        ] {
            let expected: Vec<&str> = own_rule
                .find_iter(text)
                .map(|m| m.unwrap().as_str())
                .collect();
            assert_eq!(words("tekken-num3", text), expected, "{text}");
        }
        // The rule itself looked to the run's end at every group.
        assert_eq!(words("tekken-num3", &"7".repeat(300_000)).len(), 100_000);
        for pre in ["tekken", "gpt-4o"] {
            assert_eq!(words(pre, "हिन्दी भाषा"), ["हिन्दी", " भाषा"], "{pre}");
        }
    }

    /// A word that is an entry is that entry where the family's tokenizer says
    /// so, though no merge makes it.
    #[test]
    fn a_word_the_merges_cannot_reach_is_its_own_entry() {
        let mut vocab = bpe_vocab();
        vocab.push("hew".into());
        let first = |pre: &str| {
            let ids = BpeTokenizer::from_gguf(&vocab, &merges(), pre, "gpt2", &[]).encode("hew");
            ids.iter()
                .map(|id| vocab[*id as usize].clone())
                .collect::<Vec<_>>()
        };
        assert_eq!(first("tekken"), ["hew"]);
        assert_eq!(first("llama-bpe"), ["hew"]);
        assert_eq!(first("qwen2"), ["he", "w"]);
    }

    /// Pre-tokenizer patterns need not cover their whole input — the GPT-2 one
    /// does not match interior whitespace runs. Fragments between matches must
    /// survive; dropping them deleted characters from the prompt outright.
    #[test]
    fn text_between_matches_is_never_dropped() {
        let vocab = bpe_vocab();
        for pre in ["gpt-2", "llama-bpe", "qwen2", "default", "starcoder"] {
            let tok = BpeTokenizer::from_gguf(&vocab, &merges(), pre, "gpt2", &[]);
            for text in [
                "hello   world",
                "hello \t world",
                "  hello  ",
                "hello!!!  world",
            ] {
                let decoded: Vec<u8> = tok
                    .encode(text)
                    .iter()
                    .flat_map(|id| tok.decode_token(&vocab[*id as usize]))
                    .collect();
                assert_eq!(
                    String::from_utf8_lossy(&decoded),
                    text,
                    "pre-tokenizer {pre} lost characters from {text:?}"
                );
            }
        }
    }

    /// Every pattern in the table must compile under `fancy_regex`; a pattern
    /// that does not is dropped at build time and silently weakens splitting.
    #[test]
    fn every_pattern_in_the_table_compiles() {
        for pre in [
            "llama-bpe",
            "qwen2",
            "qwen35",
            "gpt-4o",
            "llama4",
            "tekken",
            "tekken-num3",
            "deepseek-v3",
            "seed-coder",
            "gpt-2",
            "default",
            "falcon",
            "starcoder",
            "deepseek-coder",
            "whitespace",
        ] {
            let pats = pre_tokenizer_patterns(pre)
                .unwrap_or_else(|| panic!("{pre} missing from the table"));
            for p in pats {
                assert!(
                    fancy_regex::Regex::new(p).is_ok(),
                    "pattern for {pre} failed to compile: {p}"
                );
            }
        }
    }
}

#[cfg(test)]
mod declared_special_tests {
    use super::*;

    /// A reply held to a grammar never writes a control token as text, though
    /// a byte-level BPE vocabulary spells one in printable characters whose
    /// decode is exactly its name (#336) — the declared type decides.
    #[test]
    fn a_grammar_reads_a_control_token_as_never_text() {
        let vocab: Vec<String> = ["a", "<|im_end|>", "<tool_call>", "<|im_start|>", "</s>"]
            .map(String::from)
            .to_vec();
        let types = [1, 3, 4, 3, 1];
        let tok = SplitTokenizer::from_bpe(&vocab, &[], "glm4", "gpt2", false, None, &types);
        assert_eq!(
            tok.decode_token("<|im_end|>"),
            b"<|im_end|>".to_vec(),
            "the premise"
        );
        assert_eq!(tok.grammar_piece(0, "a"), Some(b"a".to_vec()));
        assert_eq!(tok.grammar_piece(1, "<|im_end|>"), None);
        assert_eq!(
            tok.grammar_piece(2, "<tool_call>"),
            Some(b"<tool_call>".to_vec()),
            "user-defined entries are text"
        );
        assert_eq!(tok.grammar_piece(3, "<|im_start|>"), None);
        assert_eq!(
            tok.grammar_piece(4, "</s>"),
            None,
            "llama.cpp's end-of-generation name"
        );
        // Declaring no types, the marker shape decides.
        let blind = SplitTokenizer::from_bpe(&vocab, &[], "glm4", "gpt2", false, None, &[]);
        assert_eq!(blind.grammar_piece(1, "<|im_end|>"), None);
        assert_eq!(blind.grammar_piece(0, "a"), Some(b"a".to_vec()));
    }

    /// GLM-4's prompt opens `[gMASK]<sop>`. `[gMASK]` is a CONTROL token in the
    /// vocabulary but not `<…>`-shaped, so the name rule alone spelled it out
    /// as ordinary pieces in every prompt (#97). A byte-level vocabulary with
    /// no merges makes the expected ids arithmetic.
    #[test]
    fn a_control_token_the_vocabulary_declares_is_one_token_whatever_its_shape() {
        let mut vocab: Vec<String> = (0u8..=127).map(|b| (b as char).to_string()).collect();
        vocab.push("[gMASK]".into()); // 128
        vocab.push("<sop>".into()); // 129
        let mut types = vec![1i32; vocab.len()];
        types[128] = 3;
        types[129] = 3;
        let text = "[gMASK]<sop>hi";

        let tok = SplitTokenizer::from_bpe(&vocab, &[], "glm4", "gpt2", false, None, &types);
        assert_eq!(tok.encode(text), vec![128, 129, b'h' as i64, b'i' as i64]);

        // THE CONTROL: without the declared types only the `<…>` one is seen.
        let blind = SplitTokenizer::from_bpe(&vocab, &[], "glm4", "gpt2", false, None, &[]);
        let ids = blind.encode(text);
        assert!(!ids.contains(&128) && ids.contains(&129), "{ids:?}");
    }

    /// Mistral v0.3 opens every turn with `[INST]` (CONTROL) and Gemma writes
    /// indentation as USER_DEFINED runs of spaces, which SentencePiece always
    /// matches whole. Both were invisible to the `<…>` rule on the SPM path.
    #[test]
    fn spm_matches_declared_control_and_user_defined_tokens_whole() {
        let toks: Vec<String> = [
            "<unk>", "<s>", "</s>", "[INST]", "    ", "\u{2581}", "a", "b",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let scores = vec![0.0; toks.len()];
        let mut types = vec![1i32; toks.len()];
        types[3] = 3;
        types[4] = 4;

        let tok = SplitTokenizer::from_sentencepiece(&toks, &scores, false, false, None, &types);
        assert_eq!(tok.encode("[INST]a    b"), vec![3, 6, 4, 7]);

        let blind = SplitTokenizer::from_sentencepiece(&toks, &scores, false, false, None, &[]);
        let ids = blind.encode("[INST]a    b");
        assert!(!ids.contains(&3) && !ids.contains(&4), "{ids:?}");
    }

    /// **One rule for both encoders** (#334 (3)): beside declared types, a
    /// `<…>` SHAPE matches nothing whole. The `<>` of `Vec::<>::new()` is an
    /// ordinary entry in every Llama 3, Qwen, Phi-4 and GLM-4 vocabulary, and
    /// Qwen's `<s>` and `</s>` are ordinary text — its own `tokenizer.json`
    /// and llama.cpp split all three. A SentencePiece byte entry written as
    /// text (`<0x0A>`) is that text, not a newline. UNKNOWN is declared
    /// special, as llama.cpp's cache counts it. A vocabulary that declares no
    /// types keeps the shapes, the only signal it has.
    #[test]
    fn an_ordinary_entry_shaped_like_a_marker_is_merged_like_any_text() {
        // A byte-level vocabulary with no merges makes the expected ids
        // arithmetic: printable ASCII is its own byte-level character.
        let mut vocab: Vec<String> = (0u8..=127).map(|b| (b as char).to_string()).collect();
        vocab.push("<>".into()); // 128, NORMAL
        vocab.push("<s>".into()); // 129, NORMAL
        vocab.push("</s>".into()); // 130, NORMAL — and a llama.cpp end-of-generation name
        vocab.push("<|im_start|>".into()); // 131, CONTROL
        vocab.push("<unk>".into()); // 132, UNKNOWN
        let mut types = vec![1i32; vocab.len()];
        types[131] = 3;
        types[132] = 2;
        let text = "<|im_start|>f::<>()<s>x</s><unk>";
        let bytes = |s: &str| s.bytes().map(i64::from).collect::<Vec<_>>();

        let bpe = SplitTokenizer::from_bpe(&vocab, &[], "", "gpt2", false, None, &types);
        let expected = [vec![131], bytes("f::<>()<s>x</s>"), vec![132]].concat();
        assert_eq!(bpe.encode(text), expected);

        // THE CONTROL: the same entries with no declared types, by shape.
        let typeless = SplitTokenizer::from_bpe(&vocab, &[], "", "gpt2", false, None, &[]);
        let by_shape = [vec![131], bytes("f::"), vec![128], bytes("()"), vec![129]].concat();
        assert_eq!(
            typeless.encode(text),
            [by_shape, bytes("x"), vec![130, 132]].concat()
        );

        // SentencePiece, the same rule.
        let toks: Vec<String> = [
            "<unk>", "<s>", "</s>", "<0x0A>", "<", ">", "0", "x", "A", "a",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let scores = vec![0.0; toks.len()];
        let mut types = vec![1i32; toks.len()];
        types[0] = 2;
        types[1] = 3;
        types[2] = 3;
        types[3] = 6;
        let spm = SplitTokenizer::from_sentencepiece(&toks, &scores, false, false, None, &types);
        assert_eq!(spm.encode("a<0x0A></s>"), vec![9, 4, 6, 7, 6, 8, 5, 2]);
        let typeless = SplitTokenizer::from_sentencepiece(&toks, &scores, false, false, None, &[]);
        assert_eq!(typeless.encode("a<0x0A></s>"), vec![9, 3, 2]);
    }

    /// The one splitter (#334 (3)): the earliest entry wins, and of two
    /// starting at the same place the longer — `<|im_start|>` over `<|im`.
    /// An empty entry, which would match everywhere, is never matched.
    #[test]
    fn a_prompt_is_cut_at_the_earliest_then_longest_entry() {
        let specials = [
            ("<|im_start|>".to_string(), 1),
            ("<|im".to_string(), 2),
            ("end".to_string(), 3),
        ];
        let cut = |s: &'static str, special: bool| (s, special);
        assert_eq!(
            split_at_special_tokens(
                "a<|im_start|>b end<|im",
                &WholeEntries::new(specials.to_vec())
            ),
            vec![
                cut("a", false),
                cut("<|im_start|>", true),
                cut("b ", false),
                cut("end", true),
                cut("<|im", true),
            ]
        );
        assert!(!matched_whole("", 0, &[3]));
        assert!(!matched_whole("", 0, &[]));
    }

    /// One pass cuts a prompt where the search per entry did, over entries
    /// that overlap, contain one another and are longer than one byte a letter.
    #[test]
    fn one_pass_cuts_a_prompt_where_a_search_per_entry_does() {
        let entries = WholeEntries::new(
            [
                "a", "ab", "abab", "bb", "\n", "\n\n", "é", "éa", "▁▁", "ba▁",
            ]
            .iter()
            .enumerate()
            .map(|(i, t)| (t.to_string(), i as u32))
            .collect(),
        );
        assert!(entries.one_pass.is_some());
        let letters = ['a', 'b', '\n', 'é', '▁', 'c'];
        let mut state = 7u64;
        let mut cuts = 0;
        for len in 0..400 {
            let text: String = (0..len % 40)
                .map(|_| {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    letters[(state >> 33) as usize % letters.len()]
                })
                .collect();
            let cut = split_at_special_tokens(&text, &entries);
            assert_eq!(cut, entries.cut_by_scanning(&text), "{text:?}");
            assert_eq!(cut.iter().map(|(t, _)| *t).collect::<String>(), text);
            cuts += cut.iter().filter(|(_, special)| *special).count();
        }
        assert!(cuts > 1000, "the texts hardly meet an entry: {cuts}");
    }

    /// Gemma 3's shape: thousands of entries, a line break among them, and a
    /// prompt of thousands of lines. A search per entry at every line took
    /// minutes here; the bound is far above what one pass needs.
    #[test]
    fn a_prompt_of_many_lines_is_cut_in_one_pass() {
        let mut entries: Vec<(String, u32)> =
            (0..6400).map(|i| (format!("<unused{i}>"), i)).collect();
        entries.push(("\n".into(), 6400));
        let entries = WholeEntries::new(entries);
        let text = "a line of code, <b>and</b> what it does\n".repeat(4000);
        let began = std::time::Instant::now();
        let cut = split_at_special_tokens(&text, &entries);
        let took = began.elapsed();
        assert_eq!(cut.iter().filter(|(_, special)| *special).count(), 4000);
        assert!(
            took < std::time::Duration::from_secs(5),
            "{took:?} for 160 KB"
        );
    }

    /// Phi-3's own tokenizer strips the whitespace after its turn markers and
    /// starts each following segment with `▁` — so the newline the chat
    /// template writes after `<|user|>` is not what the model was given.
    /// Checked on the real Phi-3.5-mini against its `tokenizer.json`: every
    /// chat prompt differed before, only in exactly this (2026-09-24).
    #[test]
    fn phi3_strips_whitespace_after_its_turn_markers_and_prefixes_each_segment() {
        let toks: Vec<String> = [
            "<unk>",
            "<s>",
            "</s>",
            "\u{2581}",
            "<0x0A>",
            "a",
            "\u{2581}a",
            "<|user|>",
            "<|end|>",
            "<|assistant|>",
            "<|endoftext|>",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let scores = vec![0.0; toks.len()];
        let mut types = vec![1i32; toks.len()];
        for id in [0usize, 1, 2, 7, 8, 9, 10] {
            types[id] = 3;
        }
        types[4] = 6;
        let text = "<|user|>\na<|end|>\n<|assistant|>\n";

        let phi3 = SplitTokenizer::from_sentencepiece(&toks, &scores, true, false, None, &types)
            .with_special_token_spacing(SpecialTokenSpacing::StripAfterSpecialAndPrefixEach);
        assert_eq!(
            phi3.encode(text),
            vec![7, 6, 8, 9],
            "<|user|> ▁a <|end|> <|assistant|> — newlines stripped, segment prefixed"
        );
        // `<s>` is NOT stripped after (HF: `rstrip: false`), and the segment
        // after it is still prefixed: " a" becomes "▁▁a".
        assert_eq!(phi3.encode("<s> a"), vec![1, 3, 6]);

        // THE CONTROL — every other family, and what Phi-3 got before.
        let plain = SplitTokenizer::from_sentencepiece(&toks, &scores, true, false, None, &types);
        assert_eq!(plain.encode(text), vec![7, 4, 5, 8, 4, 9, 4]);
    }

    /// The types read off the real files (2026-10-16): Gemma 2 and 3 keep HTML
    /// tags whole as USER_DEFINED entries and `<>` as a NORMAL one, Phi-3.5
    /// declares `</s>` user-defined. A reply shows the tags and the `<>` as
    /// llama.cpp does; CONTROL entries and llama.cpp's end-of-generation names
    /// stay hidden whatever their type — on both tokenizer kinds.
    #[test]
    fn a_reply_shows_the_markup_its_vocabulary_declares_text() {
        let toks: Vec<String> = [
            "<unk>",
            "<s>",
            "</s>",
            "<start_of_turn>",
            "<unused0>",
            "<table>",
            "<>",
            "\u{2581}new",
            "<0x0A>",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let scores = vec![0.0; toks.len()];
        let types = [2, 3, 4, 3, 3, 4, 1, 1, 6];
        let shown = |tok: &SplitTokenizer| -> Vec<String> {
            toks.iter()
                .map(|t| String::from_utf8_lossy(&tok.decode_token(t)).into_owned())
                .collect()
        };
        let want = ["", "", "", "", "", "<table>", "<>", " new", "\n"];

        let spm = SplitTokenizer::from_sentencepiece(&toks, &scores, false, true, None, &types);
        assert_eq!(shown(&spm), want, "SentencePiece");
        // TinyLlama's shape: a SentencePiece vocabulary that also ships merges.
        let bpe = SplitTokenizer::from_bpe(&toks, &[], "default", "llama", true, None, &types);
        assert_eq!(shown(&bpe), want, "SentencePiece-style BPE");

        // No type array (older converters): every `<…>` entry hidden, as before.
        let blind = SplitTokenizer::from_sentencepiece(&toks, &scores, false, true, None, &[]);
        assert_eq!(shown(&blind), ["", "", "", "", "", "", "", " new", "\n"]);
    }
}

#[cfg(test)]
mod bos_tests {
    use super::*;

    /// A chat template that renders `{{ bos_token }}` itself must not end up
    /// with two — the template's is the one (#97). A prompt without it still
    /// gets one, which is TinyLlama's template.
    #[test]
    fn a_prompt_that_already_opens_with_bos_is_not_given_a_second() {
        let (toks, scores) = llama_vocab();
        let tok = SplitTokenizer::from_sentencepiece(&toks, &scores, true, true, Some(1), &[]);
        let ids = tok.encode("<s>Hi there");
        assert_eq!(ids.iter().filter(|&&t| t == 1).count(), 1, "{ids:?}");
        assert_eq!(ids.first(), Some(&1));
        assert_eq!(
            tok.encode("Hi there").first(),
            Some(&1),
            "no BOS in the text: add one"
        );
    }

    /// A minimal Llama-style SPM vocab: `<s>` is id 1, as in every
    /// Llama/Mistral/Phi GGUF.
    fn llama_vocab() -> (Vec<String>, Vec<f32>) {
        let toks: Vec<String> = ["<unk>", "<s>", "</s>", "\u{2581}Hi", "\u{2581}there"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let scores = vec![0.0; toks.len()];
        (toks, scores)
    }

    /// The GGUF declares `tokenizer.ggml.bos_token_id`; that is the
    /// authoritative answer and must be used verbatim.
    #[test]
    fn declared_bos_id_is_prepended_for_llama_vocab() {
        let (toks, scores) = llama_vocab();
        let tok = SplitTokenizer::from_sentencepiece(&toks, &scores, true, true, Some(1), &[]);
        let ids = tok.encode("Hi there");
        assert_eq!(
            ids.first(),
            Some(&1i64),
            "declared BOS id must be prepended, got {ids:?}"
        );
    }

    /// Regression: the id used to be derived by searching the vocab for
    /// Gemma's `<bos>` literal, so every `<s>` model resolved to `None` and
    /// was prefilled with no BOS at all. The fallback must cover both
    /// families' spellings.
    #[test]
    fn undeclared_bos_falls_back_across_both_families() {
        let (toks, scores) = llama_vocab();
        let tok = SplitTokenizer::from_sentencepiece(&toks, &scores, true, true, None, &[]);
        assert_eq!(
            tok.encode("Hi there").first(),
            Some(&1i64),
            "Llama `<s>` vocab must still resolve a BOS when the GGUF omits the id"
        );

        let gemma: Vec<String> = ["<pad>", "<bos>", "<eos>", "\u{2581}Hi"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let gscores = vec![0.0; gemma.len()];
        let gtok = SplitTokenizer::from_sentencepiece(&gemma, &gscores, true, true, None, &[]);
        assert_eq!(
            gtok.encode("Hi").first(),
            Some(&1i64),
            "Gemma `<bos>` vocab must keep working"
        );
    }

    /// The BPE path must inherit BOS too. TinyLlama ships merges, so it takes
    /// this branch — BOS handling that lived only in the SentencePiece variant
    /// left every such model prefilled without one.
    #[test]
    fn bpe_path_also_prepends_bos() {
        let toks: Vec<String> = ["<unk>", "<s>", "</s>", "Hi"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let merges: Vec<String> = vec![];
        let tok = SplitTokenizer::from_bpe(&toks, &merges, "default", "llama", true, Some(1), &[]);
        assert_eq!(
            tok.encode("Hi").first(),
            Some(&1i64),
            "BPE-path models must get BOS at position 0"
        );
    }

    /// A GGUF that explicitly opts out must still be honoured.
    #[test]
    fn explicit_opt_out_is_respected() {
        let (toks, scores) = llama_vocab();
        let tok = SplitTokenizer::from_sentencepiece(&toks, &scores, false, false, Some(1), &[]);
        assert_ne!(
            tok.encode("Hi there").first(),
            Some(&1i64),
            "add_bos_token=false must not prepend"
        );
    }
}

#[cfg(test)]
mod spm_merge_tests {
    use super::*;

    /// Vocabulary engineered to force a *stale* bigram to reach the front of
    /// the merge queue.
    ///
    /// Over the input `abcd`: the initial bigrams are `ab` (score 1.0) and
    /// `bc` (score 5.0); `cd` is absent. `bc` wins and merges, which grows
    /// symbol 1 from `b` to `bc`. The queued `ab` entry still names symbols
    /// 0 and 1, and they are still live and still adjacent — but together
    /// they now spell `abc`, which is not in this vocabulary at all.
    fn stale_bigram_vocab() -> (Vec<String>, Vec<f32>) {
        let mut toks: Vec<String> = ["<unk>", "<s>", "</s>", "a", "b", "c", "d", "ab", "bc"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let mut scores = vec![0.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 5.0];
        // Byte-fallback tokens, so a failed merge is observable as `<0xNN>`
        // rather than collapsing to <unk>.
        for b in 0u16..=255 {
            toks.push(format!("<0x{b:02X}>"));
            scores.push(-1000.0);
        }
        (toks, scores)
    }

    fn pieces(toks: &[String], ids: &[i64]) -> Vec<String> {
        ids.iter()
            .map(|&i| toks[i as usize].clone())
            .collect::<Vec<_>>()
    }

    /// A queued bigram must not be applied once either side has grown.
    ///
    /// Applying it built a symbol spanning text that was never checked against
    /// the vocabulary, so the final lookup missed and dumped the whole span
    /// through byte fallback. Against Phi-3.5's real vocabulary this corrupted
    /// **64.9% of a 4128-line corpus** of ordinary sentences: `banana` came out
    /// as `▁banan` in raw bytes plus a stray `a`. The model receives gibberish
    /// and says so, which reads as the model being stupid.
    ///
    /// llama.cpp's `llm_tokenizer_spm` guards this with
    /// `left_sym.n + right_sym.n != bigram.size`; the guard is what makes the
    /// lazy queue sound, not an optimisation.
    #[test]
    fn a_grown_symbol_invalidates_its_queued_bigram() {
        let (toks, scores) = stale_bigram_vocab();
        let tok = SplitTokenizer::from_sentencepiece(&toks, &scores, false, false, None, &[]);
        let ids = tok.encode("abcd");
        let got = pieces(&toks, &ids);

        assert_eq!(
            got,
            vec!["a", "bc", "d"],
            "expected the higher-scoring `bc` merge to stand and the stale `ab` \
             bigram to be discarded; got {got:?}"
        );
        assert!(
            !got.iter().any(|p| p.starts_with("<0x")),
            "no byte fallback should occur — every character is in the vocab: {got:?}"
        );
    }

    /// The guard must not block *legitimate* merges: `ab` alone still merges
    /// when nothing has grown underneath it.
    #[test]
    fn a_valid_bigram_still_merges() {
        let (toks, scores) = stale_bigram_vocab();
        let tok = SplitTokenizer::from_sentencepiece(&toks, &scores, false, false, None, &[]);
        // No `c` to trigger the higher-scoring `bc`, so `ab` is uncontested.
        let ids = tok.encode("abd");
        assert_eq!(pieces(&toks, &ids), vec!["ab", "d"]);
    }

    /// Single characters and empty input must survive the guard untouched.
    #[test]
    fn degenerate_inputs_are_unaffected() {
        let (toks, scores) = stale_bigram_vocab();
        let tok = SplitTokenizer::from_sentencepiece(&toks, &scores, false, false, None, &[]);
        assert!(tok.encode("").is_empty());
        assert_eq!(pieces(&toks, &tok.encode("a")), vec!["a"]);
        assert_eq!(pieces(&toks, &tok.encode("bc")), vec!["bc"]);
    }
}

/// The heap-driven BPE merge in `bpe_encode_word` replaced a full re-scan of
/// every adjacent pair per merge. It is meant to be a pure speed change, so
/// these pin it against the algorithm it replaced rather than against a
/// hand-written expectation.
#[cfg(test)]
mod bpe_merge_equivalence {
    use super::*;

    /// The implementation `bpe_encode_word` replaced, verbatim in behaviour:
    /// scan every adjacent pair, apply the single lowest-ranked one, repeat.
    /// O(len²), which is the whole reason it is now only a test fixture.
    fn reference_encode_word(bpe: &BpeTokenizer, word: &str) -> Vec<i64> {
        let chars: Vec<String> = if bpe.is_sentencepiece {
            word.chars().map(|c| c.to_string()).collect()
        } else {
            word.bytes()
                .map(|b| bpe.byte_encoder[b as usize].to_string())
                .collect()
        };
        if chars.is_empty() {
            return vec![];
        }
        if chars.len() == 1 {
            let mut out = Vec::new();
            bpe.push_piece_ids(&chars[0], &mut out);
            return out;
        }
        let mut symbols = chars;
        let mut lookup_buf = String::new();
        loop {
            let mut best_rank = usize::MAX;
            let mut best_idx = usize::MAX;
            for i in 0..symbols.len() - 1 {
                lookup_buf.clear();
                lookup_buf.push_str(&symbols[i]);
                lookup_buf.push('\0');
                lookup_buf.push_str(&symbols[i + 1]);
                if let Some(&rank) = bpe.merge_ranks.get(&lookup_buf) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_idx = i;
                    }
                }
            }
            if best_idx == usize::MAX {
                break;
            }
            let merged = format!("{}{}", symbols[best_idx], symbols[best_idx + 1]);
            symbols[best_idx] = merged;
            symbols.remove(best_idx + 1);
            if symbols.len() == 1 {
                break;
            }
        }
        let mut out = Vec::new();
        for t in &symbols {
            bpe.push_piece_ids(t, &mut out);
        }
        out
    }

    /// A vocabulary with cascading merges and deliberately jumbled ranks, so
    /// ties and out-of-order priorities actually occur. A merge table in rank
    /// order would let a wrong tie-break pass.
    fn fixture(model: &str) -> SplitTokenizer {
        let alphabet: Vec<String> = "abcdefg\u{2581}".chars().map(|c| c.to_string()).collect();
        let mut pieces: Vec<String> = alphabet.clone();
        let mut merges: Vec<String> = Vec::new();
        for a in &alphabet {
            for b in &alphabet {
                merges.push(format!("{} {}", a, b));
                pieces.push(format!("{}{}", a, b));
            }
        }
        // A second generation, so merges have to cascade rather than all
        // firing against single characters.
        let two_char: Vec<String> = pieces.iter().skip(alphabet.len()).cloned().collect();
        for (i, ab) in two_char.iter().enumerate() {
            let c = &alphabet[i % alphabet.len()];
            merges.push(format!("{} {}", ab, c));
            pieces.push(format!("{}{}", ab, c));
        }
        // Deterministic shuffle (LCG) so rank order is unrelated to piece
        // length or alphabet order.
        let mut seed: u64 = 0x9E3779B97F4A7C15;
        for i in (1..merges.len()).rev() {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let j = (seed >> 33) as usize % (i + 1);
            merges.swap(i, j);
        }
        SplitTokenizer::from_bpe(&pieces, &merges, "default", model, false, None, &[])
    }

    fn as_bpe(tok: &SplitTokenizer) -> &BpeTokenizer {
        match &tok.kind {
            TokenizerKind::Bpe(b) => b,
            TokenizerKind::SentencePiece(_) => panic!("fixture must build a BPE tokenizer"),
        }
    }

    fn corpus() -> Vec<String> {
        let mut out = vec![
            String::new(),
            "a".to_string(),
            "ab".to_string(),
            "abc".to_string(),
            "gg".to_string(),
            "\u{2581}abcdefg".to_string(),
            "abcabcabcabc".to_string(),
            "\u{2581}the\u{2581}quick\u{2581}brown\u{2581}fox".to_string(),
        ];
        // Longer, varied inputs — a short word cannot exercise a cascade deep
        // enough for a stale queue entry to be reachable at all.
        let mut seed: u64 = 12345;
        for len in [17usize, 64, 257, 1024] {
            let mut s = String::new();
            for _ in 0..len {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let alphabet = ['a', 'b', 'c', 'd', 'e', 'f', 'g', '\u{2581}'];
                s.push(alphabet[(seed >> 33) as usize % alphabet.len()]);
            }
            out.push(s);
        }
        out
    }

    #[test]
    fn bpe_merges_match_the_full_scan() {
        for model in ["llama", "gpt2"] {
            let tok = fixture(model);
            let bpe = as_bpe(&tok);
            for text in corpus() {
                assert_eq!(
                    bpe.bpe_encode_word(&text),
                    reference_encode_word(bpe, &text),
                    "model={model} diverged from the scan it replaced on {text:?}"
                );
            }
        }
    }

    /// The control: the comparison above is only meaningful if this corpus
    /// actually drives merges. A fixture that merged nothing would make every
    /// assertion trivially true.
    #[test]
    fn the_corpus_actually_merges() {
        let tok = fixture("llama");
        let bpe = as_bpe(&tok);
        let long = corpus().pop().expect("corpus is non-empty");
        assert!(
            bpe.bpe_encode_word(&long).len() < long.chars().count(),
            "fixture produced no merges, so the equivalence test proves nothing"
        );
    }

    /// The same equivalence, against a REAL vocabulary rather than the
    /// synthetic fixture — 32k real pieces and 61k real merges, on text shaped
    /// like something a user would actually send.
    ///
    /// The synthetic fixture proves the algorithm; this proves it on the thing
    /// that ships. When the heap replaced the scan, the real-vocabulary
    /// evidence was that token *counts* matched at five prompt sizes — strong,
    /// but counts are not ids, and this is the component that feeds the model.
    ///
    /// Gated on `SWARM_TOKENIZER_HEADER`, in the same style as
    /// `local_embedder_load_from_real_model`; no vocabulary is committed.
    /// Point it at a GGUF header whose model declares `tokenizer_model =
    /// "llama"` AND ships merges (TinyLlama, Llama-2, Mistral, Vicuna) — that
    /// is the combination that selects the branch with no pre-tokenizer, and
    /// `examples/tokenizer_scaling` prints those two fields for any header.
    ///
    /// Run with:
    /// ```sh
    /// SWARM_TOKENIZER_HEADER=~/.local/share/swarmllm/models/tinyllama-1.1b-.../gguf_header.bin \
    ///     cargo test -- --ignored bpe_merges_match_the_full_scan_on_a_real_vocabulary
    /// ```
    #[test]
    #[ignore]
    fn bpe_merges_match_the_full_scan_on_a_real_vocabulary() {
        let header = match std::env::var("SWARM_TOKENIZER_HEADER") {
            Ok(h) => std::path::PathBuf::from(h),
            Err(_) => panic!("set SWARM_TOKENIZER_HEADER to a model's gguf_header.bin"),
        };
        let meta = crate::inference::split::GgufTokenizerMeta::from_gguf_file(&header)
            .expect("read gguf header");
        assert!(
            !meta.merges.is_empty() && meta.tokenizer_model == "llama",
            "this header selects the SPM encoder, not the branch under test — \
             pick a model with tokenizer_model=\"llama\" AND merges (got {:?} / {} merges)",
            meta.tokenizer_model,
            meta.merges.len()
        );
        let tok = meta.build_tokenizer().expect("build tokenizer");
        let bpe = as_bpe(&tok);

        // Shaped like real traffic, not like a scaling harness: prose, code,
        // punctuation, non-Latin scripts and long runs of one character all
        // drive different merge cascades.
        let samples = [
            "The quick brown fox jumps over the lazy dog.",
            "fn main() { let xs: Vec<u32> = (0..10).map(|i| i * 2).collect(); }",
            "Отправь это сообщение — 你好，世界! \u{1F600} café naïve",
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "   leading and    irregular\twhitespace\n\nand blank lines   ",
            "SELECT * FROM users WHERE id = 42 AND name LIKE '%o''brien%';",
        ];
        let long_prose = samples.join(" ").repeat(40);
        assert!(
            long_prose.len() > 8000,
            "sample must exercise a real cascade"
        );

        for text in samples
            .iter()
            .copied()
            .chain(std::iter::once(long_prose.as_str()))
        {
            // Exactly what `encode` hands the merger on this branch.
            let normalized = format!("\u{2581}{}", text.replace(' ', "\u{2581}"));
            let fast = bpe.bpe_encode_word(&normalized);
            let reference = reference_encode_word(bpe, &normalized);
            assert_eq!(
                fast,
                reference,
                "heap and scan disagree on {} chars of real vocabulary",
                normalized.chars().count()
            );
            assert!(!fast.is_empty());
        }
    }

    /// A SentencePiece vocabulary has no bare tab or newline — it carries
    /// `<0x09>` and `<0x0A>`. Resolving a miss to `<unk>` instead meant every
    /// newline in every prompt became `<unk>` on this branch, chat-template
    /// newlines included. Checked against HuggingFace `tokenizers` on
    /// TinyLlama's real vocabulary, where 17 of 17 samples now agree and the
    /// newline and tab ones did not before.
    #[test]
    fn a_character_with_no_vocabulary_entry_falls_back_to_its_byte_token() {
        let pieces: Vec<String> = ["<unk>", "a", "b", "<0x09>", "<0x0A>", "\u{2581}a"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let tok = SplitTokenizer::from_bpe(&pieces, &[], "default", "llama", false, None, &[]);
        let bpe = as_bpe(&tok);
        let unk = 0i64;
        let tab = 3i64;
        let newline = 4i64;

        assert_eq!(
            bpe.bpe_encode_word("a\tb"),
            vec![1, tab, 2],
            "a tab must resolve to <0x09>, not <unk>"
        );
        assert_eq!(
            bpe.bpe_encode_word("a\nb"),
            vec![1, newline, 2],
            "a newline must resolve to <0x0A>, not <unk>"
        );
        // The control: a character with neither a piece NOR a byte token still
        // has to land somewhere, and that somewhere is <unk>.
        assert_eq!(
            bpe.bpe_encode_word("a\u{5FC3}b"),
            vec![1, unk, unk, unk, 2],
            "no byte token for these bytes, so <unk> per byte"
        );
    }

    /// A GPT-2 vocabulary maps every byte through `byte_encoder` into a
    /// character it contains, and carries no `<0xNN>` tokens to fall back to,
    /// so the byte fallback must NOT apply there.
    #[test]
    fn a_gpt2_vocabulary_does_not_get_byte_fallback() {
        let pieces: Vec<String> = ["<unk>", "a", "<0x09>"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let tok = SplitTokenizer::from_bpe(&pieces, &[], "gpt-2", "gpt2", false, None, &[]);
        let bpe = as_bpe(&tok);
        // 'z' maps to a byte_encoder char that is not in this tiny vocabulary.
        assert_eq!(
            bpe.bpe_encode_word("z"),
            vec![0],
            "gpt2 miss resolves to <unk>"
        );
    }

    /// The regression guard. A SentencePiece-style vocabulary has no
    /// pre-tokenizer, so `encode` hands the WHOLE prompt to `bpe_encode_word`
    /// as one word — the scan above is O(len²) there, and 60k characters took
    /// about a minute. The bound is deliberately loose: it is three orders of
    /// magnitude above what the heap costs and still far below the quadratic.
    #[test]
    fn a_long_prompt_does_not_cost_quadratic_time() {
        let tok = fixture("llama");
        let bpe = as_bpe(&tok);
        let text = "\u{2581}the\u{2581}quick\u{2581}brown\u{2581}fox\u{2581}".repeat(4000);
        assert!(text.chars().count() > 60_000);
        let started = std::time::Instant::now();
        let ids = bpe.bpe_encode_word(&text);
        let elapsed = started.elapsed();
        assert!(!ids.is_empty());
        assert!(
            elapsed < std::time::Duration::from_secs(5),
            "tokenizing {} chars took {elapsed:?} — the quadratic scan is back",
            text.chars().count()
        );
    }
}

/// Gemma 4's vocabulary (`tokenizer.ggml.model = "gemma4"`) on a vocabulary
/// small enough to read. The real one agrees with llama.cpp master on all 18
/// cases of `tokenizer_agrees_with_llama_cpp` (its chat template with thinking
/// off and on, code, HTML, newline and space runs, emoji; 2026-10-16).
#[cfg(test)]
mod gemma4_tests {
    use super::*;

    fn gemma4(model: &str) -> SplitTokenizer {
        let entries: [(&str, i32); 19] = [
            ("<pad>", 3),
            ("<eos>", 3),
            ("<bos>", 3),
            ("a", 1),
            ("b", 1),
            ("\u{2581}", 1),
            ("\u{2581}b", 1),
            ("\n", 1),
            ("\n\n", 1),
            ("<|channel>", 4),
            ("<", 1),
            (">", 1),
            ("x", 1),
            ("<x>", 1),
            ("<0x0A>", 6),
            ("<0xC3>", 6),
            ("<0xA9>", 6),
            ("y", 1),
            ("<y>", 1),
        ];
        let vocab: Vec<String> = entries.iter().map(|(t, _)| t.to_string()).collect();
        let types: Vec<i32> = entries.iter().map(|&(_, ty)| ty).collect();
        let merges: Vec<String> = ["\u{2581} b", "< x", "<x >"]
            .iter()
            .map(|m| m.to_string())
            .collect();
        SplitTokenizer::from_bpe(&vocab, &merges, "", model, true, Some(2), &types)
    }

    #[test]
    fn spaces_become_the_marker_with_none_in_front_and_newline_runs_stay_whole() {
        let tok = gemma4("gemma4");
        // No `▁` before the text, a space joins the next word.
        assert_eq!(tok.encode("a b"), vec![2, 3, 6]);
        // A run of newlines that is an entry is that entry; one that is not
        // is merged like any other run (here: no merge, one per newline).
        assert_eq!(tok.encode("a\n\nb"), vec![2, 3, 8, 4]);
        assert_eq!(tok.encode("a\n\n\nb"), vec![2, 3, 7, 7, 7, 4]);
        // A character with no entry falls back to its UTF-8 bytes.
        assert_eq!(tok.encode("é"), vec![2, 15, 16]);
        // THE CONTROL: the same vocabulary read as SentencePiece-style BPE
        // puts a `▁` in front and runs merges across the newlines.
        assert_ne!(gemma4("llama").encode("a b"), tok.encode("a b"));
    }

    /// Only what the vocabulary declares is matched whole — `<|channel>`,
    /// `<eos>`; an ordinary `<y>` is merged from its pieces like any other
    /// text.
    #[test]
    fn declared_markers_are_matched_whole_and_ordinary_markup_is_merged() {
        let tok = gemma4("gemma4");
        assert_eq!(tok.encode("<|channel>a"), vec![2, 9, 3]);
        assert_eq!(tok.encode("<eos>"), vec![2, 1]);
        assert_eq!(tok.encode("<y>"), vec![2, 10, 17, 11]);
        assert_eq!(tok.encode("<x>"), vec![2, 13], "reached by its merges");
    }

    #[test]
    fn a_reply_decodes_markers_and_markup_as_llama_cpp_renders_them() {
        let tok = gemma4("gemma4");
        let text = |piece: &str| String::from_utf8(tok.decode_token(piece)).unwrap();
        assert_eq!(text("\u{2581}b"), " b");
        assert_eq!(text("<x>"), "<x>");
        assert_eq!(text("<|channel>"), "<|channel>");
        assert_eq!(text("<0x0A>"), "\n");
        assert_eq!(text("<bos>"), "");
        assert_eq!(text("<eos>"), "");
    }
}

/// Our tokenizer against llama.cpp's, on every model's own chat template.
///
/// **The independent reference this component lacked.** Every other tokenizer
/// test compares the encoder to itself or to hand-written expectations, and
/// conformance judges replies, not prompts — so vocabularies whose control
/// markers were spelled out as text (GLM-4's `[gMASK]`, Mistral v0.3's `[INST]`)
/// passed everything while every prompt to those families was malformed, and
/// GLM-4 wrote broken code where llama.cpp, on the same file, wrote correct code
/// (FUTURE_WORK #97).
///
/// What it ASSERTS is what is unambiguous:
/// - for every model, the special tokens (UNKNOWN / CONTROL / USER_DEFINED in
///   the vocabulary's own `token_type`) appear in the same order, and BOS agrees;
/// - for a GPT-2-style BPE vocabulary, the WHOLE sequence agrees.
///
/// What it only REPORTS is SentencePiece whitespace, where llama.cpp is no
/// authority: it inserts a `▁` after every special token (Hugging Face's
/// `legacy` behaviour), which Mistral's own tokenizer does not, applies Phi-3's
/// strip-after-marker rule only when the model's NAME matches, and segments
/// TinyLlama's merges-carrying vocabulary by score. **Settled 2026-09-24 against
/// each model's own `tokenizer.json`** (`examples/tokenizer_hf_reference.py`
/// rewrites the cases to HF's ids): TinyLlama 8/8 and Mistral 6/7 identical as
/// they were — the seventh a text OPENING with spaces, where SentencePiece
/// (Mistral's own tokenizer) prefixes and HF does not — and Phi-3.5 5/8 → 8/8
/// once [`SpecialTokenSpacing`] was applied. Point this test at HF-referenced
/// cases to check a SentencePiece change.
///
/// Gated on `SWARM_TOKENIZER_CASES`, a JSONL file written by
/// `examples/tokenizer_reference.py` from llama.cpp (`llama-cpp-python`,
/// `vocab_only`) over each local model's GGUF header; no vocabulary is
/// committed. Run with:
/// ```sh
/// python3 examples/tokenizer_reference.py /tmp/cases.jsonl
/// SWARM_TOKENIZER_CASES=/tmp/cases.jsonl \
///     cargo test --lib -- --ignored tokenizer_agrees_with_llama_cpp --nocapture
/// ```
#[cfg(test)]
mod llama_cpp_reference {
    use super::declared_special;

    #[test]
    #[ignore]
    fn tokenizer_agrees_with_llama_cpp() {
        let path = std::env::var("SWARM_TOKENIZER_CASES")
            .expect("set SWARM_TOKENIZER_CASES to a file from examples/tokenizer_reference.py");
        let verbose = std::env::var("SWARM_TOKENIZER_VERBOSE").is_ok();
        let mut loaded = std::collections::HashMap::new();
        // model -> (cases, fully identical, special/BOS disagreements)
        let mut per_model: std::collections::BTreeMap<String, (usize, usize, usize)> =
            Default::default();
        let mut hard_failures = Vec::new();
        for line in std::fs::read_to_string(&path).expect("read cases").lines() {
            let case: serde_json::Value = serde_json::from_str(line).expect("case json");
            let model = case["model"].as_str().unwrap().to_string();
            let header = case["header"].as_str().unwrap().to_string();
            let (meta, tok) = loaded.entry(header.clone()).or_insert_with(|| {
                let meta = crate::inference::split::GgufTokenizerMeta::from_gguf_file(
                    std::path::Path::new(&header),
                )
                .expect("header");
                let tok = meta.build_tokenizer().expect("tokenizer");
                (meta, tok)
            });
            let text = case["text"].as_str().unwrap();
            let ours = tok.encode(text);
            let reference: Vec<i64> = case["ref_ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_i64().unwrap())
                .collect();
            let specials = |ids: &[i64]| -> Vec<i64> {
                ids.iter()
                    .copied()
                    .filter(|&id| declared_special(&meta.token_types, id as u32))
                    .collect()
            };
            let bos = meta.bos_token_id.map(i64::from);
            let starts_with_bos = |ids: &[i64]| bos.is_some() && ids.first().copied() == bos;
            let full = ours == reference;
            let special_ok = specials(&ours) == specials(&reference)
                && starts_with_bos(&ours) == starts_with_bos(&reference);
            let whole_sequence_required =
                matches!(meta.tokenizer_model.as_str(), "gpt2" | "gemma4");
            let entry = per_model.entry(model.clone()).or_default();
            entry.0 += 1;
            if full {
                entry.1 += 1;
            }
            if !special_ok {
                entry.2 += 1;
            }
            if !special_ok || (whole_sequence_required && !full) {
                hard_failures.push(format!(
                    "{model}: {text:?}\n  ours {ours:?}\n  ref  {reference:?}"
                ));
            } else if verbose && !full {
                println!(
                    "WHITESPACE-ONLY {model}: {text:?}\n  ours {ours:?}\n  ref  {reference:?}"
                );
            }
        }
        for (model, (n, full, special_bad)) in &per_model {
            println!(
                "{model}: {full}/{n} identical, special tokens + BOS disagree in {special_bad}"
            );
        }
        for f in &hard_failures {
            println!("FAIL {f}");
        }
        assert!(
            hard_failures.is_empty(),
            "{} case(s) disagree with llama.cpp on special tokens, BOS, or a BPE sequence",
            hard_failures.len()
        );
    }
}
