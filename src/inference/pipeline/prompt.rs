//! Prompt construction, token decoding, and GGUF-header-driven tokenizer
//! helpers used by both the local and distributed execution paths.

use crate::inference::split::SplitTokenizer;
use crate::inference::tokenizer::PieceDecoder;

use crate::inference::chat_template;
use crate::types::LayerResult;

use super::PipelineExecutor;

/// Extract chat template, BOS, and EOS strings from a GGUF header file on disk,
/// as the centralized `GgufTokenizerMeta` extractor reads them.
///
/// Asked for every request, so read off the header this process keeps
/// (`HeaderCache`, checked against the file each time): each request parsed the
/// whole vocabulary for these three strings, 36-60 ms of a runtime thread before
/// a Qwen2.5 14B's first word (18 questions, 2026-12-22, #700). A/B
/// `SWARMLLM_HEADER_CACHE=0`.
pub fn template_from_header(
    header_path: &std::path::Path,
) -> Option<(Option<String>, String, String)> {
    let header = crate::inference::split::HeaderCache::of_this_process()
        .read(header_path)
        .ok()?;
    Some(header.template_bos_eos.clone())
}

/// The prompt text `request` renders to under its model's header template —
/// what the worker is handed and tokenizes.
///
/// **The one rendering from header data, shared by the executor and the
/// router.** The router tokenizes this same string before planning, to learn
/// how much of it this node's worker already holds in its prefix cache
/// (`scheduler::cached_prefix`). Two renderings would drift, and the drift
/// would be silent: the planner's block hashes would simply stop matching and
/// every warm prompt would be priced cold again, which is the field report of
/// 2026-09-26 all over.
pub(crate) fn render_prompt_from_header(
    request: &crate::types::InferenceRequest,
    header: &(Option<String>, String, String),
) -> String {
    let (tmpl, bos, eos) = header;
    chat_template::build_prompt_with_model(
        &request.messages,
        tmpl.as_deref(),
        bos,
        eos,
        Some(&request.model_id.0),
        request.tools.as_deref(),
        request.template_vars.as_ref(),
    )
}

/// Cached vocabulary and tokenizer state for lock-free token decoding during streaming.
/// Extracted once from the model under the mutex, then used for all subsequent decoding
/// without re-acquiring the lock.
pub(super) struct CachedDecoder {
    pub(super) vocab: std::sync::Arc<Vec<String>>,
    /// The tokenizer's decode rule, whole — `None` where this node has no
    /// tokenizer for the model and falls back to the raw vocabulary.
    pub(super) pieces: Option<PieceDecoder>,
}

impl CachedDecoder {
    /// A decoder over `vocab` by `tokenizer`'s rule, or the raw fallback
    /// without one. The ONE way a decoder is built outside tests, so none can
    /// take part of the rule and drop the rest.
    pub(super) fn new(
        vocab: impl Into<std::sync::Arc<Vec<String>>>,
        tokenizer: Option<&SplitTokenizer>,
    ) -> Self {
        Self {
            vocab: vocab.into(),
            pieces: tokenizer.map(|t| t.piece_decoder().clone()),
        }
    }

    pub(super) fn decode_tokens(&self, token_ids: &[u32]) -> String {
        if let Some(pieces) = &self.pieces {
            let mut bytes = Vec::new();
            for &id in token_ids {
                if let Some(token_str) = self.vocab.get(id as usize) {
                    bytes.extend(pieces.decode(token_str));
                }
            }
            String::from_utf8_lossy(&bytes).into_owned()
        } else if !self.vocab.is_empty() {
            let mut raw = String::new();
            for &id in token_ids {
                if let Some(token_str) = self.vocab.get(id as usize) {
                    raw.push_str(token_str);
                } else {
                    raw.push_str(&format!("[{id}]"));
                }
            }
            decode_bpe_text(&raw)
        } else {
            token_ids
                .iter()
                .map(|id| format!("[{id}]"))
                .collect::<String>()
        }
    }

    /// Decode the NEXT tokens of a reply, holding back a character whose bytes
    /// have not all arrived yet (`carry` keeps them between calls).
    ///
    /// Decoding a token on its own is wrong for streaming: emoji and most
    /// non-Latin scripts reach byte-level vocabularies as one token per BYTE,
    /// and `from_utf8_lossy` turns each of those bytes into U+FFFD — the worker
    /// learned this on 2026-08-05 (three emoji came back as nine replacement
    /// characters) and the coordinator's own paths kept doing it. Paths without
    /// a tokenizer have no byte-level decode to split, and decode as before.
    pub(super) fn decode_tokens_streaming(&self, token_ids: &[u32], carry: &mut Vec<u8>) -> String {
        let Some(pieces) = &self.pieces else {
            return self.decode_tokens(token_ids);
        };
        for &id in token_ids {
            if let Some(token_str) = self.vocab.get(id as usize) {
                carry.extend(pieces.decode(token_str));
            }
        }
        crate::inference::tokenizer::take_complete_utf8(carry)
    }
}

/// How many positions this prompt occupies in the KV cache.
///
/// **This is a position, not a statistic.** `index_pos` for the first generated
/// token is set from it, so the value is handed to the model as the rotary
/// position of that token and as the offset it attends from. Being wrong by N
/// puts every generated token N places from where its keys and values actually
/// live.
///
/// It used to be `chars / 4`, commented "approximate ... no tokenizer
/// in-process" — accurate when written, and still there after
/// `standalone_tokenizer` made one available three lines below. On a 24 KB
/// tool-calling prompt the estimate came out 6053 against a true 5529, so the
/// second token was computed 524 positions past the end of the cache; the
/// resulting logits are noise and the model reliably answered with
/// end-of-turn. That surfaces as `completion_tokens: 1`, `finish_reason:
/// "stop"` and no stop sequence matched — an external tester chased exactly
/// that across seven releases (2026-08-23 → 08-27) and could not build a small
/// reproduction, because the error scales with prompt length: a short prompt
/// misses by a position or two and still answers.
///
/// It only ever bit the pipeline path, which is the one every request takes
/// while the model is not yet loaded — so the same request failed cold and
/// succeeded warm, which is what made it look intermittent.
///
/// The estimate survives only where there is genuinely no tokenizer, and says
/// so: a node with no `gguf_header.bin` cannot count, and refusing the request
/// would be worse than a reply that may drift.
///
/// `image_rows` is every image's rows together (0 without images), REQUIRED:
/// an image prompt is tokenized with its markers and each counts as its
/// image's rows (`vision::positions_with_images`), exactly as the first
/// segment builds its input.
fn prompt_positions(
    prompt: &str,
    tokenizer: Option<&crate::inference::split::SplitTokenizer>,
    model_id: &crate::types::ModelId,
    image_rows: usize,
) -> usize {
    match tokenizer {
        Some(tok) if image_rows > 0 => crate::inference::vision::positions_with_images(
            &crate::inference::vision::encode_prompt_with_images(tok, prompt),
            image_rows,
        ),
        Some(tok) => tok.encode(prompt).len().max(1),
        None => {
            let estimate = (prompt.chars().count() / 4).max(1) + image_rows;
            tracing::warn!(
                model = %model_id,
                estimate,
                "no tokenizer for this model, so the prompt's length in tokens is being \
                 ESTIMATED — generated tokens may be placed at the wrong position. Fetch \
                 the model's gguf_header.bin to fix this"
            );
            estimate
        }
    }
}

impl PipelineExecutor {
    /// Build the chat prompt from this request's model header (`header_data`).
    pub(super) async fn build_prompt(&self) -> String {
        let header = self.header_data().await;
        self.build_prompt_with_header(header).await
    }

    /// This request's model header — its chat template, BOS and EOS — read
    /// once per request, and fetched first where this computer has none
    /// (`SharedState::model_header_here`, #580). **The one source of the
    /// template every prompt, stop set and verdict on a pipeline path is taken
    /// from** (`build_prompt`, `reply_stops`, `prompt_opened`). Each read the
    /// file on its own, and none fetched it: a computer holding none of the
    /// model, whose header prune had given back, rendered every prompt from
    /// the model's NAME — a caller's `enable_thinking` dropped, a gpt-oss reply
    /// never read as harmony (field reports 2026-12-11). Guard
    /// `a_pipeline_reads_the_model_header_only_through_header_data`.
    pub(super) async fn header_data(&self) -> Option<&(Option<String>, String, String)> {
        self.header
            .get_or_init(|| async {
                let path = self
                    .shared_state
                    .model_header_here(&self.request.model_id)
                    .await?;
                template_from_header(&path)
            })
            .await
            .as_ref()
    }

    /// Every stop sequence this request's reply must be finalised against:
    /// the caller's own, plus the ones the model's chat template implies.
    ///
    /// **This is the single answer for a coordinator that turns tokens back
    /// into text itself**, and it exists because the two halves keep being
    /// separated. `build_prompt_and_stops` keeps them together for the paths
    /// that hand `sampling_params` to somebody else's sampler; a coordinator
    /// that samples locally never sends those params anywhere, so it needs the
    /// same merge at the other end — where the reply is finalised.
    ///
    /// Both halves had gone missing on all three speculative coordinators,
    /// which share one finaliser (`finish_speculative`) and gave it no stops at
    /// all: `finalize_reply_text` was never called there, so a caller's `stop`
    /// was ignored, a `<think>` scratchpad came back as the answer, and a
    /// control marker the tokenizer had not declared as EOS reached the user as
    /// visible text. The n-gram one is the DEFAULT distributed path — the one a
    /// node holding nothing takes for every request. Same failure as gotcha
    /// #634, one path further along.
    ///
    /// It is a value on the executor rather than a parameter because a
    /// parameter is something a caller can get wrong, and seven call sites had.
    /// `build_prompt_with_header` warms it with the template it actually built
    /// the prompt from, so the stops cannot describe a different one; the
    /// `get_or_init` below is the answer for a path that finalises without
    /// having built a prompt through it.
    pub(super) async fn reply_stops(&self) -> &[String] {
        self.reply_stops
            .get_or_init(|| async {
                let header = self.header_data().await;
                let template = self.template_the_prompt_was_built_from(header).await;
                self.stops_for(template.as_deref())
            })
            .await
    }

    /// Did this request's prompt leave the reply inside a reasoning block?
    /// (`PromptOpened`, #392.)
    ///
    /// **The single answer for every finaliser and stream on a pipeline
    /// path**, a value on the executor for `reply_stops`' reason: a parameter
    /// is something a caller gets wrong. `build_prompt_with_header` warms it
    /// with the render the prompt was built from — the template's turn, never
    /// the continued reply appended after it, so a continuation reads its
    /// first attempt's verdict. A path that has rendered nothing yet (a
    /// hand-off, a led split: the prompt is rendered on another computer; the
    /// stream, told before anything runs) renders it here the same way.
    pub(super) async fn prompt_opened(&self) -> crate::inference::PromptOpened {
        *self
            .prompt_opened
            .get_or_init(|| async {
                let header = self.header_data().await;
                let prompt = self.render_messages_prompt(header).await;
                crate::inference::PromptOpened::of(&prompt)
            })
            .await
    }

    /// Record the stop set implied by `template` alongside the caller's own.
    /// Ignores a second call: the first one came from the prompt this reply
    /// answers, and that is the one the stops must describe.
    fn warm_reply_stops(&self, template: Option<&str>) {
        let _ = self.reply_stops.set(self.stops_for(template));
    }

    fn stops_for(&self, template: Option<&str>) -> Vec<String> {
        chat_template::with_template_stops(self.request.sampling_params.clone(), template).stop
    }

    /// Which chat template `build_prompt_with_header` resolves for this
    /// request, given the same `header_data`. Shared with `reply_stops` so a
    /// prompt and the stops that end it cannot be derived from different
    /// templates — including the `loaded_model_info` branch, which is only
    /// legitimate when that singleton really describes this model (#294).
    async fn template_the_prompt_was_built_from(
        &self,
        header_data: Option<&(Option<String>, String, String)>,
    ) -> Option<String> {
        match header_data {
            Some((tmpl, _, _)) => tmpl.clone(),
            None => {
                let info = self.shared_state.loaded_model_info.read().await;
                info.as_ref()
                    .filter(|i| loaded_info_describes(&i.name, &self.request.model_id.0))
                    .and_then(|i| i.chat_template.clone())
            }
        }
    }

    /// The prompt AND the stop strings its chat template implies, resolved
    /// together from one read of the model's header.
    ///
    /// They are returned as a pair because separating them is the recurring
    /// bug. A model ends its turn with a template marker (`<|user|>`,
    /// `<|im_end|>`, `<|eot_id|>`) rather than only the tokenizer's EOS id, so a
    /// path that renders the template but forwards `sampling_params` untouched
    /// lets the model run to `max_tokens` emitting those markers as **visible
    /// text**, then carry on inventing the next turn — the user sees a control
    /// token followed by a conversation they did not have.
    ///
    /// `with_template_stops` was written for exactly this and its own comment
    /// names the three paths that need it: "the streaming split path, the
    /// non-streaming split path, and the router paths". The router paths were
    /// never wired, so `remote_generate` — the fast path a node takes whenever
    /// ONE peer holds the whole model, i.e. the common case for a machine that
    /// stores nothing itself — built a templated prompt and sent the caller's
    /// params through unchanged. Observed on TinyLlama served across the
    /// network: `'Count from six to ten.\n<|user|> Can you give me a summary of
    /// the text material I just read?'`. The serving side cannot rescue it —
    /// it only truncates the list it is handed.
    ///
    /// Returning one value keeps them in step: a caller cannot take the prompt
    /// and forget the stops.
    ///
    /// It takes no `params`: both callers passed `self.request.sampling_params`
    /// and any other value would describe a different request, so there is
    /// nothing for a caller to get wrong. The stop set itself comes from
    /// `reply_stops`, which the prompt build above has just warmed.
    ///
    /// A continued reply's grammar starts where its text left off
    /// (`ReplyGrammar::written`): the prompt ends with that text, so a grammar
    /// compiled fresh would open a second JSON document after it.
    pub(super) async fn build_prompt_and_stops(
        &self,
    ) -> (String, swarmllm_types::inference::SamplingParams) {
        let prompt = self.build_prompt().await;
        let mut params = self.request.sampling_params.clone();
        params.stop = self.reply_stops().await.to_vec();
        if let (Some(continued), Some(grammar)) =
            (&self.request.continuation, params.reply_grammar.as_deref())
        {
            params.reply_grammar = Some(std::sync::Arc::new(
                swarmllm_types::inference::ReplyGrammar {
                    written: continued.text.clone(),
                    ..grammar.clone()
                },
            ));
        }
        (prompt, params)
    }

    /// Build chat prompt using pre-parsed GGUF header data or loaded_model_info fallback.
    ///
    /// **The one place every path's prompt comes from** — local whole model,
    /// hand-off, split, speculation — so it is where a CONTINUATION is honoured:
    /// a reply whose machine failed mid-stream is rendered as usual and the
    /// text the reader has already been sent is appended, inside the opened
    /// assistant turn, so the model goes on from there (FUTURE_WORK #236). The
    /// paths that render elsewhere stand aside for a continuation
    /// (`remote_generate::delegation_eligible`,
    /// `SharedState::local_executor_serves`).
    pub(super) async fn build_prompt_with_header(
        &self,
        header_data: Option<&(Option<String>, String, String)>,
    ) -> String {
        let mut prompt = self.render_messages_prompt(header_data).await;
        // Read off the template's own render, before a continued reply is
        // appended below (#392). The first render stands, as for the stops.
        let _ = self
            .prompt_opened
            .set(crate::inference::PromptOpened::of(&prompt));
        if prompt.contains(crate::inference::vision::MEDIA_MARKER)
            && crate::inference::vision::has_images(&self.request.messages)
        {
            // Each image in the frame its family was trained on (Gemma 3's
            // `<start_of_image>` … `<end_of_image>`), here where every path's
            // prompt is built. The arch is copied out before any await (a
            // DashMap guard never lives across one).
            let architecture = self
                .shared_state
                .gguf_meta_for(&self.request.model_id)
                .map(|m| m.architecture.clone());
            if architecture.is_none() {
                tracing::warn!(
                    model = %self.request.model_id,
                    "this model's family is unknown here, so its images are placed \
                     without the frame some families expect around one"
                );
            }
            prompt =
                crate::inference::vision::wrap_images_for_family(prompt, architecture.as_deref());
        }
        if let Some(c) = &self.request.continuation {
            prompt.push_str(&c.text);
        }
        prompt
    }

    async fn render_messages_prompt(
        &self,
        header_data: Option<&(Option<String>, String, String)>,
    ) -> String {
        let model_id = &self.request.model_id;
        if let Some(header) = header_data {
            // The stops that end this reply are recorded from the template it
            // is being asked in — see `reply_stops`.
            self.warm_reply_stops(header.0.as_deref());
            let prompt = render_prompt_from_header(&self.request, header);
            tracing::debug!(
                model = %model_id,
                prompt_len = prompt.len(),
                "DIAG: build_prompt from header"
            );
            return prompt;
        }
        // `loaded_model_info` is a SINGLETON describing whichever model this
        // node last loaded — which is frequently not the model being asked for.
        // Its template may only be used when it genuinely describes this model.
        //
        // Using it unconditionally meant a distributed request could be prompted
        // in another family's format entirely: observed 2026-07-29 with a
        // Phi-3.5 request rendered in Llama-3's template, which answered a
        // one-word question with `<|start_header_id|>system<|end_header_id|>`
        // in the visible text and a prompt 4x the expected length. A model
        // answers in whatever format it was asked in (gotcha #169), so a
        // foreign template is a correctness bug, not a cosmetic one.
        //
        // When it does not match, the model id alone drives the family fallback
        // — the same choice `local_exec` makes, and always better than a
        // template belonging to a different model.
        //
        // A copy, never its lock: a render is waited for (`chat_template::apart`).
        let info = self.shared_state.loaded_model_info.read().await.clone();
        let matching = info
            .as_ref()
            .filter(|i| loaded_info_describes(&i.name, &model_id.0));
        match matching {
            Some(i) => {
                self.warm_reply_stops(i.chat_template.as_deref());
                chat_template::build_prompt_with_model(
                    &self.request.messages,
                    i.chat_template.as_deref(),
                    &i.bos_token,
                    &i.eos_token,
                    Some(&model_id.0),
                    self.request.tools.as_deref(),
                    self.request.template_vars.as_ref(),
                )
            }
            None => {
                self.warm_reply_stops(None);
                if info.is_some() {
                    tracing::debug!(
                        model = %model_id,
                        "DIAG: loaded_model_info describes a different model; \
                         using the name-based template fallback"
                    );
                }
                chat_template::build_prompt(
                    &self.request.messages,
                    None,
                    "",
                    "",
                    Some(&model_id.0),
                    self.request.tools.as_deref(),
                    self.request.template_vars.as_ref(),
                )
            }
        }
    }

    pub(super) async fn decode_tokens(&self, token_ids: &[u32]) -> String {
        let model_id = &self.assignment.segments[0].shard_id.model_id;
        let entry_key = self.shared_state.find_split_model_key(model_id);
        let entry = entry_key
            .as_ref()
            .and_then(|k| self.shared_state.split_models.get(k));
        if let Some(entry) = entry {
            let vocab = entry.value().vocab.words();
            if !vocab.is_empty() {
                // Decode through the same tokenizer-aware path
                // `extract_model_cache` builds, NOT the raw `decode_bpe_text`
                // fallback. That fallback is a GPT-2 byte decoder: U+2581 is
                // outside every range it maps, so a SentencePiece model leaks
                // the word-boundary marker into the reply.
                //
                // This is the sibling of the decoder fixed in v0.3.46. That fix
                // corrected `CachedDecoder`'s CONSTRUCTION and left this
                // function, which `distributed.rs` calls whenever it has no
                // cached decoder — so the identical corruption survived on the
                // distributed path. Observed 2026-07-29: a Phi-3.5 answer over
                // the network contained `"a▁"` while the same question answered
                // locally was clean.
                let tokenizer = self.shared_state.standalone_tokenizer(model_id);
                return CachedDecoder::new(vocab, tokenizer.as_deref()).decode_tokens(token_ids);
            }
        }
        // Fallback: return token IDs as text
        token_ids
            .iter()
            .map(|id| format!("[{id}]"))
            .collect::<String>()
    }

    /// Extract prompt token count, EOS tokens, and a cached decoder from metadata.
    /// No model lock needed — uses cached metadata from SplitModelEntry.
    ///
    /// Also records the prompt's length for a possible salvage — see
    /// [`super::PartialReply`]. Here because every speculative coordinator
    /// calls this and none of them has to remember; the figure only ever
    /// decorates a partial reply's usage, so a path that skips it loses the
    /// number rather than the reply.
    ///
    /// `image_rows`: every image's rows together, 0 without images — see
    /// `prompt_positions`. The speculative coordinators pass 0: an image
    /// disqualifies them (`request_disqualifies_fast_paths`).
    pub(super) async fn extract_model_cache(
        &self,
        prompt: &str,
        image_rows: usize,
    ) -> (usize, Vec<u32>, CachedDecoder) {
        let out = self.extract_model_cache_inner(prompt, image_rows).await;
        self.partial_reply.note_prompt_tokens(out.0 as u32);
        out
    }

    async fn extract_model_cache_inner(
        &self,
        prompt: &str,
        image_rows: usize,
    ) -> (usize, Vec<u32>, CachedDecoder) {
        let model_id = &self.assignment.segments[0].shard_id.model_id;
        let entry_key = self.shared_state.find_split_model_key(model_id);
        let entry = entry_key
            .as_ref()
            .and_then(|k| self.shared_state.split_models.get(k));

        if let Some(entry) = entry {
            let eos = entry.value().eos_tokens.clone();
            // Use this node's standalone tokenizer when one can be loaded.
            //
            // These flags used to be hardcoded false, on the reasoning that
            // there is "no tokenizer in-process" — true when written, but
            // `standalone_tokenizer` now lazily builds one from
            // `gguf_header.bin` for exactly this purpose. Leaving them false
            // meant `decode_tokens` could ONLY take its fallback, which
            // concatenates raw vocabulary entries and runs them through
            // `decode_bpe_text` — a GPT-2 byte decoder. U+2581 is outside every
            // range that maps, so for a SentencePiece model the word-boundary
            // marker survived into the reply: Phi-3.5 answered
            // `A▁distributed▁system▁is…` locally while the same node returned
            // clean text for the same prompt over the network, because the
            // network path decodes on the serving side with a real tokenizer
            // (observed 2026-07-29). Byte-fallback tokens leaked the same way,
            // which is where the stray `<0x0A>` came from.
            //
            // Both are read off the header the first time this node leads a
            // split of the model, side by side, and kept.
            let vocab = std::sync::Arc::clone(&entry.value().vocab);
            let (vocab, tokenizer) = rayon::join(
                || vocab.words(),
                || self.shared_state.standalone_tokenizer(model_id),
            );
            // Still no tokenizer: the raw fallback is the best we can do, but
            // it must not pretend the vocabulary is GPT-2-encoded when it is
            // not — see `decode_tokens`.
            let decoder = CachedDecoder::new(vocab, tokenizer.as_deref());

            (
                prompt_positions(prompt, tokenizer.as_deref(), model_id, image_rows),
                eos,
                decoder,
            )
        } else {
            // No model loaded — the vocabulary from the model's header, the
            // one fetch of a missing header first (`model_header_here`, #580:
            // only from the upload this node's parts are).
            if let Some(header_path) = self.shared_state.model_header_here(model_id).await {
                match Self::decoder_from_header(&header_path) {
                    Some((eos, decoder, tokenizer_opt)) => {
                        let ptc =
                            prompt_positions(prompt, tokenizer_opt.as_ref(), model_id, image_rows);
                        tracing::debug!(
                            model = %model_id,
                            vocab_size = decoder.vocab.len(),
                            eos_count = eos.len(),
                            "Built decoder from GGUF header (no local model)"
                        );
                        (ptc, eos, decoder)
                    }
                    None => {
                        // No vocabulary, so no way to verify ANY end-of-turn id.
                        // This used to hand back Llama-2's `</s>` (id 2), which
                        // is an ordinary token in every later family — `#` in
                        // Qwen2.5 — so a coding reply beginning with a Rust
                        // attribute or a markdown heading was cut to ONE token
                        // and reported as `finish_reason: "stop"`. Silently
                        // truncating a good answer is worse than letting it run
                        // to `max_tokens`, so say we do not know.
                        tracing::warn!(
                            model_id = %model_id,
                            "No GGUF header available — this node cannot tell where this model \
                             ends its turn, so the reply will run until max_tokens or a stop \
                             sequence. Fetch the model's header to fix this"
                        );
                        let ptc = prompt_positions(prompt, None, model_id, image_rows);
                        (ptc, Vec::new(), CachedDecoder::new(Vec::new(), None))
                    }
                }
            } else {
                // Same reasoning as the branch above: with neither a loaded
                // model nor a header there is no vocabulary to check an
                // end-of-turn id against, and guessing Llama-2's `</s>` (id 2)
                // silently truncates every later family at its first `#`.
                tracing::warn!(
                    model_id = %model_id,
                    "No GGUF header or local model — this node cannot tell where this model ends \
                     its turn, so the reply will run until max_tokens or a stop sequence"
                );
                let ptc = prompt_positions(prompt, None, model_id, image_rows);
                (ptc, Vec::new(), CachedDecoder::new(Vec::new(), None))
            }
        }
    }

    /// Build a CachedDecoder + EOS tokens from a GGUF header file on disk.
    /// Used when the node has probe data but no loaded model.
    fn decoder_from_header(
        header_path: &std::path::Path,
    ) -> Option<(
        Vec<u32>,
        CachedDecoder,
        Option<crate::inference::split::SplitTokenizer>,
    )> {
        use crate::inference::split::GgufTokenizerMeta;
        use candle_core::quantized::gguf_file;

        let header_bytes = std::fs::read(header_path).ok()?;
        let mut cursor = std::io::Cursor::new(&header_bytes);
        let ct = gguf_file::Content::read(&mut cursor).ok()?;

        let meta = GgufTokenizerMeta::from_content(&ct);
        if meta.vocab.is_empty() {
            return None;
        }

        let arch = crate::inference::split::gguf_arch_str(&ct);
        let eos_tokens = meta.eos_tokens_with_arch_fallback(&arch);
        let tokenizer = meta.build_tokenizer();

        let decoder = CachedDecoder::new(meta.vocab, tokenizer.as_ref());

        Some((eos_tokens, decoder, tokenizer))
    }

    /// Unseal a LayerResult if it contains sealed token IDs.
    /// Recovers the real token_ids from the sealed envelope using this node's X25519 secret.
    pub(super) fn unseal_result(&self, mut result: LayerResult) -> LayerResult {
        if let Some(ref sealed_bytes) = result.sealed_token_ids {
            match serde_json::from_slice::<crate::types::SealedPrompt>(sealed_bytes) {
                Ok(sealed) => {
                    let local_secret = self.shared_state.identity.x25519_secret();
                    match crate::crypto::pipeline_seal::open_prompt(&sealed, &local_secret) {
                        Ok(plaintext) => {
                            // Deserialize token IDs from the decrypted payload
                            if let Ok(token_ids) = serde_json::from_slice::<Vec<u32>>(&plaintext) {
                                tracing::debug!(
                                    request_id = %result.request_id,
                                    num_tokens = token_ids.len(),
                                    "Pipeline seal: unsealed token IDs from final segment"
                                );
                                result.token_ids = token_ids;
                                result.sealed_token_ids = None;
                            } else {
                                tracing::warn!(
                                    request_id = %result.request_id,
                                    "Pipeline seal: failed to deserialize unsealed token IDs"
                                );
                            }
                        }
                        Err(e) => {
                            tracing::error!(
                                request_id = %result.request_id,
                                error = %e,
                                "Pipeline seal: failed to unseal result — rejecting (no plaintext fallback)"
                            );
                            // Do NOT fall through to plaintext — clear tokens to prevent
                            // accepting unverified data as legitimate decrypted output
                            result.token_ids.clear();
                        }
                    }
                }
                Err(e) => {
                    tracing::warn!(
                        request_id = %result.request_id,
                        error = %e,
                        "Pipeline seal: failed to parse SealedPrompt from result"
                    );
                }
            }
        }
        result
    }
}

fn decode_bpe_text(text: &str) -> String {
    // GPT-2 byte encoder maps bytes 0-255 to Unicode chars.
    // The printable ASCII range (33-126) and some others map to themselves.
    // Others are shifted: byte 0x00 → U+0100 (Ā), 0x01 → U+0101 (ā), etc.
    // Space (0x20) → U+0120 (Ġ), newline (0x0A) → U+010A (Ċ), etc.
    let mut bytes = Vec::with_capacity(text.len());
    for ch in text.chars() {
        let cp = ch as u32;
        // Printable ASCII and some others map directly
        match cp {
            // Standard printable ASCII
            33..=126 | 161..=172 | 174..=255 => {
                bytes.push(cp as u8);
            }
            // GPT-2 mapped range: U+0100..U+01FF → bytes 0..255
            0x0100..=0x01FF => {
                // The GPT-2 byte encoder maps non-printable/special bytes to U+0100+offset
                // We need to reverse this mapping
                let byte_val = gpt2_unicode_to_byte(cp);
                bytes.push(byte_val);
            }
            _ => {
                // Fallback: try UTF-8 encoding of the character
                let mut buf = [0u8; 4];
                let s = ch.encode_utf8(&mut buf);
                bytes.extend_from_slice(s.as_bytes());
            }
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Reverse the GPT-2 byte-to-unicode mapping for a Unicode codepoint.
fn gpt2_unicode_to_byte(cp: u32) -> u8 {
    use std::sync::LazyLock;
    static LOOKUP: LazyLock<Vec<u8>> = LazyLock::new(|| {
        // Build the reverse mapping once: the GPT-2 encoder assigns unicode codepoints
        // to bytes that aren't in the "printable" set. The mapping is:
        // printable bytes (33-126, 161-172, 174-255) → themselves
        // remaining bytes 0-32, 127-160, 173 → 256, 257, ... (U+0100, U+0101, ...)
        let mut non_printable = Vec::new();
        for b in 0u16..=255 {
            let is_printable =
                (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
            if !is_printable {
                non_printable.push(b as u8);
            }
        }
        non_printable
    });
    let table = &*LOOKUP;

    // non_printable[i] maps to U+0100+i
    let offset = cp.wrapping_sub(0x0100) as usize;
    if offset < table.len() {
        table[offset]
    } else {
        b'?'
    }
}

/// Whether the singleton `loaded_model_info` genuinely describes `model_id`.
///
/// The stored `name` comes from the manifest and the requested id comes from the
/// API, so they can differ in case and in separator style for the same model.
/// The comparison is deliberately conservative: a false negative costs only the
/// name-based family fallback, while a false positive prompts the model in
/// another family's format.
pub(super) fn loaded_info_describes(loaded_name: &str, model_id: &str) -> bool {
    fn norm(s: &str) -> String {
        s.to_lowercase()
            .chars()
            .filter(|c| c.is_alphanumeric())
            .collect()
    }
    !loaded_name.is_empty() && norm(loaded_name) == norm(model_id)
}

#[cfg(test)]
mod loaded_info_tests {
    use super::loaded_info_describes;

    #[test]
    fn same_model_matches_across_separator_and_case_differences() {
        assert!(loaded_info_describes(
            "TinyLlama-1.1B-Chat-v1.0.Q4_K_M",
            "tinyllama-1.1b-chat-v1.0.q4-k-m"
        ));
        assert!(loaded_info_describes("phi-3.5-mini", "phi-3.5-mini"));
    }

    /// The bug this guards: a Phi request must never be handed the template of
    /// whatever model happened to be loaded last.
    #[test]
    fn different_models_never_match() {
        assert!(!loaded_info_describes(
            "meta-llama-3.1-8b-instruct",
            "phi-3.5-mini-instruct.q4-k-m"
        ));
        assert!(!loaded_info_describes(
            "tinyllama-1.1b-chat-v1.0.q4-k-m",
            "phi-3.5-mini-instruct.q4-k-m"
        ));
        assert!(!loaded_info_describes("", "phi-3.5-mini-instruct.q4-k-m"));
    }

    /// Different quantisations of the same base model are different files with
    /// potentially different metadata — treat them as distinct.
    #[test]
    fn different_quantisations_do_not_match() {
        assert!(!loaded_info_describes(
            "phi-3.5-mini-instruct.q8-0",
            "phi-3.5-mini-instruct.q4-k-m"
        ));
    }
}

#[cfg(test)]
pub(super) mod decoder_tests {
    use super::CachedDecoder;
    use crate::inference::split::SplitTokenizer;
    use crate::inference::tokenizer::PieceDecoder;

    fn spm_vocab() -> Vec<String> {
        vec![
            "<unk>".to_string(),
            "\u{2581}Hello".to_string(),
            "\u{2581}world".to_string(),
        ]
    }

    /// A SentencePiece vocabulary must decode the word-boundary marker to a
    /// space. Running these through the GPT-2 byte decoder instead leaves
    /// U+2581 in the visible reply — the v0.3.46 corruption, which survived on
    /// the distributed path because a sibling function kept the raw fallback.
    #[test]
    fn sentencepiece_marker_becomes_a_space() {
        let d = CachedDecoder {
            vocab: spm_vocab().into(),
            pieces: Some(PieceDecoder {
                is_sentencepiece: true,
                ..Default::default()
            }),
        };
        let out = d.decode_tokens(&[1, 2]);
        assert!(
            !out.contains('\u{2581}'),
            "U+2581 must never reach the reply, got {out:?}"
        );
        assert_eq!(out, " Hello world", "got {out:?}");
    }

    /// The coordinator decodes a split's reply with the decoder it built from
    /// the tokenizer, and shows exactly what the worker would: Gemma's
    /// user-defined `<table>` and normal `<>` (both once hidden on this path
    /// and the worker's), never its CONTROL `<start_of_turn>`.
    #[test]
    fn the_coordinators_decoder_shows_the_markup_the_vocabulary_declares_text() {
        let vocab: Vec<String> = ["<unk>", "<start_of_turn>", "<table>", "<>", "\u{2581}new"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let tok = SplitTokenizer::from_sentencepiece(
            &vocab,
            &[0.0; 5],
            false,
            false,
            None,
            &[2, 3, 4, 1, 1],
        );
        let d = CachedDecoder::new(vocab, Some(&tok));
        assert_eq!(d.decode_tokens(&[1, 2, 4, 3, 2]), "<table> new<><table>");
        let mut carry = Vec::new();
        assert_eq!(
            d.decode_tokens_streaming(&[1, 2, 3], &mut carry),
            "<table><>"
        );
    }

    /// A vocabulary with byte-fallback tokens, and "🎉" (F0 9F 8E 89) spelt
    /// one byte per token — how emoji and most non-Latin scripts reach a
    /// SentencePiece or byte-level vocabulary.
    pub(in crate::inference::pipeline) fn byte_fallback_decoder() -> CachedDecoder {
        CachedDecoder {
            vocab: [
                "<unk>",
                "\u{2581}Party",
                "<0xF0>",
                "<0x9F>",
                "<0x8E>",
                "<0x89>",
            ]
            .iter()
            .map(|s| s.to_string())
            .collect::<Vec<_>>()
            .into(),
            pieces: Some(PieceDecoder {
                is_sentencepiece: true,
                ..Default::default()
            }),
        }
    }

    /// Streamed token by token, a character whose bytes span several tokens
    /// arrives WHOLE — held back until its last byte, never emitted as U+FFFD.
    /// The control is the per-token decode the coordinator used to do, which
    /// must show the defect or this test proves nothing.
    #[test]
    fn a_character_split_across_tokens_streams_whole() {
        let d = byte_fallback_decoder();
        let ids = [1u32, 2, 3, 4, 5];
        let alone: String = ids.iter().map(|&t| d.decode_tokens(&[t])).collect();
        assert!(
            alone.contains('\u{FFFD}'),
            "control: decoding each token alone mangles it, got {alone:?}"
        );
        let mut carry = Vec::new();
        let pieces: Vec<String> = ids
            .iter()
            .map(|&t| d.decode_tokens_streaming(&[t], &mut carry))
            .collect();
        assert_eq!(pieces, [" Party", "", "", "", "\u{1F389}"]);
        assert!(
            carry.is_empty(),
            "nothing left pending once the character is whole"
        );
    }
}

#[cfg(test)]
mod prompt_position_tests {
    use super::prompt_positions;
    use crate::inference::split::SplitTokenizer;
    use crate::types::ModelId;

    /// A tiny byte-level BPE over the characters used below, with no merges —
    /// so `encode` yields exactly one token per character and the expected
    /// count is arithmetic rather than a second implementation of the
    /// tokenizer.
    fn char_tokenizer() -> SplitTokenizer {
        let mut vocab: Vec<String> = Vec::new();
        for b in 0u8..=127 {
            // GPT-2 byte-level alphabet: printable ASCII maps to itself.
            vocab.push((b as char).to_string());
        }
        SplitTokenizer::from_bpe(&vocab, &[], "gpt-2", "gpt2", false, None, &[])
    }

    /// The count handed back is the number of positions the model will occupy,
    /// so it must be the tokenizer's answer and never an estimate. Without the
    /// fix this returns `chars / 4` and the assertion fails by ~4x.
    #[test]
    fn a_prompt_is_measured_by_the_tokenizer_not_by_its_length() {
        let tok = char_tokenizer();
        let model = ModelId("test-model".into());
        // 64 characters — `chars / 4` would say 16.
        let prompt = "a".repeat(64);
        let truth = tok.encode(&prompt).len();
        assert_eq!(
            prompt_positions(&prompt, Some(&tok), &model, 0),
            truth,
            "the prompt's length in positions must come from the tokenizer"
        );
        assert_ne!(
            truth,
            prompt.chars().count() / 4,
            "control: this prompt must be one the old estimate got wrong, \
             or the test above passes for the wrong reason"
        );
    }

    /// With no tokenizer there is nothing to count with, and refusing the
    /// request would be worse than a reply that may drift — so the estimate
    /// survives here, and only here.
    #[test]
    fn with_no_tokenizer_it_falls_back_to_an_estimate() {
        let model = ModelId("test-model".into());
        assert_eq!(prompt_positions(&"a".repeat(64), None, &model, 0), 16);
        // Never zero: position 0 is where the prompt starts, not where it ends.
        assert_eq!(prompt_positions("ab", None, &model, 0), 1);
    }
}
