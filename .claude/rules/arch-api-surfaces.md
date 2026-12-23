---
paths:
  - "src/api/**"
  - "src/error.rs"
  - "src/http.rs"
  - "src/inference/chat_template/**"
  - "src/inference/harmony.rs"
  - "src/inference/reply_grammar.rs"
  - "src/inference/scratchpad_budget.rs"
  - "src/cli/**"
---

# API surfaces, errors and streaming

Each heading is the rule; read the linked section before changing code a rule names.

## A reasoning model's scratchpad is not the reply

`inference::take_leading_reasoning_block` (`finalize_reply_text`) and `tool_parse::StreamingToolText` strip a leading `<think>…</think>` on all four API paths — or any block in **`inference::REASONING_BLOCKS`**, the one list both read (Gemma 4's `<|channel>thought … <channel|>`, #282); a new family's block is added there. `tool_parse::ReasoningOut` is a REQUIRED constructor argument, no `Default`: OpenAI `Separate` (`delta.reasoning_content`), Anthropic `Withheld`. A closed scratchpad is not discarded: `finalize_reply_text` returns it (`FinishedReply`, `#[must_use]`) into the REQUIRED `InferenceOutput::reasoning`, which the non-streamed OpenAI reply writes as `message.reasoning_content` (#141). Search for tool calls only AFTER a closed scratchpad. `inference::REPLY_LEADING_WHITESPACE` is the one rule for what a reply may not open with. Guard: `streamed_and_unstreamed_replies_strip_the_same_scratchpad` (both `detect_tools` modes).

**A prompt that ends INSIDE a scratchpad** (Qwen3.5-4B's template ends `<think>\n`, #392) is read as llama.cpp reads it — the opener put back in front of the reply: **`inference::PromptOpened::of(rendered prompt)`** is the one verdict, taken where the prompt is rendered and a REQUIRED argument of `finalize_reply_text`, `executor.generate` and the pool's `generate`; a stream gets it through `StreamingTokenTx`'s slot (`note_prompt_opened`, first wins), read by `StreamingToolText` at the first non-blank text. Only the FIRST finalise over raw text passes it — a second pass passes `Nothing`; a continuation passes the first attempt's. **A harmony turn** (gpt-oss: the prompt ends `<|start|>assistant`) is `PromptOpened::Harmony`: **`inference::harmony::Reply`** rewrites the channels into a leading `<think>` block, content and Hermes calls in `finalize_reply_text` (BEFORE the control-token scrub) and in `StreamingToolText` (`read_piece`, flushed by every end-of-stream method through `end_of_reply`) — never a reader of its own.

→ `docs/invariants/api-surfaces.md` § "A reasoning model's scratchpad is not the reply"

## A reply budget the caller did not choose is a ceiling, not a demand

**`model_worker::resolve_max_new_tokens`** is the single answer to "how many tokens may this reply use"; both tokenization sites call it AND assign the result back to `gen.sampling.max_tokens`. An absent `max_tokens` (`DEFAULT_REPLY_BUDGET`, 32,768: what the window leaves) is lowered to fit, never raised or refused; an EXPLICIT one is honoured or refused with the number that fits. `SamplingParams.max_tokens_explicit` is a `#[serde(default)]` bool, not `Option<u32>`.

→ `docs/invariants/api-surfaces.md` § "A reply budget the caller did not choose is a ceiling, not a demand"

## A rendered prompt that lost the question is a FAILED render

`chat_template::render_kept_the_last_question` is a post-condition inside `build_prompt_inner`: a render without the last user message is discarded and replaced by the fallback chain. Assert on CONTENT, never on the frame.

→ `docs/invariants/api-surfaces.md` § "A rendered prompt that lost the question is a FAILED render"

## A model is told about its tools the way it was trained to be

**`chat_template::build_prompt` is the ONE place that decides how a model learns its tools** (`template_renders_tools`, else `describe_tools_in_prose`); `tools` is a REQUIRED parameter, never flattened into a system message at the API edge. It also says when NOT to call one, unless `tool_choice` requires a call (`vars::ask_for_a_call`): `format_tool_prompt`; Llama 3's own switch, `llama_tools_in_the_system_turn` (#718). `tojson` is OURS (`chat_template::tojson`); `serde_json` and `minijinja` keep `preserve_order`.

→ `docs/invariants/api-surfaces.md` § "A model is told about its tools the way it was trained to be"

## A conversation's tool turns reach the template as structure (#283)

Every surface carries an assistant turn's calls and a tool turn's call id as **`ChatMessage::tool`** (`ToolTurn`, HuggingFace's chat format; arguments as an OBJECT, `ToolCallTurn::function`) — never as made-up text, never dropped. **`chat_template::tool_turns`** is the one place that decides how a template sees them, inside `build_prompt_attempt`: as is where a probe render finds them (`support_of`), else minja's polyfills (`for_renderer`). A new surface fills `tool`.

→ `docs/invariants/api-surfaces.md` § "A conversation's tool turns reach the template as structure"

## A template that refuses a system role is still told what the system turn said

**`chat_template::fold_system_into_first_user`** retries a render a template declined for a system turn (Gemma, Mistral) with the system text moved into the first user turn.

→ `docs/invariants/api-surfaces.md` § "A template that refuses a system role is still told what the system turn said"

## A model is shown no system turn the caller did not send (#284)

No default system prompt, ever (tools offered: the section above); a template's own default is its decision. **`chat_template::without_blank_system_turns`** only drops a BLANK caller system message. A reply judged against llama.cpp must be scored with the prompt it was asked.

→ `docs/invariants/api-surfaces.md` § "A model is shown no system turn the caller did not send"

## Chat templates render on minijinja, and its settings are part of the contract

`minijinja` + `minijinja-contrib` `pycompat`, never a hand-rolled subset. Keep `trim_blocks`, `lstrip_blocks`, `keep_trailing_newline`, the `pycompat` callback and every Jinja feature jinja2 has (`macros` — Qwen 3.5's template did not PARSE without it, #798); `raise_exception` fails the render, a bad `strftime_now` does not. Where minijinja answers a test differently from jinja2, ours answers as jinja2 does (`is iterable`: `none` is not). A template is untrusted input AND a program: output, instructions and source are bounded.

→ `docs/invariants/api-surfaces.md` § "Chat templates render on minijinja, not on a subset of our own"

## A prompt that closed someone else's turn is finished for the model

`chat_template::open_the_models_turn_if_the_prompt_closed_it` runs in `build_prompt_with_model`, the choke point, and appends the family's generation prompt when the render ends on a turn-CLOSING marker.

→ `docs/invariants/api-surfaces.md` § "A prompt that closed someone else's turn is finished for the model"

## A reply is read against the tools the prompt carried (#395)

**`tool_parse::RequestTools`** is the one answer to what a reply is read against — whether to look for a call, and each tool's argument schema — built by `RequestTools::from_definitions` from the SAME definitions the prompt was built from (`tool_definitions()` on OpenAI, so `tool_choice: "none"` reads text), and REQUIRED by `parse_tool_calls` and `StreamingToolText::new` (`parsed_calls` at a stream's end). Never a `bool` beside the definitions: they give a call's arguments their types, in every format (`tool_parse::typed_by`, Qwen's XML `typed_argument`; #718). `tool_choice` is settled once, on every surface, by **`tool_parse::ToolChoice::settle`** (a named tool is the only one described, `described`), and how many calls a reply keeps by **`tool_parse::calls_allowed`** (`RequestTools::most_calls`; `OfferedTools` carries both and `must_call`; a call outside the choice is never a call, `RequestTools::allowed`). A REQUIRED call is held where a worker runs the model whole: `OfferedTools::held_call` (#710).

→ `docs/invariants/api-surfaces.md` § "A reply is read against the tools the prompt carried"

## What part of a tool-carrying reply is content is decided in one place

**`tool_parse::leading_content`** is the single answer, for both non-streaming surfaces.

→ `docs/invariants/api-surfaces.md` § "What part of a tool-carrying reply is content is decided in one place"

## A tool-carrying reply streams the part that cannot be a tool call

**`tool_parse::content_prefix_len`** is the single answer to how much of a reply is certainly content; **`tool_parse::StreamingToolText`** is the buffer all four API paths share.

→ `docs/invariants/api-surfaces.md` § "A tool-carrying reply streams the part that cannot be…"

## A reply ends alike, streamed or not (#542)

**`inference::ReplyEnded`** (only via `ReplyEnded::of(matched stop)`) is REQUIRED by `finalize_reply_text` and by the flush helpers, which call `StreamingToolText::reply_ended`: the start of a stop is dropped only where that stop ended generation. The stream holds that start back meanwhile (`inference::partial_stop_len` over the caller's stops + `chat_template::every_stop_a_template_adds`). Only the first finalise over raw text passes the generator's ending; every later pass `Otherwise`. A finish event carries the stop its generator matched. Control markers alike (#623): each piece is scrubbed on entry (`StreamingToolText::scrubbed`, `inference::control_marker_start_len`).

→ `docs/invariants/api-surfaces.md` § "A reply ends alike, streamed or not", § "A streamed reply is scrubbed of control markers"

## A ticker merged into a response stream is a termination condition

`api::sse::progress_ticker` is the ONE keep-alive ticker for both SSE encoders (`watch` finish signal, comments from `api::sse::keep_alive_lines`). A surface passes a REQUIRED `Option<api::sse::IdleKeepAlive>`: a comment keeps a chunk-counting client alive for nothing. A status is DERIVED from `RequestTrace::live_status`, never cycled on a timer. A hand-off's line shows only what the far side REPORTED: its read (`prompt_progress::note_report`) and a waited-on peer's own word that it has none of the model loaded (`scheduler::peer_says_none_of_it_is_loaded`, `remote_generate::LoadingShown`), never the warm guess (#549).

→ `docs/invariants/api-surfaces.md` § "A ticker merged into a response stream…", § "A hand-off's line says…"

## Active-Pipeline Guard on Manual Mutations

Anything that removes a shard file or model MUST first check `active_pipelines` and refuse with `SwarmError::ServiceUnavailable` (503): `api/admin_models/shards.rs::delete_shard`, `api/admin_models/lifecycle.rs::delete_model`, auto-manage prune. A new delete handler adds it; memory-only unloads are out of scope.

→ `docs/invariants/api-surfaces.md` § "Active-Pipeline Guard on Manual Mutations"

## A request's keep-on-this-computer instruction is read on every surface (#251 (2b))

**`api::keep_here::asked(headers, body.swarmllm)`** (MCP: `from_header` + `from_mcp_meta`, `strictest`) is read before a surface routes, and its `KeepAsked` is passed to every scope question (`request_scope`, `local_fast_path_for`, `cloud_refused_for`, `find_peer_with_model`) and into `InferenceRequest::local`. An unreadable instruction is a 400, never "unkept"; `swarmllm` is never forwarded to a provider. Guard `a_requests_keep_instruction_is_never_replaced_by_none`.

→ `docs/invariants/network.md` § "The same choice per request"

## A reply says which computers served it, in every form (#251 (3))

**`TraceSnapshot::route_summary`** is the one reading, for the `x-swarm-*` headers (not streamed) AND `swarmllm.route` in the body: a streamed chat reply's FINISH chunk (`StreamEvent::Finish`, route REQUIRED), Anthropic's `message_delta` (`send_sse_epilogue_with_stop`'s REQUIRED `route`), both non-streamed bodies, the Responses object (copied from the chat reply, `reply_extras_from_chat`), MCP `_meta["com.swarmllm/route"]` / each fan-out result's `route`. A stream reads it when it FINISHES, from the trace the router attached to its sender (`StreamingTokenRx::route`); the local fast path bypasses the router and records its own BEFORE generating (`mark_served_here`, inside `spawn_split_stream`, #306) — never by holding headers until planning (the dashboard's queued/planning status rides the open stream), never as a chunk of its own (`choices: []` breaks clients). **A re-planned request names every computer it reached** (#302): the trace keeps the union of every route it was given (`mark_assembled`, and `RequestTrace::retake` for a takeover, installed only by `PipelineExecutor::install_takeover`; each standby tried, before it is sent anything, by `note_request_reached`) as `attempts` / `all_nodes` / `all_peers` beside the final route — a new way to move a request onto another computer records it the same way.

→ `docs/invariants/api-surfaces.md` § "A reply says which computers served it, in every form it can take"

## A reply held to JSON is settled at the door and held at every worker draw (#336)

`response_format` (`json_object` / `json_schema`) and the Responses API's `text.format` are settled ONCE in `validate_chat_request` (**`inference::reply_grammar::settle_json_object` / `settle_json_schema`**, compiled there: `strict` and unholdable → 400; else lenient, else any JSON) into `ChatCompletionRequest::reply_grammar`, which only `to_sampling_params` reads — the grammar rides in `SamplingParams::reply_grammar` (`#[serde(skip)]`) and crosses the worker IPC only through `IpcGenerate::new` / `rejoin_held`. **Anthropic's `thinking.budget_tokens` rides the same road** (#587): `SamplingParams::scratchpad_budget` → a `HeldReply` with a `ScratchpadBudget`, which at the budget writes Qwen's "limited time" line and the closer; a prompt that OPENED the scratchpad is held to its JSON after the closer (`HeldReply::after_its_scratchpad`); SWIFT asks `SamplingParams::holds_the_draw`. Every worker draw goes through `tensor_util::sample_token_with_logprob_history`, whose `held` is REQUIRED and which REFUSES a draw for a grammar-carrying request handed none. **The worker's n-gram checks a held reply too** (2026-11-01): every row drawn through the grammar, stopping at the first miss, so it is told only the kept tokens (`ngram_spec_round`), and a check carries only the guesses it allows (`HeldReply::guesses_it_allows`); SWIFT stays off. **A continued reply (#236) is held from where its text left off**: `PipelineExecutor::build_prompt_and_stops` — where the continued prompt and its sampling are built together — sets `ReplyGrammar::written`, and `HeldReply::new` advances the grammar over it; text that cannot start the JSON lets the rest go. Held where a worker runs the model whole — here, or on a peer handed the request whole (`RemoteGenerateRequest::reply_grammar` / `scratchpad_budget`, only to `features::HELD_DRAW`, settled again by **`dispatch::remote_generate::sampling_as_handed`**, #587); a split's tail only ASKS (FUTURE_WORK #336) — and a `strict` schema's finished reply is checked on its way out of the chat door, whatever wrote it (**`schema_check::StrictSchema`**, `reply_grammar::reply_matches`; a mismatch is a failure, #594). Every compile goes through **`reply_grammar::compile`**: a schema past `MOST_SCHEMA_VALUES` is never compiled, and the engine runs on a 64 MiB stack of its own; a schema from outside, door or peer, is held to `MOST_SCHEMA_BYTES` first.

→ `docs/invariants/api-surfaces.md` § "A reply held to JSON is settled at the door and held at every worker draw"

## A caller's template variables are settled at the door and rendered under ours (#391)

**`chat_template::vars::from_openai` / `from_anthropic`** settle a request's template variables ONCE (`validate_chat_request`; the Anthropic handler; the Responses API's `reasoning.effort` reaches the chat door as `reasoning_effort`) into `ChatCompletionRequest::template_vars` → `InferenceRequest::template_vars`, which every render takes as a REQUIRED argument (`build_prompt*`, `apply_chat_template`; `None` only where no request is behind the render). vLLM's mapping: `reasoning_effort` `"none"` → `enable_thinking = false`, any other → true, unset → nothing; an explicit `enable_thinking` wins; the effort itself also goes in as `reasoning_effort`, never for `"none"`. Rendered `context!{ ..ours, ..theirs }` with `vars::RESERVED` and every global of the environment (`namespace`, `range`, our helpers) filtered out — a variable never replaces `messages`, `tools`, a special token or a function a template calls. `extras` keeps both fields for cloud providers. A led split carries them (`DelegatedSplit::template_vars`, only to a head advertising `features::TEMPLATE_VARS`, bit 37). Tests `a_callers_enable_thinking_reaches_each_familys_template`, `a_callers_variable_never_replaces_the_renderers_own`.

→ `docs/invariants/api-surfaces.md` § "A caller's template variables are settled at the door and rendered under ours"

## A prompt is rendered from the model's own header, fetched where it is missing (#580)

**`PipelineExecutor::header_data`** is the one read of the template every render, stop set and `PromptOpened` verdict on a pipeline path takes; it fetches a missing header through **`SharedState::model_header_here`** (one fetch per model at a time, cooldown on failure only), as does `ensure_model_geometry`. Prune gives a held-none model's header back after an hour while its geometry stays cached. Guard `a_pipeline_reads_the_model_header_only_through_header_data`.

→ `docs/invariants/api-surfaces.md` § "A prompt is rendered from the model's own header"

## A sampling knob is applied or refused at the door, never accepted and dropped (2026-12-12)

**`SettledSampling::from_extras`** settles `top_k`, `min_p`, `repetition_penalty` and `seed` once in `validate_chat_request` (400 naming the field); only `to_sampling_params` reads it. A surface translating into a chat request hands them across by `SettledSampling::KNOBS` (`/v1/responses`). A seeded draw is keyed by its place in the reply (`sampling::seeded_noise`); trailer `0x16` is gated in ONE place, `pipeline_stream::encode_forward_for_wire` (`features::SAMPLING_EXTRAS`). Every other documented field the same way: `validate_known_fields` (chat), `responses_fields_held_here`, `validate_anthropic_options`; what only this computer cannot do is refused in `reject_unsupported_local_options`, which every local path runs (#593).

→ `docs/invariants/api-surfaces.md` § "A sampling knob is applied or refused at the door"

## A provider is sent what the caller sent, never our defaults (2026-12-22)

A Claude model gets the caller's own JSON (**`anthropic::proxy::AsSent`** + `body_for_anthropic`), never a body rebuilt from our types; `options_held_here` limits only what runs here. An unset field is not serialized; our defaults and our reply ceiling are applied where a model here is chosen, never to a `names_a_cloud_model` (#665). Another provider and its name for the model: **`providers::cloud_route`**, on every surface, never GUESSED from the name of a model the swarm has (#675); `CloudRoute::chat_body` names the budget as it reads it. Responses effort goes through `insert_effort`, a stop reason through `status_of`.

→ `docs/invariants/api-surfaces.md` § "A provider is sent what the caller sent"

## API errors must be readable by the caller

Every failure is `{"error": {"message", "type", "param", "code"}}`: take bodies with `JsonBody<T>`, never axum's `Json<T>`; keep the router `.fallback()` (`unknown_route`). Choose the STATUS from the cause (`model::huggingface::probe_failure`: no such file 404, a build the engine cannot read 400, HuggingFace's trouble 502 — `admin_hf::probe_failure_error`, #394). An MCP tool that ran and failed is **`mcp::types::tool_failed`** — an `isError: true` result the model reads, the same `error_body` under `_meta` — never a JSON-RPC error, which is only for a call no tool could run (#196).

→ `docs/invariants/api-surfaces.md` § "API errors must be readable by the caller"

## A generation loop that blocks its thread must be told to, and a full buffer is not a departed client

**`inference::executor::without_starving_the_runtime`** wraps every in-process `executor.generate*`; **`api::sse_send_live_blocking`** is what a generation callback sends with — `try_send(..).is_ok()` reads a FULL channel as a departed client.

→ `docs/invariants/api-surfaces.md` § "A generation loop that blocks its thread…"

## A streaming path must announce that it finished

`api/openai/streaming.rs` reads "no finish event" as "never streamed" and re-emits the whole `InferenceOutput.content`, so a coordinator that streams and returns without a terminal `finish_reason: Some(..)` DUPLICATES the reply.

→ `docs/invariants/api-surfaces.md` § "A streaming path must announce that it finished"

## A generation that reaches the context window has FINISHED, not failed

`SwarmError::ContextWindowReached` (pre-flight in `split/executor.rs`, decode steps only: `window_overflow_is_a_finished_reply`) becomes `finish_reason: "length"` via `pipeline::distributed::length_finish_or_error`; a prompt too long to START keeps its 400. Both decode-loop halves AND the choke point over the five alternative coordinators must ask.

→ `docs/invariants/api-surfaces.md` § "A generation that reaches the context window has finished, not failed"

## A stream that fails must say so (2026-09-01)

A failure is `StreamEvent::Error` typed through `classify_error` with no finish delta (Anthropic: `AnthropicSseEvent::Error`) — never a natural `stop` / `end_turn`. Guard: `a_stream_that_fails_never_pretends_the_model_chose_to_stop`, on BOTH surfaces. Before its first word it is no stream: **`api::sse::hold_the_head`** (both encoders) answers it as the HTTP failure, ≤ 15 s (#597, § "A refusal before a stream's first word").

→ `docs/invariants/api-surfaces.md` § "A stream that fails must say so (2026-09-01)"

## Two counters both called "tokens" — write down which event each one counts

`StreamReassembler::truncated()` is the single answer to "did tokens the peer SENT fail to arrive?" — NOT `usage.completion_tokens > emitted()`.

→ `docs/invariants/api-surfaces.md` § "Two counters both called "tokens"…"

## `PipelineError` is the route planner's signal to ITSELF

`PipelineError` is route-planner control flow, never a user-facing error; a failure raised while EXECUTING is `Internal` or gets its own variant. Guard: `an_execution_failure_is_never_the_route_planners_internal_signal`. ⚠ `ServiceUnavailable` is wrong for a failure of OUR OWN machinery (`router::remote_peer_could_not_serve` bars the peer). `PromptPrivacyUnavailable` and `PromptPrivacyNeedsFinalShard` share a 503 and `error_type` but stay two variants.

→ `docs/invariants/api-surfaces.md` § "`PipelineError` is the route planner's signal to ITSELF"

## `auto` names a model that can be SERVED, and keeps naming it (2026-09-26)

**`api::openai::resolver::resolve_auto` is the single answer to "which model is `auto`"** and the chat page's default: `best_offer`, good and quick. Past the owner's own choices it never names a model that cannot write replies (`refused_model`) or one with its safety training removed the owner did not choose (`unchosen_uncensored_model`).

→ `docs/invariants/api-surfaces.md` § "`auto` names a model that can be served, and keeps naming it (2026-09-26, #120)"

## Single-source-of-truth helpers — API surfaces, errors and streaming

A second implementation of any of these is this codebase's most-repeated defect (`architecture.md` § "One invariant, N paths").

- **`api::metrics::network_traffic_json`** — traffic in every status payload (THREE surfaces; `every_stats_surface_carries_the_traffic_figure`).
- **`api::openai::max_model_len_for`** — a model's context on `/v1/models`: declared, capped by what its reachable holders serve (`context_reachable_holders_serve` over `scheduler::served_context`: per part the best holder, over parts the least; 2026-12-11, #590), lowered to what this node holds (`ModelProcessPool::context_fits`) only while no connected holder in scope could take part (`context_served_here`, #252 (1)); never raised. → § "A model's context on `/v1/models` is what this node holds".
- **`inference::trace::TraceSnapshot::route_summary`** — which computers served a request, in every reply form (headers, `swarmllm.route`, MCP `_meta`).
- **`api::mcp::dispatch::spawn_model_call_task`** — whether a fan-out call **answered**, and its route.
- **`crate::error::reclassify_flattened_error`** — an error's CLASS after a boundary.
- **`crate::error::classify_error`** — `(StatusCode, message, error type)`.
- **`crate::error::failure_log_level` + `log_failure!`** — log loudness.
- **`crate::error::error_hint_with_key`** — the hint as `(key, english)`.
- **`responses::types::raw_tool_kind_or_unknown`**, **`cli::bail_if_no_api_key`**, **`cli::exit_daemon_unreachable`** — error wording (evidence: `invariants/network.md` § "Centralised Wire-Format Helpers").

→ `docs/invariants/api-surfaces.md` § "Single-source-of-truth helpers — API surfaces, errors and streaming"
