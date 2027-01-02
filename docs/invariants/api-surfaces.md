# API surfaces, errors and streaming

The evidence behind the rules in `.claude/rules/arch-api-surfaces.md`: what each
rule replaced, what it was measured at, and what a change must keep.

Every entry here was paid for. **Read the entry before changing the code it
names** — the rule statement in `architecture.md` is the summary, this is the
reasoning, and several of these describe a fix that looked obviously correct
and was not.

## A generation that reaches the context window has finished, not failed

**The rule.** Reaching the model's context window mid-DECODE is a reply that has
finished for length. `SwarmError::ContextWindowReached { used, window }` carries
it out of `split/executor.rs`, and `length_finish_or_error` converts it to
`finish_reason: "length"` wherever tokens were produced.

**What it replaced.** The same pre-flight answered `SwarmError::Validation` for
both cases, so a reply that ran to the wall was reported as the caller's
mistake: *"This conversation is 260 tokens, longer than the 256 this model is
currently set to serve … send a shorter prompt"* — for a 38-token prompt, after
40 seconds of work.

**Measured on a two-node rig, same request, before and after** (v0.3.188
released vs the fix). Non-streaming: `finish_reason: "error"` → **`"length"`**.
Streaming: 198 deltas followed by an **error event** → 198 deltas followed by a
terminal `"length"` chunk and **zero error events**. `total_tokens: 257` against
a 256 window on every run is the mechanism firing exactly at the wall.

⚠ **The entry that reported this (`docs/FUTURE_WORK.md` #85) said the reply was
DISCARDED and the status was 400. That was true on .187 and is not on .188** —
#88's salvage already ships. What remained was the label, and the streaming
error event. Re-measure before repeating a severity from an older entry.

**What a change must keep.**

- **Prefill overflow stays a 400 with the existing wording.** The discriminator
  is `seq_len == 1 && index_pos > 0` — one position into a conversation that has
  already started. A CHUNK of a prompt is still a prompt.
- **With nothing produced it stays an error**, rewritten to the old `Validation`
  message: the window can only be hit at the first decode step if the
  conversation already filled it, and there that wording is exactly true. This
  is why the fix needed **no new user-facing string and no new i18n key**.
- **The variant carries NUMBERS, not prose.** It must survive the worker IPC hop
  and the network hop, neither of which keeps types;
  `reclassify_flattened_error` recovers it from its Display form, so the wording
  is part of the TYPE (gotcha #295).
- **Every failure arm asks, and so does the choke point.** The decode loop has
  two arms; `keeping_the_partial` wraps the five alternative coordinators, none
  of which asks for itself. The first version of this fix covered only the loop
  and was inert on `try_ngram_only_distributed`, the DEFAULT path for a node
  holding nothing. Guard:
  `every_failure_arm_of_the_decode_loop_asks_whether_the_reply_finished`, which
  compares COUNTS rather than looking back N lines — its first version looked
  back 25 and the real code sat at 26.
- **A streamed reply gets its terminal event** at the choke point, or
  `api::openai::streaming` reads the missing finish as "never streamed" and
  re-emits the whole reply as one delta (gotcha #414).

**From the rules file (moved 2026-10-02):**

`SwarmError::ContextWindowReached { used, window }` is raised at the
`split/executor.rs` pre-flight ONLY for a decode step into an existing
conversation (`window_overflow_is_a_finished_reply(seq_len, index_pos)`), and
`pipeline::distributed::length_finish_or_error` turns it into
`finish_reason: "length"` wherever tokens were produced. A prompt too long to
START keeps its 400 and its wording, which is correct there.

**Both halves of the decode loop and the choke point wrapping the five
alternative coordinators must ask.** The default distributed path is one of
those five, so a fix written only in the standard loop is inert for every node
that holds no model — which is every new user.

## A reply is finalised on the coordinator, including one a peer generated

(2026-09-17, gotcha #634.)

**`inference::finalize_reply_text` is the single place reply text is finalised**
— it scrubs control-token artifacts, removes a leading `<think>` reasoning
block, truncates at a stop sequence and drops the newlines that step strands.
Five paths produce a reply. Four called it: `router::local_exec`,
`process_pool`, `executor`, and `pipeline::distributed`. The fifth,
**`pipeline::remote_generate` — the path taken whenever ONE peer holds the whole
model, which is the commonest distributed shape there is — called nothing.**

⚠ **"Five" was wrong too** — there were six, and the sixth is the subsection
below (2026-09-18). The count is left as it was written because being wrong
twice in the same paragraph is the lesson: a census in prose is stale as soon
as a path is added, which is why the guard asserts the property instead.

**What it cost.** A reasoning model asked over the swarm answered with its raw
`<think>...</think>` scratchpad as the reply, while the identical request
answered locally came back clean. Reproduced 3/3 on qwen3-1.7b at
`max_tokens: 500`, `finish_reason: stop`, with both tags present in `content`.

**The discriminator that ruled out "an older peer did not strip it."** The
obvious explanation is a peer on a build that predates the strip. It was ruled
out by forcing the request onto THIS node's own peer — same binary, known to
strip — using `swarm_route.exclude_nodes` to eliminate every other candidate.
Asked directly that node stripped the block; asked as a peer it did not. Same
node, same model, same build, opposite results: it is the path, not the build.

**Why the coordinator and not the serving node.** The coordinator is the only
place that covers every peer, including ones running a build that never learned
to strip anything. Fixing the serving side would leave every already-deployed
peer leaking. The helper documents itself idempotent, so a peer that already
finalised loses nothing by it running twice.

**Why an EMPTY stop set, which is the part most likely to be "corrected" later.**
The peer generated the text and already applied both the caller's stop sequences
and its own template's, reporting the result in `matched_stop_seq`. Re-running
that decision here, against stops this node would derive for a model it may not
even hold, could truncate a reply the peer correctly kept. What remains — the
control-token scrub, the reasoning block, the stranded newlines — is exactly the
part no peer can have done on our behalf.

**What a change must keep.** An unclosed `<think>` is still shown, and that is
correct: `take_leading_reasoning_block` requires the closing tag because without
one it cannot know where the scratchpad ends. Reproduced at `max_tokens: 30`
(shown) and clean at 500 (stripped). Do not "fix" this by guessing the end.

### And a second time, on the DEFAULT distributed path (2026-09-18, gotcha #643)

"Five paths produce a reply" was the wrong count. The three speculative
coordinators — `ngram_only_spec`, `dsd` and `speculative` — are reply sources
too, they share one finaliser (`finish_speculative`), and it called nothing. It
filtered EOS **ids** out of the token list and returned the decode verbatim.

**Filtering EOS ids is not finalising**, and the gap is not cosmetic:

- a control marker the tokenizer never declared as EOS — `<|im_end|>` on a
  model that declares only `<|endoftext|>`, `<|end|>` on Phi — is an id no
  filter catches, so it reached the user as visible text;
- a `<think>…</think>` block came back as the answer, i.e. #634 again;
- **a caller's `stop` was ignored outright.** `finish_speculative` took no
  stops, set `matched_stop_sequence: None` unconditionally, and nothing
  downstream applies them: `grep -n "sampling_params.stop" src/inference/`
  matched only `executor.rs`.

**Who is on that path.** `try_ngram_only_distributed` is the DEFAULT — it needs
only `ngram_lookup_enabled` (true), no draft model configured (the default) and
one remote segment, so a node holding nothing takes it for every request. That
is every new user.

**And the standard loop had the other half of the same bug.**
`pipeline::distributed` derived its stop set from `extract_stop_strings(template)`
and never read `sampling_params.stop` at all, so a caller's `stop` was ignored
on *every* distributed request, speculative or not — while the local path
applied it twice over (in the executor, then again with template stops). One
path implementing half an invariant and another implementing the other half is
`.claude/rules/architecture.md` § "One invariant, N paths" in its purest form.

**The fix is a value, not a parameter.** `PipelineExecutor::reply_stops` answers
"what stops end this reply" once per request — caller's ∪ template's, via the
existing `chat_template::with_template_stops` — and `build_prompt_with_header`
warms it with the template it actually built the prompt from, in all three of
its branches including the `loaded_info_describes` filter (#294). A parameter
was the obvious design and is the wrong one: there are seven `finish_speculative`
call sites, and `&[]` is always spellable. Warming at the prompt choke point is
also what makes it free — the standard loop had already parsed the header, and a
second `GgufTokenizerMeta::from_gguf_file` allocates the whole vocabulary.

**How it was proved before it was fixed.** Two tests written against the
unchanged code, both red:
`a_speculative_reply_is_finalised_like_every_other_reply` got
`"<think>thinking</think>\n\nAnswer<|im_end|>"` where `"Answer"` was expected,
and `a_callers_stop_sequence_truncates_a_speculative_reply` got
`"One Two Three"` for `stop: ["Two"]`. Asserted on `finish_speculative`, the
shared finaliser, rather than once per path — so a fourth speculative
coordinator inherits the coverage.

**And verified on a real request, with the discriminating control.** Two
throwaway nodes, TinyLlama's two shards split one each, a genuine 2-segment
route (`x-swarm-route: distributed`, `x-swarm-segments: 2`) confirmed on the
n-gram coordinator (`try_ngram_only_distributed ELIGIBLE`,
`num_segments=2`). The same request — `stop: ["5"]`, "count from 1 to 10" —
against the deployed **v0.3.187-alpha** and against the fixed build:

| | v0.3.187-alpha | fixed |
|---|---|---|
| content | `1. One … 5. Five … 16. Sixteen` | `1. One\n2. Two\n3. Three\n4. Four\n` |
| `finish_reason` | `length` | `stop` |

The released binary ignored the stop outright, ran to `max_tokens` and invented
numbers past ten. Unit tests cannot reach this: they prove `finish_speculative`
finalises against whatever `reply_stops` returns, not that `reply_stops` is
populated from a real header on a real route.

⚠ **Reproduction trap: the n-gram path self-disables after one request.**
`payoff_justifies_the_wire` lets `seen_x100 == 0` (unknown) through and this
workload then scores **106** against a bar of **130**, so a second request on
the same process takes the STANDARD loop instead — and the figure is a
per-process static. **A probe on this path needs a freshly started
coordinator**, not merely a fresh request. A first attempt at the salvage probe
below silently measured `pipeline/distributed.rs` for exactly this reason, and
only the `ELIGIBLE` line in the log said so.

**What a change must keep.** `remote_generate` remains the one caller passing an
empty stop set, for the reason above: the PEER ran that decode. A coordinator
that sampled the tokens itself has no peer to have done it and must pass
`reply_stops`. The distinction is "who decided which token came next", not
"is this request distributed".

**And the census is now a guard.** `every_reply_source_finalises_its_text` in
`tests/repo_consistency.rs` resolves the function enclosing each
`InferenceOutput` construction (whole body, never a character window — see
`.claude/rules/arch-guards-and-tests.md`) and fails the build when one carries
content without its function calling `finalize_reply_text`. Exempt:
`content: String::new()`, anything inside a `#[cfg(test)]` span, and
`from_gen_result`, whose producers finalise first. Verified by restoring #643's
real pre-fix line in `speculative.rs` and watching it name
`src/inference/pipeline/speculative.rs:603`; its self-test
`the_finalisation_guard_catches_a_reply_source_that_skips_the_finaliser` keeps
the planted violation, plus the two exemptions, a neighbour case (a finalising
function must not vouch for the one after it) and the end of the `#[cfg(test)]`
span — because the first version of the exemption looked for the attribute
inside the function body, where it never is, and reported four fixtures as
offenders.

## A reply ends alike, streamed or not (2026-12-04, FUTURE_WORK #542)

**The rule.** How generation ended decides whether the end of a reply is the
start of a stop: `inference::ReplyEnded` (`AtStop(the matched stop)` /
`Otherwise`, built only by `ReplyEnded::of(matched_stop_sequence)`) is a
REQUIRED argument of `finalize_reply_text` and of the streamed buffer's
`StreamingToolText::reply_ended`, which both flush helpers
(`emit_openai_tool_calls`, `emit_anthropic_tool_blocks`) call with their own
REQUIRED `ended`. One arithmetic, `inference::partial_stop_len`, says how much
of a text's end could start a stop, for both halves.

**What it replaced, and what each half got wrong.** A generator checks its stops
against the text so far and withholds only the token that COMPLETES a match, so
a stop decoded in pieces has its first pieces out already. The unstreamed
finaliser trimmed any proper prefix of any stop from the end, whatever the
ending (`trim_trailing_partial_stop`) — right after a stop, wrong after a cut:
Mistral-7B's 400th token `([` came back `(` (2026-12-03, a scored reply), and
Llama 3.2 3B capped at two tokens returned `"3 "` for `"3 <"` (live, 2026-12-04,
`route=local`). The streamed buffer held nothing back for a stop and flushed its
whole tail at the end, so it was wrong the other way: the same Llama asked with
the caller's stop `"2, 3"` streamed `x = [1, 2, ` while the unstreamed reply read
`x = [1, `. Reproduced both ways on the live node before the change
(`repro542.py`, scratch).

**Prior art.** vLLM holds back `max(len(stop)) - 1` characters while streaming and
releases them at any finish (`BaseIncrementalDetokenizer.get_next_output_text`:
`buffer_length = 0 if finished else self.stop_buffer_length`; read 2026-12-04 from
`vllm/v1/engine/detokenizer.py`); a matched stop truncates the text at its start.
llama.cpp's server holds back only a tail that could still be a stop
(`find_partial_stop_string`, the earliest position over every stop word) and
removes only a COMPLETE stop. Taken: llama.cpp's precise hold-back (a token's wait
only where a reply ends on `<` or `[`, never a fixed length), vLLM's release at
any other finish.

**What the stream holds back.** The caller's stops (REQUIRED by
`StreamingToolText::new`) and every stop a template can add
(`chat_template::every_stop_a_template_adds`, guard
`every_stop_a_template_adds_is_listed`) — the router renders the prompt after
the stream exists, often on another computer, so the template is unknown there.
A superset costs only that token's wait; what is DROPPED is only the start of the
stop the finish event names (`StreamingTokenEvent::matched_stop_sequence`).

**What a change must keep.**
- Only the FIRST finalise over raw text passes the generator's ending; a second
  pass, a peer's already-finalised reply (`remote_generate`), a continuation's
  re-finalise and the guessing paths' `finish_speculative` (whose text holds the
  stop WHOLE since #544: the loop ends at the token completing it, and step 2
  finds it) pass `Otherwise` — or a reply that
  happens to end on the start of a stop loses it to the second pass
  (`a_second_pass_over_finalised_text_changes_nothing`).
- No trim after a stop step 2 found WHOLE in the text: the text then ends where
  that stop began (`a_stop_found_whole_is_not_trimmed_again`; the old trim took
  `xa` to `x` for the stop `ab`).
- A finish event carries the stop its generator matched. Three did not and do now:
  `router::local_exec`'s stream (a template stop matched in its closure), the
  coordinator's worker-reported finish (`distributed.rs`) and the guessing
  coordinators' (`pipeline::emit_finish`, #544); every stream reads it
  into `ReplyEnded::of`. The OpenAI fallback's synthetic finish
  (`streaming.rs`, a route with no finish event) still sends `None`: the text it
  carries is the FINALISED reply, and `Otherwise` is the right ending for it.
- A control marker in pieces after any ending is still the scrub's
  (`strip_control_token_artifacts` reads `<|im_end|`, `<|eot_id` by name); the
  ending only decides the start of a STOP.

Test: `streamed_and_unstreamed_replies_end_alike_at_a_stop_and_at_a_cut` feeds
seven replies through both halves, in both `detect_tools` modes, against the
finaliser itself; `the_start_of_a_stop_is_not_sent_before_the_reply_ends` pins
the hold-back while it streams.

## A streamed reply is scrubbed of control markers as the unstreamed one is (2026-12-19, FUTURE_WORK #623)

**The rule.** `tool_parse::StreamingToolText::scrubbed` runs every piece through
`inference::strip_control_token_artifacts` as it enters the buffer — after the
harmony rewrite, before the reasoning, tool and stop readers — exactly where
`finalize_reply_text` scrubs an unstreamed reply. A marker can arrive in pieces,
so the entry keeps back the tail `inference::control_marker_start_len` names and
scrubs it at the reply's end (`end_of_reply`). One name list
(`CONTROL_TOKEN_NAMES`), one walk.

**What it replaced.** A stream ends at its template's stops and the worker's
end-of-turn ids, and held back only a stop's leading pieces, so a marker a
model file's template does not name — `<|im_end|>` from a model whose template
is not ChatML, the case the scrubber was written for — streamed as text while
the same reply unstreamed came back clean. The Phi-4-mini field report
(2026-12-18, v0.3.341: `"OK\n|im_end|>\n"`) did not reproduce on a live
holder, so the stream was shown to leak with a worker fixture that streams
scripted pieces (`ModelProcessPool::test_stream_next_generate`):
`a_streamed_reply_is_scrubbed_of_a_marker_its_stops_do_not_name` through the
split stream, and new cases in `streamed_and_unstreamed_replies_strip_the_same_scratchpad`,
both red before the change.

**Why the hold walks as the scrubber does.** A hold chosen by pattern alone can
cut inside a span the scrubber consumes: in `<|end|>|user|>` the first marker's
terminator run takes the second's opening `|`, and the scrubber leaves `user|>`.
`control_marker_start_len` follows the scrubber's own steps and splits only where
it starts afresh; `a_reply_scrubbed_in_pieces_is_the_reply_scrubbed_whole` checks
every pair of split points.

**The cost.** A piece ending on `<`, a lone `|`, or the start of a known name
after `<|` or `|` waits one piece — the same wait the stop hold already gave a
tail of `<` (#542).

**Prior art.** None found: llama.cpp, vLLM and Ollama print what the model wrote.
The scrubber is ours, so the stream follows its rules exactly.

## A reply budget the caller did not choose is a ceiling, not a demand

**`inference::model_worker::resolve_max_new_tokens` is the single answer to "how
many tokens may this reply use?"**, called from both tokenization sites, and
both must USE what it returns — they assign it back to
`gen.sampling.max_tokens` so the generation loop, the off-by-one guard and the
finish-reason check all see the budget that was granted rather than the one that
was asked for.

**What it replaced.** `prompt_fits_window` only ever refused. It compared
`params.max_tokens` against the window with no regard for where that number came
from, and for an absent `max_tokens` that number was a flat serde default of
2048 — chosen with no knowledge of any model. On every model whose context
window is also 2048, `prompt_tokens + 2048 > 2048` for any non-empty prompt
whatsoever, so **every chat turn was refused**, a 34-token one included.
TinyLlama-1.1B-Chat has exactly that window and is a shipped reference model,
i.e. the obvious first pick on a weak machine. Reported as #001 against
v0.3.181-alpha, reproduced on v0.3.182-alpha's released binary 2026-09-16 with
the discriminating control: the same prompt and model with an explicit
`max_tokens: 32` was served.

The advice compounded it and is its own lesson (the gotcha #295 family): the
message told a 39-token prompt to shorten itself "by about 39 tokens", which is
the whole prompt. **Advice that cannot be followed is worse than no advice**, so
the zero-room case now names the real overage and says to start a new
conversation, and the too-large case names the budget that WOULD fit.

**One invariant, two paths — and the other path was already right.** The
llama.cpp executor had `params.max_tokens.min(n_ctx.saturating_sub(prompt_tokens))`
(`executor.rs:571`, and again at 891) since long before. Only the candle path
refused rather than clamping. Same rule, one helper now.

**Why the distinction between absent and explicit is carried on the WIRE.**
`SamplingParams.max_tokens_explicit` exists because the effective context window
is a LOAD-time property — the GGUF's `context_length` after
`effective_context_length`, `MAX_SEQ_LEN_OVERRIDE` and the memory budget have
each had a say — so no coordinator can resolve the default before dispatch. Only
the node that loaded the model knows.

**It is a bool beside the existing `u32`, NOT `Option<u32>`, and that is the
compatibility argument.** An `Option` serialises `null` when absent, which an
older peer cannot deserialise into `u32` — it would fail the whole request, in
the new→old direction, which `.claude/rules/architecture.md` § "Additive
Protocol Evolution" forbids. `max_tokens` therefore stays a concrete number on
the wire and the flag rides beside it with `#[serde(default)]`:

- old → new: field absent, reads `false`, so that peer's request is CLAMPED
  rather than refused — more permissive, never less.
- new → old: the extra field is ignored and `max_tokens` is read exactly as
  today.

No message becomes undecodable either way, so this needs no `features` bit and
does **not** bump `PROTOCOL_VERSION`. Pinned by
`a_peer_without_the_explicit_flag_is_read_as_not_explicit` and
`the_wire_still_carries_a_concrete_max_tokens_for_older_peers`.

**Lowered to fit, never raised to fill — and since 2026-12-12 the ceiling is
what the window leaves.** `DEFAULT_REPLY_BUDGET` was 2048, a ceiling the serving
node may only lower, for fear of vLLM's `max_model_len - prompt_tokens` default
reserving far more KV than a reply needs (verl#5504). That fear stopped binding
here on 2026-09-26: a reply's reservation is capped at one growth quantum
whatever its budget (`reply_reserve_positions`), and the cache grows as the
reply does. The 2048 did bind a reasoning model asked with no budget: the
dashboard names none, and Qwen3 could think through all 2048 tokens and answer
nothing (field report 2026-12-11). `768e0b9b2` removed the dashboard's own 2048
and said the cut was gone; the door's default was the same number, so the cut
stayed (pre-release review, 2026-12-12). It is now 32,768, the most a caller may
ask (`api::DEFAULT_MAX_TOKENS`, asserted at compile time), lowered by the worker
to the room its window leaves; a split's reply ends at the window with `length`
(`length_finish_or_error`); the planner prices a reply by its expected length
capped by the budget (`forward_passes`), so a larger ceiling prices nothing
differently. Prior art: vLLM (`max_model_len - prompt_len`), llama.cpp's server
(`n_predict = -1`, "no limit", `common.h:450` at 4b1a27f), Ollama
(`num_predict = -1`). Each surface's own default is untouched — MCP asks for
512 and still gets 512 on a 128k model. Test
`a_reply_nobody_sized_may_use_what_the_window_leaves`.

**An explicit budget is honoured or refused, never shortened.** Serving a
quarter of what was asked for cannot be diagnosed from outside the server.

⚠ **The check is not on every path.** It lives in the worker, so it covers local
generation and the `remote_generate` fast path (that peer is a worker too, and
the flag reaches it). `pipeline/distributed.rs` runs its own loop over
`sampling_params.max_tokens` and never consults a window — see
`docs/FUTURE_WORK.md` #85. That is pre-existing, not a regression, and is
recorded as observed rather than reproduced. (Since 2026-09-19 #85 is closed: the
serving node's `executor.rs` pre-flight raises `ContextWindowReached` and
`length_finish_or_error` turns it into `finish_reason: "length"`; see the first
entry in this file. `distributed.rs` itself still checks no window.)

**From the rules file (moved 2026-10-02):**

**`model_worker::resolve_max_new_tokens`** is the single answer to "how many
tokens may this reply use", called from both tokenization sites, and both
**assign what it returns back to `gen.sampling.max_tokens`** so every downstream
reader sees the budget granted, not the one asked for.

An absent `max_tokens` is NOT a value to check against the window — it is our
own fallback, and checking it refused every non-empty prompt on every
2048-context model, TinyLlama included (report #001). Non-explicit is **lowered
to fit, never raised to fill** (raising it would override MCP's deliberate 512);
the chat door's own default is what the window leaves, up to 32,768, since
2026-12-12 (above). An **explicit** budget is honoured exactly or refused with the
number that would fit — never silently shortened.

`SamplingParams.max_tokens_explicit` is a `#[serde(default)]` **bool beside the
existing `u32`, deliberately not `Option<u32>`** — an `Option` serialises `null`,
which an older peer cannot deserialise. No `PROTOCOL_VERSION` bump; compatible
both directions, pinned by two tests.

⚠ `pipeline/distributed.rs` consults no window itself; the `executor.rs` pre-flight is what ends a
reply at the wall (#85, closed 2026-09-19 — first entry in this file).

## Every status payload reports traffic the same way, and there are THREE

**`api::metrics::network_traffic_json`** builds the figure; three surfaces serve
it, and all three must call it:

| surface | file | who reads it |
|---|---|---|
| `GET /api/admin/stats` | `api/admin.rs` | the dashboard's initial load |
| the WebSocket `stats_update` tick | `api/websocket.rs` | the dashboard, every 2 s |
| `GET /v1/status` | `api/openai/mod.rs` | **`swarmllm status`** |

**One builder is not one surface.** The figure was written as a single builder
and called from the first two; the third is the one a person is told to run when
they are working out whether this program is saturating their connection, and it
printed no Traffic line at all while the API served the numbers (2026-09-12).
`describe_traffic` in `cli/status.rs` was unit-tested against a hand-made JSON
object, so it passed while nothing supplied it.

That is the third instance in one day of the same shape — the unit passed, the
connection was missing — and the one that reached a released artifact, because
it was found by DEPLOYING and running the command a user would run. See gotchas
#567 (an unwatched cancel), #568 (a frontend scope error), #569 (this).

`every_stats_surface_carries_the_traffic_figure` fails by name when a surface
drops it.

**Absent, never zero.** `network_traffic_json` returns `Value::Null` when
`BandwidthMeter::current()` has nothing, every surface omits the figure rather
than printing 0, and `/metrics` emits no counter at all. A confident `0.0 Mbps`
cannot be told apart from a silent node, which is the reading the whole feature
exists to correct (gotcha #565).

## A model is told about its tools the way it was trained to be

(2026-09-10). **`chat_template::build_prompt` is the ONE place that decides how
a model learns what tools it has**, because the choice needs both the tool
definitions and the model's own template, and nothing else holds both.
`template_renders_tools` picks: a template that reads `tools` renders them
itself; one that never mentions them gets `describe_tools_in_prose`, the
hand-written JSON instruction that used to be the only option.

Before this, the two API surfaces flattened tools into a system message at the
edge — `ChatCompletionRequest::to_chat_messages` and `anthropic::convert` —
where the template is not known. So **Qwen3's own `{%- if tools %}` branch was
unreachable on every request ever made**: `apply_chat_template` had no `tools`
parameter at all, the variable was always undefined, and a model trained to emit
`<tool_call>{"name": …}</tool_call>` was instead handed a `{"tool_calls": [...]}`
format it had never seen. Reported from the field against v0.3.170 on Qwen3-8B,
where the model emitted repeated malformed special tokens and made no call at
all, through two independent clients.

**The description in prose says what a nested argument is made of (2026-12-23, #718).** `describe_arguments` named the
top-level arguments and their types only: `reminder (object, required)`, `file_type (string, required)`. A model
whose template cannot render tools (Mistral 7B, Phi-4-mini, Gemma 2 and 3) was therefore never told the fields inside an
object or a list's entries, nor the values a choice allows, and made them up: eleven of Mistral 7B's 24 calls carried
`old_content` for `old_text`, `minutes` for `minutes_before` or `Rust` for `rs`. The example object and the lines under it now
go down to every field (five levels, a definition may name itself), follow `$ref` and `Optional`, and list a choice's
values. A template that renders tools itself always showed the whole schema.

**A model is told when NOT to call a tool (2026-12-23, #718).** Asked with six tools offered, temperature 0.3
(`arms.py` / `prose.py`: 12 requests that need a tool, 6 whole round trips with a known answer, 8 messages that need
none), every small model called a tool for nearly everything: "Hi! How are you today?" made Llama 3.2 3B ask to run
`echo Hello World!`.

| Model, how it is told | right calls /12 | answered from the result /6 | no tool where none is needed /8 |
|---|---|---|---|
| Llama 3.2 3B, its template as it is | 11 | 2 | 0 |
| … tools in the system turn only (`tools_in_user_message: false`) | 10 | 1 | 1 |
| … vLLM's sentence in the system turn only | 12 | 2 | 0 |
| … the rule put before the user's question | 11 | 2 | 0 |
| **… both of the first two** | 11 | 5 | 7 |
| Llama 3.1 8B, as it is / the sentence / **both** | 10 / 11 / 11 | 1 / 1 / 5 | 0 / 2 / 6 |
| Mistral 7B, prose as it was | 11 | 5 | 1 |
| … the rule after the list / before it | 11 / 10 | 5 / 5 | 3 / 7 |
| **… before it, and one line after** | 11 | 5 | 8 |

Llama 3's template opens the USER's turn with "Given the following functions, please respond with a JSON for a function
call"; the model obeys, whatever was asked and also after a result. `llama_tools_in_the_system_turn` sets the template's own
switch and puts vLLM's sentences (`tool_chat_template_llama3.2_json.jinja`) before the caller's system text; vLLM adds them
only where the caller sent none, which no agent does, and keeps the switch as it was for 3.1, which the 8B here did
worse with. Ollama leaves the tools out once a result is the last message: a chain of calls would lose them, not taken.
`format_tool_prompt` says the rule before the list and repeats it after, right before the question. Neither is said
where the caller's `tool_choice` requires a call (`vars::ask_for_a_call`, set at both doors, carried with the other
template variables so a split's head writes the same prompt).

Three things a change here must keep:

- **`tools` is a REQUIRED parameter of `build_prompt` and of
  `InferenceRequest::local`, with no shorter form that omits it.** That exact
  convenience wrapper is how the template fallback was disabled on six of seven
  paths (gotcha #171); making it required is what made the compiler enumerate
  all eleven call sites here instead of leaving the router path silently
  tool-less.
- **Tools ride on `InferenceRequest` beside `messages`, not inside them.** The
  router path builds its prompt deep inside `pipeline/prompt.rs` and
  `router/{local,distributed}_exec.rs`, long after the API surface is gone.
- **The Anthropic surface translates.** Anthropic says `{"name",
  "description", "input_schema"}`; every HuggingFace template is written
  against `{"type": "function", "function": {"name", "description",
  "parameters"}}` and dumps it verbatim — Qwen3 does `{{- tool | tojson }}`
  straight into `<tools>`. `convert::tool_definitions_for_template` is that
  translation.

`tool_choice: "none"` is enforced by returning no definitions at all, on both
surfaces: a local model knows its tools only because the prompt describes them,
so not describing them is the only place the choice can be held.

The reading half already worked — `tool_parse::try_hermes` has always parsed
`<tool_call>`. Rendering native framing without it would have produced a reply
that looked like prose containing XML, so the round trip is pinned by
`qwen3_native_framing` tests rather than assumed.

**From the rules file (moved 2026-10-02):**

**`chat_template::build_prompt` is the ONE place that decides how a model learns
what tools it has** — it needs the tool definitions AND the model's own
template, and nothing else holds both. `template_renders_tools` chooses: a
template that reads `tools` renders them itself; one that never mentions them
gets `describe_tools_in_prose`.

Flattening tools into a system message at the API edge is what left Qwen3's own
`{%- if tools %}` branch unreachable on every request ever made. `tools` is a
REQUIRED parameter of `build_prompt` and `InferenceRequest::local`, and rides on
the request beside `messages` — the router builds its prompt long after the API
surface is gone. The Anthropic surface translates its `input_schema` shape into
the `{"type": "function", "function": {...}}` one templates are written against.

**`tojson` is a minijinja feature (`json`), and an unknown filter fails the
WHOLE render.** Every real tool-rendering template calls it.

**And the `tojson` a template gets is OURS, not minijinja's** —
`chat_template::tojson` implements the signature `transformers` defines
(`ensure_ascii`, `indent`, `separators`, `sort_keys`, Python's separator
defaults) and does not escape HTML. minijinja's builtin does both wrong for this
use: it rewrites `<`, `>`, `&` and `'` for a web page, and it rejects every
keyword but `indent` — which fails the whole render.

**And a schema's keys reach the model in the order its author wrote them.**
`serde_json` and `minijinja` are both built with `preserve_order`; drop either
and every tool schema is alphabetised on its way through `tojson`, which is
what happened on every tool-carrying request until 2026-09-12. Every other
serving stack delivers the author's order, and formatting is not cosmetic to
a small model.

## `tojson` is a minijinja FEATURE, and without it the whole render fails

(2026-09-10). This crate builds minijinja with `default-features = false`, and
the feature list did not include `json`. **Every real chat template that renders
tools calls `tojson`** — Qwen3, Llama 3.1 and the Qwen3 GGUF-shipped variant all
do — and an unknown filter fails the ENTIRE render, not that one expression. The
model then silently gets a fallback template.

It was invisible because the only `tojson` calls in those templates sit inside
the tool branch, which nothing could reach until tools were passed. So the fix
above would have shipped INERT: the first end-to-end attempt rendered Qwen3's
non-tools branch and the test failed on a template that was, by then, being
handed its tools correctly.

Pinned as behaviour by `the_tojson_filter_is_available_to_templates` rather than
as a line in `Cargo.toml` — what matters is that the filter resolves. Dropping
the feature fails that test and `qwen3_renders_its_own_tool_framing`, both
verified by removing it.

### …and the filter itself is ours, because minijinja's answers a different question

(2026-09-11). Having the filter resolve is not the same as it behaving the way
the model's author saw it behave. minijinja's `tojson` is written for embedding
JSON in a web page, and it differs from `transformers`' in two ways that both
reached the model:

- **It escapes HTML.** `<`, `>`, `&` and `'` come out as `\u003c`, `\u003e`,
  `\u0026` and `\u0027`. A tool described as "the user's location" was handed to
  the model as `the user\u0027s location`, and so was any schema mentioning `<`
  — on every tool-carrying request to every model whose template renders tools
  through the filter. `transformers` overrides the builtin for exactly this
  reason, and its source says so in a comment. llama.cpp's minja does not escape
  either, so we were the only one of the three that did.
- **It takes `indent` and nothing else**, then calls `Kwargs::assert_all_used`,
  so any other keyword raises `unknown keyword argument` — and an error inside a
  filter fails the WHOLE render. GLM-4's template asks for
  `tojson(indent=4, ensure_ascii=False)`, so every GLM-4 request carrying tools
  was answered through a fallback with none of the model's own `# 可用工具`
  framing. minja rejects that keyword too (`Unknown argument ensure_ascii`), so
  llama.cpp has the same bug: **the reference is where to start, not where to
  stop.**

`chat_template::tojson` implements `transformers`' signature —
`tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False)` —
with Python's separator defaults (`", "` / `": "` with no indent, `","` / `": "`
with one), so a bare `{{ x | tojson }}` now produces the same bytes HuggingFace
produces. The single POSITIONAL argument stays `indent`, as in Jinja2's builtin,
minijinja and minja; `transformers` reads that slot as `ensure_ascii`, but no
chat template passes it positionally and reinterpreting an indent as a flag is
the worse failure.

What a change here must keep:

- `the_glm4_template_renders_exactly_as_transformers_does` compares byte-for-byte
  against `jinja2` driven the way `transformers` drives it — key ORDER included,
  since 2026-09-12. Until then the one deliberate difference was that keys
  arrived alphabetised: a tool definition is a `serde_json::Value` by the time
  it reaches the renderer, and `serde_json` was built without `preserve_order`,
  so its map was a `BTreeMap`; minijinja's map was one too. Both crates now
  carry `preserve_order` (`Cargo.toml` says why at each), so a schema written
  `{"type", "function": {"name", "description", "parameters"}}` reaches the
  model in that order — what `transformers`, vLLM (Python dicts) and llama.cpp
  (minja's `nlohmann::ordered_json`) all deliver, and what the model was
  validated against. `a_tool_schema_reaches_the_model_in_the_order_its_author_wrote_it`
  parses a tool from text, the shape a request body has, and pins the Qwen3
  `<tools>` line jinja2 produces; it fails with the feature dropped from EITHER
  crate (verified both ways). `sort_keys=True` is now a real sort
  (`Value::sort_all_objects`), not a no-op that happened to be true.
  The blast radius was checked before switching: no signature or hash is
  computed over a serialised `Value` map (every `identity.sign` site hashes
  explicit fields), `TransactionReason` carries no `Value`, redb values are
  re-parsed, and `Value` equality is order-insensitive under `IndexMap`. Two
  things did change shape and are accepted: `json!` literals in API responses
  now serialise in literal order rather than alphabetical, and
  `claude_sub::session_key` hashed a message's JSON, so a client reordering keys
  between turns missed its session (replaced 2026-11-18 by
  `claude_sub::Conversation`, which reads each message's role and text, #471).
- `a_tool_schema_reaches_the_model_unescaped` is the regression guard for the
  escaping half; it fails on an apostrophe alone.
- All four tests were verified to fail with the filter registration removed.

## A reasoning model's scratchpad is not the reply

**Report #031 (2026-09-13): one whitespace-only first chunk disabled the
streaming filter for the entire reply.** `withholding_reasoning`'s
"can this still become `<think>`?" test read
`THINK_OPEN.starts_with(rest) && !rest.is_empty()`. When every token so far
trims away to nothing, `rest` is `""` — which means *no character has yet said
anything either way*, the weakest possible evidence — and the `!is_empty()`
clause carved exactly that case out of "undecidable". `Reasoning::Absent`
latched, and since it short-circuits the whole match and never re-reads the
text, the model's complete scratchpad streamed to the user as the answer.
Confirmed in the field on qwen3-1.7b through the dashboard chat.

Three things a change here must keep:

- **An empty remainder waits.** Withholding for ever is not the risk it looks
  like: `pending_all` releases everything at the end of the stream, and both
  streaming surfaces already call it — the same way a reply that opens with a
  bare `<` and stops has always been released.
- **A leading whitespace chunk is ordinary input, not an edge case.** A BPE
  tokenizer decodes its word-boundary marker to a literal space, so a great
  many replies begin with one as a standalone chunk. Every one of the seven
  tests that existed here started its stream with the literal `"<think>"` —
  which is precisely the case that worked.
- **Assert that the two paths AGREE, not that each is right.** The
  non-streaming sibling was correct throughout, because it runs once over the
  complete text and so never has to decide what "nothing but whitespace so far"
  means. Two implementations tested only against themselves diverge on the
  input neither author thought of;
  `streamed_and_unstreamed_replies_strip_the_same_scratchpad` feeds one reply
  through both and requires the same answer, so a new shape of input covers
  both at once.

`inference::take_leading_reasoning_block` removes a leading `<think>…</think>`
in `finalize_reply_text` (the non-streaming choke point), and
`tool_parse::StreamingToolText` withholds the same block while streaming — the
buffer both encoders already share, so all four API paths inherit it.

**Which blocks is ONE list, `inference::REASONING_BLOCKS` (2026-10-16, #282).**
Gemma 4 thinks in a channel, `<|channel>thought … <channel|>` (llama.cpp
master's `thinking_start_tag` / `thinking_end_tags`), and after a tool's
answer its template opens no turn, so the 12B opens an EMPTY channel itself
(`<|channel>thought\n<channel|>The current weather…`, greedy under llama.cpp)
— which reached the client as the start of the reply while both helpers knew
only `<think>`. Both read the list, the streaming buffer remembers which
block it is inside, and `streamed_and_unstreamed_replies_strip_the_same_scratchpad`'s
rule holds for the new block in `gemma_4s_thought_channel_is_streamed_as_reasoning_not_reply`.

**Why both.** A reply's content must not depend on whether the caller asked for
`stream`; a fork on a presentation flag is a fork in policy. Fixing only the
finaliser would mean the same question answered by a reasoning model returns the
scratchpad when streamed and the answer when not.

**Why it is removed at all.** Qwen3, QwQ and DeepSeek-R1 write their working out
first and the answer after it. Every serving stack separates the two — vLLM
extracts it with a `--reasoning-parser` into `reasoning_content`, llama.cpp
defaults Qwen3.5 to non-thinking so it is never produced — and we did neither,
so someone asking "Say OK" got several hundred tokens of deliberation with the
answer at the end. Same class as gotcha #169: content that is not the reply
reaching the user as the reply.

Four things a change here must keep:

- **Only at the START, and only CLOSED.** A `<think>` later in the text is the
  model writing about thinking. An unterminated one means the reply was cut off
  mid-reasoning, so the whole thing is scratchpad — the non-streaming path
  leaves it rather than returning an empty message the caller cannot tell from a
  real blank answer, and the streaming path releases it through `pending_all`.
- **The streaming side waits for the answer to START.** The blank line between
  scratchpad and answer arrives in a LATER token than `</think>`, so deciding on
  first sight of the closer emits it and the reply opens with a stray newline.
- **The silence is covered — on a surface with no field for the scratchpad.**
  `sse::progress_ticker` is merged into both encoders so a slow reply does not
  look dead. On the OpenAI surface the scratchpad now streams instead (below).
- **Returning it glued to the answer is the bug**, never a smaller version of
  surfacing it.

### Where the scratchpad goes: `ReasoningOut` (2026-09-28)

**Field report 2026-09-28 (qwen3-1.7b, `route=local`, v0.3.211): a reasoning
model's stream was one content chunk thinking against 50 with `/no_think`.**
Withheld while it was written, the scratchpad left the stream silent until the
block closed; at a small `max_tokens` the block never closed, and `pending_all`
released the whole of it as ONE content chunk when the stream ended —
`finish_reason: length`, nothing logged, and `swarmllm bench --stream` (which
counted `content` deltas) reported "1 tokens" and TTFT equal to the total.

`StreamingToolText::new` now takes a REQUIRED `ReasoningOut`, for the same reason
it takes `detect_tools`: the surfaces answer it differently.

- **`Separate` — the OpenAI chat surface.** `take_reasoning` hands out the
  scratchpad as it is written and `push_and_send` streams it as
  `delta.reasoning_content` before the content that token released — the field
  llama.cpp's server (`--reasoning-format deepseek`, its default) and DeepSeek's
  API use; vLLM renamed its own to `reasoning`, Open WebUI reads both. It holds
  back a tail that could be the start of `</think>` (`partial_marker_overlap`,
  vLLM's technique) and trailing whitespace, and drops the opening whitespace
  as llama.cpp trims `reasoning_content`. **An unfinished block is reasoning to
  the end, never the answer**: the stream releases no content for it, and the
  non-streamed reply moves it into `message.reasoning_content` with an empty
  `content` (`split_unfinished_reasoning`, applied in the one builder,
  `build_chat_completion_response`). The "lesser harm" argument for leaving it
  in the text does not survive a field: the scratchpad is visible and
  `finish_reason` says `length`. llama.cpp gives the same shape. **A FINISHED
  block reaches the non-streamed reply too** (#141, 2026-10-19; it was dropped
  from every one while the stream sent it): `finalize_reply_text` returns it
  (`FinishedReply::reasoning`, `#[must_use]`), each reply source puts the FIRST
  call's into the REQUIRED `InferenceOutput::reasoning` (a second call finds
  none), and `build_chat_completion_response` writes it before any unfinished
  one (`tool_parse::scratchpads_in_order`), tool calls included. The guard
  compares both halves' scratchpad as well as their content. Rig
  `split_rig.sh reasoning` (qwen3-1.7b, greedy, after a warm-up — the first
  request's n-gram path flipped a near-tie 40 tokens from the end): split
  558/558 and whole-model local 537/537 characters, same content; v0.3.244
  gave 0 against 558.
- **`Withheld` — the Anthropic surface.** A `thinking` block exists only for a
  request that enabled thinking and carries a signature this server cannot
  produce, so nothing changes there: withheld while streaming, an unfinished
  block released as text at the end, as the non-streamed finaliser leaves it.

**The agreement test covers both modes**, each against its own non-streamed
half: `Withheld` against `finalize_reply_text`, `Separate` against
`finalize_reply_text` + `split_unfinished_reasoning`. Content must agree; the
scratchpad of a reply that ended inside it must agree too.

**A tool call inside an unclosed block.** Qwen3 can go from `<think>` straight
to a call without closing it (`leading_content`'s rule). With tools requested,
the streamed scratchpad is held at the FRAMED call markers (`<tool_call>`,
`[TOOL_CALLS]`, …) while the block is open — never at a bare `{`, which a model
thinking about code writes constantly, and holding there would silence exactly
the scratchpads that run longest. At the end, `finish_reasoning(a_call_ends_it)`
stops an unclosed block where the call begins. A raw-JSON call with no framing
inside an unclosed block can still reach the streamed reasoning; the call itself
is parsed and sent either way.

**Two defects in the same buffer, found while tracing this (both predate it,
both red before the fix):**

- **A brace in a closed scratchpad held the whole ANSWER back** on every
  tool-carrying request: `releasable_len` ran `content_prefix_len` over the
  entire text, scratchpad included, so a `{` there sat behind everything already
  released. The search now starts where the reply proper begins
  (`content_from`). Test `a_brace_in_a_closed_scratchpad_does_not_hold_the_answer_back`.
- **JSON sketched inside a closed scratchpad became a `tool_calls` answer when
  streamed** and a `stop` when not: both flushes parsed `text()`, the whole
  buffer; the non-streamed surfaces parse the finalised reply, which has lost
  the block. `reply_text()` replaces `text()` and starts after `</think>`, so a
  caller cannot parse the scratchpad. Test
  `a_call_sketched_in_a_closed_scratchpad_is_not_a_call` (red with the whole
  text restored).

**Not yet:** the non-streamed reply's reasoning for a CLOSED block —
`finalize_reply_text` drops it in eight reply sources before the API sees the
text (FUTURE_WORK #141).

**From the rules file (moved 2026-10-02):**

`inference::take_leading_reasoning_block` removes a leading `<think>…</think>`
in `finalize_reply_text` (the non-streaming choke point), and
`tool_parse::StreamingToolText` keeps the same block out of the content while
streaming — the buffer both encoders already share, so all four API paths
inherit it.

**Where the block GOES is `tool_parse::ReasoningOut`, a required constructor
argument (2026-09-28).** OpenAI: `Separate` — streamed as
`delta.reasoning_content` (`push_and_send`, the one per-token send), and a reply
that ENDED inside it is reasoning, never content, on both paths
(`split_unfinished_reasoning`). Anthropic: `Withheld`, unchanged. The agreement
test runs in both modes. **The tool-call search starts AFTER a closed
scratchpad** — `reply_text()`, and `releasable_len` from `content_from`; over the
whole text, a `{` in the thinking held the answer to the end of every
tool-carrying stream.

**`StreamingToolText` has no `Default`, and that is load-bearing.** The buffer
does two jobs — hold text back while it could still be a tool call, AND withhold
the reasoning preamble — and all four streaming surfaces wrapped `push` in
`if tools_requested`, so on an ordinary chat message the filter was never
reached and the whole scratchpad streamed to the user as the answer. The mode is
a REQUIRED constructor argument (`new(detect_tools, reasoning_out)`) so no caller can express
"skip the buffer"; `push` always runs the filter and only withholds for tool
detection when asked. The two flush helpers return early with `pending_all()`
when `!detects_tools()` — they must still run, but must not find a call in prose.

**Two implementations of one rule, so the property asserted is that they
AGREE** (`streamed_and_unstreamed_replies_strip_the_same_scratchpad`), **and it
is asserted with `detect_tools` both ways** — the axis the production gate
actually varied. While each was tested only against itself they diverged on the
input neither used: a first chunk that is pure whitespace. In the streaming decision an empty
remainder is the WEAKEST evidence about a `<think>` block, not the strongest —
nothing decisive has been seen yet — and treating it as decisive latched
"no scratchpad here" on zero characters and streamed the whole thing to the
user (report #031). A lone leading space as its own chunk is ordinary: a BPE
tokenizer decodes its word-boundary marker to one.

**What a reply may not OPEN with is one rule too** —
`inference::REPLY_LEADING_WHITESPACE` (newlines and spaces), read by the
finaliser and by the streaming buffer, including its end-of-stream flush. A
SentencePiece model's first token decodes to " The"; the halves used to
disagree about it (FUTURE_WORK #103). The agreement test compares the stream
against the WHOLE finaliser, never one step of it.

### A prompt that ends INSIDE the scratchpad (2026-11-01, #392)

**Qwen3.5-4B's upload (`bartowski/Qwen_Qwen3.5-4B-GGUF`, the network's) thinks by
default, and its template's generation prompt ENDS `<|im_start|>assistant\n<think>\n`.**
The reply begins inside the block with no opener, and both helpers recognised
only a block the REPLY opened: "What is 17 times 3?" came back as content
"Thinking Process: …" with `reasoning_content` empty, on every surface, v0.3.266
and main alike (found verifying #391).

**llama.cpp's answer, taken whole.** `common/chat.cpp` (master, 974-994 and
1459-1461) takes the generation prompt as the render with `add_generation_prompt`
less the render without, and parses `generation_prompt + output`: the opener the
template wrote reaches the parser first, and nothing else changes. vLLM's Qwen3
and DeepSeek-R1 parsers read text before a closer as reasoning when the opener is
absent — a rule about the output; ours reads the prompt, as llama.cpp does.

What a change here must keep:

- **`inference::PromptOpened::of(prompt)` is the one verdict**: `Inside(block)`
  where the rendered prompt's trimmed end is an opener in `REASONING_BLOCKS`,
  else `Nothing` — a template's closed empty block (`<think>\n\n</think>\n\n`)
  ends on the closer, so it is `Nothing`. Pure: whoever holds the rendered text
  reads the same answer.
- **The opener is put back in front, and nothing else changes**
  (`PromptOpened::put_in_front_of`, a non-blank reply only): in
  `finalize_reply_text` (a REQUIRED argument) and in `StreamingToolText` at the
  reply's first non-blank text. After it the text has the shape the splitters
  already read, so `take_leading_reasoning_block`, `split_unfinished_reasoning`
  and `leading_content` take no verdict. A reply cut short inside the block is
  reasoning with empty content, as before.
- **It is taken where the prompt is rendered**: the pipeline executor
  (`build_prompt_with_header`, before images or a continuation are appended;
  `prompt_opened()` renders it where nothing built it), the router's local and
  in-process paths, `ModelProcessPool::generate` (REQUIRED), the API's fast
  paths and the Anthropic executor fallback. `executor.generate` takes it as an
  argument and never reads its own prompt: the pipeline's prompt may carry a
  continuation, which ends inside the reasoning, not on the opener.
- **A stream learns it through `StreamingTokenTx`** (`PromptOpenedSlot`, first
  write wins, unset reads `Nothing`): the router renders AFTER the API made the
  stream, so sender and receiver share the slot.
- **Only the FIRST finalise over raw text passes it.** A second pass over
  finished text passes `Nothing` (`local_exec`'s), or it would wrap the answer
  back into a scratchpad; a continuation's whole-reply finalise passes the first
  attempt's (`token_tx.prompt_opened()`).
- **Nothing crosses the wire.** A peer streams raw tokens and the coordinator
  finalises them (`pipeline/remote_generate.rs`) with its own verdict; the
  peer's dispatch reads `PromptOpened::of(&req.prompt)` for its own record only.

Tests: `a_reply_its_prompt_opened_inside_the_scratchpad_is_read_from_inside_it`
(closed → the answer and its reasoning; cut short → reasoning; blank stays blank;
a second pass with `Nothing` keeps the answer; Gemma 4's channel),
`a_reply_its_prompt_opened_inside_the_scratchpad_streams_the_answer_alone`,
`a_prompt_opens_a_scratchpad_only_where_it_ends_on_an_opener`,
`each_familys_template_says_whether_it_left_the_reply_inside_a_scratchpad`
(Qwen 3.5 4B: inside by default and with thinking on, not with it off; the 0.8B:
not by default, inside when asked; Qwen 3 and Gemma 4: not), and prompt-opened
cases in the agreement guard. Both named tests go red with `put_in_front_of` a
no-op; the agreement guard stays green then, by design — both halves share it.
**Verified on the real model** (2026-11-01, a probe node off the swarm, Qwen3.5-4B
on the processor, "What is 17 times 3? Answer with the number.", temperature 0,
`memory/tools/s392_probe.sh`): OpenAI and Anthropic, streamed and not, each
answered `51` with the scratchpad in `reasoning_content` (OpenAI) or left out
(Anthropic); cut short at 40 tokens, both OpenAI forms returned empty content and
the scratchpad as reasoning. The v0.3.266 binary on the same data directory, same
requests, returned "Thinking Process: …" as the content of all six — the
null control. Its raw reply (`…51.cw\n</think>\n\n51`, 258 tokens) is the same text
the fixed build split: the `cw` before the closer is the model's own.

### Muse Glimmer's reply: harmony's turns with a recipient in place of a channel (2026-12-27, #390)

Its template also ends the prompt `<|start|>assistant`, so the same reader takes it. Each message names whom it is
for: ` to=self<|message|>` its thinking, ` to=commentary` a remark before a call, ` to=user` the answer, ` to=NAME` a
call, whose body is `<atem:function_calls><atem:invoke name="NAME"><atem:parameter name="P">value</atem:parameter>…`.
A message inside a turn ends in `<|eom|>`, the turn in `<|eot|>`, so `<|eom|>` is no end of generation and `<|eot|>` is
(`gguf_meta::END_OF_GENERATION_TOKENS`). Read as llama.cpp reads it (`common/parsers/muse-glimmer.cpp`, 2026-12-27):

- **A header with a channel is gpt-oss's, one with only a recipient is Muse's** — told by the header, not by the model.
- **A call becomes the Hermes call** every reader takes; parameter values are strings there and `tool_parse::typed_by`
  gives them their types from the tool's schema, as for Qwen's XML. The body is not XML: values are taken as written,
  only the five entities undone. A call cut short stays open, so it is never run.
- **The scratchpad budget** (`scratchpad_budget::SCRATCHPADS`) knows both families' markers.

**Inkling's reply** (1 and 2, 2027-01-01) opens nothing the prompt began: the prompt ends on the last message's `<|end_message|>` and
the model writes every header itself. `<|message_model|><|content_thinking|>…<|end_message|>` is its thinking,
`<|message_model|><|content_text|>…` the answer, `<|message_model|>NAME<|content_invoke_tool_json|>{"name":…,"args":{…}}` a call, and
`<|content_model_end_sampling|>` its end of generation. The same reader takes it (`harmony`, `INKLING_TURN`), with a list of markers of
its own, so that an answer in one family may quote the other's. A call's name is the JSON's, as in llama.cpp's
`common/parsers/inkling.cpp`; the template asks for an effort as a number and is asked for its least where the caller named none
(`chat_template::vars`). Its template is checked byte for byte against jinja2 (`inkling_2_renders_as_jinja2_renders_it`).

**Muse's template** carries HuggingFace's `{% generation %}` … `{% endgeneration %}`, which marks what the assistant wrote and
renders its body unchanged; no Jinja but `transformers`' parses it, and an unparsed template meant the fallback chain:
a prompt in a shape the model never saw. `chat_template::without_generation_tags` turns each into an `if true` with the
same whitespace marks. Checked byte for byte against jinja2 with that tag added
(`muse_glimmer_renders_as_jinja2_renders_it`: bare, a system turn, a low effort, tools with a call and its answer).

**Effort**: the template raises on a word but `low`, `medium`, `high`, `xhigh`, and unset means its MOST (512). A template
that reads `reasoning_effort` and has no `enable_thinking` is therefore told `low` where the caller asked for none or
`minimal` (`vars::for_render`) — gpt-oss too, which was left at its own default there.

### Hunyuan's reply stands inside `<answer>` tags (2027-01-02, #390)

Hunyuan Instruct writes `<think>…</think>\n<answer>\n…\n</answer>`, a tool call inside the tags too, and its template takes them off an earlier
turn. vLLM's `hunyuan_a13b` reasoning parser strips them; llama.cpp's server prints them. `inference::answer_tags::Reply` takes them off where a
harmony reply is rewritten: once, at `finalize_reply_text` and in the streaming buffer (`inference::Rewriter` is the one list of such families).

- **Keyed on the prompt's end** (`answer_tags::TURNS`, with or without the closed empty scratchpad the template adds when thinking is off): a caller
  who asks any other model for `<answer>` tags gets them.
- Only the tag that opens the answer and the one that ends the reply are taken; one inside the answer is the answer's own, a reply with neither is
  passed as written, and a closing tag cut off in its name is dropped where one lone `<` is kept.
- The same whole or a character at a time (`answer_tags::tests`, and the family's rows in
  `streamed_and_unstreamed_replies_strip_the_same_scratchpad`).

**Its calls** are `<tool_call>name`, a line break, the arguments in a fenced JSON block, `</tool_call>` (`tool_parse::try_hunyuans`), read before the
JSON readers: an argument called `name` is no call's name.

### A harmony turn: gpt-oss's reply is channels (2026-11-02, #390 item 2 step 6)

**gpt-oss writes no `<think>` block.** Its template (the real file's, fixture
`gptoss_gguf_shipped.jinja`) ends the prompt `<|start|>assistant`, and the reply
is a run of messages: `<|channel|>analysis<|message|>…<|end|><|start|>assistant
<|channel|>final<|message|>…`, a call `… to=functions.NAME <|constrain|>json
<|message|>ARGS`, the reply ended by `<|return|>` or `<|call|>` (stop tokens,
never in the text). Every marker is a CONTROL token that a byte-level decode
writes out as its literal text, so without a reader the scratchpad, the markers
and the answer all reached the user as the answer, and a call was prose.

**llama.cpp's reading, taken whole** (`common/parsers/gpt-oss.cpp`, master,
read 2026-11-02): `analysis` is reasoning; a `commentary` message with no
recipient (a preamble) and `final` are content; a header naming
`to=functions.NAME` — in the role part or after the channel — is a call whose
body is its arguments; a message to any other recipient (the built-in browser
and python tools) is consumed; a stray `<|channel|>commentary [to=assistant]`
before the real channel is tolerated. vLLM reads it with OpenAI's
`openai_harmony` token parser; the rule is the same.

What a change here must keep:

- **It is a REWRITE at the two choke points, not a fifth reader.**
  `inference::harmony::Reply` turns the reply ONCE into shapes every reader
  already takes: the reasoning as one leading `<think>…</think>` block
  (several analysis messages joined by a blank line; reasoning after the answer
  began is consumed), content as written (messages joined by a blank line), a
  call as Hermes' `<tool_call>{"name": …, "arguments": …}</tool_call>`
  (arguments that are not JSON become a JSON string). After it,
  `take_leading_reasoning_block`, `split_unfinished_reasoning`,
  `parse_tool_calls` and the streaming buffer read the text as they read any
  other model's.
- **Keyed on the prompt, never sniffed from the reply**: `PromptOpened::of`
  answers `Harmony` where the rendered prompt's trimmed end is
  `harmony::TURN`, and `finalize_reply_text` rewrites BEFORE the control-token
  scrub (which would otherwise delete the markers the rewrite reads). The
  stream decides at its first non-blank piece (`StreamingToolText::read_piece`),
  from the same slot, before `withholding_reasoning` takes it.
- **Every end-of-stream method flushes it** (`end_of_reply`, idempotent):
  `parsed_calls`, `finish_reasoning`, `pending_content`, `pending_all` — a
  call's closing and a closed scratchpad's `</think>` are written only when the
  reply ends, and no surface can forget to ask.
- **Text that does not open as harmony passes untouched**, so a model that
  ignored its format still answers, and a second pass over rewritten text
  changes nothing (`what_is_not_harmony_passes`).
- **A rewrite does not depend on how the stream was cut**: every module test
  feeds its reply whole and one character at a time (`both_ways`); a body holds
  back only a possible marker prefix.

Tests: `inference::harmony::tests` (six), `a_harmony_reply_is_read_as_scratchpad_answer_and_call`
(the finaliser: reasoning, answer, a call `parse_tool_calls` reads, a stop
string inside the scratchpad, a non-harmony prompt's text not read as
channels), `a_streamed_harmony_reply_splits_into_reasoning_answer_and_calls`,
harmony cases in `streamed_and_unstreamed_replies_strip_the_same_scratchpad`,
the gpt-oss fixture's verdict in
`each_familys_template_says_whether_it_left_the_reply_inside_a_scratchpad`.
Toggled: the finaliser's rewrite off turns the finaliser test and the agreement
guard red; the stream's off, the streamed test and the guard. Known gap: a call
written when the request offered no tools stays `<tool_call>` text, as any
other model's does. Not yet run against the real 11.5 GB file (#390 item 2).

**Found with it — a scratchpad that closed with nothing after it streamed whole
on the surface with no field for it.** `withholding_reasoning` waits after a
closer for the answer's first character; a reply ending there (`<think>Done.</think>`,
or a harmony reply whose analysis ended and nothing followed) left the buffer
`Inside`, and `pending_all` released the whole text as content where the
surface has no reasoning field (`Withheld`: Anthropic), while the finaliser
returned nothing. Any reasoning model, before gpt-oss. `pending_all` now treats
a closed block as consumed on both surfaces; cases in the agreement guard, red
without it.

## A prompt that closed someone else's turn is finished for the model

`chat_template::open_the_models_turn_if_the_prompt_closed_it` runs in
`build_prompt_with_model` — the choke point every prompt passes through — and
appends the family's own generation prompt when the rendered prompt ends on a
turn-CLOSING marker.

**What it replaced.** The condition was already DETECTED there, named precisely,
logged at WARN, and then sent anyway. Its comment justified that as "being wrong
about this must never cost someone an answer", which is the right instinct about
warning-versus-erroring and skips the third option: the outcome is not in doubt.
A model shown a finished conversation ends its turn at once — one token,
`finish_reason: "stop"` — so proceeding costs the answer just as surely, while
explaining it.

**The evidence is positive, which is what makes repair safe.** The prompt ENDS
with one of the six `TURN_ENDING_MARKERS`; that is the presence of a closer, not
the absence of a recognised opener, so a correct-but-unusual prompt cannot be
mistaken for a broken one.

**Four of the six name one family; two do not.** `<|im_end|>`, `<|eot_id|>`,
`<|end|>` and `<end_of_turn>` each map to exactly one opener, and appending it
produces the same string that family's own template would have. `</s>` is
Llama-2, Mistral AND vicuna, and `<|endoftext|>` spans unrelated vocabularies —
those keep the warning and nothing else, because a confidently wrong opener is
worse than a diagnosable prompt. Reaching ChatML for a non-ChatML model is the
failure that put stray `<|im_end|>` in Llama-3 replies for several releases
(gotcha #169); this must never become "fall back to ChatML".

Reported against a Qwen3-8B (2026-09-05). At the time this renderer was a
hand-rolled Jinja subset and DECLINED that template — `namespace()`, a reversed
slice `messages[::-1]`, `loop.index0`, `tojson` and string methods were all past
its edge — so every request rendered a prompt ending on `<|im_end|>`. Pinned by
`a_prompt_left_on_a_closed_turn_gets_the_models_turn_opened`, with the official
template kept as a fixture.

**Rendering moved to minijinja on 2026-09-10 and Qwen3 now renders natively**,
so this particular template no longer reaches the repair. The repair stays: it
guards every template that ends a conversation without opening the model's turn,
which is a property of the template rather than of the engine.

**A test that fixtures a turn-closing prompt must now close on `</s>`**, or the
repair fixes it and the test asserts nothing — which is what
`both_prompt_entry_points_go_through_the_same_renderer` caught about itself, via
the guard it already carried.

**From the rules file (moved 2026-10-02):**

`chat_template::open_the_models_turn_if_the_prompt_closed_it` runs in
`build_prompt_with_model` — the choke point every prompt passes through — and
appends the family's own generation prompt when the rendered prompt ends on a
turn-CLOSING marker.

## A reply is read against the tools the prompt carried (2026-11-01, FUTURE_WORK #395)

**What was wrong.** Qwen 3.5, the Qwen 3.6 / 3.8 models after it and Qwen3-Coder are trained
on an XML call — `<tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n…</function>\n</tool_call>`
— and their shipped templates ask for it (the network's Qwen3.5-4B, `fixtures/qwen35_gguf_shipped.jinja`).
Since #283 those templates are handed the tools, so the model answers in that form; the reader
knew only JSON bodies, found nothing, and the call reached the client as text with
`finish_reason: "stop"`. Measured on the live node (v0.3.266, Qwen3.5-4B, processor, 2026-11-01):
"What is the weather in Paris right now? Use the tool." → a correct XML call, returned as content.

**Why the reader needs the schemas.** An XML argument is text: `<parameter=days>\n3\n</parameter>`
is the number 3 for an integer parameter and the string "3" for a string one. llama.cpp
(`common/parsers/qwen3-coder.cpp`, master `4b1a27f`) types it from the schema — no string type:
JSON; only string: the text; both: JSON of an allowed non-string type, else the text — and vLLM's
Qwen3-Coder parser does the same, keeping an argument the schema does not name as text and reading
Python's `True` / `None` for a boolean / null. Every surface held only a `tools_requested: bool`
derived from the definitions, so `RequestTools` replaced the bool everywhere: built once from the
definitions, handed to `parse_tool_calls` and `StreamingToolText::new` as a REQUIRED argument. The
local OpenAI paths now build it from `tool_definitions()` — the list the prompt is built from,
which `tool_choice: "none"` empties — where the bool had read the raw list and searched a reply
the model was told no tools for.

**What else the format needs.** One newline after `<parameter=…>` and one before `</parameter>`
are the format's; the value keeps its own lines and indentation (code). Qwen3-Coder sometimes
leaves out `<tool_call>`: llama.cpp then accepts `<function=NAME>` only for a NAME the request
defines, and so does this reader; `<function=` is a framed call marker, so a streamed bare call is
held back. A call is tried before every JSON reader — an argument may itself be JSON with a
`"name"`. A call cut off before `</function>`, or a body holding anything but parameters, is text.

**Checked**: `api::tool_parse::qwen_xml_tests` (the reply Qwen3.5-4B wrote, the typing rules, two
calls, the bare form, cut-off and malformed bodies, a JSON argument naming something, the stream)
and one test per surface (`a_qwen_xml_call_is_a_tool_call_typed_by_its_schema`,
`a_qwen_xml_call_is_a_tool_use_block_typed_by_its_schema` — an integer argument arrives as a
number); with the reader removed nine go red. The real request on main is in the commit.


**A call's arguments get the types its tool asks for, in every format (2026-12-23, #718).** 24 asks of a coding
agent, six tools, `tool_choice` left to the model, temperature 0.7 (`toolrate.py`, every call checked against its
tool's own schema): Qwen2.5-Coder-7B and Qwen3.5-4B wrote 24 usable replies, Mistral 7B 12 and **Llama 3.2 3B, the
model a new user is offered first, 7**. Sixteen of its 17 failures were three habits (the last is not JSON). Twelve wrote a number, a flag or a list as
a string (`"max_results": "50"`, `"attendees": "[]"`), which the tool's own validation refuses: `typed_by` reads such
a string as the value it spells, at any depth and through a `$ref` or an optional, ONLY where the schema allows no
string, and keeps the original where it spells none; a choice in other capitals (`Celsius`) gets the schema's spelling.
Two wrote `{…}; {…}`, Llama 3's own form of several calls, and two left out the last brace: `try_llama3` reads one
object after another (never split on `;`, which a string may hold) and closes the last where only braces are missing.
Two more habits, read the same day: Qwen2.5-Coder-7B wrote `<function name="read_file" arguments='{…}' />` in 4 of 10
replies to two tools (`try_function_element`, only for a tool the request defines), and Llama 3.1 8B Python's
`"background": False` in 3 of 24 calls, so a reply no reader takes is read once more as Python spells it (`pythons_json`).
Applied in `calls_in`, the one reading every surface takes, streamed or not, so a split's and a peer's replies have it
too. Prior art: vLLM's `coerce_to_schema_type` (which tries a string last and so turns a valid `"123"` under
`["string", "integer"]` into a number; not copied) and its `llama_json` parser's `raw_decode` loop, SGLang's
`Llama32Detector`, Ajv's `coerceTypes`; llama.cpp constrains the call while it is drawn instead.

**`tool_choice` and how many calls (2026-12-13, #595).** A field report forced `calculator` with
`get_weather` also offered and got `get_weather` on three families and both OpenAI surfaces; a name not
offered and `tool_choice: "sometimes"` were 200s; `parallel_tool_calls: false` still returned two calls.
Only `"none"` had ever been read (`tool_choice_forbids_tools`). `ToolChoice::settle` now reads every
spelling — chat's `{type: function, function: {name}}`, the Responses API's `{type: function, name}` and
`{type: allowed_tools, tools}`, Anthropic's `{type: tool, name}` / `any` / `none` — and refuses an unknown
value, a missing or unoffered name, and `required` with no tools (400 naming the field). Prior art:
llama.cpp's `common_chat_tool_choice_parse_oaicompat` — a named function is `required` with that tool alone
in the prompt, which is what `ToolChoice::described` hands `build_prompt` (the template still decides how
the model learns it, § "A model is told about its tools"). The bound on calls (`calls_allowed`: chat's
`parallel_tool_calls: false`, Anthropic's `disable_parallel_tool_use`, the Responses API's `max_tool_calls`)
rides in `RequestTools::most_calls`, applied by `parse_tool_calls` before ids are assigned — a reader that
keeps the first call, as llama.cpp's `parallel_tool_calls = false` parser does. `OfferedTools` carries the
described definitions and the bound together so no path reads one without the other.

**A call that was cut short is never completed (2026-12-24, #723).** `close_open_delimiters` writes the brackets a model
left out at its own end (Llama 3.2 3B, one `}` short), and it did so for a reply cut by `max_tokens` too, or whose computer went
away part-way: `{"tool_calls": [{"name": "run", "arguments": {"command": "rm -r build"` came back as a `tool_calls` reply a client
runs, with the `"dry_run": true` the model was about to write missing, and `10` of `1000` as 10. How the reply ended is now a
REQUIRED argument of `parse_tool_calls` and `StreamingToolText::parsed_calls` (`CutShort`, `Yes` for `length`, `max_tokens` and
`FINISH_REASON_INTERRUPTED`), and a cut reply makes only the calls it finished writing; what it began of another is dropped from
the text, and the finish reason says it was cut. Prior art: OpenAI sends a cut call with `finish_reason: "length"`; vLLM and
llama.cpp give back text; none completes one. Test `a_cut_call_is_never_completed_into_a_runnable_one`.

**A call outside the choice is never a call (2026-12-18, #595 R1).** Describing only the forced tool
narrowed the menu and forced nothing: the same field report re-run on v0.3.342 still got `get_weather` for a
forced `calculator` on Llama 3.1 8B, and an invented `weather_api` / `weather` on Mistral 7B, on chat and on
`/v1/responses`, each a 200 to a client that dispatches by name. OpenAI and llama.cpp (the tool-name rule of
the call grammar is built from the offered tools only) never emit such a call; vLLM holds a named or
`required` choice with guided decoding. A worker here could hold a call the same way, but a split's tail
only ASKS (#336), so the finished reply is checked where every surface reads its calls:
`parse_tool_calls` (and `StreamingToolText::parsed_calls`) returns `RequestTools::allowed`'s verdict.
Every call names a described tool: the calls. One names another under a choice that must call
(`ToolChoice::must_call`: `required`, `any`, a named tool, `allowed_tools` with `mode: "required"`): a
`SwarmError::Inference` naming the call and what the choice allows — the non-streamed body's failure, the
stream's failure frame in place of the calls, no natural finish after it (`tool_parse::Flushed::Refused`,
both stream flushes). Under `auto`: the text the model wrote, because a bare object carrying a `"name"` is
as likely an answer as a call, and only a call to an offered tool is the request's. A reply with NO call
under a forced choice is still answered as written (no `tool_calls`, so the client can see it): holding the
call itself needs the call grammar, open with #336 — held since 2026-12-23 (next paragraph). Tests `a_call_outside_the_tool_choice_is_never_handed_back`,
`a_streamed_call_outside_the_tool_choice_is_a_failure_frame`,
`a_call_outside_the_tool_choice_is_refused_not_a_tool_use_block`.

**A call the request requires is held to the call (2026-12-23, #710).** On v0.3.358 a Mistral 7B asked for one named
tool invented another five times of five: refused since #595 R1, but as a 500 with "try again", which at temperature 0
fails the same way every time. **`reply_grammar::settle_forced_call`** now writes the schema of the call itself — the
tool's name as a constant, its `parameters` as the arguments — and it rides `reply_grammar`'s road (#336): held at every
draw where a worker runs the model whole, here or on a peer with `features::HELD_DRAW`. Set through
`OfferedTools::held_call` in the two places a surface builds its sampling (the chat door, after a caller's own
`response_format`, which wins; Anthropic's `to_sampling_params`). One call allowed, or a choice NAMING a tool (OpenAI's
forced function is exactly one call; `OfferedTools::names_one_tool`): `{"name", "arguments"}`;
otherwise the same objects under `tool_calls`, one to eight. Both shapes open with `{`, which a stream holds back, and
both are read by `parse_tool_calls` (test `a_held_call_is_read_as_the_call_it_is`). A tool's `$defs` move to the top of
the schema, where its `$ref`s look; a tool that means something else by a name another tool's took, that refers to
anywhere but its definitions (`#`), or whose schema the engine will not take has its arguments held to an object of any
shape, its name still held (test `a_forced_call_is_never_held_to_another_tools_definition`). Prior art: vLLM (a named choice held to the tool's schema, `required` to an array of any of them),
llama.cpp (the call grammar is eager for a required call; a lazy one waits for a marker the model may never write). A
split still only asks: its wrong call is `ToolChoiceNotFollowed`, a 422 no client library retries by itself.

### A call quoted in an argument is that argument's text (2027-01-02)

A model asked to copy a page writes the page into an argument, and the page may show a tool call in the model's own notation. Gemma 4's reader cut the reply at every
`<|tool_call>call:` and took each piece that read; LFM2's, written the same night as the fix, did so at `<|tool_call_start|>`. Of
`write(text='…[x()]…')` the first piece does not read, because its quote is cut, and the second does: the page's `x()` was made in place of the model's `write`. So whoever
wrote the page chose the call.

- **`tool_parse::calls_one_by_one`** looks for the next call only behind the last one READ, with its quotes honoured, and stops at one that does not read: behind it nothing is known.
- **`is_inside_a_call`** is the other half: another family's call (Qwen's JSON, Mistral's list) may hold the marker too. Behind another format's marker, in an object that has begun
  to name a call, or behind an object that is one, whose quotes the model may have got wrong, the reader stands aside. An object that is no call, a file's contents shown before the call
  (`{"name":"app","version":1}`), does not stop it: the first form refused any JSON with a `"name"` and left LFM2's real call in the reply as raw markers (review, 2027-01-02).
  Nor do words that only name a marker ("Qwen opens calls with <tool_call>"): a marker counts where a call goes on behind it (`begins_a_call`;
  for Mistral's `[TOOL_CALLS]name[ARGS]` where an object does, or nothing yet: `mistrals_named_call`).
- **`opens_with_a_marked_call`**: a reply whose first call is Gemma 4's or LFM2's is read by that reader alone. Where it read nothing, a call cut off at the reply's limit or one wrong quote,
  the next readers found what the call was quoting and made that.
- **The other readers had the same fault.** Qwen's XML, tried first, took `<function=run>` out of a valid JSON call's text (`is_in_a_json_call` asks before a call is accepted); Hermes cut at every
  `<tool_call>` and now reads each object past its own strings, and stops where one does not read and holds another; Mistral's lost a real call that quoted `[TOOL_CALLS]`.
- **Nesting has a limit, 128, as `serde_json`'s** (`MOST_NESTED`). Gemma's reader calls itself for every bracket, and a reply of some ten thousand `[` behind its marker overflowed the stack, which
  ends the whole program, not the request. The reply may come from another computer. Test `a_reply_of_open_brackets_is_read_to_a_limit`, on a thread with a server's 2 MiB.
- A backslash Python does not know stays in the text (`\d` of a pattern), as Python leaves it: LFM2's whole list was lost to one.

Prior art: llama.cpp picks one grammar a template (`common/chat`) and reads the reply through it from the first marker, quotes honoured. Tests
`a_gemma_call_quoted_in_an_argument_is_not_made`, `lfm2s_list_of_python_calls_is_read_as_calls`, `no_reader_makes_a_call_quoted_in_another` (every pair of formats). Not read: a `"""` string, a
tuple, a comma behind a nested list's last entry.

## A tool-carrying reply streams the part that cannot be a tool call

**`tool_parse::content_prefix_len`** is the single answer to "how much of this
reply so far is certainly ordinary content", and **`tool_parse::StreamingToolText`**
is the buffer all four API paths share — OpenAI streaming and not, Anthropic
streaming and not.

**What it replaced.** A local model can only express a tool call as text, so
`parse_tool_calls` needs the whole reply to recognise one, and both streaming
encoders therefore appended every token to a `String` and flushed once at the
end. Measured on llama-3.2-3b, identical prompt: **120 content deltas without
`tools`, 1 with them.** Every agentic client sends `tools`, so every agentic
client got a single lump after a generation that can run for minutes — which is
indistinguishable from a hang and is what a client timeout actually fires on.
Reported as OpenClaw "takes ages and times out".

**Why the obvious guard is wrong, and what makes this one right.** "If it does
not start with `{`, stream freely" fails because `parse_tool_calls`
deliberately finds a call EMBEDDED after prose, and the non-streaming path used
to DISCARD that prose. Streaming it first would have made the two surfaces
disagree about the same reply.

The resolution is not a cleverer guard, it is **matching the reference
implementation**: vLLM streams text before the marker as content, and its
non-streaming path keeps that text too (`content = model_output[:start]`, null
only when empty). `content` and `tool_calls` coexist in one OpenAI message, and
in Anthropic a text block precedes the `tool_use` blocks. So the non-streaming
paths now keep the preamble as well, and the surfaces agree by being the shape
clients already expect. Discarding it was throwing away text the model
produced.

Six things a change here must keep:

- **A bare `{` is a marker.** `try_generic` and `try_llama3` accept an object
  with no marker at all, so an unadorned brace begins a possible call. The bare
  word `tool_call` deliberately is NOT one — every parser keying on it also
  needs an object, so the brace is reached first, and leaving it out lets prose
  that merely mentions tool calls keep streaming.
- **Hold back a suffix that could be half a marker.** A marker arrives a token
  at a time, so `<tool` must not go out. `partial_marker_overlap` withholds
  exactly the ambiguous tail and no more; vLLM calls the same thing
  `partial_tag_overlap`. Never emit a cut that lands inside a character.
  **Its bound is vLLM's, `min(len(tag) - 1, len(text))`** — this read
  `min(marker, text) - 1`, which never asked whether the WHOLE text so far was a
  marker's prefix, so a reply that OPENED with a marker spelled over several
  tokens (`[TOOL_CALLS]`, `functools`) streamed its first characters
  (`a_marker_that_opens_the_reply_never_leaks_a_character`, 2026-10-04).
- **A `[` that opens an array around the call is the call's.**
  `retract_over_array_opener` pulls the cut back over it, as
  `retract_over_fence_opener` does over a fence. xLAM's trained format is a bare
  array (`[{"name", "arguments"}]`), and the brace-only cut answered
  `content: "["` beside a correct call on all four paths (`xlam-2-3b-fc-r`,
  2026-10-04). vLLM's xLAM parser reads output opening with `[` as the call,
  content `None` (`vllm/tool_parsers/xlam_tool_parser.py`). Verified on the
  live swarm with the fixed build: content `null`, no text delta, no Anthropic
  text block; prose in a tools request still streamed (11 deltas).
- **So is the tag or fence a call is wrapped in — and while streaming it is HELD
  until the next token decides.** `retract_over_tag_opener` takes back an opening
  tag before the cut (`<tools>`, `<xml>` — any name `try_invented_wrapper` reads),
  and `unfinished_opener_start` holds a reply that ENDS in a tag or fence opener
  (or the first characters of one): a retraction only fires once the brace is in
  the buffer, and by then a streamed `<tools>\n  ` had already gone out.
  Qwen2.5-Coder-7B at temperature 0 answered `content: "<tools>"` beside a correct
  call on all four paths, and sampled, a streamed "```json\n" (v0.3.226,
  2026-10-05; the fixed dev build 0 of 8). llama.cpp does both halves: its Hermes
  opener regex consumes `(```(xml|json)?\n\s*)?(<tool_call>|<tools>|<xml>|…)?` with
  the call (`common/chat.cpp`, `common_chat_parse_hermes_2_pro`, b6500), and a
  PARTIAL match at the end of the text is not released. A trailing fence in an
  ordinary answer now waits one token instead of none
  (`a_trailing_fence_waits_for_what_follows_it`,
  `markup_in_an_ordinary_reply_still_streams`).
- **The emitter owns BOTH outcomes.** `emit_openai_tool_calls` /
  `emit_anthropic_tool_blocks` take the buffer by `&mut` and flush either the
  remaining prose (call found) or the whole remainder (no call). Splitting that
  across the caller is how one of them gets forgotten — the shape this codebase
  keeps being caught by.
- **Nothing emitted twice, nothing lost.** `emitted + pending == text` is the
  invariant every caller depends on, pinned by
  `nothing_is_ever_emitted_twice_or_lost` over eight reply shapes.

Verified end to end against the released binary as the control, same model and
prompt: 1 delta → 99 (OpenAI), 1 → 55 (Anthropic), tool calls still emitted and
no marker character leaked.

**From the rules file (moved 2026-10-02):**

**`tool_parse::content_prefix_len`** is the single answer to "how much of this
reply so far is certainly ordinary content", and **`tool_parse::StreamingToolText`**
is the buffer all four API paths share — OpenAI streaming and not, Anthropic
streaming and not.

## A ticker merged into a response stream is a termination condition

`api::sse::progress_ticker` is the ONE keep-alive/progress ticker for both SSE
encoders. Its wait is cancellable — `tokio::select!` on the interval versus a
`tokio::sync::watch` finish signal, which is why the signal is a `watch` and not
an `AtomicBool`: the ticker has to *wait* on it, not merely read it.

**Why it is shared.** OpenAI and Anthropic each had a byte-identical copy, and
both carried the same defect: sleep the whole interval, THEN check whether the
response had finished. `Stream::merge` ends only when both halves end, so every
streamed reply stayed open for the remainder of that sleep — measured, an
8-token reply delivered in 0.5 s held its connection to 15.0 s, while the same
request answered non-streaming in 0.56 s (gotcha #390). Clients that stop at
`[DONE]` never noticed; anything reading to end-of-stream waited, and the server
held a task and a connection per stream either way.

The comment above the old copy said *"the ticker MUST terminate"* and was right
about the hazard it had in mind — an unbounded ticker holds the response open
for ever. **Terminating late is the same bug with a bound on it.**

Three things a change here must keep:

- **A dropped sender ends the ticker.** The token stream is gone; there is
  nothing left to keep alive. Without this, `changed()` returning `Err` in a
  loop that ignored it would spin.
- **An unfinished response still gets keep-alives**, or a slow request looks dead
  to the client and to any intermediary. That is the hazard the original comment
  was written about and it is still covered by a test.
- **The interval is a `Duration`, not a count of seconds.** That is what lets a
  test drive it at millisecond scale and assert exactly, with no `tokio`
  `test-util` dev-dependency: an hour-long interval means a ticker that waits it
  out cannot possibly answer inside the timeout.

**A note on the observed period.** Keep-alive comments arrive at alternating
gaps of 12.52 s and 15.00 s, not a flat 15 s, and end-of-stream used to land on
whichever boundary came next — which is why the pre-fix measurements clustered at
those same two values and why they looked inexplicable until the ticker itself
was timed. The likely cause is two sources beating against each other: the merged
ticker on its own interval, and axum's `KeepAlive`, which resets on every write.
That explanation is *unverified* — it fits the numbers and nothing depends on it,
since the hold it produced is gone.

Ask of any periodic task merged into a response stream: when the thing it is
keeping alive finishes, how long until this notices?

### A comment keeps a SOCKET alive, not a client that counts chunks (2026-09-26)

**Field report** (v0.3.206, CPU-only Ryzen 7 5700U): nanobot 0.3.5 against a
9,235-token agent prompt read at ~13.6 tok/s. The progress comments went out
every 15 s for the whole 11-minute prefill, and nanobot hung up at 90 s:
`Error calling LLM: stream stalled for more than 90 seconds`. The daemon side
then read `Request abandoned by the client`.

**Mechanism, read from source.** nanobot (`providers/openai_compat_provider.py`)
wraps each `stream_iter.__anext__()` of the OpenAI Python SDK in
`asyncio.wait_for(timeout=90)` (`NANOBOT_STREAM_IDLE_TIMEOUT_S`). The SDK's
`SSEDecoder.decode` (`openai/_streaming.py`) returns `None` for a line starting
with `:`, so a comment never becomes a chunk and never ends the wait. A byte-level
timer (Node's undici `bodyTimeout`, the `pi` harness) IS reset by comments;
a chunk-level one is not. Both kinds exist in agent harnesses.

**What others do.** llama.cpp's `--sse-ping-interval` and OpenRouter's
`: OPENROUTER PROCESSING` are comments, with the same blind spot; llama.cpp's
`return_progress` puts `prompt_progress` inside data chunks but only on request;
vLLM declined it (#40362); nobody was found sending an empty data chunk as a
prefill keep-alive.

**The shape chosen, and why it is safe.** OpenAI's own stream opens with
`delta: {"role": "assistant", "content": ""}`, so every OpenAI-compatible client
already parses exactly that; `ChoiceDelta` has every field optional, nanobot
guards `if text:`, and our dashboard guards `if (delta.content)`. Anthropic's
counterpart is its own `ping` event, sent after `message_start` (our preamble
goes out before the prompt pass). Ollama's empty-`content` deltas DURING
generation broke a tool-call decoder (vllm-project/semantic-router#4166), which
is why this fires only after half an interval with no data at all — a stream
producing tokens never carries one. The ticker checks the finish signal with no
await before building the event, so a keep-alive cannot follow `[DONE]`.

Tests: `a_silent_stream_is_sent_data_a_chunk_counting_client_can_see` and
`a_stream_carrying_data_is_sent_no_data_keep_alive`, each red with its half of
the condition inverted.

**From the rules file (moved 2026-10-02):**

`api::sse::progress_ticker` is the ONE keep-alive/progress ticker for both SSE
encoders. Its wait is cancellable — `tokio::select!` on the interval versus a
`tokio::sync::watch` finish signal, which is why the signal is a `watch` and not
an `AtomicBool`: the ticker has to *wait* on it, not merely read it.

It carries TWO comment lines, built by `api::sse::keep_alive_lines`: prose for a
person watching a terminal, and `swarmllm-status ` + JSON
(`inference::trace::LiveStatus`) for a client that can show what is happening.
**Comments, because this rides `/v1/chat/completions`** — every conforming SSE
reader drops a `:` line, while a `data:` frame carrying a non-chat-completion
object is not safe and an `event:` name is invisible outside `EventSource`.

**But a comment keeps nothing alive for a client that counts CHUNKS.** The
OpenAI Python SDK drops `:` lines before they become chunks, so nanobot's 90 s
per-chunk `asyncio.wait_for` hung up through a 10-minute CPU prefill while the
comments flowed (field report 2026-09-26). So a surface passes the ticker a
REQUIRED `Option<api::sse::IdleKeepAlive>`: a data event its own clients
already parse — OpenAI's opening chunk (`role: assistant`, `content: ""`),
Anthropic's `ping` — sent only after half an interval with no data
(`DataActivity`), so a stream producing tokens is byte-for-byte unchanged.

**A status is DERIVED from what the trace recorded, never cycled on a timer.**
`RequestTrace::live_status` reads the marks — `mark_dequeued`, `mark_assembled`,
`set_progress`, `mark_first_token` — so queued, planning and contacting-nodes
are facts, not plausible-sounding filler. A label that advances whether or not
anything is happening looks like information and cannot be told from a hang,
which is the problem it would be there to solve.


## A hand-off's line says what the far side reported (2026-12-05, #549)

**What it replaced.** A request handed to another computer — a whole model, or a split it leads — read "Contacting the
other computers…" from the plan until its first token: the asking computer's line comes from ITS OWN trace
(`RequestTrace::live_status`), and nothing from the far side reached it. A new user's first two asks (2026-12-04,
Llama 3.3 70B from a processor laptop) waited 140 s and 116 s on a peer's 68-layer cold load with that line.

**The rule.** The line shows only what a computer REPORTED:
- the far side's read of the prompt: its `PromptProgress` reports (#430) set the asking request's trace in dispatch's
  arm through `prompt_progress::note_report` — only a report that advances; the trace rides on
  `StreamingTokenSink::trace`, since a delegated split's wire id is its attempt's own, never the request id;
- a peer's load: a peer the first token waits behind (`waited_on`: the one peer of a whole model, every peer segment of a
  delegated plan) whose own last capability names none of the model's layers resident
  (`scheduler::peer_says_none_of_it_is_loaded`) puts up `loading_model` ("Loading the model…", a key all 21 locales
  had, unused until then) for the attempt (`remote_generate::LoadingShown`). The read report or the first token
  replaces it; the attempt's end takes it down only while it still shows (`RequestTrace::clear_progress_in`, one lock),
  so a failover to a warm peer never inherits it.
- **how long a load takes** (2026-12-28, #792), "about 90s left": what has to be read at the speed the computer that reads it
  timed ITSELF (`model_load_ms_per_gib`, on the wire since #129; the planner's bytes a layer, `scheduler::time_to_load_there`),
  peers one after the other as `LoadAllowance::for_segments` sums them. A computer that never timed a load names no time: the
  planner's 10 s a GiB for it ranks computers and is no promise. It counts down by the clock where the line is READ
  (`RequestTrace::note_loading`, `TraceInner::eta_ms`), since a load sends no reports, and goes when its time is up.
- **a load HERE** (the same day): `ProgressPhase::LoadingModel` had its name, its key and 21 translations from the start and no
  sender, so the first question to a model on this computer read "Getting ready…" for the whole load.
  `ModelProcessPool::say_it_loads` sends it, at the one place a reply and the one place a pass meets its worker, less what the
  worker has already been at it (the load begun while the owner typed, #424).

**What a change must keep.** Never the 15-min warm guess (`peer_model_is_warm`, which `LoadAllowance` sizes the wait by):
the chat line (`chat.js::_waitingHtml`) shows only what the daemon was told. The residency reading is the chat line's,
never the planner's: a model a peer loaded since its last capability (≤ ~30 s) is missing from it — on the line that
costs a moment's "Loading" before a report replaces it; in pricing it would route around the best-placed machine, so
`PeerResidency` keeps its recency fallback. It is not silence: every computer still in contact publishes the list (since
2026-09-11; two releases behind is cut off), and no capability at all is never shown as a load. Tests:
`a_peers_report_of_its_read_shows_on_the_asking_requests_trace`, `a_peer_is_said_to_load_only_on_its_own_word`,
`a_hand_off_to_a_peer_loading_the_model_reads_loading_until_its_read_reports`.

**Measured live (2026-12-05 17:19Z, a v0.3.331 build with the change, `~/swarmllm-gate/check549/`).** Qwen3.8-27B asked
of Australia with none of it loaded: the stream's status comment read `"phase":"loading_model"` at 15, 30, 45, 60 and
75 s, and the reply's words followed (the whole ask took 88 s). The v0.3.331 release, asked the same way for an 8B, carried no status at
all: its reply ended inside the first 15 s tick, as the 14B did on the build (that load took under 11 s).

**Prior art.** Petals announces each server's `ServerState` (JOINING while it loads its blocks) so a client plans around
the load; we plan onto a cold peer on purpose and charge the load (`NodeCandidate::cold_load_ms`), so the wait has to be
SHOWN. llama.cpp's server streams `prompt_progress` while it reads, the shape #430 took.

**Nothing sets progress after the first token** (pre-release review, 12-05). A hand-off's read reports travel apart
from its tokens, so the last can land after the first token; a continuation (#236) can go to a peer with none of the
model loaded mid-reply. Either set a progress the first token's clear had already run past, and the active-requests
list and the stream's keep-alive comment read "reading prompt" for the rest of the reply. `RequestTrace::set_progress`,
the one writer, ignores a write once the first token is stamped, read under the lock the clear takes. Test
`trace::tests::progress_that_lands_after_the_first_token_is_not_kept`.

## A generation loop that blocks its thread must be told to, and a full buffer is not a departed client

(2026-09-11, gotchas #555/#556, FUTURE_WORK #45.) Field-reported on v0.3.172:
every streamed reply stopped at **exactly 65 completion tokens** with
`finish_reason: "stop"` — on two models, two devices, with and without tools,
purely from setting `"stream": true`, while the same request non-streaming ran to
1000 tokens. Two defects in series, and the second one hid the first.

**`inference::executor::without_starving_the_runtime` is the outer half.** The
in-process llama.cpp executor — the `-m` whole-file path, which only a GPU build
has, since `cuda` and `windows-gpu` are the feature sets that pull in `llama` —
generates on the calling thread and never yields. Called straight from a router
task, that thread is a Tokio worker, and a worker inside a multi-second C++ loop
cannot poll the task draining this request's tokens into the response. So
**nothing streamed at all**: every delta arrived at the instant generation
finished. `block_in_place` hands the worker's other tasks to a replacement thread
for the duration. All seven in-process `executor.generate*` calls go through the
helper, streaming and not — a blocking loop on a worker also stalls the libp2p
event loop, which has a tripwire of its own.

**`api::sse_send_live_blocking` is the inner half**, and it is what turned that
stall into silent data loss. `try_send` reports `Full` and `Closed` as one `Err`,
and the generation callbacks read `try_send(..).is_ok()` as "keep generating".
With nothing draining, the 64-slot channel filled and the reply ended at 65 —
and `GenerationResult` computes `finish_reason` from `completion_tokens >=
max_tokens` alone, so a generation *told* to stop reports the same `"stop"` as
one that ended its own turn. It is the blocking sibling of `sse_send_live`, with
the same two "consumer gone" conditions and the same
`SSE_CONSUMER_STALL_TIMEOUT`. Terminal `finish_reason` events go through it too:
the OpenAI encoder reads "no finish event arrived" as "this path never streamed"
and re-emits the whole reply as one delta.

**Measured on a 0.5B, one node, same prompt**: before, 65 tokens in 121 s
(`tpot_ms=1893`); after, 390 deltas ~20 ms apart, matching the non-streaming
baseline's 390 tokens at 47 tok/s. The shard path was never affected — it sends
tokens from an async task with `.send().await`, which is why it measured 0.126 s
median gaps throughout and why nothing reproduced on a CPU build, which refuses
`-m` outright.

⚠ **Fixing only the inner half makes it worse, and that is how the outer half was
found.** With backpressure handled but the runtime still starved, the generator
waited out the 60 s stall limit on the 65th token and another 60 s on the
terminal event: the same 65 tokens, now after 121 s instead of 1.4 s. A
truncation that gets slower is not a truncation that is fixed.

⚠ **Two null controls had to be repaired before either test could fail.** The
first ran the blocking loop from the test body, where it blocks `block_on`'s own
thread and starves no worker; the second gave the runtime two workers, so the
consumer was simply picked up by the other one. The test needs **one worker AND
the loop inside a spawned task** — the smallest arrangement in which the thread
running generation is the only thread that could be draining the response. It
then stalls at exactly the channel's capacity, which is the 65-on-64 shape.

**From the rules file (moved 2026-10-02):**

**`inference::executor::without_starving_the_runtime`** wraps every in-process
`executor.generate*` call: that loop never yields, and on a Tokio worker it stops
the runtime draining the response, so a streamed reply does not stream at all.
**`api::sse_send_live_blocking`** is what a generation callback sends with —
`try_send(..).is_ok()` reads a FULL channel as a departed client and ends the
reply at the buffer's capacity, reported as a natural `stop`. Terminal
`finish_reason` events go through it too.

## A streaming path must announce that it finished

`api/openai/streaming.rs` treats "no finish event arrived" as "this path never
streamed" and falls back to emitting the whole `InferenceOutput.content` as one
delta. So a coordinator that streams tokens and then returns without sending a
terminal `finish_reason: Some(..)` does not merely omit a marker — it
**duplicates the entire reply**.

`ngram_only_spec.rs` was the only coordinator missing it;
`distributed.rs`, `remote_generate.rs`, `dsd.rs` and `speculative.rs` all had
it, which is why nothing else showed the fault. Measured on the released
v0.3.135: "Count 1 to 3, digits only" came back as `1\n2\n3<|eot_id|>1\n2\n3`
from every peer-held model on default settings (gotcha #414).

The same file also streamed the EOS token as reply text at two sites, while
`finish_speculative` filters it out of the non-streaming content — so one reply
differed by transport. **End-of-turn is a control token: it ends the reply, it
is not part of it.** Keep it in the accumulator so the loop still stops on it,
and exclude it from what is streamed.

`a_streaming_pipeline_path_sends_its_terminal_finish_event` in
`tests/repo_consistency.rs` fails the build on a streaming coordinator with no
terminal send. `pipeline/mod.rs` is excluded because it holds the shared emit
helpers — ending the stream is the coordinator's job, since only it knows why
generation stopped.

Ask of any "did this happen?" flag what its consumer does when it stays false.

**From the rules file (moved 2026-10-02):**

`api/openai/streaming.rs` treats "no finish event arrived" as "this path never
streamed" and falls back to emitting the whole `InferenceOutput.content` as one
delta. So a coordinator that streams tokens and then returns without sending a
terminal `finish_reason: Some(..)` does not merely omit a marker — it
**duplicates the entire reply**.

## A stream that fails must say so (2026-09-01)

`finish_reason` carries only what the OpenAI spec defines — `stop`, `length`,
`tool_calls` — and none of them means "something went wrong". A failure on the
OpenAI streaming surface is `StreamEvent::Error`, typed through
`classify_error`, and no finish delta at all; the Anthropic sibling is
`AnthropicSseEvent::Error`. `a_stream_that_fails_never_pretends_the_model_chose_to_stop`
in `tests/repo_consistency.rs` fails the build on an `Err` arm that produces the
literal `"stop"` within a few lines.

**Why**: measured on the released v0.3.145 (gotcha #433), a streamed request for
a model no node held answered `200`, an empty assistant delta, `finish_reason:
"stop"`, `[DONE]` — while the identical request without `stream` answered 503
with the hint naming the cause. The streaming branch of the no-coverage case in
`api/openai/mod.rs` went to the legacy in-process `stream_response` (from before
the router could stream), whose error arm mapped every failure to `"stop"` with
a comment asserting the caller surfaced errors another way. Nothing did.

Two rules follow. **Two branches that differ only by `stream` must reach the
same decision-maker** — the router owns the in-process executor AND the
distributed pipeline, streaming or not, so both forms of a request go through
it and are refused by it identically; a fork on a presentation flag is a fork in
policy. And **a peer's "I do not hold it" is a stale claim at whichever hop it
arrives**: `dispatch::remote_generate::REMOTE_GENERATE_NOT_HOSTED` is the fast
path's refusal, named so `remote_error_means_missing_shard` can match it and
retract, blacklist and retry — the same handling a mid-pipeline missing-shard
error has had since July. Unmatched, one honest refusal failed a request four
other peers could have served.

**From the rules file (moved 2026-10-02):**

`finish_reason` carries only what the OpenAI spec defines — `stop`, `length`,
`tool_calls` — and none of them means "something went wrong". A failure on the
OpenAI streaming surface is `StreamEvent::Error`, typed through
`classify_error`, and no finish delta at all; the Anthropic sibling is
`AnthropicSseEvent::Error`. `a_stream_that_fails_never_pretends_the_model_chose_to_stop`
in `tests/repo_consistency.rs` fails the build on an `Err` arm that produces the
literal for a natural finish within a few lines — **on BOTH surfaces**:
`"stop"` in `api/openai/streaming.rs`, `"end_turn"` in `api/anthropic/{sse,
handlers}.rs`. It scanned only the OpenAI one until 2026-09-14; the Anthropic
sibling was correct by hand-inspection and unguarded, which is how the OpenAI
one came to need the guard in the first place.

**Part-way is a failure too (2026-12-24, #735).** The local fast path asked for its recorded failure only where NO token had been
counted, so a worker that died after a sentence left `finish = "stop"`: the reader saw a finished reply, and with tools offered the end of
the stream closed the call that was half written and sent it out to be run. `streaming::what_broke_it_off(finished, failure)` is the one
question for both streamed surfaces: no finish event and a recorded failure. It is asked BEFORE the buffer is flushed, so a call is
`CutShort::Yes`. Tests `a_reply_cut_off_by_a_failure_says_so_and_runs_no_half_written_call`,
`a_streamed_reply_cut_off_by_a_failure_ends_in_an_error`.

## A refusal before a stream's first word is answered as an HTTP failure (2026-12-13, #597)

**The rule.** A streamed request is not yet a stream until it has said something: its response head waits for
the first word, at most `api::sse::HEAD_WAITS_AT_MOST` (the keep-alive interval, 15 s). `api::sse::hold_the_head`
is the one place that decides it, and both encoders call it (`openai::streaming::stream_events_to_sse`,
`anthropic::sse::build_anthropic_sse_response`) — a new streaming path inherits it by using either. Each surface
says what an event is (`StreamEvent::first_word`, `AnthropicSseEvent::first_word`): the opening frames every
reply sends, refused or not (the role chunk, an empty delta; `message_start`, an empty text block) are held with
the head; an `error` frame before anything else is the answer, with the status `classify_error` gave it (carried
on the frame, `StreamEvent::Error::status`) and the body `error::error_object` builds, the same as `ApiError`'s;
anything else opens the stream with everything held, in order. A stream silent at the bound opens as before
with its first status line due at once (`sse::first_tick`), so a watching client sees it when it did before.
A client that SHOWS the status asks for it more often (`X-SwarmLLM-Status-Every`, 1-15 s, **`api::sse::StatusEvery`**,
2026-12-28): its interval is the bound here and the ticker's, and it is passed on to a pool device that serves the request.
The chat page asks for 2 s. On the shared 15 s it read "Thinking…" through the whole of a 9 s load, whose time left was
known from its first moment, and a countdown moved four times a minute; a comment in `chat.js` had said "a couple of
seconds" all along. Every client that does not ask keeps the 15 s and #597's guarantee whole: the page reads a refusal off
an open stream as well as off a status, an agent client does not. Prior art: llama.cpp's `return_progress`, per request.
`/v1/responses` awaits the chat answer before opening its own stream, and `truncation: "auto"` reads a refusal's
numbers off the failure (`refusal_at_the_start`) as it reads them off a stream.

**Why.** Checking the OpenClaw plugin against OpenClaw 2026.12.10 on the live node (v0.3.343): Gemma 2 2B with a
12,009-token prompt against 8,192 answered **400** unstreamed in 2.5 s and, streamed, **200** in 0.19 s, a role
chunk and `data: {"error": …}`. OpenClaw's gateway took the 200-then-error for a server fault and asked again 8
times, 18 s apart, each with its 40,191-token prompt, before telling its user "The AI service is having trouble".
A client reads the status; OpenAI's SDKs raise a streamed error object without retrying, but an agent's own loop
retries a 200 that broke.

**Prior art.** llama.cpp's server waits for a streamed request's first result before it sends the head and
answers an error first result as a plain failure ("in streaming mode, the first error must be treated as
non-stream response", PR #16486: "no way to return non-200 status code once you call
`set_chunked_content_provider`"). vLLM renders and validates the request before it builds the
`StreamingResponse`; Ollama schedules (loads) the model before writing its first NDJSON line. llama.cpp holds the
head without a bound, through the whole prompt read — ours is bounded, because nothing can keep a client alive
before its head: undici's `headersTimeout` (300 s, not reset by any byte) and a proxy's idle timeout apply.

**Measured** (isolated node, dev build, Gemma 2 2B whole, 19,613 tokens against 8,192,
`~/swarmllm-gate/night1213/p597/rig.sh`): chat, messages and responses, streamed and not, the first one cold
(load + refusal in 3.6 s), all **400** with the unstreamed body (Anthropic's shape on `/v1/messages`, rewritten
by `anthropic_error_envelope`); a short streamed reply 200 at 0.17 s.

**What a change must keep.** (1) Never hold the head past the bound, and never send a frame before deciding —
an SSE head cannot be taken back. (2) A refusal decided AFTER the bound (a large model's cold load before its
worker counts the prompt) still rides the stream as `StreamEvent::Error`: the rule above, "a stream that fails
must say so", still applies to it. (3) The held refusal is built from the frame's own status and fields — never
by mapping an error type back to a status, which would be a second classifier.

## Two counters both called "tokens" — write down which event each one counts

`StreamReassembler::truncated()` is the single answer to "did tokens the peer
SENT fail to arrive?". It is deliberately NOT `usage.completion_tokens >
emitted()`.

`decode_token` accumulates bytes in a `carry` buffer and returns EMPTY until a
multi-byte codepoint completes, and the serving node skips forwarding an
empty-text event without numbering it. So `streamed_count` — what the done token
carries and what `token_id` densely numbers — counts NETWORK SENDS, while
`usage.completion_tokens` counts MODEL STEPS. They are equal only for pure
ASCII, which is what everything got tested with.

Comparing the two therefore refused correct replies: on the released v0.3.135,
"one sentence in Chinese" answered `503 Reply truncated in transit: 1 of 3
tokens arrived` and five emoji answered `9 of 12`, both having arrived complete,
with a hint telling the user to try a different machine (gotcha #416). The
product ships 21 locales and most are multi-byte.

Three properties a change here must keep. **`missing()` is derived from the done
token**, which is the only figure comparable to what arrived. **An unsequenced
peer is never judged truncated** — it cannot say what to expect, the same
degradation `is_complete` makes for mixed-version swarms. And **a genuine loss
must still be caught**: `a_genuinely_lost_token_is_still_truncated` is the
control, because "never report truncation" would silently reintroduce the
truncated replies of gotcha #282.

The clamp of `completion_tokens` down to `delivered` now happens only on a real
truncation, so usage stops under-reporting every multi-byte reply.

**From the rules file (moved 2026-10-02):**

`StreamReassembler::truncated()` is the single answer to "did tokens the peer
SENT fail to arrive?". It is deliberately NOT `usage.completion_tokens >
emitted()`.

## A reply's usage says how much of the prompt was not read again (2026-12-24, #720)

`router::PromptCounts` (the prompt's tokens, and how many of them were in the prompt cache) is
what every surface writes its usage from: `InferenceOutput::prompt_counts`. It replaced a bare
`prompt_tokens` argument, so a surface cannot report the one without the other. The count is
`None` where the path does not know (the in-process executor, a computer older than v0.3.359, a
split's pass that keeps no prompt), and unknown is left out, never told as 0. Sources: where the
worker's prompt pass began (`GenerateDone::cached_prompt_tokens`), a peer's last frame
(`GenerateUsage::cached_prompt_tokens`, clamped to the prompt because a peer chose it), and the
position a split's kept pass resumed at (`PipelineExecutor::prompt_resumed_from`, 0 again when a
miss made it read the prompt from the start).

Found by timing an agent's conversation turn by turn: 5,600 tokens answered in 0.4 s, reported as
nothing cached. **The two APIs count differently.** OpenAI's `prompt_tokens` includes the cached
ones (`prompt_tokens_details.cached_tokens` is a part of it). Anthropic's `input_tokens` does NOT:
the prompt is `input_tokens + cache_read_input_tokens + cache_creation_input_tokens`, and Claude
Code decides by that sum when to compact, so a cached token left in both would be counted twice
(`AnthropicUsage::of`). Prior art: vLLM's `--enable-prompt-tokens-details`, SGLang, llama.cpp's
server, which subtracts on its Anthropic endpoint as well.

## `api::mcp::dispatch::spawn_model_call_task`

(2026-08-10) — the single place
that decides whether a fan-out model call actually **answered**, as opposed to
merely not erroring. Every real model call in `compare` / `research` /
`batch_prompts` passes through it, so it stamps `"empty": true` onto any result
whose call succeeded with blank text, and `count_answered` downstream only reads
that flag. Do NOT re-derive blankness by inspecting the collected JSON.
**The three tools deliberately name the answer field differently** — `content`
for compare and batch, `response` for research — so a downstream check has to
know every one of those names and silently mis-reports the moment a fourth tool
picks a new one. That is not hypothetical: the first cut of this fix did exactly
that, checked `content` only, and would have flagged every successful research
answer as blank (gotcha #291). The verdict belongs where the text is, before any
tool names it. A new fan-out tool inherits the flag with no author action.
Note `status` is deliberately NOT changed for a blank answer — clients already
branch on `"ok"`, and reclassifying a success to fix a reporting gap would break
them.

## `crate::error::reclassify_flattened_error`

(2026-08-12) — recovers an
error's CLASS from a message that crossed a boundary carrying no types.
`SwarmError` survives neither the worker IPC hop nor the network hop; both
deliver a `String`, and whatever is left is re-wrapped as `Inference` → HTTP
500. Call it at any such boundary before falling back to `Inference`.
Two boundaries had the identical problem and only the worker one had a
remedy (three private helpers in `process_pool.rs`, now folded into this).
A prompt too long for a peer-held model answered `500 server_error` carrying
the words "Validation error", while the same request on a local model
answered `400 invalid_request_error` — so whose fault a mistake was depended
on which machine held the model (gotcha #304). It also mis-attributed blame:
`failure_is_penalty_worthy` exempts `Validation` but never saw one, so the
peer was docked for the caller's mistake. **Matching on prose is #295's trap
and this is the exception** — the markers are `SwarmError`'s own
`#[error(...)]` Display prefixes, i.e. part of the type, not wording written
for a human that gets rewritten. Adding a variant means adding its marker
here; nothing else may re-derive a class from a message.

## `crate::error::classify_error`

(2026-08-12) — the single answer to "what is
this failure, to a caller": `(StatusCode, client-safe message, error type)`.
`ApiError::into_response` is one caller; the SSE encoders are the others.
**Never choose an error type at a call site.** It used to live inside
`into_response`, so streaming could not reach it and both encoders hardcoded
one: the same over-long prompt was a `400 invalid_request_error` when the
client did not stream and a `"server_error"` inside a `200` when it did — the
user's own mistake reported as this server breaking, and monitoring told this
node has a bug (gotcha #301). Classify where the typed error still exists:
`StreamFailure::from_error` does it at the site that previously discarded it
with `e.to_string()`. Do NOT re-derive a type by matching on the message —
that is #295's substring-matching-prose trap, and the wording is what changes.
`a_streamed_error_names_the_same_failure_as_its_non_streaming_sibling` fails
the build on a new literal.

## `crate::error::failure_log_level` + the `log_failure!` macro

(2026-08-17) —
the single answer to "how loudly should this failure be recorded in THIS
node's log". **Never pick `error!` vs `warn!` at a site that logs a
`SwarmError`.** The level is derived from the status `classify_error` already
had to choose, because that status IS the answer to whose mistake it was: 4xx
→ Info, `501` → Info, other 5xx → Warn, 500 → Error. A new variant therefore
inherits a sensible level with no second decision to forget.
**Why it exists**: an over-long prompt produced three `ERROR` lines when the
model happened to be peer-held and one `WARN` when it was local — the same
user mistake at a different severity, decided by which machine held the model
— and a `501` for embeddings (deliberate, documented, answered with what to
use instead) logged `ERROR Server error`. `ERROR` means "this node is broken",
so the product was reporting its users' typos as its own faults (gotcha #316).
This is the logging-layer survivor of #300-#305: the HTTP surface had already
been taught to classify, and every site that *logged* still hardcoded a level.
**`classify_error` is pure and must stay pure** — it used to `tracing::error!`
from its catch-all, which meant merely *asking* it what level to use emitted
an ERROR of its own (gotcha #315). The full error is logged by whoever reports
the failure, from the original `SwarmError` rather than the genericised
message. Pin that behaviourally by counting emitted events, not by scanning
source for `tracing::` — the first attempt did the latter and tripped over the
comment explaining the removal.

## `crate::error::error_hint_with_key`

(2026-08-17) — returns the actionable
hint as a stable `(key, english)` pair, from ONE match arm. `error_hint` is a
thin view over it. The envelope carries `hint_key` beside the unchanged
English `hint`, and the dashboard looks up `error_hint.<key>`, falling back to
the English it was sent so nothing can ever render as a raw key name.
A separate `error_hint_key` function would be a second decision to keep in
step — this codebase's most-repeated defect — so they cannot drift here.
Adding a hint means adding its translation in all 21 locales;
`every_backend_hint_key_has_a_translation` fails the build both ways (a key
with no entry, and an entry no variant can emit).

## `AnthropicSseEvent::Error`

(2026-08-12) — the ONLY way the Anthropic
streaming surface reports a failure. Emit `event: error`; never write the
reason into assistant content, and never invent a `stop_reason` for it.
Before it existed this surface could not say "that went wrong" at all, so each
path improvised: the router arm reported every failure as `stop_reason:
"end_turn"` with an empty body (a `PromptPrivacyUnavailable` refusal — the
thing #295 exists to explain — reached the client as the model choosing to say
nothing), and the split path wrote `[inference failed: …]` into the message,
where a client cannot tell it from a real reply and it persists as an
assistant turn, alongside `stop_reason: "error"`, which the API does not
define (gotcha #300). Three invariants a new caller must keep: the frame is
**terminal** (`build_anthropic_sse_response` ends its keepalive ticker on it,
as it does on `message_stop` — a terminal frame that does not stop the ticker
hangs the connection); close any open content block first; and translate the
type through `anthropic_error_type`, because our canonical types are
OpenAI-flavoured and Anthropic clients match on Anthropic's own set (#302).

## A rendered prompt that lost the question is a FAILED render

**Rule:** `.claude/rules/arch-api-surfaces.md` § "A rendered prompt that lost the
question is a FAILED render".

### What it replaced

`build_prompt_inner` took any `Some(..)` from `apply_chat_template` as success.
The renderer was then a hand-rolled Jinja subset, and the official Qwen3
template uses `messages[::-1]`, `namespace()`, `loop.index0`/`first`/`last`,
`tojson`, and `startswith`/`split`/`rstrip`. Given that template it did not
decline — it produced:

```
<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>assistant
```

Every user message gone. The model received a well-formed request to answer
nothing and answered something else, fluently, which is why it was field-reported
as a broken forward pass ("RoPE, KV heads, or rotation dimensions") rather than
a broken prompt.

Measured here on `Qwen/Qwen3-1.7B-GGUF`: three prompts of 3, 6 and ~540 words
all reported `prompt_tokens=14` and returned byte-identical replies. Control
`llama-3.2-3b-instruct-q4-k-m` on the same node reported 42 and answered
correctly. After the fix: 25 / 31 / 42, every reply on topic.

### Why the existing test could not see it

`the_official_qwen3_template_opens_the_assistants_turn` asserts the render ends
on `<|im_start|>assistant`. A render that dropped every message ends that way
too. **A test on the frame cannot see the content going missing** — which is
the general lesson, not a Qwen3 one.

### What a change must keep

- **The check is a post-condition on the render, not a template allowlist.** Any
  template the engine cannot fully run falls back loudly rather than silently
  dropping the conversation. This still matters with a real engine behind it:
  the guard is about the OUTCOME, not about which constructs are implemented.
- **Falling back is the safe outcome.** The fallback chain (gemma → model-name →
  ChatML) carries the question and the turn markers. For Qwen3 it reaches
  ChatML, which is the format Qwen3 actually uses.
- **Only the LAST user message is required to survive.** Templates legitimately
  transform or truncate history; none legitimately drops the question being
  asked. An empty or absent user message passes, because there is nothing to
  check.
- **Working templates must still render natively.**
  `the_official_llama3_template_renders_exactly_as_jinja2_does` is the guard on
  that, and it passes unchanged.

### Resolved 2026-09-10 — the engine underneath was replaced

Qwen3 no longer falls back: both revisions of its template render natively. See
"Chat templates render on minijinja" below for what changed and what a change
must keep. This guard is unchanged and still load-bearing — it is what makes a
future template the engine cannot run fail safely instead of silently.

**From the rules file (moved 2026-10-02):**

`chat_template::render_kept_the_last_question` is a post-condition on
`apply_chat_template`, inside `build_prompt_inner`: a render that does not
contain the last user message's text is discarded, logged, and replaced by the
fallback chain.

Asserting on the FRAME cannot see this. The Qwen3 render test asserted the
prompt ends on `<|im_start|>assistant`, which a prompt that dropped every
message also does, and it was green while every Qwen3 request in the field
arrived with no question in it.

## A conversation's tool turns reach the template as structure

(2026-10-16, FUTURE_WORK #283.) `ChatMessage` was role and text, so each API
edge decided alone what an earlier call and its answer became: the OpenAI edge
dropped `tool_calls` (an empty assistant turn where the call had been), the
Anthropic edge wrote `[Tool call: …]` prose and folded each `tool_result` into
the user turn's text. No template was ever handed a call. Gemma 4's reads a tool
answer ONLY beside the call it answers, so a Gemma 4 agent never saw a tool's
result at all; strict-alternation templates (Gemma 2, Mistral) raised on the
`tool` role and fell back.

Now every surface carries them as **`ChatMessage::tool`** (`ToolTurn`:
HuggingFace's chat format, `#[serde(flatten)]`, so a template reads
`message.tool_calls`, `tool_call_id`, `name` exactly where it expects them), and
**`chat_template::tool_turns`** decides, inside `build_prompt_attempt`, how the
template in hand sees them:

- **Arguments are an OBJECT** (`ToolCallTurn::function` parses the client's JSON
  string; vLLM does the same before rendering). Templates iterate them
  (`arguments.items()` in Gemma 4's) or `tojson` them; a string renders as a
  quoted blob.
- **Support is found by RENDERING**, once per template (`support_of`, cached by
  hash) — minja's `chat_template_caps` probe: a call carrying an
  `argument_needle` key, an answer reading `response_needle`. The needle is
  matched WITHOUT quotes: Gemma 4 writes keys bare, and minja's quoted check
  would call its template unable.
- **Where a template cannot render them, minja's polyfills**: calls become
  `{"tool_calls":[{name, arguments}]}` text in the turn (the shape the prose tool
  description asks for), each answer a user turn `{"tool_response":{tool,
  content}}`, joined to a neighbouring user turn so strict alternation renders.
- **A turn with several calls goes to a template that refuses two one call at a time**, each followed by its own
  answer (`one_call_a_turn`, 2026-12-23). Llama 3's raises ("This model only supports single tool-calls at once!"), and
  the failed render cost the model its own format for the whole conversation; found by the probe (`several`), as
  minja's `supports_parallel_tool_calls` is.
- **A tool turn missing its tool's name gets it from the call it answers**
  (`name_of_call`) — Anthropic results carry none, and Gemma 4's template prints
  `unknown` without one.

**Measured** (throwaway processor-only node; question → `get_weather` call → its
answer, temperature 0, both surfaces):

| Model | v0.3.239 prompt tokens (OpenAI / Anthropic) | this build | template failures |
|---|---|---|---|
| Llama 3.2 3B | 235 / 250 | 258 / 258 | 0 → 0 |
| Gemma 2 2B | 201 / 214 | 234 / 234 | 1 → 0 |

258 is the token count of jinja2's render of the 3B's own template (transformers'
`tojson`) under llama.cpp's tokenizer, and the two surfaces now build ONE prompt.
**The 3B still calls `get_weather` again — and so does llama.cpp (llama-cpp-python
0.3.16) given the identical 258-token prompt.** This section said "that is the model, not the
prompt" until 2026-12-23; it is the prompt, the same one in both: told differently, it answers 5 of 6
(§ "A model is told about its tools the way it was trained to be"). Gemma 4 12B (no shards here; the bytes are pinned by
`a_tool_conversation_reaches_gemma_4_as_jinja2_renders_it`): llama.cpp master
answers our prompt "The current weather in Paris is 17.3°C with light rain and a
north-west wind of 13 km/h." after an empty thought channel (#282 strips it).

### What a change must keep

- **A new surface fills `tool`** — never prose, never dropped. The edge is where
  structure is lost for good.
- **`for_renderer` stays inside `build_prompt_attempt`**, the choke point: the
  local, remote-prompt and delegated-split paths all render through it.
- **A new fallback renderer is fed `ToolTurnSupport::FALLBACK`** (reads no calls,
  maps a tool turn itself); the template-failed branch re-fits the conversation
  before the fallback chain.
- **Wire: additive.** The fields are `#[serde(default)]` and skipped when empty;
  an older peer handed a delegated split ignores them and renders as v0.3.239 did.

Guards: `a_tool_conversation_reaches_gemma_4_as_jinja2_renders_it`,
`a_tool_conversation_reaches_qwen3_as_jinja2_renders_it` (exact jinja2 bytes),
`a_template_without_tool_turns_is_shown_them_in_turns_it_accepts`,
`the_probe_finds_what_each_template_renders`,
`an_earlier_call_and_its_answer_reach_the_prompt` (OpenAI JSON → prompt),
`tool_use_and_its_result_become_tool_turns` (Anthropic).

## A template that refuses a system role is still told what the system turn said

(2026-09-11, gotcha #554, FUTURE_WORK #44.) Gemma and Mistral declare no system
role, and their templates do not ignore one — they `raise_exception` on it, which
by contract fails the whole render. The tool description IS a system message
(`describe_tools_in_prose`), so **every Gemma-2 request carrying tools rendered
through `gemma_fallback` rather than the template that shipped with the model**,
and so did any request carrying a caller's own system message. Found by
`examples/family_conformance.sh`, whose "the model's own template rendered" check
exists for exactly this: a fallback answers, plausibly, and nothing else says the
real template never ran.

**`chat_template::fold_system_into_first_user`** moves every system turn into the
first user turn — the remedy both publishers document — and it runs as a **RETRY
on the failure path**, after `apply_chat_template` has already declined. That
placement is the point: the template has answered the question for itself, so a
model that renders a system turn today cannot have its prompt changed by this.

**It was deliberately not keyed on `template_expects_system`** (deleted with the
default system prompt it gated, #284). That predicate answered false for ANY
template containing `raise_exception`, including ones that raise only on role
alternation — conservative for deciding whether to ADD a system turn, wrong as
grounds for rewriting a prompt that already renders. Key a retry on the render's
own failure, never on a guess about the template's text.

A conversation with no user turn answers `None` and takes the fallback, which
does render a system turn: losing what the system message said is worse than
rendering it in a shape the model was not trained on.

⚠ **A test that asserts the turn markers cannot tell the template from the
fallback** — `gemma_fallback` emits the same `<start_of_turn>` markers and the
same generation prompt. The regression test puts a marker in its template that
only the template can produce, because the first draft's identity assertion
passed on the fallback it existed to rule out.

**From the rules file (moved 2026-10-02):**

Gemma and Mistral `raise_exception` on a system turn, which fails the whole
render — and the tool description IS a system message, so every such request
rendered through a FALLBACK instead of the model's own template.
**`chat_template::fold_system_into_first_user`** moves the system text into the
first user turn, as a RETRY after the render has already declined, so a template
that renders a system turn today is untouched.

## A model is shown no system turn the caller did not send

(2026-10-16, FUTURE_WORK #284; history #100.) Hugging Face's
`apply_chat_template`, llama.cpp, vLLM and Ollama render exactly the messages
they are given; a template's OWN default (Qwen2.5's "You are Qwen, created by
Alibaba Cloud…", Llama-3.x's knowledge-date header) is the template's decision.
This node used to add "You are a helpful assistant." whenever the template wrote
no default of its own — a rescue for TinyLlama answering a bare question with
nothing — and that rule reached Qwen3, Gemma 4, Phi-3.5, Phi-4-mini, GLM-4 and
TinyLlama: six families asked every plain question with a turn no other runtime
shows them, so a reply here could not be compared with theirs.

**What replaced it**: `chat_template::without_blank_system_turns` — the only
system-message rewrite left. A BLANK caller system message is dropped so a
template's own default applies instead of an empty turn; nothing is ever added.

**Evidence** (isolated node, `examples/reply_ab.sh`, processor, greedy, vs
llama.cpp on the real files, `~/swarmllm-ref/ref_all.jsonl`):
- The rescue's reason is gone: TinyLlama answers "What is the capital of
  France?" with "The capital of France is Paris." — identical to llama.cpp, as
  are Phi-3.5, Phi-4-mini and GLM-4.
- Phi-4-mini's code reply moved TO llama.cpp's: with the turn it differed from
  the first word; without it, 232 characters in common and 94 of 95 tokens
  llama.cpp's top choice (`examples/score_against_reference.py`, worst a
  0.075-logit rank 2). GLM-4's: every token past the first within 0.71 logits of
  llama.cpp's pick (the first, 17.8 for Phi-3.5 and GLM-4 alike, is llama.cpp's
  leading "\n", which a reply never opens with — `REPLY_LEADING_WHITESPACE`).
- TinyLlama's code reply parts from llama.cpp's at token 7, " returns" vs
  " calculates" — llama.cpp scores them 14.160 / 14.148, a near-tie any
  arithmetic difference flips. The scorer cannot show this one: it re-tokenizes
  the reply text, and SentencePiece splits " calculates" as " calculate" + "s",
  ranking pieces the model never generated (rank 103 and 35). Read the logits at
  the step instead.

⚠ **Score a reply with the prompt it was asked**: a reply from a build before
2026-10-16 on those six families needs `--system "You are a helpful assistant."`;
"prompt tokens" must equal the node's `usage.prompt_tokens`.

Guard: `a_template_with_no_system_turn_of_its_own_is_given_none` (TinyLlama, plus
Gemma 4's, GLM-4's and Qwen3's shipped templates byte-exact against jinja2; red
with the old injection restored); `a_template_that_writes_its_own_system_turn_keeps_it`.

## Chat templates render on minijinja, not on a subset of our own

**Rule:** `.claude/rules/arch-api-surfaces.md` § "A rendered prompt that lost the
question is a FAILED render" — the post-condition above sits on top of this.

### What it replaced

About a thousand lines of hand-rolled Jinja (`chat_template/parser.rs` +
`eval.rs`, both deleted 2026-09-10). A subset is not the wrong idea — llama.cpp,
Jan and GPT4All all use `minja`, a C++ subset written for exactly this — but
**ours failed in the worst available way**: a template past its edge did not
decline, it HALF-rendered, emitting a well-formed prompt with every user message
dropped.

The decision was researched rather than assumed (diagnosis rule 0), and the
research is what settled it: **HuggingFace's own Rust inference server (TGI) and
SGLang both use `minijinja`**, and the `pycompat` shim TGI needs was contributed
by minijinja's author. A spike proved it rendered both Qwen3 revisions —
including the one an actual GGUF ships, which our subset could not — for three
new crates, everything else already being in the tree.

### What a change must keep

- **The environment must match what model authors write against.**
  `transformers` renders chat templates with
  `ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)` and
  `keep_trailing_newline`, so a template's own indentation and the newline after
  a block tag are NOT part of the prompt. Rendering with Jinja's defaults puts
  the author's layout into the text the model reads. Invisible on a template
  that marks every block `{%-` (Qwen3 does, which is why it agreed either way);
  the whole difference on one that does not.
- **`pycompat` is required, not optional.** Chat templates call Python string
  methods — `split`, `lstrip`, `startswith`. minijinja implements no Python
  methods natively; the shim is what makes real templates work.
- **The Jinja LANGUAGE is part of the contract too, not only the settings
  (2026-10-06, gotcha #798).** The crate is built with `default-features =
  false`, and its feature list had left out `macros`: Qwen 3.5's template opens
  with `{% macro render_content %}`, so it failed to PARSE ("unknown statement
  macro"), every request fell back to ChatML, and the empty `<think></think>`
  its generation prompt ends with was lost. (This said Qwen3.5-4B then reasoned
  where its publisher's template asks it to answer: wrong, corrected 2026-11-01 —
  that is the 0.8B's template; the 4B's thinks by default, #391.) Nothing said why: the parse
  error was discarded (`add_template(..).ok()?`) and `test-split` had its own
  silent ChatML fallback, so the check meant to catch it agreed with llama.cpp
  on the fallback's text. Now `macros`, `adjacent_loop_items` and (for the
  `fuel` + `macros` combination to compile) `multi_template` are on — jinja2 has
  all of them — a parse failure is logged beside a render failure, `test-split`
  says when it falls back, and `the_qwen35_template_renders_exactly_as_jinja2_does`
  pins four conversations to jinja2's output (red without `macros`). **A new
  feature list must keep every Jinja statement and loop attribute jinja2
  has**; check a new family's template with a jinja2 render before trusting a
  fallback-free log.
- **Undefined must be falsy, not an error.** Templates guard optional fields
  (`message.reasoning_content`) and probe for callables with `is defined`.
- **`raise_exception` must fail the render.** It is how Gemma and Mistral
  templates say they cannot accept a message; the caller then falls back. The
  old engine skipped it silently and rendered a turn those models were never
  trained on.
- **A bad `strftime_now` specifier must not fail the render.** `chrono`'s
  `Display` PANICS on an unknown specifier so it has to be caught, but the
  format string comes from model metadata and one bad `%Q` should not discard an
  otherwise fine prompt. It yields an empty string.
- **The three amplification bounds stay.** A template arrives inside a
  downloaded GGUF — untrusted input, and a program. R101 capped rendered output
  at 4 MiB because a recursion cap does not stop `{% set x = x + x %}`; that
  guard lived in the deleted evaluator. It is now output size + an instruction
  budget (`fuel`) + a bound on the template SOURCE, because doubling a value is
  one cheap instruction that costs a lot of memory. All three are tested by
  planting the attack, with controls just under each ceiling so a refusal is
  attributable to the cap rather than to any render failure.

### A node renders none itself: a child of its own binary does (2027-01-02)

The three bounds above say nothing about DEPTH. minijinja 2.24 limits its virtual
machine to 500 levels and part of its parser to 150; what is left recurses on the
stack: a namespace put inside itself, a list wrapped by a loop (its DROP recurses
too), operators and brackets in the source. Nobody can catch a stack that ran
out, so one such template ended the node at the first question, and again after
each restart. Nor did they bound MEMORY before the output was measured: a text
doubled thirty times in a loop costs a few hundred instructions.

`chat_template::apart` asks `swarmllm template-renderer`, a child kept running
with the node, over its pipes (a length, then JSON). What a change must keep:

- **Parsing goes there too**, and every probe render: both are `apply_chat_template`.
- **A child that ends is a template that failed**, no error of the request's: the
  fallback chain runs, and the node's log warns. Two within ten minutes and the
  template is refused until ten minutes after the last, not for good: a computer
  short of memory ends children as well, and a model must not keep a built-in
  format because of it. Only time takes a failure back, never a render that went
  well: a template chooses when it does.
- **A template is refused for questions at least as long as the second shortest
  that ended a child** (`Ended`), never for all at once: a caller's own
  `chat_template_kwargs` can fill a child's memory under any template, and two
  such requests would have cost every model with that text its own. A first form
  blamed no template for a question over 256 KB beside it, and a template whose
  text is long once it is written as JSON (control bytes are six each) was never
  blamed at all (review, 2027-01-02).
- **20 s, 512 MB, 32 MB a question.** The child reads its own memory every 20 ms
  while it renders, which works alike on every system (`RLIMIT_AS` does not on a
  Mac, and a job object is Windows'), and ends itself after the 20 s too: a node
  that was killed ends no child.
- **At most two children on one template and eight in all.** Without it, thirty
  requests for one hostile model were thirty children of 512 MB. Who waits for a
  place asks again whether the template is refused by then, and waits 20 s at most
  and with 255 others: each wait holds one of the runtime's 512 threads, and the
  node stands still when they are gone.
- **One child is kept between renders**: in a build for a card each holds 104 MB
  of its own (`RssAnon`; 170 more are the program's file, which the node shares),
  and two renders rarely meet: one takes 0.1-3 ms for a conversation of 100 KB.
- **No lock is held over a render**, which is a wait now: `loaded_model_info` is
  copied out first (tokio's lock lets no reader past a waiting writer), and the
  daemon's own executor is locked after it
  (`router::local_exec::prompt_for_the_loaded_model`), then asked again whether it
  still serves the model.
- **A probe nobody answered is not remembered** (`NoPrompt::Unanswered`,
  `tool_turns::support_of`), or one busy moment would flatten a model's tool
  turns until the node restarts.
- **The child makes no crash dump** (`PR_SET_DUMPABLE`): a core limit of 0 is not
  asked where `core_pattern` is a program, as systemd's and WSL's are, and each
  dump kept the question waiting two seconds.
- It ends with the node: its input closes, and Windows' job ends it.
- A command of the command line's and the unit tests render in their own process;
  `tests/integration/test_template_renderer.rs` goes through the real binary.

**Prior art:** minijinja's issues on the same failures (#1029, #1074, #1075,
#1107) are open, with no release that closes them, and neither `stacker`, fuel nor
its recursion limit does; llama.cpp caps its own template parser at 128 levels;
jinja2's documentation asks for limits set outside the process. Vendoring
minijinja with the three open changes was the second choice: each form nobody has
found yet would still end the node.

### What this did NOT change

Tool definitions are not passed to the renderer, so `{% if tools %}` is always
false here and native rendering does not add tool-call framing to any model.
That is handled separately by the API layer and `tool_parse`. (Written 2026-09-10;
superseded the same day — `build_prompt` now takes `tools` and templates that read
them render them natively, see "A model is told about its tools the way it was
trained to be".)

### Known divergences from Jinja2 — each pinned by a test

The hand-rolled engine kept `<think>…</think>` in assistant HISTORY where jinja2
strips it. minijinja + pycompat matches jinja2 there.

**`none is iterable` (2026-11-02, FUTURE_WORK #390).** minijinja's `is iterable`
asks `Value::try_iter`, which iterates `none` and undefined alike as empty, so
`none is iterable` was TRUE. jinja2's `tests.test_iterable` asks Python's
`iter()`, which refuses `None` — FALSE (undefined is iterable there too, as an
empty one). Every request without tools passes `tools` as `none`, as
`transformers` does, so IBM Granite 4.2's template —
`{%- if tools is iterable and tools | length > 0 %}` — took the branch, failed on
the `length` of `none` ("cannot calculate length of value of type none (in
chat:52)"), and the WHOLE render fell back to ChatML: no system turn and no
`<think>` opener, a prompt the model was never trained on. Nothing showed it but a
debug line. `apply_chat_template` registers an `iterable` test of its own (not
`none`, and iterable to minijinja) — in the ONE environment every render uses, so
every model's template gets jinja2's answer. Pinned by
`none_is_not_iterable_as_in_jinja2` and the Granite row of
`a_template_with_no_system_turn_of_its_own_is_given_none` (its shipped template,
the expected text rendered by jinja2 as `transformers` renders it); both fail
without the test. (pycompat prints a boolean as Python does, `False`.)

If a further divergence is found, pin it the same way rather than leaving it in a
comment.

**From the rules file (moved 2026-10-02):**

Rendering is `minijinja` + `minijinja-contrib`'s `pycompat` — the engine
HuggingFace's TGI and SGLang use — NOT a subset of our own. A thousand lines of
hand-rolled Jinja were deleted on 2026-09-10 because a subset does not decline
on a template past its edge, it HALF-renders.

Four settings are load-bearing and must not be dropped: `trim_blocks`,
`lstrip_blocks` and `keep_trailing_newline` (what `transformers` renders with,
so a template's own indentation is not part of the prompt), and the `pycompat`
unknown-method callback (templates call `split` / `lstrip` / `startswith`, which
minijinja does not implement natively). `raise_exception` must fail the render;
a bad `strftime_now` specifier must not.

A template arrives inside a downloaded GGUF, so it is untrusted input AND a
program: output size, an instruction budget, and the template source are all
bounded.

## The scratchpad filter is not a tool-calling feature, and must not be gated like one

`StreamingToolText::new(detect_tools: bool)` is the only constructor — **there is
no `Default`** — and `push` runs the reasoning filter unconditionally.
`releasable_len` withholds text for tool detection only when `detect_tools`, so
an ordinary reply streams token by token exactly as before. The two flush
helpers (`emit_openai_tool_calls`, `emit_anthropic_tool_blocks`) return early
with `pending_all()` when `!detects_tools()`, and both end-of-stream flushes run
unconditionally.

**What this replaced.** The buffer was built for tool detection, and the
reasoning filter was added to it later as a shared side effect — the rule file
recorded that approvingly, as "the buffer both encoders already share, so all
four API paths inherit it". What they inherited was a buffer that only existed
inside `if tools_requested`:

```rust
if tools_requested {
    if let Some(safe) = buffered.push(&event.text) { …send safe… }
    continue;
}
// …otherwise send event.text RAW…
```

An ordinary chat message carries no `tools`, so `push` — the only thing that runs
the filter — was never called. Reproduced on the released v0.3.179 with
qwen3-1.7b, same prompt, one field different: without `tools` the reply opened
`{"delta":{"content":"<think>"}}` and streamed the whole scratchpad; with them it
was `"C" "iao" "!"`.

**What a change must keep.** Removing `Default` is what makes the mistake
unrepresentable — a caller must say which kind of reply it is reading, and the
compiler finds every site. And the equivalence test runs `detect_tools` both
ways: the tests shipped with the previous fix all called `push` directly, which
is what production did *only on the branch that was not taken*, so they could
not have caught this. **A test that exercises a helper cannot tell you the
helper is called.**

→ gotcha #601

## The pre-token window is reported, and reported from evidence

**Rule:** `.claude/rules/arch-api-surfaces.md` § "A ticker merged into a response
stream is a termination condition".

### What this replaced

The chat tab displayed a fixed `Thinking...` from the moment a question was sent
until the first token. On a cold request that window is model loading plus
prefill — prefill alone is linear in prompt length and ~99% of a long request —
so on a modest machine the label sat there for minutes, saying the same thing
whether the node was working, waiting on a peer, or wedged. It was also simply
wrong for the many models that do no "thinking" at all.

The information existed the whole time. `progress_ticker` had been interleaving
`format_progress_comment` — phase, percent, tokens done, and an ETA measured
from that request's own rate — into every streamed response. It reached the
browser and `utils.js::readSseStream` dropped it on its first line, which
skipped everything that was not `data:` (gotcha #605).

### What a change must keep

- **Comments, not frames.** This rides an OpenAI-compatible stream. A `data:`
  frame carrying a non-chat-completion object breaks clients that deserialise
  every frame strictly; an `event:` name is invisible to anything not using
  `EventSource`. A `:` line is dropped by every conforming reader, so the
  feature costs nothing to anyone who does not want it. `STATUS_COMMENT_PREFIX`
  is the marker that separates the machine half from the prose half; it is a
  wire contract, not a private handshake.
- **Both halves.** The prose line is for a person watching `curl` and was the
  original reason the ticker existed. Do not replace it with JSON.
- **Derived, never cycled.** `LiveStatus.phase` comes from which marks the trace
  carries. There is no timer walking through stages. This is the difference
  between a status line and decoration: a label that moves regardless of what
  the node is doing is indistinguishable from a hang, which is precisely the
  complaint being answered.
- **An unknown phase must not blank the line.** A newer worker naming a phase
  this build does not know maps to `Working`, and the frontend falls back to the
  generic label when a key is missing. A mixed-version swarm is ordinary.
- **Tokens outrank the status.** `_onStatus` returns early once `live.cleared`
  is set, so a late keep-alive cannot repaint over an answer being written.
- **Node-level detail is opt-in** (`App.NODE_DETAIL_KEY`, off by default). The
  default line answers "is it working, and how long"; which computer holds which
  layers is a node operator's question, and putting it in everyone's chat bubble
  is how a chat box starts reading like a log. It is a browser preference, not
  node config — it changes only what is drawn, so it must not depend on the
  daemon being reachable, and it must not ride the Settings panel's config save.


---

## One invariant, N paths — the full path enumeration

> Rule statement: `.claude/rules/architecture.md` § "One invariant, N paths".
> This section is the evidence and the complete list of paths.

The single most repeated defect here is a **shared invariant implemented per
path**, where fixing the path in the bug report leaves the others broken. It
recurred *seven times* on 2026-07-25/26 alone: stop-string application, tool-call
buffering (twice), `include_usage` emission (twice), control-token scrubbing, and
`strip_provider_prefix`. In every case a correct helper already existed and one
consumer didn't call it.

**Before fixing anything in the request/response path, enumerate the paths.**
There are more than you expect:

- **Inference text sources (THREE, as first written — there are more now: see
  "A reply is finalised on the coordinator", which counts six-plus and is guarded
  by `every_reply_source_finalises_its_text`)** — `inference/executor.rs` (in-process),
  `inference/process_pool.rs` (worker subprocess), `inference/pipeline/
  distributed.rs` (assembled from remote segments). A reply-content rule belongs
  at all three. Note the cold-start request takes the *distributed* path while
  later ones take the split path, so a per-path bug can look fixed five times
  and leak on the sixth.
- **OpenAI response paths** — `router_inference` + `split_non_stream_response`
  (non-streaming), `router_inference_stream` + `split_stream_response`
  (streaming).
- **Anthropic response paths** — `anthropic_non_stream` +
  `anthropic_split_non_stream`, `anthropic_stream` + `anthropic_split_stream`.
  The `_split_` variants are the local-complete fast path; the others go via the
  router.
- **Responses API** — `run_streaming` (foreground) and the background task's own
  chat request in `responses/background.rs`. They share the event loop but build
  their chat requests separately, so an opt-in set on one is absent on the other.

**A shared helper is not enough — put it where the caller cannot skip it.**
This was the standing advice here, and it kept failing: `with_template_stops`,
`emit_openai_tool_calls`, `emit_anthropic_tool_blocks` and
`strip_control_token_artifacts` all existed, were documented, and were still
missed by a sibling path. A helper nobody is *obliged* to call will eventually
not be called. Three escalating ways to make it obligatory, best first:

1. **Do it at the choke point, not in the callers.** Find the single place the
   value crosses the boundary and transform it there.
   `providers::strip_prefix_in_body` now runs inside `try_proxy_openai`,
   `proxy_to_anthropic` and `proxy_via_subprocess_anthropic` — the three
   functions that actually send — so a new proxy path is correct with no
   author action. Same shape for `inference::finalize_reply_text`: the
   reply-text sources (three when this was written; more now) call one finaliser that owns the whole ordered sequence
   (scrub → truncate → trim → newline cleanup), instead of each composing those
   steps itself, which is how they silently diverged.
2. **Make the wrong call unrepresentable.** If context is needed to be correct,
   make it a required parameter rather than an `Option` with a convenience
   wrapper that passes `None` — that wrapper is how `build_prompt` disabled the
   template fallback on 6 of 7 paths (gotcha #171).
3. **Assert the property on the shared helper**, not once per path, so a new
   path inherits the coverage instead of needing its own test.

Only when none of those fit should you fall back to a doc comment saying
forgetting it is the bug.

**Verify by running the request, not by reading the diff.** Every one of the
seven passed review. The ones caught early were caught by executing the actual
path — and where a report names a specific model, that model is part of the
reproduction (gotcha #168).

**Bad reply content is evidence about the PROMPT first, the output second.**
The `<|im_end|>` leak was chased across four releases as an output-scrubbing
problem. It was a prompt problem: `apply_chat_template` returned `None` for
every official Llama-3.x template, and the fallback chain reached ChatML, so a
Llama-3 model was asked a ChatML question and answered in ChatML (gotcha #169).
Before touching `strip_control_token_artifacts` or the stop-string list, check
`grep "chat template failed" node.log` — that WARN names the real fault and had
been firing on every request for several releases. `build_prompt_with_model`
falling back at all is a bug report, not a safety net: the fallbacks
(gemma/vicuna/llava/ChatML) exist for models that ship no template, and any
model that DOES ship one should be rendering it.

---

## Timeouts — the five instances that produced the rule

> Rule statement: `.claude/rules/architecture.md` § "Timeouts: bound what actually varies".

A fixed deadline is only correct when the work behind it has a fixed size.
Where it does not, the constant silently becomes a **minimum-capability
requirement for the user** that nobody chose deliberately. Five instances were
found in one night (2026-07-27, gotcha #190):

- `UPDATE_DOWNLOAD_TIMEOUT_SECS = 300` against a ~933 MB GPU build required a
  sustained ~3.1 MB/s. Anyone slower could **never** complete an update.
- `HF_DOWNLOAD_TIMEOUT_SECS = 3600` required ~145 KB/s for a 512 MB shard.
- `INFERENCE_FORWARD_TIMEOUT_SECS = 120` capped a question forwarded to a peer
  regardless of prompt length. Its fix — the prompt-scaled first-token budget —
  was still set as reqwest's REQUEST timeout, which in reqwest 0.12 runs until
  the body has finished, so a long STREAMED reply was cut mid-stream (#229,
  2026-10-07). Now a streamed forward is bounded by inactivity
  (`peer_forward::PEER_STREAM_IDLE_SECS`, four of the peer's 15 s keep-alives)
  and a non-streamed one — silent until complete, headers included — by the
  budget plus its `max_tokens` at 0.5 tok/s, capped (`forward_deadline`).
- `PROVIDER_PROXY_TIMEOUT_SECS = 300` was documented as being about time to the
  first token but enforced on the whole exchange, cutting off cloud replies that
  were still streaming.
- `REQUEST_TIMEOUT_SECS = 300` capped every HTTP request, generation included —
  and so silently capped the prompt-scaled first-token budget at 300s no matter
  what it was raised to.

Rules that follow:

1. **Prefer an inactivity timeout to a total one.** `reqwest`'s `read_timeout`
   (0.12+) catches a stalled transfer just as fast while leaving a slow healthy
   one alone, and requires no guess about size or bandwidth. Use it for every
   download and every streamed proxy response.
2. **Where inactivity does not apply, scale the budget by the input and cap it** —
   `pipeline::remote_generate::first_token_timeout(prompt_tokens, load, read)` is
   the shared helper; call it rather than inventing another rule. Prefill is
   linear in prompt length and is ~99% of a long request. The cap was itself a
   minimum prompt speed nobody chose: a sole holder reading a 27B's 4,110-token
   prompt at 7-9 tok/s failed every such request at 600 s (#430). Where the peer
   has been MEASURED reading prompts of that model whole (`MeasuredRead`, its
   believed floor × layers × tokens), the wait is twice that, up to an hour; a
   wait that still runs out raises the floor, so the next is longer (RFC 6298's
   back-off on expiry).
3. **Generation gets no blanket deadline.** Routes that can run a model are
   merged into the router OUTSIDE the `TimeoutLayer` (`generation_routes` in
   `api/server.rs`). The merge MUST stay before the auth layer or those
   endpoints answer without a key — pinned by
   `generation_routes_still_require_a_key`.
4. **When you change a limit, grep the whole path for other limits.** A budget
   is only as generous as the tightest ceiling above it, and that ceiling is
   usually in another file, in middleware, behind a comment that went stale
   before the code did.
5. **Read the comment against the code.** In four of the five, the comment
   reasoned about one quantity ("before the first token") while the constant
   bounded another (the total). A stale comment asserting an invariant reads as
   verification and stops anyone re-deriving it.
6. **The frontend is part of "the whole path".** The five instances above were
   all in Rust, and the tightest ceiling on a comparison request turned out to
   be a hardcoded 45 s `AbortController` in `frontend/js/components/compare.js`
   — on the very requests the daemon deliberately serves outside its own
   `TimeoutLayer`. It discarded replies the daemon had finished computing
   (report #009: `execute_ms=44886`, `finish_reason=stop`, aborted a fraction of
   a second earlier), and the duration was baked into the translated string in
   all 21 locales, so it was not even greppable as a number. A generation
   request from the browser gets no client-invented deadline either; where one
   is unavoidable it is derived from what the daemon permits and says something
   true when it fires — the node may still be working, and the reply was not
   necessarily lost.
   **Streaming is what makes rule 1 available to a browser**: a non-streaming
   `fetch` has no intermediate bytes, so it cannot have an inactivity timeout.
   The chat tab streams, which is why its 30 s `authFetch` default bounds only
   time-to-headers and is harmless there.
   Compare streams too, and its backstop (`COMPARE_BACKSTOP_MS`) was still a
   TOTAL: 600 s, "derived" from a first-token cap the daemon had since raised to
   an hour for a measured or still-moving read (`MEASURED_FIRST_TOKEN_MAX`,
   #430), and timing the whole reply, so a long answer still arriving from a slow
   processor was cut off at 10 minutes. Since 2026-11-27 it is a SILENCE limit,
   re-armed by every event, set past that hour (the v0.3.314 sweep). A derived
   number goes stale when what it was derived from moves: cite the constant.

## "At this machine" is decided once, from the socket AND the headers (2026-09-23)

**What it replaced.** Seven privileges were granted to "the person at this
machine", each decided with `addr.ip().is_loopback()`: the automatic API-key
handout (`middleware.rs`, through `dashboard_trust::classify`), keyless
`/metrics`, `POST /api/admin/update/check` and `/update/apply`, `/shutdown`,
prompt previews in `GET /api/admin/responses`, and the admin rate-limit
exemption. Loopback means only that the last TCP hop began in this network
namespace — and a reverse proxy on the same host is exactly that, for everyone
who can reach it. The book's own nginx example (`proxy_pass
http://127.0.0.1:8800`) therefore gave every visitor admin: the page served them
a nonce, the nonce plus loopback bought the key. `tailscale serve` and Funnel do
the same by design. Found by a docs audit reading the example against
`dashboard_trust.rs`, whose own header had described the proxy case since it was
written — the fix there changed the classifier's other branches and left the
loopback branch as it was.

**What was researched.** Jupyter (`check_host`, `ServerApp.local_hostnames`)
treats a request as local only if the `Host` header is `localhost` or a
loopback IP — it was written against DNS rebinding and covers proxies for the
same reason: both carry the name the visitor used. Home Assistant
(`trusted_proxies`) refuses forwarding headers from a proxy nobody declared.
`tailscale serve` adds `X-Forwarded-For/Host/Proto` and `Tailscale-User-Login`;
Caddy adds `X-Forwarded-*` by default; nginx adds nothing by default.

**The rule.** `api::origin::RequestOrigin` is computed from the socket and the
headers; `is_this_machine()` = loopback AND a local `Host` (or none) AND no
forwarding header (`Forwarded`, `X-Forwarded-*`, `X-Real-IP`, `Via`,
`Tailscale-User-Login`). `classify` takes the whole origin — never a bare
address — and answers `DashboardTrust::Proxied` for any proxied request, so a
LAN or tailnet proxy cannot carry LAN/overlay trust to whoever is behind it.
`is_trusted` and the frontend's `isTrustedOrigin` are ALLOWLISTS: the frontend
check had been `!== 'untrusted'`, which would have read the new label as trusted.

**What it does not do.** It is defence in depth. A proxy configured to send no
forwarding header and `Host: 127.0.0.1` (nginx's defaults) is still loopback and
still trusted — which is why the docs keep saying never to proxy over loopback.
Every signal only REMOVES a privilege, so none of them has to be trusted: a
forged header costs its sender the automatic key and grants nothing. A person
browsing their own machine by its hostname (Debian's `127.0.1.1`) now pastes the
key once; failing closed there is the intended direction.

Guard: `no_request_privilege_is_decided_by_a_bare_loopback_check` (with a
planted self-test). Tests: `api::origin` (truth table incl. DNS rebinding and
look-alike hosts), `a_proxied_request_is_never_trusted`.

## `auto` names a model that can be served, and keeps naming it (2026-09-26, #120)

**What it replaced.** `resolve_model_for_inference` answered `auto` with
`loaded_model_info` when set, else the registry's first manifest in DashMap
order. `loaded_model_info` is written by `auto_manage::scan::check_and_load_model`
for the first range of EVERY model it registers (`any_loaded` is per call, i.e.
per model), a partial holding included — so it named whichever model the scan
touched last. Live, 2026-09-26 04:06: the node started at :37.9, the scan
registered qwen2.5-14b's layers 4-12 at :41.539, and an `auto` request at :41.600
resolved to that 14B, held 14 of 48 layers here. Three plans followed — two peers
handed the whole model in turn, both refusing "needs about 10362 MB", then a
seven-segment split — and the request failed after 16 s. The next `auto` answered
from a local model. Same event 2026-09-21, 62 s after a start. The same overwrite
could move `auto` to another model between two turns of one conversation.

**Now** (`resolver::resolve_auto` → `auto_model_for`, both surfaces):

1. `inference.default_model`, when it names a known model — documented since the
   config reference existed ("Default model. Empty = first available") and read
   by nothing;
2. a `-m` whole-file model (`model_loaded`), which is also an owner's choice;
3. `state.models.auto_model` — what `auto` answered last — while still servable and asked for in the last 30 minutes
   (`AUTO_STAYS_FOR`, 2026-12-23: a choice made seconds after a start, with few computers in reach, held until the next);
4. the best model to start with (`best_to_start_with` → `best_offer`, 2026-12-23, #711): every model held whole here or
   servable by the swarm is planned as a request sent now would be, so one without room is never it. In order: 2 GB and up
   writing 15 tok/s and up (this computer's own first, then the largest); 2 GB and up at 4 tok/s and up, the fastest; a
   smaller one that is quick; the smallest of the rest. The speed is the one measured here, else
   `PipelineScheduler::expected_whole_pace`; a split nobody asked yet has none. A new computer may not use the swarm for its
   first ~30 s, so nothing out there can be planned and only the drafter it just fetched could: until then the model most
   computers in reach hold whole (`held_by_most`), as its owner's question is held until it may (#517);
5. where nothing could be planned: a model held whole here (`has_complete_split_model`, files checked on disk), one the
   swarm can serve from here (`ModelRegistry::model_is_servable`, 2026-12-12), anything listed. Ties by model id: never map order.

A request its caller keeps on this computer is offered in steps 3-4 only what is held whole here. The chat page opens on the
same answer (`GET /api/admin/models/outlook`, `start_with`) for a reader who has picked nothing, and does not remember it as
their pick.

**What step 4 replaced**: the first name in the alphabet, held whole here before the swarm's; the chat page took the first in
map order. On 2026-12-23 that was a 0.5B drafter for a computer that held one, and Gemma 2 2B for one that held nothing,
beside a 30B another computer wrote at 58 tok/s. Prior art: LM Studio's first launch offers one starter model and marks what
will not fit; OpenRouter's Auto Router pins its choice for a session and falls back to a fixed set when it cannot rank. Not
taken from either: a list of names kept by hand, which this swarm outgrows in weeks. Test
`a_reader_who_named_no_model_gets_a_good_quick_one`.

**Deliberately NOT changed**: what the scan writes into `loaded_model_info`. It
has a dozen readers (templates, MCP status, listings), each matching it against
a request's own model name; `auto` was the one reader using it to CHOOSE.

**Tests**: `auto_prefers_a_model_held_whole_over_the_last_one_the_scan_touched`
(red with the old rule: it answers the partial model),
`auto_keeps_answering_with_the_model_it_chose`,
`auto_is_the_owners_default_model_when_one_is_set`,
`auto_falls_back_to_a_model_the_swarm_can_serve`. The fixture owns its data
directory — "held whole" checks shard files on disk.

**Still true** (#120 is closed; its half (b) was a recorded decision, not open work): with nothing servable here, the planner's
`PeersAtCeiling` rung can still hand a whole model to a peer that advertised too
little room NOW — a recorded decision (report #025), not an oversight — but since
v0.3.230 never one past what that peer could EVER hold (`docs/invariants/scheduling.md`
§ "Never past what a peer could EVER hold"). The other half,
a peer that had published no capability yet, is narrowed by sending ours on
identify (`docs/invariants/network.md` § "A newcomer is told our capability").

**From the rules file (moved 2026-10-02):**

**`api::openai::resolver::resolve_auto` is the single answer to "which model is
`auto`"**, for both surfaces: the owner's `inference.default_model`, a `-m`
model, the model `auto` last answered with while still servable
(`state.models.auto_model`), one held whole here, one the swarm can serve — ties
by id. It used to read `loaded_model_info`, which the shard scan overwrites with
every model it registers, partial holdings included: four seconds after a
restart `auto` named a 14B held 14 of 48 layers here and failed on two peers
that could not load it (#120).

## A model's context on `/v1/models` is what this node holds, when nobody else can take part (2026-10-14, #252 (1))

**What it replaced.** `max_model_len_for` reported the declared context, capped
by the owner's override, whatever the card held. Field report #035: Qwen3-14B on
a 12 GB card, `max_model_len: 8192`, an 860 MB conversation budget once the
weights were loaded, and a 6,228-token prompt refused. Open WebUI and Home
Assistant learn the limit only from failed requests; an agent client (OpenClaw)
sizes its compaction by this figure, so it kept building turns the card refused.

**How the systems with more scars do it.** vLLM's `--max-model-len auto` profiles
memory after the load and serves the longest context the KV cache holds; without
it vLLM REFUSES TO START when the declared length does not fit (its error names
the length that would). llama.cpp's server allocates `n_ctx` up front, so the
figure it reports is by construction what fits. Both are single machines. Here
the context is never shortened (`arch-worker-memory.md` § "A card's KV budget is
kept whatever the context setting") — a prompt too long for this card is
re-planned across the model's other holders — so the lowered figure is true
only where no re-plan has anywhere to go.

**Now.** The worker reports the longest conversation the model it holds WHOLE
admits with nothing else held (`model_worker::whole_model_context_fits`:
`longest_prompt_that_fits` in each memory the caches are charged to, the least)
— `WorkerMsg::ContextFits`, gated on `DAEMON_READS_CONTEXT_FITS` like every new
worker message — read when the loaded ranges change and at most every
`CONTEXT_FITS_EVERY` (60 s) after, never per message: the read synchronizes the
device. The daemon keeps it on the worker's handle, so it dies with the worker
(`ModelProcessPool::context_fits`). `context_served_here` lowers the declared
figure to it only while `another_holder_could_take_part` is false — a connected
holder of any part inside `pool::scope::request_scope` — and never raises it (a
processor's budget can hold more positions than the model was trained for).

**What a change must keep.** The budget as ADMISSION reads it (`kv_budget_now`
over the caches live in that memory, the promises not yet written and the cached
prompts beside them): the load-time budget capped by what the device holds for
caches plus what it has free. That sum does not move with what the
conversations hold at the moment, so it describes the device. The load-time
budget alone can promise more than the device grants (#187 measured the two
bases ~60% apart in the marginal case). The figure is the positions that budget
holds in whole growth quanta less the DRAFT MARGIN, not less the whole reply
cap: admission reserves `min(max_tokens + margin, one quantum)`, so every
request whose prompt and reply fit in it is admitted however they divide it,
and one position more is refused for a one-token reply (pinned by
`the_context_a_whole_model_holds_is_its_tightest_memorys`). A refusal names the
same quanta less ITS reserve ("up to about N tokens"), so for a short reply the
two agree. First written less the whole cap, the live run read 4,608 for a 14B
whose card took 5,088 — a list that under-reports makes an agent client compact
early for nothing. No figure is not 0: a model with no room at all reports the
declared context and its refusal says why.

**Left open**: with no worker loaded the declared figure stands; a peer's room
is not gossiped (#252 (b)).

**Tests**: `the_context_a_whole_model_holds_is_its_tightest_memorys`,
`a_model_only_this_node_can_serve_reports_the_context_its_memory_holds`,
`only_a_connected_holder_in_scope_could_take_part`.

## What part of a tool-carrying reply is content is decided in one place

**`tool_parse::leading_content`** is the single answer for both non-streaming
surfaces, which each computed `text[..content_prefix_len(text)].trim()`
themselves. It adds the one rule that only makes sense once a call has been
found: **a reasoning block ended by a tool call rather than by `</think>` is
still a reasoning block.** `inference::take_leading_reasoning_block` requires
the closing tag and is right to — without one it cannot know where the
scratchpad stops. Here the call answers that.

## Active-Pipeline Guard on Manual Mutations

Anything that removes a shard file or model from a node MUST first
check whether `active_pipelines` references it, and refuse with
`SwarmError::ServiceUnavailable(...)` (mapped to HTTP 503) if so —
yanking a shard file out from under an in-flight token loop surfaces
as `ShardNotFound` mid-stream, which is unrecoverable. The
auto-manage prune path already does this via `active_pipeline_shards`
in `model/auto_manage/prune.rs`. The same guard MUST live in:

- `api/admin_models/shards.rs::delete_shard` — `SharedState::model_is_in_use`,
  plus a segment-spans-this-shard check against `active_pipelines`.
- `api/admin_models/lifecycle.rs::delete_model` — `SharedState::model_is_in_use`
  (which covers `active_pipelines`, active traces and in-flight serving; checking
  `active_pipelines` alone missed local split replies and peer-served work).

New "delete" or "evict-from-disk" admin handlers MUST add the guard
before the destructive operation. Note that `unload_model` /
`unload_shard` (memory-only eviction) are NOT in scope — the worker
will simply re-load on next request.

## API errors must be readable by the caller

Every failure the API can produce has to come back as
`{"error": {"message", "type", "param", "code"}}`. Two ways to break that, both
of which shipped:

- **Using axum's `Json<T>` as a request extractor.** Its rejection is raw text
  with a 422. Nine handlers used the `JsonBody<T>` wrapper and 27 did not, so
  most admin, model and pool endpoints returned something the dashboard could
  not read. `getApiErrorMessage` does `await resp.json()` inside a try/catch, so
  raw text throws, the catch swallows it, and the user gets the generic fallback
  with the real reason discarded — every one of those endpoints could only ever
  say "action failed". Use `JsonBody<T>` in the request-body position.
- **No `.fallback()` on the router.** An unrouted path returned a bare 404 with
  an empty body. `/v1/completions` is the case that matters: OpenAI deprecated it
  but plenty of tooling still calls it, and an empty 404 gives no hint that
  `/v1/chat/completions` exists. `unknown_route` now answers in the envelope and
  names the replacement.

Choose the STATUS from the cause, not from where the error came from.
`probe_failure` is the pattern: a mistyped HuggingFace repo is a
404 the caller can act on, a file in a quantization the engine cannot read a 400
naming what to choose instead (#394: it was a 502 with "Try again"), while a rate
limit or an upstream outage stays a 502.
Reporting a typo as `502 Bad Gateway` says this server is broken about something
in the caller's own input.

## `PipelineError` is the route planner's signal to ITSELF

It is control flow, not a user-facing error. The capacity-rung walker in
`assemble_pipeline_for` catches each one and tries the next `CapacityBound`;
`greedy_assign` catches its own capacity refusal and re-runs unbounded. Those
producers never reach a caller and are correct as they are.

**A failure raised while EXECUTING is ours, or it gets its own variant** —
never this one. Three execution failures were filed under it ("Pipeline has no
segments", "Pipeline completed without producing a result", "Response channel
dropped") and each inherited its hint: *fetch the model part that is missing*.
None of them is that, so the advice could not help — gotcha #295's family. They
are `Internal` now, which carries no hint by design. Guard:
`an_execution_failure_is_never_the_route_planners_internal_signal`, drawn at the
DIRECTORY because that is where the meaning changes — `scheduler/` plans a
route, `pipeline/` runs one.

⚠ **`ServiceUnavailable` is the wrong home for a failure of OUR OWN machinery**:
`router::remote_peer_could_not_serve` reads it as "a peer could not serve" and
bars that peer from the retry.

**Both ends of the prompt-privacy refusal are named separately** —
`PromptPrivacyUnavailable` (shard 0, the embedding table) and
`PromptPrivacyNeedsFinalShard` (the output head). Same 503 and same
`error_type`, because to a caller it is one situation; two variants because the
two send the reader after DIFFERENT parts, and one hint cannot do that.

## A reply says which computers served it, in every form it can take (2026-10-18, #251 (3))

**What was wrong.** The route — which computers ran a request — was only ever in the
`x-swarm-*` headers of a reply that was NOT streamed. `attach_route_headers` said it served "all
four (OpenAI, Anthropic, Responses, MCP)" and took a `streaming: true` flag "for SSE", but no
caller ever passed it: no streamed reply on any surface carried a route, and MCP has no headers.
Measured on the live node (v0.3.242, gemma-2-2b): `stream: false` answered `x-swarm-route: local`,
`-segments`, `-peers`, `-nodes`, `server-timing`; `stream: true` answered none of them. FUTURE_WORK
#251 had also said chat streaming "already waits for planning before its headers"; it does not —
`router_inference_stream` returns its SSE response as soon as the request is queued.

**Why not hold the headers until the route is planned.** The dashboard reads a stream's
`swarmllm-status` comments for the phases BEFORE any token — queued, planning, contacting other
computers (`api::sse::keep_alive_lines`). Holding the response until planning would put nothing on
the wire for exactly that window, and a queued request can wait minutes. And a route planned is not
the route finished: a re-plan after a failure replaces it, so headers flushed at the start could name
computers that ended up serving nothing.

**So the route travels in the body**, as `swarmllm: {"route": {...}}` — the reply-side twin of the
request's `swarmllm` field — from ONE reading of the trace, `TraceSnapshot::route_summary`, which
the headers are now built from too (`a_replys_route_summary_and_its_headers_say_the_same_thing`):

| Reply | Where `swarmllm.route` goes |
|---|---|
| Chat completion, not streamed | the body (beside the headers) |
| Chat completion, streamed | the FINISH chunk only (`StreamEvent::Finish`, route REQUIRED) |
| Anthropic `/v1/messages`, not streamed | the body (beside the headers) |
| Anthropic, streamed | `message_delta` (`send_sse_epilogue_with_stop`'s REQUIRED `route`) |
| Responses API, any form | the response object, copied from the chat reply under it (`translate::reply_extras_from_chat`) — live, background, and as stored |
| MCP `chat` / `delegate` | the result's `_meta["com.swarmllm/route"]` |
| MCP fan-out (compare, research, batch) | each model's own result object, `route`, stamped in `spawn_model_call_task` |

**Where a streamed reply gets the route.** The router makes a request's trace at admission and
attaches it to the token sender it was handed; the API code holds only the receiver. The channel now
shares that trace (`StreamingTokenTx::channel` → `StreamingTokenRx::route`), read when the reply
FINISHES — every re-plan has happened by then, so it is the route a non-streamed reply's headers give
for the same request. Not `active_traces`: only the distributed path writes it, and the router
removes the entry as it finishes, possibly before the reader takes the last token. The Anthropic
router stream already awaits the router's final result before its epilogue, so it uses that
snapshot (the headers' own source) and falls back to the receiver. The local split paths own their
trace and read it directly.

**The local fast path records its own route, before generating** (#306, found live after
v0.3.243). A model held whole here is answered by `spawn_split_stream` (streamed, OpenAI and
Anthropic) or `run_split_generate` (not streamed), which bypass the router — and the router is
what marks a trace assembled. Only the unstreamed one did it itself, so .243's streamed replies
from this node said `"segments": 0, "nodes": []` (an unassembled trace reads as `Route::Local`,
the enum's default, with no segments). Every test above drives a fake router and the rig a split,
so none reached this path. `mark_served_here` is now called inside `spawn_split_stream`, the one
function both streamed surfaces use, and by `run_split_generate`; a new fast path calls it before
its generate (the reader can take the last token before anything after that call runs). Test
`a_reply_streamed_by_a_model_held_here_names_this_computer`; rig `split_rig.sh route` with
`SHARDS_A` naming every shard, which keeps the model on A: on the processor with a peer up the
router plans even a whole-model holder (`local_fast_path_for`, gotcha #443), so without the keep
the rig never reaches this path — v0.3.243 PASSED it that way, and FAILS it with the keep (the
three streamed forms, Responses' included). The fix passes 8/8.

**A re-planned request names every computer it reached** (#302, 2026-10-19). The route was read
from the trace's segments, and `RequestTrace::mark_assembled` REPLACES them on every assembly —
so a request that went to a peer, failed there and was re-planned onto this computer said
`local`, one segment, no peers, while that peer had been handed its hidden states (or, for a
continued reply, had written its first part). The answer #251 (3) promised is "which computers
served this", and for a privacy reading the machines TRIED are the question. The trace now keeps
`every_node`, the union of every route it was given in first-seen order: `mark_assembled` adds
each plan's nodes, a mid-request takeover (one stand-in or a composite cover) reaches it through
`RequestTrace::retake`, called only from the one place a takeover is installed
(`PipelineExecutor::install_takeover`, which keeps the pure splice as `splice_cover`), and each
standby tried for a failed segment is recorded BEFORE it is sent anything
(`SharedState::note_request_reached`), so one that fails too is still named.
`RouteSummary` reports it as `attempts` (assemblies), `all_nodes` and `all_peers`, in the body and
as `x-swarm-attempts` / `x-swarm-all-peers` / `x-swarm-all-nodes`; the final route's fields keep
their meaning, so a reader of `nodes` sees no change. OpenRouter's reply names only the model a
fallback ended on — fine for billing, not for "who saw my prompt". Two limits: a chain led by its
head that fails over on the head's side reaches computers this node never hears of, and a node is
counted once it is PLANNED, so one that failed before receiving anything is over-reported — the
safe direction for this question. Tests `a_request_re_planned_off_a_peer_still_names_the_peer`,
`a_takeover_moves_the_route_and_keeps_the_holder_it_replaced` (trace),
`a_takeover_is_the_route_the_reply_names` (through `install_takeover`, red with the `retake` call
removed); rig `split_rig.sh continue` (`RIG_NETNS=1`, llama-3.2-3b on the processor, B's worker
killed after 24 chunks): the finish chunk's route named both peers, `attempts: 2`, `all_peers: 2`
— v0.3.244 named only the one it finished on and fails the same check. Found alongside: the
dashboard's streamed chat never showed a route label (it read headers a stream does not have);
it now reads the finish chunk's `swarmllm.route` (`U.routeFromBody`).

**Why these carriers** (researched 2026-10-18, primary sources):

- An extra top-level field on an existing chunk is what OpenRouter (`provider`) and this server
  (`session_id`, on the same finish chunk) already do; the OpenAI and Anthropic Python SDKs keep
  unknown fields (`BaseModel` `extra="allow"`), the Node SDKs pass the parsed JSON through.
- NEVER a chunk of its own: a `choices: []` chunk a client did not ask for breaks every reader
  that indexes `choices[0]` — Azure's first `prompt_filter_results` chunk did
  (azure-sdk-for-go #21086), and OpenRouter gives its usage chunk one empty choice for that reason.
- Anthropic's Python SDK silently drops an event NAME it does not know (`_streaming.py`), so a
  new event would vanish there; a field on `message_delta` is kept.
- MCP 2025-11-25 § `_meta`: a `Result` (so `CallToolResult`) may carry `_meta`; keys take a
  reverse-DNS prefix, and `…modelcontextprotocol…`/`…mcp…` second labels are reserved. `_meta` is
  for the program driving the tool — the route is not put in the text the model reads.
- HTTP trailers are not readable from `fetch`/XHR (MDN), and no LLM API uses them for this.

**What it reports, and does not.** The route the reply FINISHED on. A request re-planned after a
failure (`assemblies > 1` on the trace) reports its last route only — in the body and the headers
alike; FUTURE_WORK #302. A reply with no swarm route (a cloud provider's, a refusal before
dispatch, the router-less in-process executor) carries no `swarmllm` at all: absent is honest where
a guessed `local` would not be.

**What a change must keep.** A new streaming path passes a route to `StreamEvent::Finish` /
`send_sse_epilogue_with_stop` (the compiler asks); a new reply builder takes the trace
(`build_chat_completion_response`'s REQUIRED `trace`, `build_messages_response`); a new MCP tool
that answers with one model call uses `tool_text_result_with_route`, a fan-out goes through
`spawn_model_call_task`. Tests: 11 (`route_in_body_tests` in `openai/streaming.rs` and
`anthropic/handlers.rs` drive the real stream tasks over a router that attaches a trace,
`route_test_support`), 13 mechanisms toggled off and shown red.
Live, `examples/split_rig.sh route` (2026-10-18, TinyLlama, A holding shard 0 and B shard 1, both
on the processor): all eight forms — chat, Anthropic and Responses each streamed and not, MCP
`chat` and `compare` — named `distributed`, 2 segments, 1 peer, the nodes the headers named; the
streamed chat carried it on its finish chunk alone, and the text the model reads held none of it.

## A reply held to JSON is settled at the door and held at every worker draw (2026-10-30, #336)

**What it replaced.** `response_format` was an instruction in the prompt and nothing more
(`to_internal_messages`), and the Responses API's `text.format` was dropped entirely on the local
path (`translate.rs` wrote `response_format: None`). A small model wrapped its JSON in a markdown
fence, or wrote prose first, and the caller's parser failed.

**The engine and why.** llguidance 1.9.1 (MIT, Rust 1.87): vLLM's `guidance` backend, SGLang's,
llama.cpp's `%llguidance`. It needs only each token's BYTES — `GrammarVocab` builds them once per
loaded model from `SplitTokenizer::grammar_piece` (the reply decode, `PieceDecoder`), with every
entry that is never text written `0xFF` + its name (llama.cpp's `common/llguidance.cpp` does the
same). "Never text" cannot be read off the bytes: a byte-level BPE vocabulary spells `<|im_end|>`
in printable characters whose decode is exactly the bytes `<|im_end|>`, which a JSON string would
accept — so the tokenizer keeps the declared types' answer (`never_text_ids`: UNKNOWN, CONTROL,
UNUSED, llama.cpp's end-of-generation names, a marker shape only where no types are declared).
Built without default features: no `referencing` (a `$ref` resolves only inside the schema — the
engine never fetches one), no `lark`, no `rayon`.

**Decisions, each with its reason.**
- *Settled once, at the door, compiled there* — against a one-byte-per-token vocabulary
  (`ApproximateTokEnv::single_byte_env`): a compile error is a property of the grammar, not the
  vocabulary, so a schema the engine cannot hold is a 400 before the reply starts, never a
  stream that fails after its headers. The worker compiles exactly the schema the door checked.
- *`strict`* — `true`: an unholdable schema is refused with the engine's reason. `false` (both
  surfaces' default): unknown keywords are not enforced (`lenient`), and a schema that still will
  not compile holds the reply to JSON of any shape — never less than before, when nothing was held.
- *Our compiler options replace the caller's `x-guidance`*: one line, `", "` and `": "`
  (`json.dumps`' layout), no free whitespace — a grammar that lets whitespace through lets a model
  write newlines inside a valid prefix for ever (the runaway behind xgrammar's
  `any_whitespace=False` and vLLM's `disable_any_whitespace`); `coerce_one_of`, since no
  token-by-token grammar can rule out a reply matching two `oneOf` branches.
- *In `SamplingParams`, `#[serde(skip)]`* — vLLM's place for it (`structured_outputs`): every path
  that already hands a request's sampling to a worker carries it without a new argument. Skipped
  wherever sampling is serialized, so no wire message changes for it. A request handed to a peer
  whole carries it beside (`RemoteGenerateRequest::reply_grammar`, #587, below); the worker
  IPC carries it beside (`IpcGenerate::grammar`), written only by `IpcGenerate::new` and read only
  by `rejoin_held`, the worker's first act on a generate.
- *One draw helper, `held` REQUIRED, refusing a forgotten one* — every worker draw for a reply
  goes through `tensor_util::sample_token_with_logprob_history` (the first token through its
  history-free sibling): the mask before penalties, top-k/top-p and the logprob, the matcher told
  the token after. A draw for a grammar-carrying request handed `None` is an error, so a new draw
  site that forgets it fails loudly instead of letting the reply off its JSON.
- *SWIFT is off for a held reply* (SWIFT's gate, the batch gate's SWIFT clause): its drafts are
  drawn without the mask. A held reply may batch.
- *The worker's n-gram checks a held reply* (2026-11-01; until then it was off with SWIFT). Each
  row of a check is drawn through the grammar where the rows before it left it, and the grammar is
  told each token drawn; the round stops at the first token that is not the guess, so the grammar
  is told exactly the tokens the reply keeps and nothing is taken back — llama.cpp's
  `common_sampler_sample_and_accept_n` (`common/sampling.cpp`), the same draw-and-accept loop.
  vLLM v1 does it the other way round (`StructuredOutputManager.grammar_bitmask` advances through
  the draft with `accept_tokens` for a mask per position, then one `rollback`), which needs a
  rollback this design never does. Before the check the guesses are cut to the ones the grammar
  allows (`HeldReply::guesses_it_allows` → llguidance's `Matcher::validate_tokens`, which does
  not move the matcher) — vLLM's scheduler cuts a structured request's draft the same way
  (`update_draft_token_ids` → `trim_spec_tokens`, read 2026-11-01) — so a check never pays for
  positions the mask rules out. The count stops at an end-of-reply token (drawn, never guessed) and at an id past the
  grammar's vocabulary: `validate_tokens` answers that by STOPPING the matcher, which would fail
  the reply at its next draw (`a_check_carries_only_the_guesses_the_json_allows` is red without
  the bound). Real-model check: `a_held_reply_guessed_ahead_is_the_held_reply_read_one_token_at_a_time`
  (ignored; needs a GGUF).
- *A matcher error FAILS the request* with its reason (llama.cpp drops the constraint silently on
  a mask failure), and a mask that leaves no finite score is an error, never an arbitrary draw.

**Where it is NOT held (yet).** A split, a whole model handed to a peer, the in-process executor
fallback and the drafter's guesses: each still only asks. FUTURE_WORK #336 carries the residual
(the grammar on the wire behind a feature bit, the far end masking every row, tool calls as a
lazy grammar).

**Tests.** `reply_grammar::tests` (a model that prefers prose, markdown and a control token still
writes `{"color": "blue"}`; the end token only once the JSON is whole; a strict schema with a
remote `$ref` refused, the lenient one held to JSON; the caller's `x-guidance` replaced).
Red with the fix off (2026-10-30): the forgotten-grammar refusal in the draw helper removed →
`the_worker_draw_holds_the_reply_and_refuses_a_forgotten_grammar` fails; `IpcGenerate::new` not
copying the grammar → `a_generate_request_carries_its_reply_grammar_to_the_worker` fails.

**Verified on real models (2026-10-30, `~/swarmllm-gate/deep/rg336/run336.sh` + `check336.py`, the
dev build on an isolated probe node, CPU, offline).** Four models, four tokenizer families —
Qwen2.5-1.5B Q8_0 (BPE), Llama-3.2-1B Q8_0 (llama-bpe), Gemma-2-2B Q4_K_M (SPM), TinyLlama-1.1B
Q4_K_M (llama SPM) — each asked "Tell me about Paris." at temperature 0.7: with no format every one
wrote prose; with a strict `json_schema` (four required keys, a number, an array of at most three
strings, no extra keys) every reply parsed and matched, non-streamed, streamed, through the Responses
API's `text.format`, and with a second request held to a different schema decoding beside it; an
`enum` schema gave `{"mood": "happy"}` / `{"mood": "sad"}`; a strict schema with a remote `$ref` was a
400 naming why. `json_object` parsed on Qwen and TinyLlama; on Llama and Gemma it ran into the
caller's `max_tokens` (160 of 160) — the prompt never asked for JSON, so the model wrote its prose
into a string value (Gemma's `{"": "Paris, officially…`). That is OpenAI's behaviour too
(`finish_reason: "length"`, and OpenAI refuses `json_object` unless the messages mention JSON); this
node does not refuse, so a caller should ask for JSON in the prompt.


**A continued reply is held from where its text left off (pre-release review of v0.3.262).** A reply whose machine fails mid-stream is continued (#236): its prompt is rendered again with the text the reader already has appended inside the assistant turn, and the request is a clone — grammar included. The worker compiled that grammar FRESH, so after `{"a": 1, ` it allowed only the opening of a new object: the reader got `{"a": 1, {"b"…`, invalid. It reaches a held worker whenever a split or a peer (not held) fails and the re-plan runs the model whole here, or a held reply here is retried after `LocalMemoryUnavailable`. Two paths create a continuation (the router's, `router::continuation_after`, and the pipeline's own), so the text is attached where the continued PROMPT is built beside its sampling, `PipelineExecutor::build_prompt_and_stops` (`ReplyGrammar::written`), and `HeldReply::new` advances the fresh matcher over it with llguidance's `Matcher::consume_tokens`, spelled by its own vocabulary (`tok_env().tokenize_bytes`): the grammar reads bytes, so any spelling of the same text leaves it in the same place. Only an exact spelling counts — the approximate tokenizer skips a byte its vocabulary lacks (llguidance #138) — and text the grammar cannot take as a start (an unheld split wrote prose, or another layout) is LET GO: the rest of the reply is unheld, as every reply was before #336, since holding it could only append a second document to text already sent. A let-go `HeldReply` still satisfies the draw site's "handed its grammar" check. Tests `a_continued_reply_finishes_the_json_it_began` (red without the fix: the rest opened a new object), `a_continued_reply_that_is_not_json_so_far_is_let_go`, and `a_continuation_follows_the_rendered_prompt_and_nothing_else_renders_it` (the sampling carries the text).

**A strict schema is checked where it is not held, and a non-schema is refused (2026-12-13, #594).** A field
report under `strict: true` got a value under the `minimum`, one outside the `enum` and an extra property
past `additionalProperties: false`, all 200 — the reply ran where nothing held it — and `{"type":
"nonsense"}` was a 200 with prose, because a non-strict compile is lenient and falls back to any JSON. Two
changes. `settle_json_schema` first walks the schema for what the standard fixes (`type`'s seven names,
`required` a list of names, `enum` a list, every subschema keyword an object/list of schemas) and refuses
a violation as a 400 naming the place, strict or not; a keyword the standard does not define stays allowed.
And a `strict` reply is checked at the one chat door AFTER the route answers (`schema_check::StrictSchema`,
`chat_completions` → `routed`): `reply_matches` parses the finished reply, re-lays it out as the held
layout writes (`HeldLayout`: `", "` and `": "`; every object's members in the schema's order, `in_schema_order`
— llguidance compiles an object's `properties` then its other `required` names in the schema's order with no
option to relax it, and JSON objects are unordered (RFC 8259 § 4), so before the release review caught it a cloud
provider's or a split's `{"temp": 150, "city": "Rome"}` was a 500 against `properties: {city, temp}`; test
`a_reply_in_another_order_is_the_same_value`), and walks it through the same compiled grammar with
`consume_tokens` + `is_accepting` — the grammar the worker would have held it to, so a held reply passes by
construction and the check needs no route to say whether it held. A non-streamed mismatch is a 500
(`SwarmError::Inference`, naming the schema and the route that could not hold it); a stream's `stop` finish
for a mismatching choice is replaced by the chat failure frame (`streaming::error_frame`, now the one
spelling), and `/v1/responses` fails on such a frame — before it, a chat stream's mid-stream failure
COMPLETED the response on the text written so far. `length` finishes and tool calls are not checked: they are
not finished values (OpenAI answers them as they are). Prior art: OpenAI refuses an invalid schema with a 400
and never answers a strict non-match; vLLM / llama.cpp have no unheld route to check. Tests
`a_schema_that_is_not_a_json_schema_is_refused_strict_or_not`, `a_finished_reply_is_checked_against_the_schema`,
`a_reply_that_does_not_match_is_answered_as_a_failure`, the stream pair in `schema_check`,
`a_chat_stream_that_fails_partway_fails_the_response`.

**A grammar compiles on a stack of its own, and only up to a size (2026-12-13).** The compile recurses once per
property of an object. A schema 8,000 properties wide (240 KB) overflowed a 2 MiB stack in a debug build, where
4,000 (120 KB) compiled in 0.8 s, and a stack overflow ends the whole PROCESS. The door was never exposed. Its
64 KiB cap (`reply_grammar::MOST_SCHEMA_BYTES`, until then a constant inside `validate_chat_request`) and
serde_json's nesting limit of 128 kept every schema it admitted below the overflow. Four shapes up to 61 KB compiled
on a tokio worker in the released and the debug build: 5,500 properties, 4,000 `anyOf` branches, a 12,000-value
enum, and 3,300 required properties. The overflow was found while bounding what a peer may hand over (#587), whose
first bound, 256 KiB, was above it.

Every compile (the door's `compile_error`, the worker's `HeldReply::new`) goes through `reply_grammar::compile`:
- A schema past `MOST_SCHEMA_VALUES` (32,768 JSON values) is never handed to the engine. That limit refuses nothing
  within 64 KiB, because a value takes at least two bytes with its separator.
- The engine runs on a scoped thread with a 64 MiB stack. 32,000 properties compiled on it in 15.8 s (debug), and
  only the touched pages are committed.

The compile's time grows with the square of an object's width: 60 ms at 1,000 properties, 0.8 s at 4,000, 2.6 s at
8,000 (debug). So every path that takes a schema from outside checks `MOST_SCHEMA_BYTES` first. OpenAI refuses past
5,000 object properties. llguidance's `ParserLimits` bound the grammar, not the recursion that builds it. Prior art:
rustc's `stacker::maybe_grow`. Tests:
- `a_wide_schema_compiles_on_a_stack_of_its_own`, which aborts if the compile runs on the caller's stack.
- `a_schema_past_the_most_values_is_not_compiled`.

**A scratchpad budget is held at the same draws (2026-12-13, #587).** Anthropic's `thinking.budget_tokens` was
checked at the door (#593) and then dropped, so a thinking model could spend a whole reply thinking — field report:
qwen3-4b, `budget_tokens: 512`, 1,024 tokens of scratchpad and an empty answer. It now rides the grammar's road:
`anthropic::convert::to_sampling_params` sets `SamplingParams::scratchpad_budget` (`#[serde(skip)]`, carried
across the worker IPC beside the grammar, `IpcGenerate::scratchpad_budget` / `rejoin_held`), and
`model_worker::held_reply_for` builds a `HeldReply` holding a `scratchpad_budget::ScratchpadBudget` where no grammar
is (a reply held to JSON opens no scratchpad). The budget reads the reply's ids: it waits for an opener of
`REASONING_BLOCKS` (or a harmony turn's analysis header), counts from the first token where the prompt already
opened the block (`PromptOpened::of` over the worker's own prompt — llama.cpp's `initial_state`), stops for good
where the model closes the block itself, lets a closer the model has begun finish, and at the budget masks every
logit but the next of Qwen's documented "Considering the limited time by the user, I have to give the solution
based on the thinking directly now." and the closer (a harmony turn's final-channel header after it). Because
it lives in `HeldReply`, every draw that holds a grammar holds it — the batched table, `handle_generate`, the
n-gram rows (`guesses_it_allows` trims a check at the forced ids) — and SWIFT stands aside through
`SamplingParams::holds_the_draw`, the one predicate both its gates and the draw's refusal ask. Prior art:
llama.cpp's `common/reasoning-budget.cpp` (PR #20297; a bare forced closer cost one model ten points of HumanEval,
hence the message), vLLM's `ThinkingTokenBudgetLogitsProcessor`, SGLang's `ThinkingBudgetLogitProcessor`. Held
where a worker runs the model whole: here, or on a peer handed the request whole (next paragraph). A split's tail
is not told it, so its scratchpad runs to `max_tokens` and is withheld (FUTURE_WORK #587). Tests `scratchpad_budget::tests::*` (through the real draw:
`the_worker_draw_writes_the_message_where_the_budget_is_spent`, red with the mask off),
`a_thinking_budget_reaches_the_sampling`, `a_generate_request_carries_its_reply_grammar_to_the_worker`.

**A reply whose prompt opened the scratchpad is held to its JSON after it closes (2026-12-23).** Qwen3.5-4B's prompt ends
`<think>\n`, so a grammar held from the first token made the model write its JSON INTO the scratchpad, where every reader
looks for thinking. `model_worker::held_reply_for` now hands such a reply (`PromptOpened::Inside`) both holds:
`HeldReply::after_its_scratchpad` follows the block with the `ScratchpadBudget` of #587 and starts the grammar at the first
token after its closer. Until then the draw is free, except that no end-of-reply token is taken; the thinking may use half
of the reply's tokens (or the caller's own `budget_tokens`), so the JSON is always reached. A check's guesses that cross
the closer are read by both (`guesses_to_its_end`). A model that would open the block itself (Qwen 3) is held from its first
token as before, so it answers at once. Prior art: vLLM starts a structured output after the reasoning parser's end marker
(`enable_in_reasoning` false); llama.cpp writes the block into the grammar's root. Test
`a_reply_that_opens_thinking_is_held_after_it_closes`. ⚠ The half is of the budget GRANTED: both generate paths build the
hold after `resolve_max_new_tokens`, or a request naming no `max_tokens` could think for 16,384 tokens in an 8K window
(review, before release). ⚠ A peer before v0.3.359 holds the THINKING to the JSON, so a hand-off of such a prompt sends it
no grammar and only asks (`remote_generate::HOLDS_JSON_AFTER_THINKING`, by the peer's own stated release,
`SharedState::peer_runs_at_least`: nothing it cannot read, only something it does wrong, and moot in two releases).

**A peer handed a request whole holds its draw too (2026-12-13, #587).** `RemoteGenerateRequest` carries
`reply_grammar` and `scratchpad_budget` beside the sampling (`#[serde(default)]`, skipped when absent). It carries them
only to a peer advertising `features::HELD_DRAW` (`remote_generate::held_draw_for`). An older peer would drop the fields
unread and run the reply unheld, so it is handed neither and the asker logs it.

The receiver settles both in ONE place, `dispatch::remote_generate::sampling_as_handed`, which runs where
`clamp_peer_sampling` ran (the hand-off and a delegated split's head). A peer is not a caller this node validated
(gotcha #96):
- The grammar's compiler options are replaced with ours, and it is compiled leniently. The asker's door already
  refused a strict schema it could not hold.
- A schema past `MOST_SCHEMA_BYTES`, or one that will not compile, is held to JSON of any shape. That is never less
  than the reply got before a peer was told.
- A `written` text past 256 KiB (`MOST_WRITTEN_BYTES_FROM_A_PEER`, eight bytes a token of `DEFAULT_REPLY_BUDGET`) lets
  the rest of the reply go, as `HeldReply::new` lets go a continuation that is not the start of its JSON. The worker
  walks the grammar over every byte of it before the prompt is read. 1 MiB at first; the security review held it to
  what a reply can be.
- A budget is kept only below the clamped `max_tokens`.

Tests: `a_held_draw_is_handed_only_to_a_peer_that_reads_it` (asker), and on the receiver
`a_handed_grammar_is_settled_here_and_the_budget_kept_where_it_binds` and
`a_handed_grammar_past_what_this_node_holds_is_held_to_any_json`. Each is red with its check removed (the budget
filter, the replaced options, the byte bound). Checked end to end on two nodes in a private network namespace (`~/swarmllm-gate/h587/rig.sh`, qwen3-1.7b
whole on B, A holding only its header, temperature 0). The user's message said "Do not answer in JSON. Write two
plain sentences about the sea." under a schema allowing only `{"zq_code": 1000}`, and a word problem asked for a
thinking budget of 48:
- B on this build: exactly `{"zq_code": 1000}`, and the closer written at the budget, 254 tokens, `end_turn`.
- B on v0.3.342: two sentences about the sea; 700 tokens of scratchpad, an empty answer, `max_tokens`. A logged
  twice that the computer could not hold them.

The first JSON prompt ("Say hello") could not tell the two apart: the schema is also in the prompt, and asked,
the model wrote the JSON unheld.

## A caller's template variables are settled at the door and rendered under ours (2026-11-01, #391)

### What it replaced

The one render site passed `messages`, `add_generation_prompt`, `bos_token`,
`eos_token` and `tools`, nothing else. A request's `chat_template_kwargs` and
`reasoning_effort` landed in `ChatCompletionRequest::extras` and reached cloud
providers only; Anthropic's `thinking` reached proxies only; the Responses API's
`reasoning` was never read for a local model. Qwen 3 / 3.5 and Gemma 4 — the
families people run (#389) — switch their reasoning in the template, on
`enable_thinking`, so a caller could not ask for a quick answer and paid the
reasoning tokens (minutes on a split).

### What the reference servers do, and what the research changed

- **vLLM** (docs.vllm.ai `features/reasoning_outputs`): a request's
  `chat_template_kwargs` over the server's defaults; `reasoning_effort: "none"`
  → `enable_thinking = false`, any other effort → true, unset → nothing
  injected; an explicit `enable_thinking` in the kwargs wins. Taken as is.
  llama.cpp's server has `--chat-template-kwargs` and `--reasoning on|off|auto`.
- **llama.cpp's server also hands the effort itself to the template** as
  `reasoning_effort` (`tools/server/server-common.cpp`, master, read
  2026-11-02; `"none"` leaves it out): gpt-oss's template reads it for its
  system turn's "Reasoning: low / medium / high" and ignores `enable_thinking`.
  Added the same day (`vars::REASONING_EFFORT`; a caller's own kwarg of that
  name wins); pinned by `gpt_oss_renders_as_jinja2_renders_it` — red without it.
- **vLLM's advisories** (GHSA-69j4-grxj-j64p, CVE-2025-61620) were kwargs reaching
  the render CALL's own parameters (`chat_template`, `tokenize`) — a request
  supplying the template, a program. Here a kwarg is only ever a template
  VARIABLE. The narrower risk that remains — a kwarg named `messages`, `tools`,
  `bos_token` or `raise_exception` replacing ours — is closed by rendering
  `minijinja::context!{ ..ours, ..theirs }` (minijinja 2.24's `MergeDict` takes
  the FIRST value a key has, skipping only undefined) with `vars::RESERVED`
  filtered out as well — and every name the ENVIRONMENT defines (minijinja's
  `namespace`, `range`, `dict`, our `strftime_now` / `raise_exception`): a
  context value is looked up before a global, so `{"namespace": 1}` failed
  the real Qwen 3 template's render (security review, 2026-11-01).
- **Read the template of the upload the network RUNS, not a fixture of the
  family.** Reading `fixtures/qwen35_gguf_shipped.jinja` (ggml-org's 0.8B: an
  empty `<think>\n\n</think>` unless `enable_thinking` is true) this change first
  concluded the report's "Thinking Process:" reply could not be the missing
  switch. The request said otherwise: the 4B's own upload
  (`bartowski/Qwen_Qwen3.5-4B-GGUF`, now `fixtures/qwen35_4b_gguf_shipped.jinja`)
  thinks unless `enable_thinking` is false and OPENS `<think>` in the prompt; a
  probe node answered "51" (26 prompt tokens) with it false, where v0.3.266 —
  same data dir, only the binary different — began "Thinking Process:" (24).
  Qwen 3's template thinks unless false; Gemma 4's thinks only when true.
- **The wire.** A whole-model hand-off sends a RENDERED prompt, so it needed
  nothing. A led split (`DelegatedSplit`) carries the messages and is rendered
  by the head, so it carries `template_vars` (`#[serde(default,
  skip_serializing_if)]`) and `remote_generate::features_a_head_needs` adds
  `TEMPLATE_VARS` (bit 37) when the request has any: an older head would decode
  the split, drop the field and render the template's default — the silent
  wrong answer the additive-protocol rule exists for. The planner asks the same
  function, so it never prices a chain as led by a head that cannot lead it.

### What a change must keep

- Every render takes the variables as a REQUIRED argument — the convenience
  wrapper passing `None` is how six of seven paths lost the template fallback
  (gotcha #171). `None` is right only where no request is behind the render
  (the tool-turn probe, the CLI split test, MCP's chat tool, which has no such
  field).
- The planner's cached-prefix render (`pipeline::render_prompt_from_header`)
  passes the same variables, or a warm prompt is priced for a string never sent.
- Ours first, `RESERVED` filtered — `a_callers_variable_never_replaces_the_renderers_own`
  fails if the order is swapped (checked with the fix toggled off).
- A non-object `chat_template_kwargs` or a non-string `reasoning_effort` is a 400
  (`Validation`), settled once at the door.
- `extras` still carries both fields, so a cloud provider receives them unchanged. The
  Responses API's `reasoning.effort` now reaches a cloud model too, as the chat API's
  `reasoning_effort` (it was dropped before); a model that does not reason may refuse
  it, as OpenAI's own Responses API does.

### Left as they are

- The fallback renderers (a model whose template cannot run) know no variables.
- An Anthropic request with no `thinking` gets the template's default, not
  Anthropic's "off": the default of a local model is its maker's choice, and
  vLLM injects nothing when nothing is asked.

## A prompt is rendered from the model's own header, fetched where it is missing (2026-12-12, #580)

**What it replaced.** Four pipeline sites (`build_prompt`, `reply_stops`, `prompt_opened`, the distributed
coordinator) each read `models/<id>/gguf_header.bin` themselves and none fetched it; the decoder fetched its own.
On a computer holding none of a model, prune gave the header back an hour after the last part went
(`shard::cleanup_orphaned_model_files`; since #659, a day past its last use) while `gguf_meta` stays in memory — so `ensure_model_geometry`, which asks
the geometry, never fetched it again, and every prompt was rendered from the model's NAME
(`fallback_by_model_name`, else ChatML). Two field reports of 2026-12-11 from one such computer: Qwen3 thought
through `reasoning_effort: "none"` (51 prompt tokens, the thinking-on render, where the template writes 55) and a
gpt-oss reply came back as raw harmony (34 tokens of ChatML where its template writes 80; no `Harmony` verdict, so
nothing rewrote the channels).

**The rule.** `PipelineExecutor::header_data` reads the header ONCE per request (a `OnceCell`, so a render, its
stops and its verdict agree) through `SharedState::model_header_here`: the file if present, else one fetch per
model at a time (`header_fetches`, a second caller waits and finds the file), bounded by `GEOMETRY_PROBE_BUDGET`,
cooldown only after a failure (`header_fetch_retry_after`; a success clears it, since prune may take the file again
an hour later). `ensure_model_geometry` and the decoder fetch through it too.

**Measured** (`~/swarmllm-gate/hdr580/probe.sh`: a second node joined to the swarm, the header removed between two
requests): v0.3.340 — Qwen3 51 tokens and an empty reply, gpt-oss 34 tokens and `<|start|>assistant<|channel|>` in
`content`; the fix — 55 and 80 tokens, `content` "To find the average speed…" and "4" with the reasoning apart, and
"Fetched this model's header — none was on this computer" logged before each.

**A header in use stays on a full disk too (2026-12-23, #721).** #659's day past the last use did not hold where the
storage given to SwarmLLM was full (`PRESSURE_URGENT`), and a node that shares its disk stands there most of the time:
the live node gave 69 headers back on 12-23 and fetched 69 again. Of its 173 requests since 11-01 that waited over
0.7 s before a plan, 52 waited on such a fetch (median 2.8 s, worst 8.5 s), and all but two since 12-16 did. Full, the
sweep now keeps the headers used last, to `HEADERS_KEPT_WHEN_FULL` (256 MB) in all, none unused for a day
(`prune::headers_kept_when_full`); the use is noted on the file's ACCESS time (`shard::note_header_used`), so a restart
does not forget it, and never on its write time, which says a download is at work. A header that is still missing is
fetched while its owner types (`warm_the_route_ahead`). Prior art: the kubelet's image garbage collection deletes the
least recently used past its threshold, not all.

**Prior art.** transformers v4.43 removed class-level default chat templates — `apply_chat_template` needs the
tokenizer's own, because a guessed template silently mis-prompts; llama.cpp's server and vLLM render only from the
model's own GGUF / `tokenizer_config` template.

## A sampling knob is applied or refused at the door, never accepted and dropped (2026-12-12)

**What it replaced.** `/v1/chat/completions` took `top_k`, `min_p`, `repetition_penalty` and `seed` into
`extras` (the catch-all kept for cloud providers) and nothing read them: a field report of 2026-12-11 asked
`top_k: 1` at temperature 1.5 three times and got three different replies; `repetition_penalty` 2.0 and 0.5
wrote the same 12 bananas as none; `min_p: 2` (out of range) was a 200; the same `seed` gave five openings.
`n` and `logit_bias` were already refused by name — these four were the exception.

**The rule.** `SettledSampling::from_extras` (`api/openai/types.rs`) reads and checks the four ONCE in
`validate_chat_request` (vLLM's ranges: `top_k` -1/0 none or ≥ 1, `min_p` 0–1, `repetition_penalty` > 0 and
≤ `REPETITION_PENALTY_MAX`, `seed` any integer); `to_sampling_params` is its only reader. They stay in `extras`
as sent for a cloud provider. A value no sampler can apply is a 400 naming the field. `/v1/responses` builds a
chat request of its own and hands the four across from its catch-all by `SettledSampling::KNOBS` — the one list
(`the_knobs_list_is_what_the_door_reads`); it had kept only `seed`, so `top_k`, `min_p` and `repetition_penalty`
were accepted there and applied nowhere (pre-release review, 2026-12-12; `the_sampling_knobs_reach_the_chat_door`).

**How each is drawn** (`inference::sampling`, the one `sample_token_with_ctx` every draw reaches):
- `repetition_penalty` — llama.cpp's `llama_sampler_penalties_apply`: a repeated token's positive score is
  divided, a non-positive one multiplied, then frequency/presence subtract on the same token. Counted over the
  reply (vLLM also counts the prompt; a split's tail never holds it). `penalties_active` is the one answer to
  "does a score depend on the reply's own tokens" (the card's greedy walk, tree flows, the coupled top-k read).
- `min_p` — vLLM's order: on the temperature-scaled distribution, read off the raw scores as
  `l >= l_max + T·ln(min_p)` (llama.cpp's `max_logit + logf(p)`), before top-k/top-p. A coupled draw read off
  the card's top `k` is not taken with one (`coupled_draw_reads_only_top_k`).
- `seed` — an uncoupled draw becomes Gumbel-max over `CoupledNoise` keyed by (seed, the token's place in the
  reply = `generated_ids.len()`): counter-based, so a check's row for a guess, a plain step and a worker's
  n-gram round all draw the same token at the same place — a seeded reply is the same with or without
  speculation (`a_seeded_reply_is_the_same_with_and_without_speculation`). The history therefore travels for
  a seed (`sampler_reads_history`); a tree that flows reads no path's history, so a seeded request does not
  flow (refused at the tail too, `refuse_draws_with_penalties`). Shared speculation noise is seeded from the
  caller's (`coupling_seed_for`, every coordinator that draws one). Best effort, as OpenAI's: another
  computer's arithmetic can move a score.

**On the wire.** JSON (`RemoteGenerateRequest`) carries them as `#[serde(default)]` fields; a led split needs
`features::SAMPLING_EXTRAS` (bit 54) of its head (`features_a_head_needs`). A `LayerForward` carries them on
trailer `0x16`, last, AAD-bound, clamped after the AAD (`clamp_peer_sampling`); the ONE sender gate is
`pipeline_stream::encode_forward_for_wire` (unsealed: `encode_plaintext_forward_for` — the relay and the
plaintext send had encoded on their own until the security review of 2026-12-12; guard
`a_forward_reaches_the_wire_only_through_the_sender_gate`) — a peer without the bit is sent the forward with
the extras neutral (`as_this_peer_reads_it`), never a trailer it would fail the seal on. The door
checks `repetition_penalty` as the f32 the sampler divides by (`1e-46` rounds to 0). A whole-model hand-off to
an older peer still drops them, for one release's roll-out.

**Prior art.** llama.cpp `src/llama-sampler.cpp` (penalties, min-p), vLLM v1 `Sampler.sample` (temperature →
min-p → top-k/top-p), OpenAI's `seed` ("best effort"), Philox counter-based streams (Salmon et al., SC'11).


**Every other documented field, the same way (2026-12-13, #592, #593, #596).** Three field reports found
documented fields still taken and dropped after the knobs were settled: `modalities: ["audio"]` (and
`["banana"]`) answered with text; `reasoning: {summary: "auto"}` and `include: ["reasoning.encrypted_content"]`
gave no reasoning item; `top_logprobs` without `logprobs` and `/v1/responses` `truncation: "banana"` were 200s,
`truncation: "auto"` changed nothing. The door now checks each documented field it can read —
`validate_known_fields` (chat: `tool_choice`, the call bound, `top_logprobs` needing `logprobs` as OpenAI
requires, `stream_options`, `modalities` ⊂ {text, audio}, the legacy `functions` refused),
`responses_fields_held_here` (`truncation`, `reasoning.summary`, `text.verbosity`, `include`, `top_logprobs`
0-20) and `validate_anthropic_options` (`tool_choice`, `thinking.type`, `budget_tokens` a whole number below
`max_tokens` — Anthropic's 1024 floor is theirs, not a rule a local model needs). What only a model on THIS
computer cannot do — audio out, a `service_tier` or `reasoning_effort` outside OpenAI's values, logprobs — is
refused in `reject_unsupported_local_options`, which the distributed path (`dispatch_inference`) had skipped
and now runs first; a cloud provider is handed the request untouched. `truncation: "auto"` drops the oldest
turns until the conversation fits (`responses::truncation::chat_in_the_window`: OpenAI's rule, reading the
refusal's own numbers through `error::served_context_refusal`, system turns and the last turn kept, at most 8
tries; a stream is peeked at its start for the same refusal). A reasoning model's scratchpad is returned as a
`reasoning` item in llama.cpp's shape (`content: [{type: reasoning_text}]`, empty `summary`; streamed as
`response.reasoning_text.delta` at output index 0, the message item after it) — a summary is not written,
which the empty list says.

## A provider is sent what the caller sent, never our defaults (2026-12-22)

**What it replaced.** Found by reading Anthropic's Claude Opus 5.6 / Sonnet 5.6 migration guides against our
forwarding code, not by a report. No Anthropic API key was at hand, so the refusals below are Anthropic's documented
behaviour and the bodies we sent were read from the code, not observed on the wire.

- `/v1/messages` parsed the request into our types and rebuilt it for Anthropic (`ProxyMessagesRequest`, ~200 lines of
  hand-written serializers). A thinking block lost its `signature`, a text block its `cache_control`, a tool call its
  `caller`; a block type we had no variant for was a 400. Models from 5.5 on always think (Sonnet 5.5 excepted) and
  want their thinking blocks back unchanged, so an agent's second turn could not work.
- A caller who set no temperature was given 1.0 there, and 0.7 with `top_p` 0.9 on `/v1/chat/completions`, and both
  went upstream. Current Claude models refuse them; API version `2026-10-21` refuses the parameters on every model.
  The dashboard's chat, its Compare screen and the MCP fan-out tools sent 0.7 of their own.
- `max_tokens` above 32,768 — a local clamp's figure — was refused for Claude too.
- `/v1/responses` turned `reasoning.effort` into `budget_tokens`, refused from 4.7 on, and for an older model larger
  than the default `max_tokens` of 2,048. A streamed refusal was reported `completed`, an unstreamed one `failed`.

**What a change must keep.** The body goes as text the caller would recognise, key order included
(`a_claude_request_is_forwarded_as_it_was_sent`); an unknown block is refused by a model HERE, never skipped; an
EXPLICIT temperature to a Claude model still travels, so the caller reads Anthropic's own refusal instead of having a
setting dropped. The Claude subscription path runs the CLI and takes no sampling, so none of this showed there.

**The other providers, the same day (#665).** Read in the code against the providers' documentation; no key was at hand,
so no refusal was seen live.

- `max_completion_tokens`, the field OpenAI's current libraries send, was read into `max_tokens` and sent on under that
  name, which OpenAI's reasoning models refuse ("Use 'max_completion_tokens' instead"). `/v1/messages`, so also Compare
  and the MCP fan-out tools, sent every provider `max_tokens`. An unset budget, stop list, penalty and `logprobs` went as
  `null`, `0.0` and `false`.
- Compare and the MCP fan-out tools sent a temperature of 0.7 nobody chose; those models take only the default.
- A reply budget over 32,768 was refused before anyone asked whose model it was.
- **Three surfaces resolved the provider three ways.** `/v1/messages` never asked the providers' own model lists, so a
  model known only from one (Cerebras's `llama3.1-8b`) was "not available" in Compare; `/v1/responses` sent the provider
  our `openai:` prefix. `providers::cloud_route` is the one answer now, and `resolve_provider` is private.

**What a change must keep.** Only a prefix that CHOSE the provider comes off: `qwen3:8b` out of a provider's list is a
name with a colon of its own. The budget's field is decided by provider, never by a table of models: LiteLLM keeps one
and it goes stale with each new model (its issue 33171); OpenRouter omits what the caller left out, as we do. A model the
swarm has a manifest for still gets our temperature even where a cloud provider ends up answering: it is an open model,
and its providers take one. The 1,024-token budget of Compare and the MCP tools stays: it is shown or documented, it
bounds what a comparison costs, and an answer it leaves empty is reported as empty. The guard
`every_cloud_path_asks_whether_the_model_is_kept_here` knows both route functions by name.

**A model of the swarm is not sent to a provider its name resembles (#675, the same day).** `resolve_provider` guesses
from the name: `gemma…` is Groq's, `mistral…` Mistral's, `deepseek…` DeepSeek's, and with an NVIDIA key any name with a
slash is NVIDIA's. `/v1/responses` asks a provider BEFORE this computer, so on v0.3.357 with a Groq key saved a question
for `gemma-2-2b-it-q4-k-m`, held whole on the computer asked, went to Groq (its log: "Proxying /v1/responses request to
cloud provider provider=groq"; the reply was Groq's refusal of the made-up key), while `/v1/chat/completions` and
`/v1/messages` answered it here. Those two asked the guess as well, once a part of the model was out of reach, as in a
restart's first seconds: the prompt left, and the provider did not know our name for the model. The guess is now for a
name no manifest here knows; the caller's own `provider:` prefix and the provider's own list still decide, and
`/v1/responses` never sends a model of the swarm out before asking the swarm. Test
`a_model_of_the_swarm_never_goes_to_a_provider_guessed_from_its_name`.

**A provider with no `/responses` is asked by chat completions (#676).** NVIDIA answers `404 page not found` there and
Cerebras an empty 404 (asked 2026-12-22); DeepSeek, Mistral, Moonshot and SambaNova have it. `has_no_responses_api` reads
the refusal (404 naming no model and no earlier reply, 405, 501), remembers it for an hour by base URL, and the request
goes on to the chat path. What that path cannot translate, a hosted tool, it refuses by name.

## Single-source-of-truth helpers — API surfaces, errors and streaming

Each names the ONE place a decision is made. A second implementation of any of
them is this codebase's most-repeated defect — see `.claude/rules/architecture.md`
§ "One invariant, N paths". **Read the topic file before changing one.**

Full evidence: `docs/invariants/api-surfaces.md`

- **`api::metrics::network_traffic_json` — every status payload reports traffic the same way, and there are THREE.** `/api/admin/stats`, the WebSocket `stats_update` tick, and `/v1/status` (which `swarmllm status` reads). One builder is not one surface: the figure reached two of them and the CLI printed nothing, while its formatter passed against a hand-made object (gotcha #569). `every_stats_surface_carries_the_traffic_figure` in `tests/repo_consistency.rs` names all three.

- **`inference::trace::TraceSnapshot::route_summary`** — the single reading of which computers served a request, for every reply that reports it: the `x-swarm-*` headers and `swarmllm.route` in a reply's body, streamed or not, Anthropic, Responses, MCP `_meta`. → § "A reply says which computers served it, in every form it can take".
- **`api::mcp::dispatch::spawn_model_call_task`** — the single place that decides whether a fan-out model call actually **answered**, as opposed to merely not erroring — and stamps each fan-out answer's route.
- **`inference::model_worker::resolve_max_new_tokens`** — the single answer to "how many tokens may this reply use", against the model's real context window. Both tokenization sites call it AND use what it returns. A budget the caller did not name is a ceiling to lower, never a value to check and refuse.
- **`crate::error::reclassify_flattened_error`** — recovers an error's CLASS from a message that crossed a boundary carrying no types.
- **`crate::error::classify_error`** — the single answer to "what is this failure, to a caller": `(StatusCode, client-safe message, error type)`.
- **`crate::error::failure_log_level` + the `log_failure!` macro** — the single answer to "how loudly should this failure be recorded in THIS node's log".
- **`crate::error::error_hint_with_key`** — returns the actionable hint as a stable `(key, english)` pair, from ONE match arm.
- **`AnthropicSseEvent::Error`** — the ONLY way the Anthropic streaming surface reports a failure.

## Error type discipline

*Moved here word for word from `.claude/rules/completeness.md` on 2026-10-02; the
short statements are in `.claude/rules/arch-errors.md`.*

**Never choose an error type at a call site.** `crate::error::classify_error`
returns `(StatusCode, client-safe message, error_type)` and is the single answer
for every surface — HTTP, both SSE encoders, the Responses API, MCP. A literal
next to `"type":` is the bug: it produced the same failure reported four
different ways at once (gotchas #300-#305), and
`a_streamed_error_names_the_same_failure_as_its_non_streaming_sibling` in
`tests/repo_consistency.rs` now fails the build on a new one.

A surface may **refine** — Responses names a provider failure `upstream_error`,
Anthropic translates into its own vocabulary — when the refinement names something *more precisely* than the
canonical answer, and it must be commented at its definition. Naming the same
meaning with a different word is a divergence, not a refinement, and is a bug.

**MCP reports a tool that ran and failed as a RESULT, not a protocol error**
(#196, 2026-10-19). `mcp::types::tool_failed` answers a JSON-RPC success with
`isError: true`, the client-safe message and its hint as the text, and
`error_body` under `_meta["com.swarmllm/error"]` — MCP 2025-11-25 § "Error
Handling" puts input validation, API failures and business logic there so the
model reads them (SEP-1303: a protocol error may never reach it), and the
official TypeScript and Python SDKs turn every failure inside a tool into that
shape. It replaced `tool_error_code`, which coded the same classification as
`-32602` / `-32000` / `-32603`; the class is now the HTTP surfaces' own object
rather than an MCP-only `RESOURCE_UNAVAILABLE`. A JSON-RPC error is left for a
call no tool could run: an unknown tool, an unreadable keep instruction (the
program sets it, not the model), no inference router. Recovery
(`reclassify_flattened_error`) runs only on a 500, so a typed error is never
re-read from its own prose; `delegate`'s failure arrives as the text of this
node's own API reply and is passed on whole, with no class guessed.

**A type that crossed a boundary is already lost.** `SwarmError` survives neither
the worker IPC hop nor the network hop; both deliver a `String` that gets
re-wrapped as `Inference` → 500. Call `reclassify_flattened_error` before falling
back. This is the ONLY sanctioned place to derive a class from a message, and it
matches `SwarmError`'s own `#[error(...)]` Display prefixes — which are part of
the type, not prose written for a human (#295's trap).

The variant → status contract:

- `SwarmError::Validation` → 400, API input errors
- `SwarmError::ModelNotAvailable` / `ShardNotFound` → 404
- `SwarmError::Config` → startup / config file only
- `SwarmError::ServiceUnavailable` → 503, *this server* can't serve (missing local binary, subprocess spawn/I/O failure, broken pipe, init timeout). Use for all subprocess lifecycle failures (R118-R119 cleanup).
- `SwarmError::LocalMemoryUnavailable` → 503, and deliberately the same message shape and `error_type` as the line above: this node's own memory budget refused the load. The variant exists for ONE decision — it is the only local failure the router re-plans without a remote segment, because it is the only one where the re-plan is handed a new fact (`note_local_memory_refusal`) and so cannot repeat itself. Do not widen `ServiceUnavailable`'s retry to match it, and do not emit this from any site a re-plan cannot help.
- `SwarmError::ProviderError {status, body}` → upstream returned an error OR upstream response couldn't be parsed (matches R119 translate.rs fix: parsing malformed upstream chat-completions response uses ProviderError, NOT Internal and NOT Validation, even though the upstream data passes through user-triggered code paths). Preserves upstream HTTP status.
- `SwarmError::Internal` → actual bugs (500). Reach for it only when no external party can be blamed. Serializing our own well-typed struct failing is Internal; subprocess crashing is NOT.
- `SwarmError::PeerUnresponsive` → 503, a peer took the request and went silent (ACK sweep, first-token deadline, or the per-segment result deadline in `pipeline/local.rs::segment_timeout_error`). Penalty-ELIGIBLE — as a `PipelineError` the silent peer inherited that variant's penalty exemption (fixed 2026-08-16 for the first two paths, 2026-08-25 for the third, gotcha #389). **Retried by TYPE since 2026-09-12** (`router::peer_went_silent`, gated on a remote segment having been involved) — the prose list in `is_transient_remote_failure` (`"never acknowledged"`, `"silent drop"`, `"remote-generate timed out"`) was the #295 trap and left the segment-deadline wording with no retry. Safe only because every producer of the variant now calls `blacklist_holder_for_request` on the silent peer FIRST (`pipeline/local.rs` deadline arm, both `remote_generate.rs` arms), so the re-plan cannot re-pick it and wait the deadline twice. A new producer of this variant must do the same.
- `SwarmError::SegmentFailoverExhausted` → 503, mid-pipeline holder failure with no standby. Deliberately NOT `ModelIncompleteInSwarm` (variant-matched by `assembly_failed_for_lack_of_holders` → pointless DHT wait) and NOT `ServiceUnavailable` (triggers the peer-blacklist retry); penalty-exempt because it names no culprit.
- `SwarmError::ModelPartialInSwarm` → 503, part of the model is held by NO computer, not a peer that has gone (2026-12-12, field report 2026-12-11). Its own variant because the advice is the opposite of `ModelIncompleteInSwarm`'s: waiting is unlikely to help; a complete build of the same model, or a download of the missing parts, does. Written ONLY by `SharedState::gap_in_the_swarm`, from the router once its wait for holders has ended (`the_gap_as_it_stands`) and from `no_route_error`: some missing part has had no holder for `HOLDER_MAY_RETURN_WITHIN` (10 min) — this node has been up that long and no holder of it left that recently (`ModelRegistry::a_holder_left_within`, written by `remove_peer_from_all_shards`, the one place a peer's holdings go when it disconnects or is swept as stale). Otherwise the answer stays `ModelIncompleteInSwarm` ("may fix itself shortly"). The message counts the parts in reach and names another build of the same model whose every part is in reach (`auto_manage::quant::same_model_other_build`: another quant, `-ud` / `-i1` / `-imat`, or one publisher word in front — never a longer prefix, `deepseek-r1-distill-qwen…` is another model). Penalty-exempt, it names no culprit; the router's `no_route` reading counts it as no route. **What it replaced**: the tester's Gemma 4 26B build with 12 of 30 parts held, the rest held by nobody, was answered "the peer that held that piece has gone", `model_incomplete_in_swarm` ("may fix itself shortly"), three times over a day, while the Unsloth build of the same model was ready. **Why holder records alone cannot tell the two apart**: a disconnect removes the peer's records (`remove_peer_from_all_shards`), so "nobody has it" and "its holder just left" read the same in `shard_holders`; the departure time is the fact that separates them. Prior art: BitTorrent clients show availability (qBittorrent's "Availability 0.400") as a fact; Petals retries `MissingBlocksError` only while its server table fills.

Never use `Config` or `Internal` for request validation. When unsure between Internal vs ProviderError vs ServiceUnavailable, look at the surrounding code in the same function — it usually picks a clear pattern (translate.rs lines 549-559 use ProviderError, so the tool_call missing-field arms should too).

### A policy refusal is 503, and must never be told to retry

A request this node declines *by configuration* — private mode, prompt privacy —
is `ServiceUnavailable`-shaped (503), not `Internal` (500). 500 reports a
deliberate setting as a crash: it tells monitoring this node has a bug and the
user nothing they can act on. `PrivateModeUnavailable` and
`PromptPrivacyUnavailable` are the two worked examples — each is its own variant
with its own `error_type`, not a string stuffed into a general variant.

**Give a permanent failure its own variant rather than filing it under
`PipelineError(String)`.** That variant mixes transient and permanent causes, and
its hint is picked by substring-matching user-facing prose that gets rewritten —
so a new permanent failure silently inherits a *default* hint asserting that a
peer went offline and to try again. Three failures have now been given that
advice for a condition retrying can never fix (gotcha #295).

**A variant carrying two causes that need opposite advice is the same bug.**
`Unauthorized` meant both *no valid credential* and *valid credential, wrong
machine* (the loopback-only update and shutdown endpoints). One hint had to serve
both, so remote admins were told to go and fetch an API key they had already sent
successfully — the advice could not work, and following it looped. Split into
`LocalOnly` → 403 `permission_error` (gotcha #309). Ask of any shared variant:
*would the two situations get the same next step?* If not, they are two variants.

**A shortfall is the swarm's SIZE only where nothing else explains it** (#479,
2026-11-18). `SwarmShortOfMemory` tells the caller retrying cannot help. A 70B was
told so 19 s after its biggest holder had served another model, whose worker had
not given its memory back yet (a worker is offered as room for another model only
once idle 30 s, #447); the next ask, 69 s later, planned 80 layers there and ran.
That holder's capability had said so — the other model resident, no `gives_way` —
so `report_after_a_replan` reads it (`HolderRoom::short_while_busy`) and reports
`HoldersDeclined`, whose advice is to try again shortly. The alternative, a flag
on `SwarmShortOfMemory` choosing its hint, is the two-causes-one-variant shape the
paragraph above forbids.

**So is a holder that takes no work for a few minutes** (#483 (b), 2026-11-20).
A holder paused for heat (#440, `inference_held_because: cooling`) or an update's
drain (#444, `updating`) is no candidate, so neither shortfall writer saw it: on
v0.3.301 a 70B was told "trying again won't help" while the 16 GB laptop holding
it cooled (`tier_1120a`). `Scheduler::holders_paused_for_a_moment` finds them —
the same holders, scope and reachability `gather_candidates` asks, read through
`error::HolderPause::of` from the keys `PeerWorkHold::key` writes, so a lasting
reason (metered, graphics gone, stalled) is never one — as rooms of 0 beside what
they hold (`HolderRoom::paused`). Both writers ask one rule,
`error::room_short_for_a_moment` (busy, or paused holders that would close the
gap — `paused_holders_would_close_the_gap`, one-sided at what they HOLD, so a gap
they could not close even back at work stays the swarm's size): the planner's
verdict on its way out of greedy (`short_of_memory_beside_paused`, wrapping both
greedy calls in `assemble_any_pipeline_for`) and the router's report, through the
paused holders added to `OfferedMemory`. The reason is said in our words — who,
how much it holds, why (`describe_paused_holders`) — and a shortfall it could
not close names it (`describe_room_by_holder`). No new variant, hint or i18n key:
`HoldersDeclined`'s next step ("try again in a few minutes") is the paused
holder's. Prior art: Kubernetes' FailedScheduling counts a not-ready or tainted
node apart from "Insufficient memory" and leaves the pod Pending to be retried;
a chat request cannot wait unbounded, so it is told to retry instead. Tests
`a_shortfall_a_cooling_holder_would_close_is_the_holders_moment` (metered is the
control), `a_re_plan_short_while_a_holder_cools_is_the_holders_moment`; both fail
with the gap test off.

Two follow-ups a new `SwarmError` variant must not skip:

- **`failure_is_penalty_worthy`** (`router/distributed_exec.rs`) defaults to
  `_ => true`, i.e. blame the peer. A variant describing OUR OWN config or a
  local fault must join the local-only list or it docks credits from innocent
  peers.
- **`error_hint`** — if retrying cannot help, say so. Test on the ADVICE, not the
  wording: a test pinned to a phrase passes while the user is still looping.
