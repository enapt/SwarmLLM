# OpenAI-Compatible API

SwarmLLM provides a drop-in replacement for the OpenAI API. All endpoints require Bearer token authentication.

## POST /v1/chat/completions

Chat completions with streaming support.

```bash
curl http://localhost:8800/v1/chat/completions \
  -H "Authorization: Bearer YOUR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen2.5-coder-7b",
    "messages": [
      {"role": "system", "content": "You are a helpful assistant."},
      {"role": "user", "content": "What is Rust?"}
    ],
    "stream": true,
    "max_tokens": 512,
    "temperature": 0.7
  }'
```

### Request Body

| Field | Type | Required | Default | Description |
|---|---|---|---|---|
| `model` | string | yes | — | Model name, or `"auto"`: the `inference.default_model` setting if set, else the model `auto` answered with in the last 30 minutes, else the most capable one that would answer quickly now, one this node holds completely before the network's |
| `messages` | array | yes | — | Chat messages (`role` + `content`). Roles: `system`, `user`, `assistant`, `tool` |
| `stream` | boolean | no | `false` | Enable SSE streaming |
| `max_tokens` | integer | no | what the model's context window leaves, up to `32768` | Max tokens to generate. A value you send is honoured exactly or refused with the budget that fits; outside 1–32768 it is refused (400), never clamped. A cloud model has its provider's own limit, and OpenAI's are sent it as `max_completion_tokens` |
| `temperature` | float | no | `0.7` | Sampling temperature (0.0-2.0) |
| `top_p` | float | no | `0.9` | Nucleus sampling threshold |
| `stop` | string or array | no | — | Stop sequence(s), 1–256 chars each, max 16 |
| `frequency_penalty` | float | no | `0.0` | Frequency penalty (-2.0 to 2.0) |
| `presence_penalty` | float | no | `0.0` | Presence penalty (-2.0 to 2.0) |
| `top_k` | integer | no | `40` | Draw only among the `k` likeliest tokens; `-1` or `0` for no limit (vLLM's convention). `top_k: 1` is a greedy reply at any temperature. Any other value is refused (400) |
| `min_p` | float | no | `0.0` | vLLM's min-p (0–1): a token is drawn only if its probability, at the request's temperature, is at least this share of the likeliest token's |
| `repetition_penalty` | float | no | `1.0` | vLLM's / Hugging Face's repetition penalty (above 0, at most 10): a token already in the reply has its score divided by it (multiplied where negative). Counted over the reply, as the frequency and presence penalties are; vLLM also counts the prompt |
| `tools` | array | no | — | Tool/function definitions for function calling. A local model's arguments come back with the types the tool's schema names: a number or a list it wrote as a string is read as one wherever the schema allows no string |
| `tool_choice` | string or object | no | — | `"none"`, `"auto"`, `"required"`, or `{"type":"function","function":{"name":"..."}}`. `"none"` is honoured for a local model by not describing its tools at all. Naming a function restricts the model to it: only that tool is described, and where one computer runs the whole model the reply is held to a call to it, with arguments that match its schema. `"required"` is held the same way to any of the tools. A model split across computers is asked for the call; a call to a different tool is then refused with a 422. An unknown name or value is refused (400) by name |
| `parallel_tool_calls` | boolean | no | — | `false` keeps at most one tool call in a reply. Sent without `tools`, refused (400) |
| `max_tool_calls` | integer | no | — | The most tool calls a reply keeps |
| `logprobs` | boolean | no | `false` | Log probabilities per output token. **Cloud models only** — a request for these against a model running locally is refused with a 400 explaining why, rather than answered without them |
| `top_logprobs` | integer | no | — | Number of top log probabilities per token (0-20, requires `logprobs: true`). Cloud models only, as above |
| `session_id` | string | no | — | Reuse KV-cache from a previous request |
| `max_completion_tokens` | integer | no | — | Same as `max_tokens` (the spelling current OpenAI SDKs send) |
| `n` | integer | no | `1` | Only `1`: one completion per request; a larger value is refused (400) |
| `logit_bias` | object | no | — | Not supported; a non-empty value is refused (400) rather than ignored |
| `response_format` | object | no | — | `{"type": "json_object"}` or `{"type": "json_schema", …}`. Where this node runs the whole model, every token is held to it: the reply is JSON (matching the schema), written on one line with `", "` and `": "`. A schema with `strict: true` that cannot be enforced is refused (400); without `strict`, keywords the engine does not support are not enforced, and a schema it cannot read at all holds the reply to JSON of any shape. A model handed whole to another computer on a current release is held to it there the same way. A model split across computers is only asked for it in the prompt, and its reply is checked on the way out: one that breaks a `strict` schema is answered as a failure (500, or a failure frame at the end of a stream), never as a success. A schema that is not valid JSON Schema is refused (400), `strict` or not. A reply cut short by `max_tokens` is unfinished JSON (`finish_reason: "length"`), so ask for JSON in the prompt too, as OpenAI requires for `json_object`: a model never told may write its whole answer into one string value |
| `stream_options` | object | no | — | `{"include_usage": true}` adds a last chunk with `usage` and empty `choices` |
| `seed` | integer | no | — | The same seed, prompt and settings write the same reply when the same computers serve it — with or without speculation. Best effort, as OpenAI's own `seed` is: a different route can change a score. Forwarded to cloud providers as sent |
| `lora_adapter` | string | no | — | The id of an adapter registered on this computer (`POST /api/admin/adapters`). The reply is computed on this computer alone, so it must hold the whole model; a 400 says why when it cannot be used (not registered, model not whole here, or made for a different model) |

### Response (non-streaming)

```json
{
  "id": "chatcmpl-abc123",
  "object": "chat.completion",
  "model": "qwen2.5-coder-7b",
  "choices": [{
    "index": 0,
    "message": {"role": "assistant", "content": "Rust is a systems programming language..."},
    "finish_reason": "stop",
    "logprobs": null
  }],
  "usage": {
    "prompt_tokens": 15,
    "completion_tokens": 42,
    "total_tokens": 57,
    "prompt_tokens_details": {"cached_tokens": 0}
  }
}
```

`cached_tokens` is how much of the prompt was still in memory from an earlier turn and was
not read again. It is left out where the computer that wrote the reply did not say.

### Response with logprobs

When `logprobs: true` and `top_logprobs: 3`:

```json
{
  "choices": [{
    "message": {"role": "assistant", "content": "Hello"},
    "finish_reason": "stop",
    "logprobs": {
      "content": [{
        "token": "Hello",
        "logprob": -0.234,
        "bytes": null,
        "top_logprobs": [
          {"token": "Hello", "logprob": -0.234, "bytes": null},
          {"token": "Hi", "logprob": -1.456, "bytes": null},
          {"token": "Hey", "logprob": -2.012, "bytes": null}
        ]
      }]
    }
  }]
}
```

### Response with tool_calls

When the model calls a tool, `finish_reason` is `"tool_calls"` and `content` is null:

```json
{
  "choices": [{
    "message": {
      "role": "assistant",
      "content": null,
      "tool_calls": [{
        "id": "call_abc123",
        "type": "function",
        "function": {
          "name": "get_weather",
          "arguments": "{\"location\":\"NYC\"}"
        }
      }]
    },
    "finish_reason": "tool_calls"
  }]
}
```

### Streaming (SSE)

When `stream: true`, responses arrive as Server-Sent Events:

```
data: {"id":"chatcmpl-abc123","choices":[{"delta":{"content":"Rust"},"index":0}]}

data: {"id":"chatcmpl-abc123","choices":[{"delta":{"content":" is"},"index":0}]}

data: [DONE]
```

A request refused before the model writes anything (a prompt longer than the
model serves, a model nobody runs) gets a real HTTP error, with the same status
and body as the same request without `stream`: the node waits for the first
word, at most 15 seconds, before it opens the stream. A reply that has started,
or is still on its way after 15 seconds, streams, and a failure after that point
arrives inside the stream.

## GET /v1/models

List available models: those loaded on this computer, and those every part of which is held by a computer this one is connected to. A model whose parts are held only by computers this one has heard of but not reached is left out until it reaches one; a request for it is still tried, and says which part no computer in reach holds.

```bash
curl http://localhost:8800/v1/models \
  -H "Authorization: Bearer YOUR_API_KEY"
```

```json
{
  "object": "list",
  "data": [
    {
      "id": "qwen2.5-coder-7b-instruct-q4-k-m",
      "object": "model",
      "created": 1756000000,
      "owned_by": "local",
      "max_model_len": 32768,
      "context_length": 32768,
      "architecture": {
        "input_modalities": ["text"],
        "output_modalities": ["text"]
      }
    }
  ]
}
```

`architecture.input_modalities` includes `image` for a model that answers a
picture sent to it now: a computer in reach holds the part that reads pictures,
or this computer downloads that part for the first picture (the request waits
while it does). A picture sent to any other model is refused before the model
runs: 503 where nobody in reach holds the part, 400 where the model answers
text only.

`owned_by` says where the model's parts sit: `local` (every part is on this
computer), `hybrid` (some parts here, some on peers) or `network`. It does
**not** say where a request runs. A `local` model that this computer's
graphics card cannot hold whole may still be run with peers' help, and peers
then compute on the model's working data for the layers they run. They are not
handed the prompt as text, but that data can be turned back into much of it
([Security > Start and finish on this computer](../architecture/security.md#start-and-finish-on-this-computer-boomerang)).
To keep one model's requests on this computer, turn on **Keep on this
computer** in the model's ⚙ panel on the Dashboard (or
`PUT /api/admin/models/{id}/keep-on-this-computer` with `{"enabled": true}`):
no other computer, in the swarm or a cloud provider, is then handed anything of
those requests, and one this computer cannot run alone is refused with
`kept_on_this_computer_error` (503) instead of being sent out. To keep every
request on your own computers, use a private pool with
`private_mode = true` and `private_mode_allow_lan = false`
([Joining the network > Private Networks](../getting-started/joining-network.md#private-networks)).

Every reply says which computers answered it. A reply that is not streamed
carries the `x-swarm-route`, `x-swarm-segments`, `x-swarm-peers` (how many
OTHER computers took part), `x-swarm-nodes` and, where they declared one,
`x-swarm-regions` headers. The same facts are in the reply itself, as
`"swarmllm": {"route": {"route": "distributed", "segments": 2, "peers": 1,
"nodes": ["0718d8b9", "96842635"], "attempts": 1, "all_nodes": ["0718d8b9",
"96842635"], "all_peers": 1}}`: in the body of a chat completion or an
Anthropic reply, in the last chunk of a streamed chat completion (the one with
`finish_reason`), in a streamed Anthropic reply's `message_delta`, and in the
response object of `/v1/responses` (also when it is streamed, run in the
background or read back later). A streamed reply has no route headers — they are
sent before the route exists — so read it there. An MCP tool that asks one model
puts it in the result's `_meta["com.swarmllm/route"]`; `compare`, `research` and
`batch_prompts` give each model's result its own `route`. A reply a cloud
provider wrote carries none.

`route`, `segments`, `peers` and `nodes` describe the computers the reply
finished on. When a computer failed or refused part-way and the request was
planned again (or its reply carried on elsewhere), the computers it was sent to
first saw it too — so `all_nodes` and `all_peers` name every computer any
attempt reached, this one included, and `attempts` says how many plans it took
(headers `x-swarm-all-nodes`, `x-swarm-all-peers`, `x-swarm-attempts`). A reply
that says `local` with `all_peers` above 0 was answered here after another
computer had been handed it. The dashboard's chat says so beside the route, as
"tried 1 other computer first".

To keep a single request on this computer, whatever the model's setting, send
the header `X-SwarmLLM-Keep-On-This-Computer: true`, or put
`"swarmllm": {"keep_on_this_computer": true}` in the body of
`/v1/chat/completions`, `/v1/messages` or `/v1/responses`. An MCP tool call
takes `"_meta": {"com.swarmllm/keep_on_this_computer": true}` in its `params`
(or the same header on `/mcp`), and every model call the tool makes is kept.
The request is then treated like one for a kept model: nothing of it goes to
another computer or to a cloud provider, and if this computer cannot run it
alone it is refused with `kept_on_this_computer_error` (503). The `swarmllm`
field itself is never passed on to a provider. Whichever instruction is
strictest wins — `false` never undoes the model's own setting — and an
instruction the node cannot read (a header value other than `true`, `false`,
`1`, `0`, `yes` or `no`, or a misspelt field name) is refused with a 400 rather
than ignored.

```bash
curl http://localhost:8800/v1/chat/completions \
  -H "Authorization: Bearer YOUR_API_KEY" \
  -H "Content-Type: application/json" \
  -H "X-SwarmLLM-Keep-On-This-Computer: true" \
  -d '{"model": "auto", "messages": [{"role": "user", "content": "Hello"}]}'
```

While a streamed reply has nothing to say yet, the stream carries comment lines
(they start with `:`, and every SSE reader skips them) that say what the request
is waiting for: loading the model, reading the prompt, and how long is left where
that is known. They come every 15 seconds. A program that shows them can ask for
them more often with the header `X-SwarmLLM-Status-Every: 2` (whole seconds, 1 to
15), as the dashboard's own chat does. The answer's HTTP status is then sent
after that many seconds too, so a refusal that takes longer to reach arrives as
an `error` event in the stream instead of as an HTTP error.

`max_model_len` and `context_length` are
the same number — the longest conversation a route this node can reach will
serve: for each part of the model, the most any computer holding it serves (its
own 65,536-token default or `inference.max_seq_len_override`), and the least of
those over the parts, never past what the model declares. The
first is the name vLLM clients read, the second the name OpenClaw's model
discovery reads. Both are omitted when the model's declared context cannot be
read, rather than guessed. Up to v0.3.224 that is every model no part of which
is on this machine; from v0.3.225 such a model reports the context its holders
declare, once they run v0.3.225 or later too.

It is THIS node's limit. When a model is split, each computer applies its own,
and each advertises it: a prompt is not sent to a computer that has said it
serves less, and one that refuses is failed over from. If no computer that could
run some part of the model serves the length, the request fails with a 400 that
says the limit is set on those computers — raising your own setting does not
change it.

## GET /v1/status

Node status (SwarmLLM extension).

```bash
curl http://localhost:8800/v1/status \
  -H "Authorization: Bearer YOUR_API_KEY"
```

## Using with OpenAI Client Libraries

### Python (openai)

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8800/v1",
    api_key="YOUR_API_KEY"
)

# Basic streaming
response = client.chat.completions.create(
    model="qwen2.5-coder-7b",
    messages=[{"role": "user", "content": "Hello!"}],
    stream=True
)

for chunk in response:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="")
```

### Python — Function calling

```python
response = client.chat.completions.create(
    model="qwen2.5-coder-7b",
    messages=[{"role": "user", "content": "What's the weather in NYC?"}],
    tools=[{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather",
            "parameters": {
                "type": "object",
                "properties": {"location": {"type": "string"}},
                "required": ["location"]
            }
        }
    }],
    tool_choice="auto"
)

if response.choices[0].finish_reason == "tool_calls":
    for tc in response.choices[0].message.tool_calls:
        print(f"Call {tc.function.name}({tc.function.arguments})")
```

### JavaScript (openai)

```javascript
import OpenAI from "openai";

const client = new OpenAI({
  baseURL: "http://localhost:8800/v1",
  apiKey: "YOUR_API_KEY",
});

const stream = await client.chat.completions.create({
  model: "qwen2.5-coder-7b",
  messages: [{ role: "user", content: "Hello!" }],
  stream: true,
});

for await (const chunk of stream) {
  process.stdout.write(chunk.choices[0]?.delta?.content || "");
}
```

### curl (streaming)

```bash
curl -N http://localhost:8800/v1/chat/completions \
  -H "Authorization: Bearer YOUR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen2.5-coder-7b","messages":[{"role":"user","content":"Hello!"}],"stream":true}'
```

### OpenClaw

[OpenClaw](https://github.com/openclaw/openclaw) accepts any OpenAI-compatible
server as a model provider. The simplest route is the SwarmLLM plugin in
[`integrations/openclaw`](https://github.com/enapt/SwarmLLM/tree/main/integrations/openclaw):
it adds SwarmLLM to OpenClaw's setup wizard and discovers every model the node
serves with its real context window:

```bash
openclaw plugins install clawhub:openclaw-plugin-swarmllm
openclaw models list --refresh --provider swarmllm
```

The same package is on npm as `npm:openclaw-plugin-swarmllm`; OpenClaw installs
an npm source, which is outside ClawHub's review, only with `--force`.

Without the plugin, export your key as
`SWARMLLM_API_KEY` (the daemon reads the same variable) and add a `swarmllm`
provider to `~/.openclaw/openclaw.json`:

```json5
{
  models: {
    providers: {
      swarmllm: {
        baseUrl: "http://127.0.0.1:8800/v1",
        apiKey: "${SWARMLLM_API_KEY}",
        api: "openai-completions",
        timeoutSeconds: 300,
        models: [{ id: "meta-llama-3.1-8b-instruct-q4-k-m", name: "SwarmLLM Llama 3.1 8B",
                   contextWindow: 65536, maxTokens: 4096,
                   cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 } }],
      },
    },
  },
  agents: { defaults: { model: { primary: "swarmllm/meta-llama-3.1-8b-instruct-q4-k-m" } } },
}
```

Two requirements, both on the SwarmLLM side:

- **A real key.** OpenClaw accepts a non-secret marker such as `"ollama-local"`
  for loopback servers, but a marker sends no `Authorization` header at all,
  and every `/v1` route here requires one.
- **A context window that holds an agent's turn.** Measured with OpenClaw
  2026.12.10, an agent's first turn is 6,000-8,000 tokens when OpenClaw defers
  its tool schemas behind Tool Search, and 40,191 when it sends them all, before
  the reply it reserves. A node after v0.3.345 serves 65,536 by default; on
  v0.3.345 or older, set `max_seq_len_override = 65536` under `[inference]` in
  `config.toml` (config file only — it is not a dashboard setting or an
  environment variable) and restart the node.

Model ids are whatever `GET /v1/models` lists, referenced as
`swarmllm/<id>`. Each entry carries `context_length`, which is the field
OpenClaw's self-hosted discovery reads; with it absent OpenClaw assumes
128,000 and sends prompts the node has to refuse. Embeddings are not served
here (see below), so point OpenClaw's memory search at another embedding
provider.

## POST /v1/embeddings

Returns `501 Not Implemented`. Text embeddings are not supported via the subprocess inference path. Use a dedicated embedding provider or the OpenAI embeddings API directly.

## GET /v1/providers

List configured cloud providers and their available models.

```bash
curl http://localhost:8800/v1/providers \
  -H "Authorization: Bearer YOUR_API_KEY"
```

Returns `{"providers": [{"name": "...", "configured": true}, ...]}`, one entry per provider this node knows, saying whether a key is set for it; a custom provider also carries `"custom": true`.
