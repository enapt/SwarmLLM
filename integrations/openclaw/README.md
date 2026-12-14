# SwarmLLM provider for OpenClaw

Use the models a [SwarmLLM](https://github.com/enapt/SwarmLLM) node serves —
local, or split across a peer-to-peer swarm — as a model provider in
[OpenClaw](https://github.com/openclaw/openclaw). No per-token bill; the only
cost is the hardware you already own.

The plugin is built on the same OpenClaw SDK helper as the bundled vLLM and
SGLang providers, so it gives you:

- an entry in `openclaw onboard` / `openclaw configure` (**SwarmLLM** under
  "Peer-to-peer inference network"),
- live model discovery from the node — `openclaw models list --refresh --provider swarmllm`
  shows what the swarm can serve you right now, with each model's real context
  window,
- model refs of the form `swarmllm/<model-id>`.

## Before you start: two things the node needs

1. **A real access key.** SwarmLLM writes one to `api_key` in its data
   directory (also under *Settings → Access Token* in the dashboard). OpenClaw's
   "local marker" keys such as `ollama-local` send no `Authorization` header at
   all, and every `/v1` route on a node refuses a request without one.

   ```bash
   export SWARMLLM_API_KEY="$(cat ~/.local/share/swarmllm/api_key)"   # Linux
   # macOS: ~/Library/Application Support/swarmllm/api_key
   # Windows: %APPDATA%\swarmllm\api_key
   ```

   The daemon reads the same variable as its own key override, so one export
   serves both sides.

2. **A context window that holds an agent's turn.** Measured with OpenClaw
   2026.12.10: when OpenClaw defers its tool schemas behind Tool Search, as
   `agent exec` and a fresh profile did, the first turn's prompt is
   **6,000-8,000 tokens**. When it sends every schema, it is **40,191 tokens**
   with the `full` tool profile (39,732 with `coding`, 35,581 with `minimal`),
   so with OpenClaw's `maxTokens` reserved for the reply the node must accept
   about 48k. Every turn adds its history and tool output.

   SwarmLLM releases after 0.3.345 serve **65,536 tokens by default** (or the
   model's own limit, if smaller), so there is nothing to set. On 0.3.345 or
   older the default was 8192, which refuses that first turn; raise it in
   SwarmLLM's `config.toml` and restart the node:

   ```toml
   [inference]
   max_seq_len_override = 65536
   ```

   This is a config-file setting (not a dashboard control, not an environment
   variable). Either way it is the limit of the models **this computer runs**:
   a model split across other computers is held to theirs, and the node's
   refusal says so (*"the computers that could run layers 0-47 of this model
   right now serve at most 8192"*) — a computer still on an older release
   serves 8192 until it updates. A model your computer runs whole avoids that,
   if its card has room for the longer cache.

## Install

From ClawHub (OpenClaw's default source), or the same package from npm:

```bash
openclaw plugins install clawhub:openclaw-plugin-swarmllm
openclaw plugins install npm:openclaw-plugin-swarmllm --force   # the same package, from npm
```

OpenClaw asks you to accept the provider capability the plugin declares
(`--accept-capabilities` accepts it up front, for scripts). An npm source is
outside ClawHub's review, so OpenClaw installs it only with `--force`.

From a checkout of the SwarmLLM repository instead (a local archive is outside
ClawHub's review, so OpenClaw asks for `--force`):

```bash
cd integrations/openclaw && npm install && npm run build && npm pack --pack-destination /tmp
openclaw plugins install npm-pack:/tmp/openclaw-plugin-swarmllm-0.1.0.tgz --force --accept-capabilities
```

## Configure

Interactive:

```bash
openclaw configure        # pick SwarmLLM, accept the default URL, paste or confirm the key, choose a model
```

Non-interactive (it writes a provider block for the one model, with
OpenClaw's 128k default window rather than the node's — delete
`models.providers.swarmllm` from `~/.openclaw/openclaw.json` afterwards and
the plugin discovers every model with its real window, as below):

```bash
openclaw onboard --non-interactive --accept-risk --skip-health \
  --mode local \
  --auth-choice swarmllm \
  --custom-base-url "http://127.0.0.1:8800/v1" \
  --custom-api-key "$SWARMLLM_API_KEY" \
  --custom-model-id "meta-llama-3.1-8b-instruct-q4-k-m"
```

Or by hand in `~/.openclaw/openclaw.json`. With `SWARMLLM_API_KEY` exported
and the node on its default port, no provider block is needed at all — the
model list is discovered from the node:

```json5
{
  agents: { defaults: { model: { primary: "swarmllm/meta-llama-3.1-8b-instruct-q4-k-m" } } },
}
```

For a node on another machine, add a provider block **and** the `swarmllm/*`
wildcard. OpenClaw (2026.12 and later) refuses a provider block that names no
models, so name each model you will use with its `contextWindow`: the
`context_length` the node's `/v1/models` lists for it. Without it OpenClaw
assumes a window of 200,000 tokens, which the node does not serve:

```json5
{
  models: {
    providers: {
      swarmllm: {
        baseUrl: "http://192.168.1.20:8800/v1",
        apiKey: "${SWARMLLM_API_KEY}",
        api: "openai-completions",
        // Generous on purpose. An agent turn sends thousands of tokens of
        // tool schema, reading them takes minutes on a processor-only node,
        // and a reply that might be a tool call arrives in one piece at the
        // end — so OpenClaw can legitimately see nothing for a long time.
        timeoutSeconds: 1800,
        models: [
          { id: "meta-llama-3.1-8b-instruct-q4-k-m", name: "Llama 3.1 8B", contextWindow: 65536 },
        ],
      },
    },
  },
  agents: {
    defaults: {
      model: { primary: "swarmllm/meta-llama-3.1-8b-instruct-q4-k-m" },
      models: { "swarmllm/*": {} },
    },
  },
}
```

Then:

```bash
openclaw models list --refresh --provider swarmllm
openclaw agent exec "Say hello" --model swarmllm/meta-llama-3.1-8b-instruct-q4-k-m
```

Without `--refresh`, `models list` shows OpenClaw's cached list, which stays
empty until a refresh or a running Gateway fills it. `agent exec` needs neither:
it starts from an empty state directory, so the plugin asks the node for the
model you name.

## What to expect

Checked end to end with OpenClaw 2026.12.10 against a SwarmLLM node running on
its processor only, with 1-2B models and the context override above. Every
command in this README worked as written: install from the package; discovery
with each model's real window (66k); `agent exec` in a fresh state directory,
where the plugin asks the node for the model; a turn through the Gateway; and
non-interactive onboarding. In a tool call, Qwen3.5-2B ran a shell command and
reported its output, in 86 s and two requests of about 7,200 prompt tokens
each. Such small models follow an agent prompt poorly: a 1B one may answer
with OpenClaw's own instructions, or write until the reply cap.

On a small graphics card (OpenClaw 2026.8.2, an RTX 3070 with 8 GB, a 3B
model): that version's 14,633-token first turn was read in about 15 s, but the
KV cache for that many tokens is 5 GB beside the weights and fills the card,
and a reply to a 30-tool agent prompt then came back at about one token per
second (it streams as it is written since v0.3.154; before that it
arrived only once the model stopped). A 3B model also does not
follow a prompt of that size; it rambles to the reply cap. Use the largest
model the swarm offers you, keep `maxTokens` modest (4096 is a reasonable
start), and expect a card with more memory, or a peer that has it, to be what
makes the loop comfortable. The node-side work this points at is recorded in
`docs/FUTURE_WORK.md` in the SwarmLLM repository.

## Which model?

Whatever `openclaw models list --provider swarmllm` shows. A node lists every
model the swarm currently covers — held locally, split between this machine and
peers, or served entirely by peers. For a tool-heavy agent loop pick the
largest one on offer: small models call tools less reliably, and serving models
your machine could not hold alone is what the swarm is for.

## Troubleshooting

- **No models listed.** `SWARMLLM_API_KEY` is unset or wrong (discovery sends
  it as a Bearer token and the node answers 401 without it), or the node is not
  running at the configured `baseUrl`. `curl -H "Authorization: Bearer $SWARMLLM_API_KEY" http://127.0.0.1:8800/v1/models`
  should list models.
- **"Context overflow: prompt too large for the model"** (OpenClaw), or in the
  node's own words *"This conversation is too long … the model's limit is
  8192"*. The node is on 0.3.345 or older and the context override above is
  not set (or the node was not restarted after setting it). OpenClaw's
  auto-compaction cannot help on a first turn — there is nothing to compact yet.
- **Every model shows a 128000 context window.** The node predates
  v0.3.148, whose `/v1/models` reports `context_length`; upgrade it, or set
  `contextWindow` by hand in a `models:` block.
- **`context_length` reads 8192 for every model.** That figure is the NODE's
  configured context, not the model's: the node is on 0.3.345 or older, whose
  default was 8192, or `max_seq_len_override` in its `config.toml` says 8192.
  It changes only after the node restarts (or updates). A split model also
  reads the least that the computers holding its parts serve.
- **`openclaw models list --provider swarmllm` says "No models found" although
  `curl` to `/v1/models` with the same key works.** Without `--refresh` and with
  no Gateway running, OpenClaw prints its cached list ("Showing the local cached
  model catalog"), which is empty on a fresh install. Run
  `openclaw models list --refresh --provider swarmllm`. If that is empty too,
  declare the models by hand: `models.providers.swarmllm` with a `models:` array
  (`id`, `name` and `contextWindow` per model, as `/v1/models` reports them) and
  `agents.defaults.model.primary` set to `swarmllm/<id>`.
- **"Unknown model: swarmllm/…" from `openclaw agent exec`.** Plugin 0.1.0 asks
  the node for the model when OpenClaw's catalog does not hold it, so this means
  the node does not serve that id right now (check `/v1/models`) or no key
  reached the plugin (`SWARMLLM_API_KEY`, or the key `openclaw configure`
  stored).
- **The turn takes ages and then times out.** Three different causes, and
  they are easy to tell apart from the node's own log.
  - *A model split across machines, and the node is v0.3.153 or older.* Look
    for `Tensor too large` in the node's log. Any prompt past about 8,000
    tokens was refused outright by the machine receiving it, so OpenClaw's
    retries each hit the same wall and the session eventually gave up. Fixed
    in v0.3.154 — upgrade the nodes.
  - *Nothing arrives until the model stops.* Fixed in v0.3.154. Before it, a reply that might be a tool call was held back until
    it could be told from prose, and OpenClaw always sends tools — so an agent
    turn showed nothing at all until the model finished. Now everything up to
    the first thing that could begin a tool call is sent as it is written.
    Upgrade the node; `timeoutSeconds` above is still worth raising for a long
    prompt on a processor.
  - *Reading the prompt is simply slow.* `DIAG` lines in the node's log time
    the prompt pass. A 14 k-token turn is minutes on a processor and seconds
    on a card — use the largest model the swarm offers, and check the node's
    dashboard says the model is on the graphics card rather than the
    processor.
- **Embeddings.** A node does not serve `/v1/embeddings`; point OpenClaw's
  memory search at another embedding provider.

## Development

```bash
npm install
npm run build     # tsc → dist/ (what the package ships and OpenClaw loads)
npm test          # vitest: registration + wizard wiring, and discovery and the model lookup agent exec uses,
                  # against a real node's /v1/models body
                  # Use the Node OpenClaw itself needs (24.16+, or 26.1+): its state DB
                  # imports `node:sqlite`, so on Node 20 the suite fails to load with
                  # `No such built-in module: node:sqlite` before any test runs.
npm run validate  # build + `clawhub package validate`
```

The plugin is intentionally small: `src/index.ts` calls
`defineSelfHostedOpenAICompatibleProvider` with SwarmLLM's defaults, adds a
hint for unknown model refs, and answers OpenClaw's `prepareDynamicModel` hook
by asking the node for a model the catalog does not hold, as OpenClaw's bundled
llama.cpp and LM Studio providers do. Everything else — auth prompts,
discovery, the wizard — is OpenClaw's own, shared with its bundled self-hosted
providers.

## Publishing

From this directory, after `npm run validate`:

```bash
npm exec clawhub -- login
npm exec clawhub -- package publish .
```

ClawHub's trusted-publishing workflow (GitHub OIDC) publishes from a repository
root, so it is not wired up here; if the plugin moves to its own repository,
`openclaw plugins init <id> --type provider` generates the workflow to copy.
