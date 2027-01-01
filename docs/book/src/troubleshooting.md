# Troubleshooting

## SwarmLLM closes by itself right after it starts

Start it once more. Unless you turned automatic updates off, a start that follows such a run
looks for a newer version before it does anything else, and if there is one, installs and
starts that. It looks at most once in ten minutes.

If it still closes, [download the newest version](https://github.com/enapt/SwarmLLM/releases/latest)
and put it in the place of the old one. Your models, settings and conversations are kept in the
data directory named below, not beside the program.

## Start here: why was that request slow, or where did it fail?

SwarmLLM logs to the window it runs in and to `logs/swarmllm.log` in the data directory — `~/.local/share/swarmllm/` on Linux, `~/Library/Application Support/swarmllm/` on macOS, `%APPDATA%\swarmllm\` on Windows (it starts over
at 50 MB and keeps three older ones, `swarmllm.log.1` the newest). Docker:
`docker compose logs` as well; .deb package: `journalctl -u swarmllm` as well.
The examples below call that file `node.log`.

Every completed request writes **one** summary line. Read it before anything
else — it usually identifies the problem on its own:

```bash
grep "DIAG: request complete" node.log | tail -5
```

```
DIAG: request complete request_id=1ddd2912-… route=distributed segments=2
  nodes=0718d8b9,96842635 regions=TH,TH queue_ms=3 sched_ms=1 ttft_ms=180
  decode_ms=1420 total_ms=1604 tokens=48 tok_per_sec=33.8
  seg0_ms=520 seg1_ms=900 outcome=ok
```

| What you see | What it means |
|---|---|
| `queue_ms` large | this node is saturated — raise `max_concurrent_requests` |
| `sched_ms` large | the scheduler is struggling to find holders — check the peer table below |
| `ttft_ms` large, `decode_ms` small | prefill or a cold model load. Not the network |
| `decode_ms` large | per-token cost — find the slow hop in the `segN_ms` values |
| one `segN_ms` dominates | that peer is the bottleneck |
| `route=relayed` | no direct path to a holder, so traffic takes an extra hop each way |
| `outcome=error error_type=…` | the name points at the subsystem that failed |

A missing field means "not measured", never zero. `ttft_ms` and `decode_ms` are
absent on requests that did not stream, because there is no honest way to split
decode out of the total there.

### No log file to hand?

```bash
swarmllm diagnostics
```

This is the single most useful thing to attach to a bug report, and it is safe
to post in public: no API key, no invite code, no file paths, and every network
address — yours and your peers' — replaced by a placeholder naming only its kind.
Add `--full` if you are debugging your own machine and need the addresses back. It includes
whether your machine is reachable from the internet, the last 50 requests with
their routes, **per-peer serving performance** (ping, ms per layer, latency,
region — slowest first), what your node has served for others, and recent
failures with *which machine served each one*. That last detail is what separates
"my node has a problem" from "one peer has a problem". A peer marked "(not that
peer's doing)" only carried the request: the failure was on your own computer.

### Diagnosing from the client side

You do not need server access. Every response carries its route:

```bash
curl -i -X POST localhost:8800/v1/chat/completions \
  -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
  -d '{"model":"…","messages":[{"role":"user","content":"hi"}]}' \
  | grep -i '^x-swarm-\|^server-timing'
```

```
x-swarm-route: distributed
x-swarm-peers: 1
x-swarm-nodes: 0718d8b9,96842635
server-timing: queue;dur=3, sched;dur=1, ttft;dur=180, decode;dur=1420
```

On a **streaming** response `Server-Timing` carries only what is known before the
body starts — queue and scheduling. Token-level figures arrive at the end of the
stream, because a header cannot be revised once sent.

## Can't Connect to Peers

**Check the bootstrap address format:**
```
/ip4/203.0.113.50/udp/8800/quic-v1/p2p/12D3KooW...
```

**Firewall:** SwarmLLM needs **TCP port 8810** (P2P) and optionally **UDP port 8800** (QUIC) open.
- **Linux:** `sudo ufw allow 8810/tcp && sudo ufw allow 8800/udp`
- **Windows:** Windows Defender Firewall > Inbound Rules > New > Port > TCP 8810 + UDP 8800
- **macOS:** System Settings > Network > Firewall > allow SwarmLLM

**Same LAN?** Use local IP (e.g., `192.168.1.x`). LAN peers should be found automatically via mDNS.

## Model Download Stuck

1. Check disk space — a 7B model needs ~4-5 GB free
2. Verify internet access to `https://huggingface.co`
3. Cancel and retry from the Dashboard
4. Start with `-v` for verbose logs: `./swarmllm run -v`
5. Try a smaller model first (TinyLlama, ~700 MB)

## GPU Not Detected

1. Verify GPU works: `nvidia-smi`
2. Install NVIDIA drivers if needed
3. Check you downloaded a GPU build (`-gpu` on Windows, `-cuda` on Linux)
4. On Linux the card must be an NVIDIA RTX 30-series or newer; older cards use the processor automatically and say so in the log
5. A Mac with an Apple chip uses its graphics chip to read questions and its processor to write; the dashboard says whether it is in use

**WSL2 users:** The CUDA driver comes from your Windows NVIDIA driver. Check that `/usr/lib/wsl/lib/libcuda.so.1` exists and add to your `~/.bashrc`:
```bash
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:/usr/lib/wsl/lib:$LD_LIBRARY_PATH
```

## A Model Runs on the Processor Although There Is a Graphics Card

The model's card on the Dashboard says why ("Running on the processor — …"),
and so does `swarmllm status`. The reasons, and what to do:

| Reason shown | Means | Do |
|---|---|---|
| Needs more graphics memory than was free | Other models or programs held the card's memory when this one started | Nothing: it moves to the card once memory frees up |
| Set to use the processor only | `inference.gpu_layers = 0` | Change it in Settings if you did not mean it |
| Card older than this build supports | This build's kernels need a newer card (on Linux, RTX 30-series or newer) | Nothing; the processor is used |
| Lost access to the graphics card | The graphics libraries went away, usually a driver update while SwarmLLM ran | Restart SwarmLLM |
| The graphics driver is not answering (0.3.230+) | The driver has not answered for a minute or more (it is resetting the card); a pause of a few seconds is waited out on the card instead | Nothing: it moves back once the driver answers |

A model too big for the card whole runs partly on it ("N of M layers on the
graphics card") rather than wholly on the processor; that is a split, not one of
the reasons above.

## Port Already in Use

```bash
./swarmllm run --port 9000    # Use a different port
lsof -i :8800                 # Find what's using 8800
./swarmllm status             # Check if another instance is running
```

## Dashboard opens but nothing saves

Symptoms: the page loads from another device, but the setup wizard's "Start
SwarmLLM" button appears to do nothing, settings won't save, and panels sit
empty. The hardware panel may say "CPU only" on a machine that has a GPU.

Every admin call is returning 401 because the page was never handed an access
key. The daemon only hands it out automatically over networks it trusts:
loopback always, a Tailscale-style overlay when this node is on one too, and a
private/LAN address only if you opted in.

A banner at the top of the page states this, and — importantly — names the
address the daemon actually saw for you. Behind a NAT, a container publish, or a
Tailscale **subnet router** that is *not* the address in your browser's address
bar, because those rewrite the source address by default.

Two ways through:

- Paste your access key into the banner. It's in the `api_key` file in the data
  directory (read it from inside the container, if that's where SwarmLLM runs),
  and is remembered per node so this is a one-time step per browser.
- Turn on **Allow access from my local network** in Settings → Identity &
  Access. This applies immediately without restarting the node, which matters
  when the node you can't reach is the one you'd have to restart.

Inference and the OpenAI/Anthropic APIs are unaffected — they accept the key as
a Bearer token from any address. Full detail in
[Tailscale / WAN](operations/tailscale-wan.md).

## A worker keeps working after the client gave up

Symptoms: a client timed out or was closed, the log says the request was
cancelled, and `top` still shows a `swarmllm model-worker` process at full CPU
minutes later — on a processor-only machine, sometimes long enough to trip a
thermal warning.

Since v0.3.152 a cancel reaches every place a request can wait, so this should
stop within one prompt chunk (about 128 tokens' worth of work, seconds on a
processor). To see what the node is computing and stop a worker without
`kill -9`:

```bash
./swarmllm status                     # "Workers:" lists each model worker, its pid,
                                      # card or processor, and requests in flight
./swarmllm unload <model-id>          # retire that worker; the files stay, it
                                      # loads again on the next request
```

If a worker stays busy longer than a chunk after the client has gone, the cancel
did not reach it — `docs/DIAGNOSTICS.md` § "The client left — did the work
stop?" lists the log lines to check, in order.

## Slow First Request

If the first inference request to a model takes noticeably longer than subsequent ones, this is expected. SwarmLLM uses **on-demand model loading** — models whose shards are on disk but not loaded into VRAM are loaded when first requested. If VRAM is full, an LRU eviction occurs first. Subsequent requests to the same model will be fast.

## Slow Inference

1. **GPU vs CPU:** CPU is 5-20x slower. Check Dashboard for GPU status.
2. **Model too large:** Use Q4 quantization, match model size to VRAM.
3. **Far-apart helpers:** a model split across distant computers is slow, because each word of the reply passes through every one of them. `swarmllm diagnostics` lists the slowest computers first.

## "Another computer asked this one to run layers … of …"

This notice (since 0.3.255) means another computer is answering a request
with a model too big for it alone, and asked yours to run its part. The
layers load into the amount of memory the notice names. This is the swarm
working as intended — it is how models larger than any one computer run.

How much of your computer this may take is set by **Settings → Contribution
Level**: a lower level leaves more of it for you. On a graphics card,
SwarmLLM uses free memory while it has work and gives it back when idle. On a
connection your computer reports as metered (a phone hotspot, for example),
work for other computers pauses.

## Database Corrupted

```bash
# Stop SwarmLLM first, then back up just the database
cp ~/.local/share/swarmllm/db.redb ~/swarmllm-db-backup.redb
rm ~/.local/share/swarmllm/db.redb
./swarmllm run
```

Models and `config.toml` are kept, but your **Access Token changes** (apps
using the old one need the new one) and this device leaves its My Devices
group.

## GPU Out of Memory

If a model is bigger than your graphics card, SwarmLLM puts as many of its
layers on the card as fit and runs the rest on the processor. If loading on
the card still runs out of memory, it retries on the processor and logs:

```
GPU OOM — retrying model load on CPU
```

The processor is 5-20x slower, and a model that doesn't fit in the memory
SwarmLLM may use is refused rather than swapped. To avoid OOM:
- Use smaller quantizations (Q4 instead of Q8)
- Use a model that fits in VRAM (check model size vs available VRAM in the dashboard)
- For models too large for one GPU, use distributed inference across multiple nodes

## GPU Memory Stays Full When Idle

Seeing high VRAM use with little activity is usually **expected, not a leak**. Your
node keeps models loaded in GPU memory so it can serve the swarm without a cold
start. How much it commits is set by your **contribution** level
(`[node] contribution` — minimal / moderate / maximum, also on the dashboard).

The daemon reclaims VRAM in two ways:

- **When a model is idle:** a model that has answered nobody — not you, not
  another computer — for `[auto_manage] idle_unload_secs` (default 5 min) is
  unloaded from GPU memory automatically, checked every 30 seconds. Its parts stay
  on disk, so it reloads (one cold start) on the next request — your holder
  status never changes. This is the same for every model: one you downloaded,
  pinned or locked keeps its parts on disk, not its place in memory (before
  v0.3.270 such a model stayed loaded for up to an hour). Set
  `idle_unload_secs = 0` to keep every loaded model resident.
- **When another program takes the card (automatic):** if a game or a video
  editor takes graphics memory SwarmLLM's models were loaded into, the daemon
  gives back what it can — the largest model that is not answering anyone loads
  fewer of its parts onto the card. A model answering a request is left alone,
  the parts stay on disk, and the model grows back once the memory is free. A
  card full of SwarmLLM's own model is normal and triggers nothing.

To free VRAM immediately, restart the daemon, or lower `contribution`. There is no
leak here — the `model-worker` subprocess holding a model is killed (freeing all
its GPU memory) whenever the daemon unloads it by either path above.

## Distributed Inference Issues

**Peers visible but inference fails:**
1. Ensure both nodes have the required shards loaded (check Dashboard > Models)
2. Verify P2P TCP connectivity: port `<base_port> + 10` must be reachable
3. Run with `-vv` and filter: `./swarmllm run -vv 2>&1 | grep "DIAG:"`
4. Check for `DIAG: segment TIMED OUT` — indicates network or compute bottleneck

**High latency per token:**
- Splitting a model adds one network round trip per computer for every word of the reply — fast on a local network, slow across continents
- Tensor parallelism is off by default (`inference.tensor_parallel`) and only helps on a fast local network

**Pipeline assembly fails:**
- The scheduler needs enough shard coverage to build a complete pipeline
- Check `DIAG: assemble_pipeline_for` for candidate counts

**"Not enough memory in the swarm for …" or "… are online but turned it down":**
- *Not enough memory in the swarm* — the computers that hold this model cannot set
  aside enough memory between them to run it (the message says how many of its
  layers they have room for). Trying again will not help; pick a smaller model,
  or wait until a computer with more memory holds this one.
- *Online but turned it down* — the computers holding that part of the model are
  connected but busy, usually running other models; the message quotes the last
  one's own reason. Try again in a few minutes.
- Versions up to v0.3.224 reported both cases as "No reachable node holds layers
  X-Y … the peer that held that piece has gone", which was usually not true —
  look in the log for `need about … MB more` or `Not enough free memory` beside
  the request to tell.

**Inference fails with "peer never acknowledged" or "silent drop":**
- A `SendDirectMessage` was issued but neither a Response nor an
  `OutboundFailure` event arrived from libp2p within 10s
  (`RR_ACK_TIMEOUT_SECS`). Treated as a transient failure: the router
  automatically retries once with a fresh pipeline assembly that
  filters out the unreachable peer. If retry also fails, the user
  sees the error within ~20s (vs the first-token deadline: 120 s plus
  0.5 s per prompt token, at most 600 s — plus 240 s for each computer that
  may first have to load the model, since 0.3.230).
- A peer that DISCONNECTS while you wait for its first token is noticed
  within 5 s (0.3.230+): the log says `the peer disconnected before its
  first token` and the request is retried elsewhere.
- Most common cause: the target peer was killed or partitioned and
  the local libp2p connection state hasn't yet caught up.
- Look for `DIAG: rr ACK timeout — closing streaming caller` in
  the logs to confirm the fast-fail path engaged.

**Concurrent requests stall when only some get dispatched:**
- This node runs at most half of `inference.max_concurrent_requests` of its
  own requests at once (5 with the default 10 — every request gets the same
  tier while credits are dormant); the rest queue until earlier ones finish.
  Raise the setting to allow more. Work arriving from OTHER computers has its
  own cap set by your contribution level (8 / 24 / 64 at minimal / moderate /
  maximum), and no single computer may take more than half of that.

## Cross-Node Prefix-KV Sharing

Off by default: a computer only shares its prefix cache if its owner sets
`inference.share_prefix_cache_with_peers = true`, because announcing it
reveals hashes of the prompts it has cached. Expected logs on a successful
first hit of a peer's cached prefix:

```
B: DIAG: cross-node prefix HIT — hydrated KV matched_tokens=N total_tokens=M
A: DIAG: served PrefixKvFetch ... hit=true
```

**I never see `cross-node prefix HIT`:**
- Only fires on iter 1 of a prompt whose prefix your local node hasn't
  prefilled yet. Iter 2/3 hit the local cache (populated by iter 1).
- Check the peer even announced the prefix: look for
  `DIAG: PrefixCacheAnnounce indexed node_id=... blocks=N` in your log.
  No announce → peer's gossip never reached you (check
  `grep 'Published message to GossipSub' | grep 'swarm/models'`).
- Check the peer passes the trust gate: default
  `cross_node_prefix_trust_min = 0.5` equals `DEFAULT_TRUST`, so a
  freshly-seen peer should just barely pass. Any misbehavior drops it
  below.

**I see `prefix-probe: fetch timed out`:**
- The peer didn't return a snapshot inside the worker-probe window
  (3000 ms by default). On a large model (7B+) with cold CPU this can
  happen if the snapshot is >100 MB. The path degrades to local prefill
  — no worse than not having the feature. The current 3000/2500/2000 ms
  chained timeouts are sized for 7B-class snapshots; the older
  500/400/500 ms values were TinyLlama-sized and forced a fallback to
  local prefill on larger models.

**I see `rejected KV snapshot — penalizing peer trust`:**
- The returned snapshot failed BLAKE3 reverification or contained
  NaN/Inf. Three rejection reasons:
  - `hash_chain_mismatch` → `prefix_cache_block_tokens` differs between
    nodes (default 64, common alternatives 32/128)
  - `non_finite_tensors` → GPU overflow on the serving side
  - `deserialize_failed` → wire corruption — open an issue

**Stop sharing your own prefix cache:**
Leave `inference.share_prefix_cache_with_peers = false` (the default).

## Running the Test Suite

Building SwarmLLM and running its tests is covered in
[CONTRIBUTING.md](https://github.com/enapt/SwarmLLM/blob/main/CONTRIBUTING.md).
See [Benchmarking](./operations/benchmarking.md) for reproducing the
performance benchmarks and [Performance](./operations/performance.md)
for which knobs turn each speedup on/off.

## A model the swarm never picks up

Computers only download parts of a model on their own once it has earned
some trust, so a model from an unknown source can't make everyone download
gigabytes. The trust levels you may see in the app are "Manually approved by
you", "Has received real inference requests" and "Widely hosted across the
network".

- **Download any part of it yourself** (see [First Model](./getting-started/first-model.md)) —
  that marks it as approved by you on this computer.
- Popular models on HuggingFace are approved automatically once they are at
  least a day old and have enough downloads: 10,000 for well-known publishers
  (meta-llama, mistralai, Qwen, google, microsoft, deepseek-ai, bartowski,
  TheBloke, unsloth and others), 100,000 for everyone else.
- A model also earns trust when people send it requests, or when many
  computers host it.

## A computer in the peer list shows no country, or its figures never change

Look at the same computer twice, a minute or more apart. If its **uptime does not go
up**, its updates are not reaching you, and everything shown for it — country, free
memory, what it has loaded — is what it said the moment it connected. Up to v0.3.272
this happened when a computer restarted (for an update, say) before your computer had
noticed it go: it came back unheard by you until the old connection dropped. Updating
**your** computer fixes it; nothing is needed on theirs.

If its uptime does go up and the country is still empty, its own location lookup
failed. It asks again on its own (after 30 seconds, then less often, at most once an
hour); its owner can also state it with `region = "AU"` (a two-letter country code)
under `[identity]` in `config.toml`. On the network map a computer with no known country
is counted but not drawn. The log lines are in `docs/DIAGNOSTICS.md` § "A computer shows no
location".

## Chat dropdown shows "No models available yet"

This is the cold-start state. Click **Get shared test model** in the Chat tab
to download a small model everyone can use and start chatting straight away.
Once your computer hears from others, the Chat tab also shows three rows:

- **"Available right now on the swarm"** — models the swarm can run for you
  today. Click one to select it and open a fresh chat.
- **"The swarm is gathering these"** — the swarm has some of the parts; they
  will be ready once the rest finish downloading.
- **"Popular models the swarm could adopt"** — popular models nobody is
  running yet. Clicking one opens the model search.

If none of these appear, your computer hasn't heard from any others yet.
Check the **Computers** panel on the Dashboard, or run `swarmllm peers`, to
see whether it found other computers. A computer with
`hf_watcher_enabled = false` won't see the "could adopt" row by design.

## Still Stuck?

- Run `./swarmllm diagnostics` and paste its output into your report — it is
  safe to post publicly
- For more detail in the log: `./swarmllm run -vv 2>&1 | grep "DIAG:"`
- See the [Diagnostics Guide](https://github.com/enapt/SwarmLLM/blob/main/docs/DIAGNOSTICS.md) for detailed log instrumentation
- Check [GitHub Issues](https://github.com/enapt/SwarmLLM/issues)
- Open a new issue with your OS, hardware, `./swarmllm version`, and the
  `swarmllm diagnostics` output
