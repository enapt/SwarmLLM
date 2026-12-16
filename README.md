# SwarmLLM

[![Release](https://img.shields.io/github/v/release/enapt/SwarmLLM?include_prereleases&label=release)](https://github.com/enapt/SwarmLLM/releases)
[![Discord](https://img.shields.io/badge/discord-join%20chat-5865F2.svg?logo=discord&logoColor=white)](https://discord.gg/nq9be3u828)
[![GitHub stars](https://img.shields.io/github/stars/enapt/SwarmLLM?style=flat&label=stars)](https://github.com/enapt/SwarmLLM)
[![License: MIT/Apache-2.0](https://img.shields.io/badge/license-MIT%2FApache--2.0-blue.svg)](LICENSE-MIT)

**Free AI on your own computer — and when a model is too big for it,
computers team up over the internet to run it together.**

A ChatGPT-style app for everyone, and an OpenAI- and Anthropic-compatible
server for your code, agents and Claude Code — running open models (Llama,
Qwen, Gemma, gpt-oss, Mistral and more) on your Windows, Mac or Linux computer.
**No account · No subscription · No ads · No crypto · Open source · Updates itself**

<!-- headline:begin. Every number here must appear in the speed section's visible text below: the_readme_headline_figures_come_from_its_speed_section -->
- **1.4× the speed of llama.cpp.** On an 8 GB laptop graphics card it writes
  89–91 tokens a second to llama.cpp's 64; on the processor alone it reads a
  document 2× as fast. ([The numbers](#how-fast-is-it))
- **3× faster together.** A 14B model shared between a laptop in Thailand and a
  volunteer's computer in Australia writes code 3–3.5× as fast as the laptop
  can alone.
- **Models bigger than your computer.** Computers that each hold part of a
  model run it together, up to 70B.
- **A free OpenAI- and Anthropic-compatible API.** Your code, agents and Claude
  Code on open models, with no per-token bill. ([How](#use-it-as-an-api))
<!-- headline:end -->

**Download it for your computer:**

| Windows | Mac | Linux |
|---|---|---|
| **[With an NVIDIA RTX 30-series card or newer](https://github.com/enapt/SwarmLLM/releases/latest/download/swarmllm-windows-x86_64-gpu.zip)** | **[With an Apple chip (M1 or newer)](https://github.com/enapt/SwarmLLM/releases/latest/download/swarmllm-macos-aarch64.tar.gz)** | **[With an NVIDIA RTX 30-series card or newer](https://github.com/enapt/SwarmLLM/releases/latest/download/swarmllm-linux-x86_64-cuda.AppImage)** |
| **[Any other Windows computer](https://github.com/enapt/SwarmLLM/releases/latest/download/swarmllm-windows-x86_64-cpu.zip)** | **[With an Intel chip](https://github.com/enapt/SwarmLLM/releases/latest/download/swarmllm-macos-x86_64.tar.gz)** | **[Any other Linux computer](https://github.com/enapt/SwarmLLM/releases/latest/download/swarmllm-linux-x86_64.AppImage)** |

Not sure about your graphics card? Take **"Any other"**: it runs on any computer, on the processor.
Then open it, pick a model and chat — [step by step below](#get-started). Docker, `.deb`/`.rpm` and
downloads for older computers are on the [release page](https://github.com/enapt/SwarmLLM/releases/latest).

![The SwarmLLM chat: two everyday questions, each answered by Llama 3.2 3B on this computer in about a second](docs/images/chat.png)

**Building something?** The same install is a drop-in API on `localhost:8800`:
chat completions, the Responses API, Anthropic Messages, embeddings,
streaming, tool calls, JSON schemas and an MCP server — with no per-token bill,
and models bigger than your machine behind the same URL. It works with the
OpenAI SDK, Claude Code, Continue, Cline, Open WebUI, agent frameworks and
Home Assistant.

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8800/v1", api_key="<Settings → Access Token>")
reply = client.chat.completions.create(
    model="auto",  # or any model id the app lists
    messages=[{"role": "user", "content": "Write a haiku about peer-to-peer AI."}],
)
print(reply.choices[0].message.content)
```

```bash
# Claude Code on open models
ANTHROPIC_BASE_URL=http://localhost:8800 ANTHROPIC_AUTH_TOKEN=<your key> \
  claude --model qwen2.5-coder-7b-instruct-q4-k-m
```

Headless on a server? Run `swarmllm run`, or use [Docker](#get-started).
More in [Use it as an API](#use-it-as-an-api).

## Why people run it

- **There's nothing to set up.** Install it, pick a model, chat. The app shows
  which models fit your computer and keeps itself up to date.
- **It's hackable.** Open source (MIT/Apache-2.0), written in Rust, one
  program with a config file and a command line; run it on a desktop, a
  home server or in Docker. ([Under the hood](#under-the-hood))
- **It's safe to leave running.** Other computers can't run programs on yours —
  they only exchange parts of AI models and the numbers the AI works with — and
  you choose how much of your computer it may use, and when.

## Get started

**1. Download** the file for your computer [from the table above](#swarmllm).

**2. Open it.**

<details>
<summary><b>Windows</b></summary>

1. Right-click the downloaded file and choose **Extract All**.
2. Open the extracted folder and double-click **`swarmllm.exe`**. If Windows
   shows a blue box saying *"Windows protected your PC"*, click **More info**,
   then **Run anyway** — it says that about programs from small projects that
   aren't registered with Microsoft yet.
3. A black window with scrolling text appears: that *is* SwarmLLM. **Leave it
   open** (minimising is fine) — closing it switches SwarmLLM off. The app
   opens in your web browser by itself.

</details>

<details>
<summary><b>Mac</b></summary>

1. Double-click the download to unpack it, and keep the folder in
   **Documents** or **Downloads** — not in Applications, where it can't update
   itself.
2. Double-click **`swarmllm`**. macOS blocks the first launch because the app
   isn't registered with Apple yet: open **System Settings → Privacy &
   Security**, click **Open Anyway**, and double-click it again.
3. A Terminal window opens — that's SwarmLLM running, so leave it open. The
   app appears in your web browser.

</details>

<details>
<summary><b>Linux</b></summary>

1. Make the download runnable: right-click it, choose **Properties →
   Permissions** and tick **Allow executing file as program** (or run
   `chmod +x` on it in a terminal).
2. Double-click it. It has no window of its own: the app opens in your web
   browser by itself, and its **Stop** button switches SwarmLLM off. Keep the
   file where you can change it, such as **Downloads**: it updates itself by
   replacing that file.

Rather use a terminal? The `.tar.gz` downloads on the release page hold the
same program: unpack one and run `./swarmllm run`.

</details>

<details>
<summary><b>Docker, or a Linux package</b></summary>

```bash
curl -LO https://raw.githubusercontent.com/enapt/SwarmLLM/main/docker-compose.yml
docker compose up -d                 # add --profile gpu for an NVIDIA card
docker exec swarmllm cat /data/api_key   # the access key the app asks for
```

Then open `localhost:8800`. The `.deb`/`.rpm` packages (which run as a
background service) are on the
[release page](https://github.com/enapt/SwarmLLM/releases/latest). Neither
these nor the Docker images update themselves: install the new package, or
pull the new image, when a release comes out. Step-by-step help for every
system is in the
**[installation guide](https://enapt.github.io/SwarmLLM/getting-started/installation.html)**.

</details>

**3. Pick a model and start chatting.** The app shows which models fit your
computer. Your first one is a one-time download of a few gigabytes. If the
browser doesn't open by itself, type `localhost:8800` into its address bar.

![The Models tab: search for a model, see its size and whether it runs on your computer, and download it](docs/images/models.png)

**Then leave it running, and tell someone near you.** While SwarmLLM is open,
your computer helps the swarm with what it can spare, and every computer nearby
makes bigger models faster for everyone around it —
[here's why](#help-build-the-swarm). Keep automatic updates on (they are unless
you switch them off): a computer two or more releases behind can't use the
swarm until it updates.

## What people use it for

- **A private assistant.** Ask about health, money or work with a model that
  runs entirely on your computer: the conversation doesn't leave it, and
  there's no company on the other end. ([Is it private?](#is-it-private))
- **A free coding assistant.** Point Claude Code, Continue, Cline or another
  coding tool at SwarmLLM and use an open coding model, with no per-token bill.
  ([How](#for-developers))
- **Models too big for your computer.** Computers in the swarm each hold part
  of a bigger model and answer together — 27- to 70-billion-parameter models
  that no laptop can hold.
- **One AI for a home, an office or a school.** Computers on the same network
  find each other and team up. Link your own laptop, desktop and home server
  into one group, and **Private Mode** keeps your questions among them and the
  other computers on your network.
- **A use for an older computer.** No graphics card needed: small models run on
  the processor alone, faster than you can read, and a spare computer left on
  adds its room to the swarm.
- **Your own apps, agents and smart home.** Anything that works with OpenAI's
  or Anthropic's API — chat apps, agent frameworks, Home Assistant, OpenClaw —
  can use SwarmLLM instead.
- **Helping others.** While SwarmLLM is open, your computer keeps parts of
  popular models and helps answer other people's questions, like seeding a
  torrent. There's no payment and no token; what you get back is the swarm
  itself: every model it can run, you can use.

The app comes in 21 languages, works on a phone, and shows which model gave
each answer and how long it took.

![The Dashboard: whether you're connected, what the swarm can run right now, and how much of your computer SwarmLLM is using](docs/images/dashboard.png)

## How it works

An AI model is built from a stack of layers. SwarmLLM cuts a model into parts,
and each computer in a team holds a few of them. Your question is passed from
one computer to the next like a baton in a relay race — each does its share of
the work, and the answer comes back to you. (If you know BitTorrent: it's that
idea, applied to running AI instead of sharing files.)

```text
   your question ──▶ [ computer A ] ──▶ [ computer B ] ──▶ [ computer C ] ──▶ answer
                       parts 1–10         parts 11–20        parts 21–30
```

- **No central server.** Computers find each other on their own, even behind
  home routers.
- **Nobody has to download the whole model.** Each computer keeps only the
  parts it has room for, within limits you set — or every part, if the model
  fits and you want to run it yourself.
- **Every part is checked.** Model parts are verified when they arrive and
  each time SwarmLLM starts, so a bad copy is caught and replaced.

## Under the hood

For the technically curious — the details are in the
[architecture guide](docs/ARCHITECTURE.md):

- **Pipeline-parallel across the internet.** A planner prices the ways to
  cut a model across the computers that hold its parts — each one's measured
  speed, memory and distance — and runs the cheapest; a computer that drops out
  mid-reply is replaced and the reply continues.
- **Speculation built for long links.** A small model guesses a tree of
  likely next words and the big model checks them all in one pass, so each
  trip across a slow link brings back several words.
- **Peer-to-peer networking on libp2p.** QUIC and TCP, hole punching and
  relays to get through home routers, a Kademlia index of who holds which
  parts, and encrypted connections between computers.
- **Models arrive in parts, not whole.** GGUF models from Hugging Face are cut
  into parts; a computer fetches only the parts it serves — from Hugging Face or
  from other computers — and each part is checked against its hash.
- **Its own inference engine.** Built on Candle with CUDA kernels of our own
  for NVIDIA cards, and hand-tuned processor code for x86 and Apple chips.
- **One binary, no runtime.** No Python, no services to install: the app,
  the API and the dashboard come in one download that updates itself, with
  releases signed by the project.

## How fast is it?

<!-- speeds:begin, reviewed for 0.3.348-alpha. Refreshed at every release: .claude/rules/completeness.md § "README speeds" -->
Speed is in **tokens a second**: a token is a word or part of one, and most
people read about 5 a second. The figures are from the project's test laptop,
with an 8 GB NVIDIA RTX 3070 graphics card and an 8-core AMD Ryzen 7 5800H
processor, on its own or teamed up with volunteers' computers.

<!-- release-check:begin -->
<!-- from the v0.3.347 release check's speed step, timed again on the published release with the machine idle, the check's own figures set aside -->
**On one computer.** Each model reads a 1,800-token document and writes 128
tokens about it.

| Model | Runs on | Writing (tokens a second) | Reading (tokens a second) |
|---|---|---|---|
| Qwen2.5 Coder 7B | the graphics card | 87–92 | 2,190–2,240 |
| Qwen2.5 14B | card and processor (too big for the card) | 14.3–14.6 | 690–730 |
| Qwen3 30B-A3B (2-bit) | card and processor (a mixture of experts, too big for the card) | 31–32 | 250 |
| Llama 3.2 3B | the processor only | 19.1–19.4 | 130–140 |
<!-- release-check:end -->

**Across computers.** The same laptop, in Thailand, asking a volunteer's
computer in Australia with a 12 GB RTX 3060 card, about 115-135 ms there and back.
When a model is split, a small helper guesses the next few words and the big
model checks them all at once, so each trip across the long link brings back
several words.

| Model, and how it is shared | Writing code | Writing prose |
|---|---|---|
| Qwen2.5 14B, about a sixth on this laptop and the rest in Australia | 50.8–60.3 | 19.8–26.9 |
| Qwen2.5 14B, half on each, set to "Start and finish on this computer" | 34.8–36.2 | 12.1–12.2 |
| Qwen3.5 9B, about half on this laptop and half in Australia, a smaller Qwen 3.5 guessing on this laptop's card | 27.6–31.5 | 18.8–19.9 |
| Qwen3.8 27B, the whole model on the computer in Australia, 33 of its 64 layers on its card and the rest on its processor | 16.0–17.1 | 7.1–7.4 |
<!-- measured on: every across-computer row the published v0.3.343 on both computers (this laptop's deployed CUDA build; the far computer aa3d1e66 in Australia, v0.3.343 too; 127-130 ms minimum round trip as each arm measured it), 12-13 17:34-18:33Z, ~/swarmllm-gate/field343/readme343.sh + ~/swarmllm-gate/night1213/chain{,2}.sh, ~/swarmllm-gate/deep/fr/real_link.sh (real_link9b.sh for the 9B), 160-token greedy replies after a warm-up, the client's decode_tok_s: the 14B sixth-and-rest row TAG=readme343f2 arms flowwide 1-2 (18:06-18:17Z, the owner's reply store off, the 1.5B helper on this card, every reply flowed: code 50.80-60.27 (6 replies), prose 19.79-26.94 (18); a first sitting 17:36-17:47Z set aside, a build shared the machine); the laptop-alone 14B figures TAG=readme343 arms locald 1, 3 and 5 (17:47-17:57Z: code 15.82 / 17.22 / 16.21, prose 13.44 / 12.42 / 12.80), interleaved with the "start and finish" row's arms dsdwfit 2 and 4 (this laptop [0, 12) and the end, the far computer the middle on its card, the 0.5B helper on this card: code 36.22 / 34.81, prose 12.11 / 12.24); its processor-helper figures TAG=readme343h arms dsdwfit 1-4 (to 18:03:59Z, SWARMLLM_PROCESSOR_MODELS=qwen2.5-0.5b-instruct-q8-0, drafter_on_card=false in every reply: code 22.83 / 22.97 / 22.75 / 23.53, prose 10.14 / 9.87 / 10.12 / 10.14); the Qwen3.5 9B row TAG=readme343_9b2 arms flowc 1-2 (18:29-18:33Z; parts 0-4 [0, 17) here with Qwen3.5-2B Q8_0 guessing on this card, 5-9 and the head [17, 32) on the far computer's card, every reply flowed: code 31.54 / 27.59, prose 18.84 / 19.87); the 27B row the live node's own route (~/swarmllm-gate/field343/readme343.sh, 17:34-17:35:38Z: the whole model to aa3d1e66, 33 of its 64 layers on its card, the rest on its processor; ask_tier.py, 160 tokens, thinking off, code and prose twice each after a warm-up: code 17.06 / 15.96, prose 7.07 / 7.43) -->

These replies always take the model's likeliest next word. Many chat apps ask
for some randomness instead (a "temperature" of 0.7 to 1.0): on the 14B split
such replies ran a tenth to a quarter slower, since a random pick is harder to
guess.

On its own this laptop writes the 14B's code at 15.8–17.2 tokens a second and
its prose at 12.4–13.4, so the two continents together write code 3–3.5×
as fast, and prose one and a half to two times as fast. Code is easier to
guess, and the guesses keep the long link busy ([how](docs/plans/faster_than_local.md)).
"Start and finish on this computer" is that fast only while its small helper
model fits on this laptop's card beside the 14B: with other programs holding a
gigabyte of the card, the helper runs on the processor and the split writes
about 23 tokens a second of code and 10 of prose.

**Against llama.cpp.** The same laptop and the same 1,800-token document, the
two programs run one after the other, llama.cpp on its best settings and, on
the graphics card, asked the same way as SwarmLLM, through its own server:

| Model, and where it runs | Writing: SwarmLLM | Writing: llama.cpp | Reading: SwarmLLM | Reading: llama.cpp |
|---|---|---|---|---|
| Qwen2.5 Coder 7B, the graphics card | 89–91 | 64 | 2,250–2,330 | 2,120–2,130 |
| Llama 3.2 3B, the processor only | 19–22 | 15–16 | 148–152 | 76–77 |

On the card SwarmLLM writes about 1.4× as fast and reads the document a
little faster. On the processor it writes about 1.3× as fast and reads the
document about 2× as fast.
<!-- measured on: both programs in one sitting, 12-12 20:30-20:43Z (~/swarmllm-gate-common/vs_llamacpp.sh, ~/swarmllm-gate/deep/vsllama-1212-2030/), the card idle at 518 MiB with the live node stopped: SwarmLLM the published v0.3.341 as the release check runs it (its own 1,812-token document, 128 tokens written, the reply store off, two runs of two replies, range across all four; its runs before and after llama.cpp: card writing 88.7 / 90.0-90.9, processor 19.1-19.9 / 19.0-22.5); on the card llama.cpp 4b1a27f's llama-server (-ngl 99, flash attention on, no prompt cache) asked by the SAME client, nonces and warm-up (reading 2,116-2,128, writing 63.5-64.2) — llama-bench reads back to back and never meets the card's clock drop after ~2 s idle (flash attention on: it read 2,367-2,379 and wrote 64.9-65.1; off: read 1,973-1,978, one sample of 884 set aside, and wrote 59.7-60.7); on the processor llama.cpp's CPU-only build in llama-bench, 8 threads (4: reading 51.5-52.2, writing 12.4-14.3). 0 driver events. -->

**Deep into a conversation.** With about 8,000 tokens of conversation already
read, on the processor only, each program timed by its own benchmark tool:

| Model | Writing: SwarmLLM | Writing: llama.cpp | Reading: SwarmLLM | Reading: llama.cpp |
|---|---|---|---|---|
| Llama 3.2 3B | 13.0–13.1 | 7.4–8.1 | 105–106 | 65 |
| Qwen2.5 Coder 7B | 7.9–8.0 | 5.2 | 52–53 | 34 |

That far into a conversation SwarmLLM writes about two-thirds faster than
llama.cpp on the 3B and half as fast again on the 7B, and reads the
conversation about half as fast again.
<!-- measured on: v0.3.340 — timed on main `83fbc78a1` (the code it ships; its processor code is v0.3.339's) in one sitting 2026-12-11 22:33-22:58Z, live node stopped, 10 threads, no card, arms llama.cpp/ours/ours/llama.cpp per model (~/swarmllm-gate/pv546/depth.sh, out depth_340.out): ours `prefill_bench` PROMPT=8000 DECODE=32 (decode 76.9/76.4 and 126.7/125.1 ms a token at ~8,016 positions; prefill 105.6/105.1 and 52.6/51.9 tok/s), llama.cpp `llama-batched-bench` 4b1a27f `-c 8200 -npp 8000 -ntg 32 -npl 1 -t 10 -ngl 0` (S_TG 8.10/7.41 and 5.18/5.24, S_PP 65.37/65.41 and 33.80/33.84). Reading rose from the 12-04 sitting (69-70 and 33-34) with the processor prompt work released between the two; llama.cpp level with it. Evidence: docs/invariants/inference.md § #179 (#546 paragraph). -->
<!-- speeds:end -->

## Is it private?

It depends on where the model runs, so here's the straight answer:

- **On your own computer — yes.** When a model runs entirely on your machine,
  your conversation doesn't leave it.
- **In the public swarm — only partly.** Connections between computers are
  encrypted, so nobody watching the internet can read them. But the computers
  doing the work for you do see what they're working on, and a determined
  person running one of them could reconstruct your question. **Don't send
  anything sensitive through the public swarm.**
- **Start and finish on this computer — harder to read, still not private.**
  When your computer holds a model's first and last parts, you can have it do
  the first and last steps itself (switch it on per model on the model's card
  on the Dashboard; it is off unless you do, so replies take the fastest
  route). Other computers then never receive your typed text or the reply —
  only the numbers in between. Those numbers can still reveal much of
  what you wrote, so it is a real improvement but not a guarantee, and replies
  get slower.
- **Private Mode** keeps your questions on your own linked devices and, by
  default, on other SwarmLLM computers it treats as local: any on your network,
  or any that answer in under about 2.5 milliseconds. In a shared building or on a fast
  city network that can include strangers — `private_mode_allow_lan = false` in
  the config file turns that part off. Your computer still helps others with
  what it can spare. Switch Private Mode on under **More → My Devices** in the
  app.

The model list in the app shows which models are **on this computer**. The
details are in the
[security guide](https://enapt.github.io/SwarmLLM/architecture/security.html).

## Help build the swarm

How big a model the swarm can run, and how fast, is set by who is online. A
model too big for one computer answers fastest when the computers holding it
are **near each other**, because every word of the reply passes through all of
them. Computers on different continents work together too, but nearby is
faster.

So the swarm needs **more computers, and enough of them close together.** No
amount of code can do that part — only people can.

![The network map, lighting up the countries with SwarmLLM computers online](docs/images/network-map.png)

- **Install it, leave it running, and bring someone near you** — a friend
  across town, a housemate, your office. They don't need to set anything up:
  they install it too, and the computers find each other.
- **[Find people near you on Discord](https://discord.gg/nq9be3u828)** and
  team up.
- **Star this page** so others can find it.

Computers near each other already share out a big model's parts and run it
together on their own, and where there aren't enough of them nearby, the swarm
teams up computers further away.

## Get help

**The common first-run problems:**

- **The browser didn't open.** With SwarmLLM's window open, go to
  `localhost:8800` in your browser.
- **Windows or macOS won't start it.** Both warn about apps that aren't
  registered with Microsoft or Apple yet; [Get started](#get-started) shows the
  one-time click past it.
- **It closes straight away with *Illegal instruction*.** Your processor is
  from before 2013: take the download with `-baseline` in its name.
- **It doesn't use my graphics card.** It needs an NVIDIA RTX 30-series card or
  newer and, on Windows, the `-gpu` download. Any other card leaves the work to
  the processor.
- **No other computers show up, a download is stuck, or a model is slow.** The
  [troubleshooting guide](https://enapt.github.io/SwarmLLM/troubleshooting.html)
  goes through each.

**Still stuck?** Ask on **[Discord](https://discord.gg/nq9be3u828)** or open an
**[issue](https://github.com/enapt/SwarmLLM/issues)**, and paste the report
from **Settings → Testing & Diagnostics → Copy diagnostics** (or run
`swarmllm diagnostics`). It is safe to post in public: no keys, no invite
codes, and network addresses are replaced with placeholders.
[What else helps](docs/TESTING.md). Ideas and questions go in
**[Discussions](https://github.com/enapt/SwarmLLM/discussions)**; please report
security problems privately ([SECURITY.md](SECURITY.md)).

## Common questions

**What's the catch?** There's nothing to buy — no account, no ads, no
cryptocurrency. The only cost is your own electricity and internet while your
computer helps others. It's a community project: the app is free and open
source, and the computing power comes from people who leave it running.

**Can someone use the swarm without helping?** Not for long. Other computers
run your chats only while yours shares at least two parts of a model — leave
auto-manage on and that happens by itself — and only while it stays up to date.
A computer that shares nothing can still see the swarm, and still run the
models it holds itself. The list of computers on the Dashboard shows, for each
one, how many chats it ran for yours and how many yours ran for it, so anyone
can see a computer that only takes. Those counts are what your own computer
saw, and nothing is charged or paid by them.

**How is this different from Ollama or LM Studio?** They run AI on one
computer, and they're great at it. SwarmLLM does that too — and also lets
computers pool together, your own devices or the public swarm, to run models
one machine can't hold. ([How it compares with Petals, exo and
others](https://enapt.github.io/SwarmLLM/comparison.html).)

**What do I need?** A Windows, Linux or Apple-chip Mac computer, ideally with
8 GB of memory or more, and a few gigabytes of free disk space per model. A
graphics card makes it much faster but isn't required; the
[download table](#swarmllm) shows which ones it uses. A Mac runs models on the
processor for now — slower than a PC with a gaming card, but a MacBook Air runs
the smaller models.

**Will it slow my computer down?** It can, while it's answering someone.
SwarmLLM keeps a slice of your graphics card free and fits around whatever
memory other programs are already using, but it doesn't know when you're
gaming or busy. If something feels slower, close the SwarmLLM window while
you play, pick a lighter contribution level in Settings, or set a
**Resource Schedule** so it holds back at the times you choose. The download
from the release page runs only while its window is open; the `.deb`/`.rpm`
packages install it as a background service, which starts with the computer
once you enable it.

**How much internet does it use?** Left running with nothing to do, connected
to seven other computers, **up to about 15 MB an hour each way** — what keeps it in
touch with the swarm. It uses more while it shares model parts or works for
others, and nothing while it is closed. In Settings you can cap how fast it
shares parts, and on a connection your computer marks as metered (like a
phone's hotspot) it pauses its own downloads and its work for others — or you
can tell it to pause them always.
<!-- idle traffic measured on v0.3.300: total less parts, inference and relay, 10-min samples 15-45 min after a start: in 6.9-9.8, out 5.3-15.2 MB/h; and on main 2026-11-19 over 18.9 min ~30 min after a start: in 14.0, out 11.3 MB/h; seven computers connected. Over half the upload is forwarding other computers' gossip and answering their DHT lookups (FUTURE_WORK #91 (2n)) -->

**How much disk space?** SwarmLLM keeps what it stores within a disk limit —
50 GB by default — which you can change in Settings. Whatever the limit, it
always leaves at least a tenth of your disk free.

**Is it a virus?** No. Every line of the program is public for anyone to
inspect, and SwarmLLM's automatic updates only install releases signed by the
project. Windows and macOS warn you the first time only because the app isn't
registered with Microsoft or Apple yet — common for small free projects. Other
computers in the swarm can never run programs on yours: they only exchange
parts of AI models and the numbers the AI works with.

**How do I remove it?** Close the SwarmLLM window, then delete the folder you
unpacked and the folder where it keeps models: `%APPDATA%\swarmllm` on Windows,
`~/Library/Application Support/swarmllm` on a Mac, `~/.local/share/swarmllm`
on Linux.

**Which models can I run?** Popular open models — Llama, Qwen, Gemma, gpt-oss,
Mistral, Phi, GLM and more, from small ones that run on a laptop up to a
70-billion-parameter Llama shared across the swarm. The app shows which ones
your computer, or the swarm, can actually run.

## For developers

*(You can skip this part if you just want to chat.)*

[![CI](https://github.com/enapt/SwarmLLM/actions/workflows/ci.yml/badge.svg)](https://github.com/enapt/SwarmLLM/actions/workflows/ci.yml)
[![Rust 1.90+](https://img.shields.io/badge/rust-1.90%2B-orange.svg)](https://www.rust-lang.org/)

### Use it as an API

**A free OpenAI- and Anthropic-compatible endpoint on your own machine.** Point
any agent, coding assistant or chat app at `http://localhost:8800` — no
per-token bill, and models bigger than your machine behind the same URL. Copy
your key from **Settings → Access Token** in the app:

```bash
export SWARMLLM_KEY=...   # from Settings → Access Token

curl http://localhost:8800/v1/chat/completions \
  -H "Authorization: Bearer $SWARMLLM_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model": "llama-3.2-3b-instruct-q4-k-m",
       "messages": [{"role": "user", "content": "Hello!"}]}'
```

As a Claude Code backend:

```bash
ANTHROPIC_BASE_URL=http://localhost:8800 ANTHROPIC_AUTH_TOKEN="$SWARMLLM_KEY" \
  claude --model qwen2.5-coder-7b-instruct-q4-k-m
```

**Works with the tools you already use.** Any app that takes an
OpenAI-compatible address — for example Open WebUI, LibreChat, Continue, Cline
or Home Assistant — can use SwarmLLM: give it `http://localhost:8800/v1` and
the key. Anthropic clients like Claude Code take `http://localhost:8800`, as
above.

Also included: tool calling with local models, streaming, an MCP server, and
optional routing to 12 cloud providers with your own keys. Agents send long
prompts: a node serves 65,536 tokens per conversation by default (or the
model's own limit, if smaller), enough for an agent's first turn, and
`max_seq_len_override` under `[inference]` in `config.toml` sets another. That
setting covers the parts of a model your computer runs; a part running on
another computer follows that computer's own setting, and the swarm routes
around one that is set too short.

- **[API reference](https://enapt.github.io/SwarmLLM/api/openai.html)** — OpenAI, Anthropic, Responses and MCP
- **[Claude Code](https://enapt.github.io/SwarmLLM/api/anthropic.html)**, **[OpenClaw](integrations/openclaw/)** (a plugin that adds SwarmLLM to OpenClaw's setup wizard: `openclaw plugins install clawhub:openclaw-plugin-swarmllm`) and **[Continue, Cursor and other MCP clients](https://enapt.github.io/SwarmLLM/api/mcp.html)** — setup notes
- **[Configuration](https://enapt.github.io/SwarmLLM/configuration/reference.html)** and **[command line](https://enapt.github.io/SwarmLLM/configuration/cli-env.html)**
- **[Architecture](docs/ARCHITECTURE.md)** ([every document, one page](docs/README.md)), **[performance](https://enapt.github.io/SwarmLLM/operations/performance.html)** and **[how it compares](https://enapt.github.io/SwarmLLM/comparison.html)**

To build it yourself:

```bash
# Requires Rust 1.90+
git clone https://github.com/enapt/SwarmLLM.git && cd SwarmLLM
cargo build --release
```

GPU builds — the build command for each release variant — are in [CONTRIBUTING.md](CONTRIBUTING.md).
**[Contributing](CONTRIBUTING.md)** covers building, testing and sending a pull
request; the **[changelog](CHANGELOG.md)** says what changed recently.

## Built in the open

SwarmLLM is built by a human developer working with Claude Code, an AI
programming assistant: the human sets the direction, tests and reviews, and
Claude writes the code. We say so openly so you can judge the project on its
merits. Every change is checked by thousands of automated tests
(5393 lib tests + 80 integration tests) before it ships, and regular
automated audits are logged in the repository. Scrutiny and contributions are
welcome.

## License

Dual-licensed under [MIT](LICENSE-MIT) and [Apache 2.0](LICENSE-APACHE).
