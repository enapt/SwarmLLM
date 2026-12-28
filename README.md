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
- **Faster than llama.cpp.** On an 8 GB laptop graphics card it writes 78–92
  tokens a second to llama.cpp's 61–62; on the processor alone it reads a
  document 1.7× as fast. ([The numbers](#how-fast-is-it))
- **Popular models come with a helper.** On that card Llama 3.1 8B writes code
  at 260–267 tokens a second, 78–79 without the small helper SwarmLLM fetches for it.
- **Faster together.** A 14B model shared between a laptop in Thailand and a
  volunteer's computer in Australia writes code about 3× as fast as the
  laptop can alone, and prose about 1.7× as fast.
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
streaming, tool calls, JSON schemas, questions about pictures and an MCP
server — with no per-token bill,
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

<!-- speeds:begin, reviewed for 0.3.366-alpha. Refreshed at every release: .claude/rules/completeness.md § "README speeds" -->
Speed is in **tokens a second**: a token is a word or part of one, and most
people read about 5 a second. The figures are from the project's test laptop,
with an 8 GB NVIDIA RTX 3070 graphics card and an 8-core AMD Ryzen 7 5800H
processor, on its own or teamed up with volunteers' computers.

<!-- release-check:begin -->
<!-- from the v0.3.366 release check, timed on the downloaded release -->
**On one computer.** Each model reads a 1,800-token document and writes 128
tokens about it.

| Model | Runs on | Writing (tokens a second) | Reading (tokens a second) |
|---|---|---|---|
| Qwen2.5 Coder 7B | the graphics card | 91–93 | 2,190–2,280 |
| Qwen2.5 14B | card and processor (too big for the card) | 15.1–15.8 | 730–760 |
| Qwen3 30B-A3B (2-bit) | card and processor (a mixture of experts, too big for the card) | 36–40 | 1,040–1,050 |
| Llama 3.2 3B | the processor only | 19.7–20.2 | 140–150 |
<!-- release-check:end -->

**With a helper.** For many popular models SwarmLLM also fetches a small helper
by itself. It guesses the next few words, and the model checks them all at once
and keeps only those it would have written. The same laptop, 128 tokens of a
reply to a short question:

| Model, and where it runs | Code | Code, no helper | A story | A story, no helper |
|---|---|---|---|---|
| Llama 3.1 8B, the graphics card | 260–267 | 78–79 | 99–100 | 61–62 |
| Qwen3 8B, the graphics card | 118–161 | 70–71 | 95–99 | 61–66 |
| Qwen3 4B, the graphics card | 189–209 | 98–116 | 132–155 | 86–95 |
| Llama 3.1 8B, the processor only | 25–30 | 10 | 12–14 | 8.5–8.8 |
<!-- measured on: main's CUDA builds of 12-27 (the code v0.3.363 ships), wholecpu.py under iso.sh (~/swarmllm-gate/n1227/end/whole8.sh), greedy, streamed, first to last token, two runs an arm in the order off/on/on/off, live node stopped, Q4_K_M, default context: Llama 3.1 8B on the card again on the published v0.3.366, 12-28 09:48-09:50Z (~/swarmllm-gate/n1228/bench366/l8card.out, DFlash 626 MB, lending its room), Qwen3 8B and 4B 12-26 22:22-22:28Z (batchq3b.sh, DFlash 2; Qwen3 thinks first, so these are mostly its thinking), Llama 3.1 8B on the processor 12-27 (one run an arm: 30.0 / 10.3 / 14.0 / 8.5) and once more on the published v0.3.366, 12-28 10:01-10:06Z (l8cpu.out: 25.4 / 9.9 / 12.1 / 8.8). -->

**The first word.** How long a model that is not loaded yet takes to its first
word, and how long the next question waits, on the same laptop:

| Model, and where it runs | First question | Next question |
|---|---|---|
| Llama 3.2 3B, the processor only | 1.6–2.3 s | 0.3 s |
| Llama 3.1 8B, the processor only | 3.3–4.4 s | 0.6 s |
| Llama 3.1 8B, the graphics card | 1.6–4.8 s | under 0.1 s |
| Qwen2.5 Coder 7B, the graphics card | 3.1–3.4 s | under 0.1 s |
<!-- measured on: the published v0.3.366, 12-28 09:45-09:48Z and after the day's campaign (~/swarmllm-gate/n1228/bench366/first.py under n1224/iso.sh, first.out), a new node every time, two runs a row on the processor and three on the card (8B 1.64 / 3.19 / 4.83, 7B 3.36 / 3.24 / 3.05; next question 0.04-0.09), the model's files read before (in the computer's file cache, which the card runs did not check: the 8B's spread is likely that), short questions, raw clock. -->

**On other people's computers.** Two volunteers' computers without a graphics
card we use, each running the whole model on its processor, asked from the
laptop in Thailand while their owners may have been using them:

| Model | Computer | Writing (tokens a second) | Reading a 1,700-token document |
|---|---|---|---|
| Llama 3.2 3B | a Mac mini with an Apple M4 | 42–50 | about 170 |
| Qwen3.5 4B | the same Mac mini | 25–45 | about 120 |
| Llama 3.1 8B | the same Mac mini | 18–19 | |
| Ornith 1.5 9B | the same Mac mini | 15 | about 70 (850 tokens) |
| Llama 3.2 3B | a Windows PC with an Intel Core i7-4770, a processor from 2013 | 9–14 | about 48 |
<!-- measured on: the published v0.3.366 on all three computers, 12-28 09:43-09:45Z (~/swarmllm-gate/n1228/bench366/peer.py, mac.out, win.out), greedy, streamed, 128 tokens a reply, two stories, two code questions and the release check's document, first to last token on the raw clock at the asking end; reading = the prompt over the wait for the first word less one round trip. The Mac's owner was testing on it in the same half hour. Its 8B and 9B rows are its owner's own figures on the published v0.3.366 the same day, warm, whole on the Mac, asked from outside it, network included: 8B code 17.7-19.0 and prose 18.0-19.4 (11.9-13.6 and 11.2-12.3 in their earlier run), 9B 15.1-15.5, 849 tokens read in 12.47 s. -->

**Several chats at once** share the helper, and the model checks all their
guesses in one go. Qwen3.5 4B on the same graphics card writes 163–174 for one
chat, 165–247 for two between them and 181–228 for three.
<!-- measured on: Qwen3.5 4B: main's CUDA build of 12-27 (the code v0.3.365 ships), ~/swarmllm-gate/n1227/batch/par.sh, ~/swarmllm-gate/n1228/batch/notes365.out ("card, 4B prose"), greedy, streamed, 200 tokens a reply, four arms, the first question of each, on a clock nothing adjusts (CLOCK_MONOTONIC_RAW); once more on the published v0.3.366, 12-28 10:00Z (~/swarmllm-gate/n1228/bench366/chats.out): 163.8 / 247.3 / 181.1. -->

**Across computers.** The same laptop, in Thailand, asking a volunteer's
computer in Australia with a 12 GB RTX 3060 card, 130 to 150 ms there and back.
When a model is split, a small helper guesses the next few words and the big
model checks them all at once, so each trip across the long link brings back
several words.

| Model, and how it is shared | Writing code | Writing prose |
|---|---|---|
| Qwen2.5 14B, this laptop alone | 12.7–15.5 | 12.5–16.2 |
| Qwen2.5 14B, about a sixth on this laptop and the rest in Australia | 36.5–53.0 | 21.3–24.2 |
| Qwen2.5 14B, half on each, set to "Start and finish on this computer" | 26.2–26.3 | 11.5–11.8 |
| Qwen3.5 9B, about half on this laptop and half in Australia, a smaller Qwen 3.5 guessing on this laptop's card | 26.4–28.5 | 16.7–17.0 |
| Mistral 7B, a third on this laptop and the rest in Australia | 21.5–38.3 | 14.6–23.2 |
| Mistral 7B, about a quarter on this laptop without its graphics card and the rest in Australia | 12.2–12.7 | 10.0–10.3 |
| GLM-4 9B, a third on this laptop and the rest in Australia | 39.2–40.7 | 11.8–14.3 |
| Qwen3.8 27B, a third on this laptop and the rest in Australia (too big for either card) | 14.2–16.8 | 8.8–9.0 |
| Gemma 4 12B, a fifth on a home server without a graphics card, most on this laptop and the end in Australia | 12.3–15.1 | 8.0–9.1 |
<!-- measured on: Qwen2.5 14B, alone and with the rest in Australia: the published v0.3.366 on both computers, 12-28 10:12-10:19Z (~/swarmllm-gate/deep/fr/real_link.sh, TAG=n366a, arms locald / flowwide, one run each, three code and three prose prompts, 160 tokens, greedy, after a warm-up, the 1.5B helper on this card in both, the client's decode_tok_s): alone code 15.53 / 12.65 / 14.19, prose 12.61 / 12.45 / 16.17; split code 52.96 / 39.84 / 36.45, prose 21.33 / 24.15 / 23.25; the means are 3.05x and 1.67x. Its "start and finish" row is the older one described below. Gemma 4 12B: main's CUDA build of 12-26 (the routing v0.3.362 ships) on this laptop, layers 9-44 of 48, the published v0.3.361 on a home server (i5-10500T, no card, 1-2 ms away, layers 0-9) and in Australia (aa3d1e66, layers 44-48, ~146 ms), 12-26 07:05-07:26Z, 100-160 tokens, greedy, a new question every ask, the client's reply_tokens_per_s on the raw clock, the planner's own route (~/swarmllm-gate/n1226day/live777.sh with QSET=q_live2, repro781.sh b): code 13.05 / 14.72 / 12.71 / 15.08 / 12.34, prose 8.16 / 8.01 / 9.01 / 8.99 / 9.05. Mistral 7B without the laptop's card: main `ea16ffb94`'s CUDA build (what v0.3.361 adds to it is storage, planning and lookups) with CUDA_VISIBLE_DEVICES=-1 on this laptop, parts 0-1 of 9 here, the published v0.3.360 in Australia (aa3d1e66), 12-25 19:20-19:28Z, ~150 ms round trip, 160 tokens, greedy, after three warm-ups, the client's decode_tok_s, arms new / off / off / new (~/swarmllm-gate/n1225/link756.sh, TAG=n1225_756_cpu; Qwen2.5 0.5B guessing on the processor): code 12.67 / 12.24 against 5.98 / 6.16 with no guessing, prose 10.27 / 9.98 against 5.31 / 5.51. Mistral 7B and GLM-4 9B: main e580b8eaa's CUDA build (the code v0.3.360 ships) on this laptop, the published v0.3.359 in Australia (aa3d1e66), 12-24 22:24-22:39Z, 146-148 ms minimum round trip, 160 tokens, greedy, after three warm-ups, the client's decode_tok_s on the raw clock, arms new / old / old / new (~/swarmllm-gate/n1225/link752.sh, TAG=n1225_752_mistral and _glm; parts 0-2 of 9 and 0-3 of 11 here; Llama 3.2 1B Q8_0 guessing on this card): Mistral code 34.99 / 38.34 against 7.11 / 7.37 without the helper, prose 23.21 / 22.79 against 6.43 / 6.42; again 12-25 00:44-00:48Z (link760b.sh, TAG=n1225_760b, d0182ddad's build, 41% of trips a whole round trip late) code 21.54 / 21.73, prose 14.63 / 14.75; GLM code 39.22 / 40.65 against 7.98 / 8.02, prose 14.25 / 11.82 against 6.15 / 6.13. Every other across-computer row main e61a6a0bd's CUDA build on this laptop against the far computer aa3d1e66 in Australia on the published v0.3.357, 12-22 19:03-19:29Z, 131-139 ms minimum round trip, greedy replies after a warm-up. The 14B that evening: ~/swarmllm-gate/deep/fr/real_link.sh, 160 tokens, the client's decode_tok_s, alone and split in one sitting, mirrored (TAG=n1223a, arms locald / flowwide / flowwide / locald, three code and three prose prompts, the 1.5B helper on this card in every arm: alone code 16.11 / 15.69 / 16.70 / 17.21 / 14.46 / 16.23, prose 13.55 / 13.24 / 16.07 / 13.99 / 13.99 / 16.58; split code 50.81 / 41.64 / 32.38 / 57.73 / 43.79 / 36.65, prose 22.53 / 24.26 / 18.61 / 23.79 / 23.24 / 22.29); "start and finish" TAG=n1223s dsdwfit x2 (code 27.06 / 27.24, prose 11.91 / 12.16); the 9B real_link9b.sh TAG=n1223_9b flowc x2 (code 27.32 / 29.50, prose 17.57 / 17.25). The 27B: ~/swarmllm-gate/n1223/real/final27.sh, two arms, thinking off, 300 tokens of code and 118 of prose, the ask's own reply_tok_s (code 16.47 / 16.94 / 14.70 / 17.35, prose 9.09 / 9.30, copying a passage 28.22 / 25.59); this laptop holds 13 of its parts, Australia layers 21-63. Corrected 12-24: this laptop's clock ran slow that evening (it counted 0.967 s a second, from the system journal over those very minutes), so every figure in the table is that evening's times 0.967; the ones above are as they were timed. Checked again 12-23 23:49 - 12-24 00:06Z on the raw clock (~/swarmllm-gate/deep/fr/real_link_n1224a, main 5482d438b here, the published v0.3.358 in Australia, the same prompts and arms): arm 1 alone code 15.49 / 12.58 / 14.28, prose 13.11 / 12.71 / 13.65; arm 2 split code 8.73 / 7.93 / 8.97, prose 4.82 / 4.92 / 5.26; arm 3 split code 53.78 / 37.49 / 35.9, prose 20.72 / 20.22 / 22.64; arm 4 alone code 15.15 / 13.45 / 14.18, prose 11.65 / 12.65 / 12.69. Arm 2's far copy had 3 of its 40 layers on a card with 2,489 MB free at the load (FUTURE_WORK #461), arm 3's all 40: arm 2 is the sentence below the table, not a row. -->

Mistral and GLM have no small model of their own family: one small Llama guesses
for both, its words matched to theirs by spelling. Without it they wrote 7 to 8
tokens a second of code and 6 of prose over the same link (6 and 5 without the
laptop's graphics card). Mistral's lower figures with the card are from an hour
when the long link was poor.

These replies always take the model's likeliest next word. Many chat apps ask
for some randomness instead (a "temperature" of 0.7 to 1.0): on the 14B split
such replies ran a tenth to a quarter slower, since a random pick is harder to
guess.

Together the two continents write the 14B's code about 3× as fast as the
laptop alone, and its prose about 1.7× as fast. Code is easier to guess, and the
guesses keep the long link busy ([how](docs/plans/faster_than_local.md)).
Both graphics cards need room for it: with the Australian one nearly full, the
same split wrote only 5 to 9, slower than the laptop alone. Once a card has room
again, the model moves onto it.
"Start and finish on this computer" crosses the long link twice for every
check, so it is slower than the usual split. The 27B is newer to this: its
guesses come from the model itself, a few at a time.

**Against llama.cpp.** The same laptop and the same 1,800-token document, the
two programs run one after the other, llama.cpp on its best settings and, on
the graphics card, asked the same way as SwarmLLM, through its own server:

| Model, and where it runs | Writing: SwarmLLM | Writing: llama.cpp | Reading: SwarmLLM | Reading: llama.cpp |
|---|---|---|---|---|
| Qwen2.5 Coder 7B, the graphics card | 78–92 | 61–62 | 2,080–2,200 | 2,140–2,150 |
| Llama 3.2 3B, the processor only | 17.4–20.1 | 15.0–18.9 | 149–155 | 86–94 |

On the card SwarmLLM writes about 1.4× as fast and reads the document as
fast. On the processor it writes about 1.2× as fast and reads the document
about 1.7× as fast.
<!-- measured on: both programs in one sitting, 12-27 22:39-22:50Z (~/swarmllm-gate-common/vs_llamacpp.sh, ~/swarmllm-gate/n1228/vs_llamacpp365.out, rows by lctable.py), the live node stopped: SwarmLLM main `622c6b1f0`'s CUDA build (the code v0.3.365 ships) as the release check runs it (its own 1,751-1,793-token document, 128 tokens written, two runs of two replies, range across all four; card writing 82.8 / 91.9 and 78.4 / 88.8, reading 2,146 / 2,080 and 2,197 / 2,176; processor writing 20.1 / 19.8 and 17.4 / 20.1, reading 152 / 154 and 155 / 149); on the card llama.cpp 0bc838c7 (2026-12-09)'s llama-server (-ngl 99, flash attention on, -c 8192, no prompt cache) asked by the SAME client, nonces and warm-up (writing 61.6 / 61.4, reading 2,148 / 2,142), every one of these on a clock nothing adjusts (CLOCK_MONOTONIC_RAW); on the processor llama.cpp's CPU-only build of the same commit in llama-bench, 8 threads (4 were slower), which times itself on the adjusted clock: 14.1 / 17.8 / 14.1 written and 88.4 / 81.0 read a second as it printed them, times that clock's rate, 1.060-1.064 (clockrate.py before and after). 0 driver events. -->

**Deep into a conversation.** With about 8,000 tokens of conversation already
read, on the processor only, each program timed by its own benchmark tool:

| Model | Writing: SwarmLLM | Writing: llama.cpp | Reading: SwarmLLM | Reading: llama.cpp |
|---|---|---|---|---|
| Llama 3.2 3B | 14.1–14.5 | 7.9–8.4 | 92–96 | 68–70 |
| Qwen2.5 Coder 7B | 7.7–7.8 | 5.4–5.5 | 47–49 | 37 |

That far into a conversation SwarmLLM writes about 1.8 times as fast as
llama.cpp on the 3B and 1.4 times as fast on the 7B, and reads the
conversation about 1.3 times as fast.
<!-- measured on: SwarmLLM main `622c6b1f0` (the code v0.3.365 ships), one sitting 12-27 23:21-23:45Z, live node stopped, 10 threads, no card, arms llama.cpp/ours/ours/llama.cpp per model (~/swarmllm-gate/pv546/depth.sh, out ~/swarmllm-gate/n1228/depth365.out): ours `prefill_bench` PROMPT=8000 DECODE=32 (decode 75.1/73.9 and 137.8/137.9 ms a token at ~8,016 positions; prefill 89.4/86.5 and 45.4/44.4 tok/s), llama.cpp 0bc838c7 (2026-12-09) `llama-batched-bench` `-c 8200 -npp 8000 -ntg 32 -npl 1 -t 10 -ngl 0` (S_TG 7.42/7.81 and 5.18/5.07, S_PP 65.42/64.15 and 34.49/34.58). Both programs count on the clock this computer adjusts, which ran 6.1-7.1% fast in that sitting (clockrate.py before and after), so every figure in the table is the printed one times 1.061-1.071. Evidence: docs/invariants/inference.md § #179 (#546 paragraph). -->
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
auto-manage on and that happens by itself, usually within a minute of starting
(a question asked before then waits for them) — and only while it stays up to
date.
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
Mistral, Phi, GLM, Muse and more, from small ones that run on a laptop up to a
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
(6071 lib tests + 80 integration tests) before it ships, and regular
automated audits are logged in the repository. Scrutiny and contributions are
welcome.

## License

Dual-licensed under [MIT](LICENSE-MIT) and [Apache 2.0](LICENSE-APACHE).
