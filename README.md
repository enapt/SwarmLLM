# SwarmLLM

[![Release](https://img.shields.io/github/v/release/enapt/SwarmLLM?include_prereleases&label=release)](https://github.com/enapt/SwarmLLM/releases)
[![Discord](https://img.shields.io/badge/discord-join%20chat-5865F2.svg?logo=discord&logoColor=white)](https://discord.gg/nq9be3u828)
[![GitHub stars](https://img.shields.io/github/stars/enapt/SwarmLLM?style=flat&label=stars)](https://github.com/enapt/SwarmLLM)
[![License: MIT/Apache-2.0](https://img.shields.io/badge/license-MIT%2FApache--2.0-blue.svg)](LICENSE-MIT)
[![CI](https://github.com/enapt/SwarmLLM/actions/workflows/ci.yml/badge.svg)](https://github.com/enapt/SwarmLLM/actions/workflows/ci.yml)
[![Rust 1.90+](https://img.shields.io/badge/rust-1.90%2B-orange.svg)](https://www.rust-lang.org/)

## Run AI on your own computer. Run bigger AI together.

SwarmLLM is a free app that gives you a ChatGPT-style assistant running on
your own computer, using open AI models from Meta, Google, OpenAI, Alibaba,
Mistral and others. When a model is too big for one machine, computers running
SwarmLLM team up over the internet and run it together, each holding part of
it. Teamed with a computer on another continent, a laptop runs a 14-billion-
parameter model faster than it can alone, and models no home computer can
hold, like Llama 3.3 70B, run across several.

**No account · No subscription · No ads · No crypto · Open source · Updates itself**

**[Download](#get-started)** · **[What people use it for](#what-people-use-it-for)** · **[Join the Discord](https://discord.gg/nq9be3u828)** · **[Get help](#get-help)** · **[For developers](#for-developers)**

![The SwarmLLM chat: two everyday questions, each answered by Llama 3.2 3B on this computer in about a second](docs/images/chat.png)

> [!IMPORTANT]
> **Keep automatic updates on, or your computer drops off the swarm.** New
> versions come out often, sometimes more than one a day, and **a computer two
> or more releases behind is disconnected until it updates.** Updates are on
> unless you turned them off: **Settings → Software updates** should say
> *Install automatically and restart when idle*. The `.deb`/`.rpm` packages and
> the Docker images can't update themselves — install the new package, or pull
> the new image, when a release comes out.

## Get started

Pick the download for your computer from the
[latest release page](https://github.com/enapt/SwarmLLM/releases/latest):

| Your computer | Download | Runs models on |
|---|---|---|
| Windows with an NVIDIA RTX 30-series card or newer | `swarmllm-windows-x86_64-gpu.zip` | the graphics card and the processor |
| Windows, any other (AMD or Intel graphics, no card, not sure) | `swarmllm-windows-x86_64-cpu.zip` | the processor |
| Mac with an Apple chip (M1 or newer) | `swarmllm-macos-aarch64.tar.gz` | the processor, for now |
| Linux with an NVIDIA RTX 30-series card or newer | `swarmllm-linux-x86_64-cuda.AppImage` | the graphics card and the processor |
| Linux, any other | `swarmllm-linux-x86_64.AppImage` | the processor |

Macs with an Intel chip aren't supported yet. A processor from before 2013
needs the download with `-baseline` in its name, which runs on the processor
only.

**Windows**

1. Right-click the downloaded file and choose **Extract All**.
2. Open the extracted folder and double-click **`swarmllm.exe`**. If Windows
   shows a blue box saying *"Windows protected your PC"*, click **More info**,
   then **Run anyway** — it says that about programs from small projects that
   aren't registered with Microsoft yet.
3. A black window with scrolling text appears: that *is* SwarmLLM. **Leave it
   open** (minimising is fine) — closing it switches SwarmLLM off. The app
   opens in your web browser by itself.

**Mac**

1. Double-click the download to unpack it, and keep the folder in
   **Documents** or **Downloads** — not in Applications, where it can't update
   itself.
2. Double-click **`swarmllm`**. macOS blocks the first launch because the app
   isn't registered with Apple yet: open **System Settings → Privacy &
   Security**, click **Open Anyway**, and double-click it again.
3. A Terminal window opens — that's SwarmLLM running, so leave it open. The
   app appears in your web browser.

**Linux**

1. Make the download runnable: right-click it, choose **Properties →
   Permissions** and tick **Allow executing file as program** (or run
   `chmod +x` on it in a terminal).
2. Double-click it. It has no window of its own: the app opens in your web
   browser by itself, and its **Stop** button switches SwarmLLM off. Keep the
   file where you can change it, such as **Downloads**: it updates itself by
   replacing that file.

Rather use a terminal? The `.tar.gz` downloads hold the same program: unpack
one and run `./swarmllm run`.

**Then pick a model and start chatting.** The app shows which models fit your
computer. Your first one is a one-time download of a few gigabytes. If the
browser doesn't open by itself, type `localhost:8800` into its address bar.

![The Models tab: search for a model, see its size and whether it runs on your computer, and download it](docs/images/models.png)

**And leave it running, and tell someone near you.** While SwarmLLM is open,
your computer helps the swarm with what it can spare, and every computer nearby
makes bigger models faster for everyone around it —
[here's why](#help-build-the-swarm).

<details>
<summary>Docker or Linux packages?</summary>

The `.deb`/`.rpm` packages (which run as a background service and don't
update themselves) are on the same release page, the Docker images are
`ghcr.io/enapt/swarmllm:latest` (`:latest-cuda` for an NVIDIA card), and
step-by-step help for every system is in the
**[installation guide](https://enapt.github.io/SwarmLLM/getting-started/installation.html)**.

</details>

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

## How fast is it?

<!-- speeds:begin, reviewed for 0.3.333-alpha. Refreshed at every release: .claude/rules/completeness.md § "README speeds" -->
Speed is in **tokens a second**: a token is a word or part of one, and most
people read about 5 a second. The figures are from the project's test laptop,
with an 8 GB NVIDIA RTX 3070 graphics card and an 8-core AMD Ryzen 7 5800H
processor, on its own or teamed up with volunteers' computers.

<!-- release-check:begin -->
<!-- from the v0.3.331 release check's speed step, timed again on the published release with the machine idle, the check's own figures set aside -->
**On one computer.** Each model reads a 1,800-token document and writes 128
tokens about it.

| Model | Runs on | Writing (tokens a second) | Reading (tokens a second) |
|---|---|---|---|
| Qwen2.5 Coder 7B | the graphics card | 85–87 | 2,140–2,240 |
| Qwen2.5 14B | card and processor (too big for the card) | 17.1–17.2 | 600–610 |
| Qwen3 30B-A3B (2-bit) | card and processor (a mixture of experts, too big for the card) | 27.9–28.0 | 240–250 |
| Llama 3.2 3B | the processor only | 20.1–20.5 | 90–100 |
<!-- release-check:end -->
<!-- release-check:skipped v0.3.332 — its speed step ran with the processor at 93-95 C (the processor arms 18.4-19.6 against 20.1-20.5 idle, one card-and-processor sample 0.73x, level 0.99x when re-read cool at REPS=6), so the v0.3.331 re-run stands -->

**Across computers.** The same laptop, in Thailand, asking a volunteer's
computer in Australia with a 12 GB RTX 3060 card, about 115-135 ms there and back.
When a model is split, a small helper guesses the next few words and the big
model checks them all at once, so each trip across the long link brings back
several words.

| Model, and how it is shared | Writing code | Writing prose |
|---|---|---|
| Qwen2.5 14B, about a sixth on this laptop and the rest in Australia | 55.0–61.9 | 20.6–28.8 |
| Qwen2.5 14B, half on each, set to "Start and finish on this computer" | 35.0–35.5 | 13.7–13.8 |
| Qwen3.5 9B, about half on this laptop and half in Australia, a smaller Qwen 3.5 guessing on this laptop's card | 26.5–28.2 | 16.5–17.9 |
| Qwen3.8 27B, the whole model on the computer in Australia, 26 of its 64 layers on its card and the rest on its processor | 6.3–10.8 | 4.5–5.4 |
<!-- measured on: the 14B sixth-and-rest row main as v0.3.322 ships it (real_link.sh flowwide, TAG=cand322 arms 2-3, 11-30 19:48-20:01Z, ABBA against the published v0.3.321 in arms 1 and 4 — code medians 58.1 / 57.7, prose 25.0 / 25.6, level; this computer on main 42c1f4cb2's CUDA build, later commits off the inference path; the far computer aa3d1e66 on v0.3.321 holding layers [8, 48), all 40 on its card; the planner's own cut [0, 8) here, the flow balance stepping to 9-10; the 1.5B helper on this card, the owner's reply store off, 160-token greedy replies, 116-130 ms; the client's decode_tok_s, 24 of 24 served: code 54.97-61.89 (medians 56.3 / 57.6), prose 20.64-28.80 (medians 24.5 / 26.5)); the laptop-alone 14B figures below the published v0.3.321 (real_link.sh TAG=readme321 locald arms 1, 3 and 5, 11-30 19:01-19:09Z, interleaved with dsdw arms, the client's decode_tok_s — the node's own decode_ms within 1% — code 17.53 / 16.58 / 15.35, prose 13.57 / 13.91 / 13.09); the "start and finish" row the published v0.3.319 (real_link.sh TAG=readme320 dsdwfit × 2, 11-30 01:03-01:06Z, one sitting, aa3d1e66 on v0.3.319 holding shards 4-11, 119-126 ms, the 0.5B helper on the card, the client's decode_tok_s: code 34.98 / 35.47, prose 13.69 / 13.76, the node's decode_ms within 1%; the prose reply differs from .305's from its 178th character, so its helper kept 94 of 251 guesses against 102 of 249, each check 152-162 ms as before) and its processor-helper figures the published v0.3.321 (real_link.sh dsdwfit with SWARMLLM_PROCESSOR_MODELS=qwen2.5-0.5b-instruct-q8-0, drafter_on_card=false in every reply; TAG=readme321h arms 2-3 and readme321h2 arms 1-2, 11-30 19:39-20:10Z, aa3d1e66 on v0.3.321 with the far layers all on its card, 119-127 ms; the client's decode_tok_s, the node's own decode_ms within 1%: code 19.16 / 22.77 / 22.49 / 23.99, prose 8.08 / 12.02 / 11.93 / 9.74; readme321h arm 1 left out — AU had loaded its slice with 11 of 26 layers on its card while something else held the card, prose 6.22, code 16.46); every figure the node's own decode_ms (the client's wall clock stepped, gotcha #1112); the Qwen3.5 9B row main as v0.3.324 ships it (real_link9b.sh flowc, rf9b_1202 arms 1 and 4 of an ABBA against SWARMLLM_FLOW_LIVE=128 in arms 2-3, 12-02 20:19-20:24Z; this computer on main 5cddb627b's CUDA build — later commits off the inference path — holding parts 0-4 [0, 17) with Qwen3.5-2B Q8_0 guessing on its card, 5-9 and the head on aa3d1e66's card on v0.3.323, ~133 ms; 160-token greedy replies, the client's decode_tok_s, every reply flowed: code 26.47 / 28.22, prose 16.48 / 17.94; 128 live rows: code 26.09 / 30.90, prose 17.78 / 17.72); the 27B row main as v0.3.322 ships it (main 42c1f4cb2's CUDA build as the live node, later commits off the inference path; the far computer on v0.3.321) (tier27_1130, the live node's own route: the whole model to AU aa3d1e66, card_layers 26, the rest on its processor, its block drafter in system memory; ask_tier.py, 160 tokens, thinking off, code and prose twice each after a warm-up, 11-30 18:47-18:51Z: code 8.2 / 7.71, prose 4.76 / 4.83); and split27d_1201's whole arm, main as v0.3.323 ships it (12-01 07:33-08:12Z, the far computer on v0.3.322, the same route held whole to AU, three code and three prose 160-token greedy replies: code 6.25 / 10.12 / 10.77, prose 5.10 / 4.47 / 5.41) -->

These replies always take the model's likeliest next word. Many chat apps ask
for some randomness instead (a "temperature" of 0.7 to 1.0): on the 14B split
such replies ran a tenth to a quarter slower, since a random pick is harder to
guess.

On its own this laptop writes the 14B's code at 15.4–17.5 tokens a second and
its prose at 13.1–13.9, so the two continents together write code three
to four times as fast, and prose one and a half to two times as fast. Code is easier to
guess, and the guesses keep the long link busy ([how](docs/plans/faster_than_local.md)).
"Start and finish on this computer" is that fast only while its small helper
model fits on this laptop's card beside the 14B: with other programs holding a
gigabyte of the card, the helper runs on the processor and the split writes
19–24 tokens a second of code and 8–12 of prose.

**Against llama.cpp.** The same laptop and the same 1,800-token document, the
two programs run one after the other, llama.cpp on its best settings and, on
the graphics card, asked the same way as SwarmLLM, through its own server:

| Model, and where it runs | Writing: SwarmLLM | Writing: llama.cpp | Reading: SwarmLLM | Reading: llama.cpp |
|---|---|---|---|---|
| Qwen2.5 Coder 7B, the graphics card | 78–84 | 60 | 2,050–2,170 | 2,050–2,070 |
| Llama 3.2 3B, the processor only | 18–20 | 14–15 | 91–96 | 79–80 |

On the card SwarmLLM writes about a third faster and reads the document at
about the same speed. On the processor it writes about a third faster and reads
the document about a sixth faster.
<!-- measured on: both programs in one sitting, 12-05 21:39-21:52Z (~/swarmllm-gate-common/vs_llamacpp.sh, ~/swarmllm-gate/deep/vsllama-1205-2139/): SwarmLLM the published v0.3.331 as the release check runs it (its own 1,812-token document, 128 tokens written, the reply store off, two runs of two replies, range across all four; its runs before and after llama.cpp level: card writing 78.3-83.7 / 77.9-81.3, processor 18.1-19.1 / 19.2-19.7); on the card llama.cpp 4b1a27f's llama-server (-ngl 99, flash attention on, no prompt cache) asked by the SAME client, nonces and warm-up (reading 2,048-2,071, writing 60.1-60.4) — llama-bench reads back to back and never meets the card's clock drop after ~2 s idle (flash attention on: it read 2,237-2,252 and wrote 61.3-61.8, one written sample of 98.6 set aside; off: wrote 57.4-57.6, one read sample of 8,059 set aside); on the processor llama.cpp's CPU-only build in llama-bench, 8 threads (4: reading 52.1-53.0, writing 12.8-14.6). llama.cpp ran 7-10% under its 11-29 sitting with the same build (server writing 64.4-64.9, 8-thread processor writing 15.6-16.4) while SwarmLLM matched its own; nothing in the card telemetry marks the sitting. 0 driver events. -->

**Deep into a conversation.** With about 8,000 tokens of conversation already
read, on the processor only, each program timed by its own benchmark tool:

| Model | Writing: SwarmLLM | Writing: llama.cpp | Reading: SwarmLLM | Reading: llama.cpp |
|---|---|---|---|---|
| Llama 3.2 3B | 12.1–12.4 | 8.0–8.1 | 69–70 | 62–63 |
| Qwen2.5 Coder 7B | 7.2–7.3 | 5.3–5.4 | 33–34 | 32 |

That far into a conversation SwarmLLM writes about half as fast again as
llama.cpp on the 3B and about a third faster on the 7B, and reads a little
faster.
<!-- measured on: v0.3.329 — the processor decode change it ships (#546), timed on main `d0fb5dff8` (the same code) in one sitting 2026-12-04 07:30-07:56Z, live node stopped, 10 threads, no card, arms llama.cpp/ours/ours/llama.cpp per model (~/swarmllm-gate/pv546/depth.sh): ours `prefill_bench` PROMPT=8000 DECODE=32 (decode 80.7/82.5 and 137.4/139.2 ms a token at ~8,016 positions; prefill 69.1/69.5 and 33.7/33.3 tok/s), llama.cpp `llama-batched-bench` 4b1a27f `-c 8200 -npp 8000 -ntg 32 -npl 1 -t 10 -ngl 0` (S_TG 8.03/8.06 and 5.28/5.40, S_PP 62.96/61.83 and 31.89/32.01). Evidence: docs/invariants/inference.md § #179 (#546 paragraph). -->
<!-- speeds:end -->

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
graphics card makes it much faster but isn't required; the table in
[Get started](#get-started) shows which ones it uses. A Mac runs models on the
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
prompts, so raise the context size first (`max_seq_len_override = 32768`
under `[inference]` in `config.toml`). That setting covers the parts of a model
your computer runs; a part running on another computer follows that computer's
own setting, and the swarm routes around one that is set too short.

- **[API reference](https://enapt.github.io/SwarmLLM/api/openai.html)** — OpenAI, Anthropic, Responses and MCP
- **[Claude Code](https://enapt.github.io/SwarmLLM/api/anthropic.html)**, **[OpenClaw](integrations/openclaw/)** (a plugin that adds SwarmLLM to OpenClaw's setup wizard) and **[Continue, Cursor and other MCP clients](https://enapt.github.io/SwarmLLM/api/mcp.html)** — setup notes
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
(5110 lib tests + 80 integration tests) before it ships, and regular
automated audits are logged in the repository. Scrutiny and contributions are
welcome.

## License

Dual-licensed under [MIT](LICENSE-MIT) and [Apache 2.0](LICENSE-APACHE).
