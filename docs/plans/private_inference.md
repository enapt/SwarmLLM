# Private inference: what this network can promise, and what "no plaintext" would cost (2026-10-23)

**The question** (the user, 2026-10-23): end-to-end encryption with no plaintext anywhere. No
machine but the user's own may be able to read the conversation, while other machines do the
compute. The user also asked whether parallelism would pay for "proper" encryption, and whether
our own kernels could stand in for secure-hardware cards.

**The answer in one line.** A machine that runs PUBLIC layers on the real hidden state can read
it. Hiding the state needs one of three things: cryptography, about two orders of magnitude too
slow on our links; a disguise, broken when the weights are public; or attested hardware, which no
consumer card has. What follows is the evidence, what we promise instead, and the two designs kept
with their triggers (FUTURE_WORK #328, and #327 for the route).

**Read again 2026-12-27**, after a user proposed secret sharing over three groups of peers, or masking
as in Maverick (arXiv 2609.10264). Both exist as measured systems since this autumn, both let the peer
work at its usual speed, and both cost four waits on the network per layer and word: ~12 s a word for a
32B between two homes 30 ms apart. Sharing needs machines that do not compare notes; masking needs a
~1 TB table on the owner's side instead. § 5 has the arithmetic and what would reopen it.

## 1. What a peer reads today

The table is in `docs/ARCHITECTURE.md` § Pipeline Privacy Model:
- The first segment reads token ids, unless `local_embedding_privacy` is on. Even then it is sent
  rows of its own embedding table, which it maps back exactly.
- The last segment samples, so it reads the reply, unless "Start and finish on this computer" is
  on. In a flowing tree the far end draws EVERY row, so it also reads every guess.
- Middle segments read hidden states, which are invertible:
  - 88.4% token accuracy on Llama-65B from any position in a 3-5 machine chain (2503.09022), and
    87-93% across positions.
  - Gaussian noise at σ = 1 still leaves 79.5%, at perplexity 14.2. 4-bit quantization costs
    perplexity 28.3.
  - Over 90% on Llama-3.2 and Phi-3.5 (2503.09291).
  - Keeping the first and last layers local still leaves ~59% recoverable at a 2-layer split
    (2602.16760).
  - Petals' own security page says peers can recover inputs and outputs.

## 2. Why "no plaintext" is not an engineering gap

The attacks above work because the attacker holds the public model. A machine that computes the
public layers on the real state holds everything it needs to invert it. Hiding the state from that
machine leaves exactly three families.

**(a) A disguised state** — permutations, rotations, "equivariant encryption". The machine computes
on a transformed copy at near-zero cost.
- Public weights break the permutation schemes. 2505.18332 recovers prompts "with nearly perfect
  accuracy" from the hidden-dimension permutations of PermLLM (2405.18744), STIP (2312.00025) and
  Centaur (2412.10652). Ritual reproduced it on Llama-3.1-8B: a 50-token prompt in minutes.
- A fixed rotation of the residual stream (QuaRot's invariance, used for privacy) is a Procrustes
  problem against the public Q/K weights. It also falls to norm-matching against the public
  embedding table, which 2606.16461's own attack section calls nearly trivial. Unproven at best.
- Nesa's equivariant encryption (2502.01013) reports +8.88% latency on Llama-3.1-8B. It argues
  security from the size of the permutation space, tests no attack and does not address public
  weights.
- None of these is a basis for a claim.

**(b) Cryptography.** The best measured results for 6B-8B models:

| Work | Model | Time | Link | Traffic | Trust |
|---|---|---|---|---|---|
| PermLLM 2405.18744 | ChatGLM-6B | ~3 s/token; ~7 s/token | 10 ms, 1 Gbps; 20 ms, 100 Mbps | — | 2PC + a permutation assumption |
| Centaur 2412.10652 | LLaMA-7B, 8 in, 1 out | 3.02 s | not stated | 0.39 GB | 2PC, permuted plaintext |
| BumbleBee (NDSS'25) | LLaMA-7B, 8 in, 1 out | 7.96 min | 1 Gbps LAN | 6.27 GB | 2PC |
| SIGMA eprint 2023/1269 | Llama2-7B, 128 tokens | 5.72 min | 305 Mbps, 60 ms | 12.07 GB + 255 GB keys | 2PC + dealer |
| POST 2505.15252 | Vicuna-7B + 68M drafter | ~3.4 s/token (20.32 s a forward ÷ 6.0) | 400 Mbps, 80 ms | — | 2PC, speculative |
| Cachemir 2602.11470 | Llama-3-8B decode | 1.61 min/token | one A100 | — | FHE |
| Cerium 2512.11269 | Llama3-8B, 128-token prefill | 43 s | 8× B200 | — | FHE |
| Belfort (author's post, 2026-11-30) | Llama3-8B decode | ~0.5 s/token | 8× B200 | — | FHE, ~45 GiB of keys |
| Gupta, Katz, Miers eprint 2026/1849 † | Llama-2 7B; 70B | 2.0; 5.2 s/token | 12 and 22 ms, 3-4 Gbps | 27; 136 MB/token | 2 servers that do not collude |

† Read 2026-12-27 from excerpts only: ePrint refused the download.

Our link is Chiang Mai ↔ Melbourne: a 387 ms minimum round trip and a home uplink of ~50 Mbit/s.
- PermLLM's ~20 rounds a layer, across 28 layers at 390 ms, is ~220 s a forward from latency alone.
- Centaur's 0.39 GB is 62 s at 6.25 MB/s.
- SoK eprint 2026/935 puts the gap at about four orders of magnitude.

The second problem is independent of speed. Two-party schemes are private only while the two
machines do not compare notes. In an open network one person can run both (a Sybil), and no
protocol can tell.

**(c) Attested hardware.** NVIDIA confidential computing (R580 release notes) covers:
- H100, H200, H20 and H800;
- B200 and HGX B300;
- RTX PRO 6000 Blackwell Server Edition.

It needs a TDX or SEV-SNP host. No GeForce card is on any supported list (looked again 2026-12-27, release notes r595).
- **Cost:** 4-8%. Llama-3.1-8B at batch 1 ran 123.3 against 132.4 tok/s (2409.03992).
- **Guarantee:** plaintext only inside hardware whose measurements NVIDIA's chain signs. The client
  verifies the GPU report and the CPU quote (NRAS or nvtrust's local verifier), each bound to a
  nonce and to the key it seals to.
- **Out of scope:** physical attacks. TEE.fail extracted TDX and SEV-SNP keys with a sub-$1000
  DDR5 interposer. Hopper's card memory is access-controlled, not encrypted.
- **Who runs it:** NEAR AI, Venice and Phala run this, each on hardware they operate.

### Why parallelism does not close it

More machines divide the WORK. Private inference is bound by the CHAIN of steps: rounds between
parties for MPC, bootstraps a layer for FHE. More machines do not shorten that chain, any more
than more lanes shorten a road.

Our one structural lever is speculation, and it is prior art. POST (2505.15252) checks a plaintext
drafter's guesses in one secure forward and gains 2.1-6.0×, with chains of 4-16. Speculation
divides ROUNDS by E, but it multiplies bytes and compute by the rows checked a token. Our flowing
trees check 22-28 rows a token, so under bandwidth-bound MPC a tree LOSES and a short chain is the
best case. (A message to the user on 2026-10-23 claimed 5-7× for our trees and called the idea new.
Both were wrong: POST already did it, and the rows cancel most of it.)

### "Our own kernels"

Our kernels are programs the machine's owner runs. Confidential computing rests on what the owner
cannot touch:
- a key fused into the chip and certified by the maker;
- encryption on the bus;
- firmware that refuses a debugger.

On a GeForce card the owner controls the driver and every byte of card memory, and can run a
modified build. No software can prove to a distant user that it runs unmodified without such a key.
Obfuscating the kernel is white-box cryptography, which an owner who watches every instruction
defeats. 2602.11088 broke precomputed-noise shielding schemes on LLaMA-3-8B in ~6 minutes a layer.

## 3. What is true, and what we say

1. **Private mode keeps every word among machines you chose.** It uses your pool, and LAN only if
   `private_mode_allow_lan` is on — off it isolates, #352. Every hop is sealed (ChaCha20-Poly1305
   per session, X25519). A relay in between sees only a body sealed to the recipient
   (`crypto::relay_seal`). This is end-to-end in the messaging sense: the endpoints are yours.
2. **"Start and finish on this computer" + `local_embedding_privacy`.** No token id and no sampled
   token leaves. Peers in the middle read hidden states that can be turned back into most of the
   text, and the interface says so in its own words — never "private" or "encrypted"
   (CLAUDE.md § Key Design Decisions).
3. **Not promised:** that a stranger's machine cannot read what it computes on.

## 4. Designs kept, with what would start them

**(a) Private work on attested hardware — FUTURE_WORK #328.** Route a request marked private only to
peers whose GPU report and CPU quote verify. The session key is sealed to a key generated inside the
attested VM, and the reply is signed there. This is the one design under which "no plaintext
outside the user's machine and attested hardware" is TRUE, at 4-8% cost.
- **Needed:** a verifier for NVIDIA's certificate chain and measurements and for TDX/SEV-SNP quotes
  (crypto and attestation → `security-reviewer`); a capability bit; a routing scope beside
  `pool::scope::request_scope`.
- **Trigger:** a swarm peer with a confidential-computing GPU. Today none: 4 peers, one RTX 3060,
  three without a card.

**(b) Client-aided split, weights public — NOT built.** The owner keeps every weight-free step in
plaintext: attention, norms, activations, the KV cache. Two machines compute only the matmuls, on
additive shares. A second server precomputes the masks' products, which do not depend on the input.
- **Rounds:** for the 7B, 2-4 owner round trips a layer (56-112 a forward).
- **Bytes:** ~9 MB a row a forward in a 32-bit ring, plus ~5.6 MB of mask products. That is
  bandwidth-bound on any home link.
- **Risks:** reused masks are attacked (2602.11088), and the two servers must not collude.
- POST's chain speculation is its best case. Recorded so the arithmetic is not redone.

**(c) The route, not the cipher — #327.** On this link the round trip is a bad route, not the
distance:
- **The route:** Chiang Mai → Bangkok → Los Angeles → Sydney → Melbourne, 387 ms.
- **The alternative:** from the same machine, Singapore answers in 40 ms. A detour through a peer
  on that path would roughly halve each miss's cost.
- **Not a leak:** the relay already carries sealed bodies it cannot read.
- **Trigger:** a well-placed peer, which the swarm does not have.

## 5. Masked delegation: one untrusted machine, no collusion assumption (2026-12-27)

**The scheme** (Maverick, Yale, arXiv 2609.10264v2, 23 Nov 2026, read whole). The weights are public. The
owner's machine keeps every step that is not a product with a weight: norms, activations, attention, the KV
cache, sampling. For each product `y = W x` it sends `x + G e`, where `e` is sparse and secret and `G` a public
code, so what leaves looks uniformly random (dual-LPN, 128-bit). The peer multiplies as usual, over a 31-bit
prime field. The owner subtracts `P e`, with `P = W G` made once per model by anybody. A sparse Freivalds check
catches a wrong answer except with probability 2^-40. Slalom (1806.03287) is the ancestor; MOSAIC (2607.29221)
is the concurrent system, and hides the weights too.

**Against additive sharing** (§ 4 (b)): with public weights two groups are enough, a third adds nothing to
privacy. Gupta, Katz and Miers (eprint 2026/1849; read from excerpts, see § 2) built it with two: 130 waits a word on a 7B, 322 on a 70B, and
4.9 of the 70B's 5.2 s are waiting, on links of 12 and 22 ms. The products go out in the same order as in masking, so the
waits are the same; the work and the bytes double. What it gains is the owner's side: 179 MB kept for the 70B, on
a machine with two processor cores. What it assumes is that the two never compare notes. One person can run both
in an open network, and nothing can show it. Masking drops that assumption and pays for it with the table below.

**What it costs here.** Four products a layer must wait for each other (Q|K|V, O, gate|up, down), plus the head.
A word sends `(h + q + h + f) L + h` values out and `(q + kv + h + 2f + h) L + vocab` back, 31 bits each: masked
values do not compress. The count gives the paper's own 13.8 MB a word for its unmasked mode on Qwen3 32B.

| Model | Waits a word | Out + back | 10 ms, 1 Gbit/s | 30 ms, 50 Mbit/s | Australia, 139 ms | 1,000-token prompt at 50 Mbit/s |
|---|---|---|---|---|---|---|
| Qwen2.5 7B | 113 | 3.2 + 6.0 MB | 1.2 s | 4.9 s | 17 s | 25 min |
| Qwen3 32B | 257 | 10.9 + 18.4 MB | 2.8 s | 12 s | 40 s | 78 min |
| Llama 3 70B | 321 | 16.5 + 26.5 MB | 3.6 s | 17 s | 52 s | 115 min |

These are computed from the shapes, with the arithmetic itself counted as free. The authors say the same:
the private mode "is only feasible when the two are connected by a low-latency link", and they measure it
between two H200s in one machine (NVLink), masks made beforehand. Their first version simulated a slow link:
8 prompt tokens of a 4B took 9.9 s at 50 ms and 19.0 s at 100 ms.

**Three things the headline figures hide:**
- *The 81-270x is the other mode.* "Verification-only" sends the prompt in the clear, in one round trip.
- *The table.* `P` has 8 columns for each of the matrix's (code rate 1/8), 4 bytes each: 32 bytes a weight, so
  ~1 TB for the 32B and ~0.24 TB for the 7B (our arithmetic; the paper gives no size and calls storage "a key
  bottleneck"). Its distance proof allows rate 1/3, still 12 bytes a weight. Someone who cannot hold a 20 GB model
  is asked to hold fifty times that. Asking a peer for the columns tells that peer the mask; a second machine that
  makes the masks is § 4 (b)'s collusion assumption back again.
- *The alternative.* The owner's machine can run a model larger than its memory by reading it off the SSD for every
  word, and nothing leaves it. The paper measured llama.cpp doing that with the 32B at 8 bits: ~28 s a word on a
  laptop, ~5 s on a desktop with a 16 GB card (at 4 bits there is about 40% less to read). Between homes the private route
  is no faster than the desktop.

**Guessing ahead** divides the waits by the words kept a check (~3.3 with a block drafter) and multiplies the bytes
by the rows checked (8): 32B, 30 ms, 50 Mbit/s: 2.3 s of waiting and 11 s of bytes a word. Worse than one word at a time.
POST (2505.15252) stays the only published pairing of the two. A trap for whoever builds it: a position asked again after a
refused guess needs a FRESH mask, or the difference of the two messages is the difference of the two inputs.

**Fewer waits a layer** are possible only where the model is shaped for it: a block whose attention and feed-forward read
the same input needs two a layer, not four. No popular model between 14B and 70B is. Homomorphic encryption has no waits
and needs data-centre cards (§ 2 (b)); a forum report of ~1 s a word on one DGX Spark names neither the model's size nor a network.

**What would reopen it:** a scheme with ten waits a word or fewer that keeps to a home line's bytes (the authors
name fewer rounds as the open problem), or a user with a peer under ~1 ms away that is not theirs (a shared office
or a data centre). Then: exact integer products beside the GGUF kernels, a `P` the asker can hold, and the
`security-reviewer` on the masks.

**Useful without privacy: checking a peer's work.** The verification half needs 84 MB on the owner's side for the
32B and catches any wrong product. Today a peer that answers fluently and wrongly is not caught (`router/spot_check.rs`).
As published it streams every product, 13.8 MB a word, more than a home line carries at reading speed, and it needs the peer's
arithmetic to be exact integers. A sampled form is FUTURE_WORK #789.
