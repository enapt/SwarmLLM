# Guessing Ahead

SwarmLLM writes replies faster by guessing. Something cheap guesses the next
few words, the model you asked checks all of them at once, and every guess the
model agrees with is kept. **The reply is still the model's own**: a guess
never puts a word in the reply that the model would not have chosen there. The
guesses only decide how many words each step produces. Researchers call this
*speculative decoding*.

## Why guess at all

A language model writes one token at a time (a token is a word or a piece of
one). Each token needs a full pass through the model, and a pass costs almost
the same whether it handles one token or several: most of its time goes on
reading the model from memory, not on the arithmetic. So checking five guessed
tokens costs little more than writing one.

When a model is [split across computers](./getting-started/joining-network.md),
every pass also crosses the network. Between Thailand and Australia that trip
takes about 115-135 ms there and back, which on its own would cap a reply at
roughly eight tokens a second however fast the graphics cards are. A check of
several guesses makes the same trip and brings back several tokens.

## How a guess becomes words

1. A guesser proposes the next few tokens.
2. The model reads all of them in one pass, as if it had written them itself.
3. Left to right, each guess is kept while it matches what the model would
   have written there. At the first mismatch the model's own word is used
   instead, and the guesses after it are thrown away.
4. The next round starts from the new end of the reply.

Say the reply so far is "The capital of France", and the guesser proposes
"is Paris. It". The model agrees with "is", "Paris" and "." but would have
written "The" where the guess said "It". One pass has added four words: "is
Paris. The". A wrong guess costs a little time. It never costs a wrong word.

How many tokens to guess is not fixed: SwarmLLM measures what a check and a
guess actually cost on the computers involved and guesses as many as pay.

## Does it change the reply?

No. Every word in the reply is one the model chose:

- **With no randomness** (temperature 0), a guess is kept only where it is the
  model's own likeliest word.
- **With randomness** (a temperature above 0, which most chat apps use), the
  model draws its own word as usual and the guess is kept only when the two
  agree. A guess is therefore kept exactly as often as the model would have
  picked that word, so replies keep the same variety.

One fine point: checking several tokens in one pass adds the same numbers in a
slightly different order. Where two words score almost exactly alike, a
guessed reply can take the other one. Either way the word is the model's
choice, never the guesser's.

## The guessers

| Guesser | Where it is used | What it needs |
|---|---|---|
| **The conversation itself** | Any model, on one computer or split | Nothing: it reuses runs of words already in the prompt or the reply |
| **What this reply has shown so far** | Any model split across computers, where the last one has a graphics card | Nothing: it is learned while the reply is written |
| **The graphics card on its own** | Most models that share their layers between a graphics card and the processor of one computer | Nothing |
| **A small model beside it** | A model split across computers, and one run whole | A small model of the same family, else a small general one, fetched automatically |
| **The model's own guess head** | Qwen 3.5 and 3.6 models whose file carries one | 120-900 MB more memory on the device it sits on |
| **The block drafter** | Llama 3.1 8B, Qwen3 14B, Qwen 3.5, 3.6 and 3.8, Qwen4 35B-A3B and Gemma 4, on the computer that runs the first layers or the whole model | A separate 0.2-2 GB file per model, fetched automatically |
| **A block drafter where the split ends** | gpt-oss-20b, Qwen3 14B, Qwen 3.5 4B, 9B and 35B, Qwen 3.6 27B and 35B, on the computer that finishes each word, with a graphics card or without | A separate file of 0.4 to 1.8 GB and a word list of 0.3 to 0.7 GB, fetched automatically |
| **Gemma 4's own helper** | Gemma 4 12B, 26B and 31B, where one computer runs the whole model or the last part of it | A separate file of about 0.5 GB per model, fetched automatically |

### The conversation itself

Replies often repeat what is already on the page: a function name, a quoted
sentence, a list's pattern. SwarmLLM looks for the last few tokens earlier in
the prompt or the reply and guesses that what followed them then follows them
again. Nothing is downloaded and no second model runs. It pays most where a
reply copies from its input (summaries, editing code, answering from a
document) and makes little difference to free-flowing prose.

It also looks in **your own earlier replies**. A question asked again, or an
agent repeating steps from an earlier session, is mostly guessed right and
written much faster. That store of replies:

- holds only replies to requests made with this computer's own key, and only
  those requests read it;
- lives in memory, never on disk, and is never shared or announced (at most
  4 models and 4,096 replies);
- feeds a split only where every computer in it served the earlier reply, so
  no computer is sent words it had not already seen.

### What this reply has shown so far

While a model writes, SwarmLLM keeps watching how each word changed the model's
inner state, and learns to expect the next change. The model's own last step
turns what it expects into words. Nothing is downloaded and nothing was trained
beforehand: every reply starts new, and what it learned is dropped when the
reply ends. Wrong guesses teach it as well as right ones, so it improves over
the first few hundred words.

It runs on the computer that finishes each word, so its guesses
travel back together with the answer and cost no extra trip. That computer needs a
graphics card: on a processor the learning takes longer than the words it saves.
A model that runs whole on one computer does without it, for the same reason.

### The graphics card on its own

When a model is too big for the graphics card, the processor runs some of its
layers, and those take most of each word's time. The card guesses the next few
words with its own layers alone, leaving out the processor's and putting an
estimate of their work in their place. The whole model then checks the guesses
at once. Qwen2.5 14B on a laptop with an 8 GB card writes about 16 tokens a
second this way, and 10 without.

### A small model beside it

When a model is split across computers, the computer that asked runs a much
smaller model of the same family as the guesser: Qwen2.5-1.5B guessing for
Qwen2.5-14B, for example. A model of the same family shares the big one's
vocabulary, so a guess means the same token to both.

Many models have no small version: Mistral, Phi and Gemma 2 among them. For
those a small general model of another family guesses (Llama 3.2 or Qwen2.5).
Two families number their tokens differently and cut some words in different
places, but they spell most of them the same, so SwarmLLM matches the two
vocabularies by spelling. Where the big model writes a word in pieces, the
small one's guess goes on piece by piece. A Llama 3.2 1B has the next token of
Mistral 7B or Phi-4 mini right 73 times in 100 this way, of Phi-3.5 mini 70
times.

- **It is chosen automatically**: the largest model this computer holds that
  shares the big model's vocabulary and is at most a quarter of its size (up to
  half, for a small one, when this computer's graphics card is in use). Only
  where there is none is one of another family taken. On a computer without a
  graphics card it is the one that is quickest to guess instead, because there
  each guess is waited for.
- **It is fetched when missing.** A computer that splits a model with no guesser
  fetches the largest suitable one other computers already share: never more
  than 2 GiB, never one that is not trusted, never over a metered connection.
  It keeps it while splits use it and for a week after the last.
- **It uses only graphics memory that is free**, never the card memory of the
  model it guesses for, and runs on the processor otherwise.
- **It loads while you type**, beside the model you picked, so the first reply
  already guesses.
- **If it fails**, the reply finishes without guessing.

### Guessers made for one model (Qwen 3.5 to 3.8, Gemma 4)

Some newer models come with their own guessers:

- **The guess head** is a small next-word block carried inside the model's own
  file. It works from values the model computes anyway, so when the model is
  split nothing new crosses the network, and while the far computer checks one
  round of guesses, the head already guesses the next.
- **The block drafter** is a separate small file for each model that guesses a
  block of up to 15 tokens in one pass from the model's own working values. It
  comes from a fixed list, its size and checksum are verified before it is
  kept, it waits while the connection is metered, it never takes the disk's
  last 10%, and it is deleted with the model. A computer that runs models only
  on its processor does not fetch it for a model with a guess head: the head
  is faster there. On a graphics card it guesses a **tree**: where two words are
  both likely, both are guessed, with what would follow each, and the model
  checks all of them in one pass. How sure the drafter has to be is learned
  from what the reply kept.
- **Where a split ends**, a block drafter sits on the computer that
  finishes each word. It reads the
  layers that run there, and its guesses travel back with the answer, so they
  cost no extra trip. Without a graphics card a batch of guesses takes that computer
  about a tenth of a second or more, and it still pays when the computers are far apart; where it does
  not, the reply stops asking for them. Beside it goes the model's word list, cut
  from the model's own file. If the disk is full, the computer first gives back spare
  copies of models nobody runs, never the last copy of anything.
- **Gemma 4's own helper** is four small layers that Google publishes for each
  size. It reads the big model's memory of the conversation instead of the
  conversation itself, so a long prompt costs it nothing. It comes from the same
  kind of fixed list, under the same rules, on a computer that holds the whole
  model or its last part; the block drafter is not loaded beside it. A Gemma 4 12B with 36 of
  its 48 layers on an 8 GB card wrote a story 1.3 times and code 1.8-1.9 times as
  fast with it.

## Why it matters most for a split model

On one computer, guessing saves passes through the model. In a split it saves
**round trips**, and round trips are what make a split slow. Two things make
each trip count:

- **A tree of guesses, not a single line.** The helper proposes several
  alternatives at each step, typically 8 per level, and the far computer checks
  every branch in the same pass. Whichever branch the model really takes, its
  longest matching run is kept, so one wrong word does not waste the round.
- **Guesses flow without waiting**, on links of 110 ms or more there and back.
  The computer you asked from keeps growing the tree and sending new rows while
  earlier ones are still on their way. The far computer answers each row with
  the word the model would pick there, and each word is written out as soon as
  its answer arrives. A full round trip is waited out only where no guess held
  the model's word. On shorter links, guesses go in rounds instead.

This is how a model split between two continents can write faster than one
computer alone, most of all for code. It depends on the helper having room:
when other programs fill the graphics card, the helper runs on the processor,
guesses more slowly, and the split slows with it.

**A computer without a graphics card** can start such a split too, as long as the
other computers have one: its helper then grows a small tree, three alternatives
at a step, which its processor can keep up with. For Qwen 3.5 and 3.6 it grows one
line of guesses; your computer times that against guessing from what the reply has
shown, and keeps whichever is faster between those computers.

## When it helps, and when it does not

- **Code and structured text gain the most.** They are easy to guess, so most
  guesses are kept. Prose gains less.
- **Randomness makes guessing harder.** A random pick is harder to predict; on
  a 14B model split across two continents, replies at a temperature of 0.7-1.0
  ran a tenth to a quarter slower than replies with none.
- **Computers side by side gain little.** Where the round trip is short there
  is little time to save, and guessing can cost more than it saves: on two
  computers side by side with the helper on a processor, it once made replies
  six times slower. SwarmLLM now measures what each round costs, guesses
  nothing where that does not pay, and leaves guessing out of requests on
  those same computers for the next ten minutes.
- **On one computer with a graphics card** the card is already quick per token,
  so copying from the conversation makes a difference of a few percent either
  way. On a processor it is 1.3-1.5 times as fast on replies that copy from
  their input.

Current speeds, with and without a split, are in the README's
[How fast is it?](https://github.com/enapt/SwarmLLM#how-fast-is-it) section.

## Settings

Guessing is on by default and needs no setup; the dashboard has no switch for
it. These settings, in the `[inference]` section of `config.toml`
([full reference](./configuration/reference.md)), change it:

| Setting | Default | What it does |
|---|---|---|
| `speculative_decoding` | `true` | `false` switches guessing off |
| `decentralized_spec_decoding` | `true` | `false` stops guessing for models split across computers |
| `ngram_lookup_enabled` | `true` | `false` stops guessing from the conversation itself |
| `draft_model` | none | Names the small model (by its id) to guess with, instead of the automatic choice |
| `speculative_gamma` | `4` | How many tokens to guess per check to start with; a split then adjusts it each round |

For comparing speeds, these environment variables switch single parts off:
`SWARMLLM_MTP=0` (no guess head anywhere), `SWARMLLM_SPLIT_GUESS_HEAD=0` (no
guess head beside a split), `SWARMLLM_SPLIT_HEAD_AHEAD=0` (no guessing the next
round during a check), `SWARMLLM_MOST_COPIES=4` (at most four words copied from
the conversation a check), `SWARMLLM_SPLIT_COUPLING=0` (a split's guess head always
guesses the likeliest word), `SWARMLLM_BLOCK_DRAFTER=0` (no block drafter),
`SWARMLLM_LOCAL_TREES=0` (its guesses on one computer are checked as one line, not
as a tree), `SWARMLLM_BLOCK_KERNELS=0` (the drafter runs without its own graphics card code),
`SWARMLLM_END_TREE=marginals` (where a split ends, the drafter's own odds are not
corrected), `SWARMLLM_GEMMA_HELPER=0` (no Gemma 4 helper), `SWARMLLM_LEARNED_PAIRS=0` (no
guessing from what the reply has shown), `SWARMLLM_FAR_GUESSES=0` (no guesses from
the computer that finishes each word),
`SWARMLLM_FAR_GUESSES_WEIGHED=0` (always ask that computer for the full number of
guesses, whether or not they pay), `SWARMLLM_END_DRAFTER=0` (no block drafter
where a split ends; `=card`: only where it ends on a graphics card),
`SWARMLLM_SPELLED_DRAFTER=0` (no helper of another family),
`SWARMLLM_HELPER_PRELOAD=0` (the helper loads with the question, not while you
type), `SWARMLLM_PROCESSOR_GUESSING=0` (a computer without a graphics card picks
its helper as one with a card does),
`SWARMLLM_SPEC_STREAM=0` (checks one batch at a time) and
`SWARMLLM_FLOW_COPY_STORE=0` (no guessing from your earlier replies).

## Questions people ask

**Why was the second answer to the same question so much faster?** The first
answer was kept in memory, and the second was guessed from it (see *The
conversation itself* above). The model still checked every word.

**Does guessing send my words anywhere new?** No computer is added to a
request for it. Guesses go only to computers already running part of the
request, and like the rest of a split request they can read what they are
sent. [Pipeline Privacy Model](./architecture/security.md#pipeline-privacy-model)
explains what each computer in a split sees.

**Does the helper take memory from my model?** It uses only graphics memory
that is free, never the memory of the model it guesses for, and runs on the
processor when the card is full. On disk it takes at most 2 GiB, given back a
week after a split last used it.

**Why does a split sometimes not guess?** Usually one of three reasons: this
computer has no helper for that model family yet and is still fetching one;
guessing cost more than it saved on those computers in the last ten minutes;
or guessing is switched off in the settings.

**Can I see it working?** Not as a number in the dashboard. It shows up as
speed: the same model writes more tokens a second, most of all for code and
for text that repeats what came before.

## Further reading

- [Performance & Inference Speedups](./operations/performance.md) — each
  guessing method in technical detail, with measurements.
- [Inference Pipeline](./architecture/inference.md) — how a split request
  travels between computers.
