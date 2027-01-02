---
paths:
  - "src/inference/reply_learner.rs"
  - "src/inference/word_followers.rs"
  - "src/inference/far_guesses.rs"
  - "src/inference/guess_worth.rs"
  - "src/inference/guessing_turns.rs"
  - "src/inference/split/learned.rs"
  - "src/inference/split/row_tree.rs"
  - "src/inference/split/shared_kv_head.rs"
  - "src/inference/split/end_drafter.rs"
  - "src/inference/split/block_drafter.rs"
  - "src/inference/pipeline/far_source.rs"
  - "src/inference/pipeline/whose_round.rs"
  - "src/inference/pipeline/rows_behind.rs"
  - "src/inference/split/spelled.rs"
  - "src/inference/pipeline/engine_drafter.rs"
  - "src/inference/pipeline/dsd_tree.rs"
---

# Guessers that read the model's last layers

Heading = rule; read its linked section first. The other guessers' rules: `arch-inference.md` § "A whole model guesses where the n-gram has
nothing", `arch-scheduling.md` § drafters.

## A head's guess is checked while it is worth its row, by how sure the head was of it (2027-01-02)

**`guess_worth::Worth`**: how often a guess of that sureness was kept so far (`HowOften`, carried to the next reply), less what its row and its making cost at the reply's own pace:
`another` before a guess is made, `how_many` before the check. Every round teaches it, a round that checks nothing too. A new guesser that can say how sure it is goes through it; none gets a fixed
threshold. On a card the best word and its share are found there (`mtp::best_on_the_card`), never off a row read back. A/B `SWARMLLM_HEAD_SURENESS=0`.

→ `docs/invariants/inference.md` § "A head's guess is checked by how sure the head was"

## On one computer a block drafter's guesses are checked as a TREE (2027-01-02)

**`draft_tree::BlockTree::grown`**: the likeliest words first whatever branch they are on, each scored after the word before it IN THE TREE, its share corrected by what replies kept
(`guess_worth::TreeChances`), and of 4, 8 or 16 rows as many as pay (`TreePrice`: a card keeps a graph a size). Only where the check is captured
(`SplitModel::rows_of_a_local_tree_check`; a recurrent model's parents are on the card before it, `layers::stage_a_tree_check`); a grammar and a shared pass read one line. After it
**`KvCacheStore::keep_the_path`** brings the kept branch together and nothing is read again; the guessers are handed its rows alone (`rows_along`). A/B `SWARMLLM_LOCAL_TREES=0`, `SWARMLLM_CHECK_TREE_GRAPH=0`.
A model whole on the processor reads a tree of any size (`tree_checks_of_any_size`) and its drafter is asked for no more places than the round may check. Where a split ends the same tree is grown,
taught by the words of the next check it answers (`BlockTree::taught_by`; A/B `SWARMLLM_END_TREE=marginals`), and so is the first segment's, for prose (`model_worker::taught_by_what_came`; judged by `TreeCheck::as_a_chain`). Never grow a tree for the words a sampled reply's noise will pick: measured twice, no gain.

→ `docs/invariants/inference.md` § "On one computer a block drafter's guesses are a tree"

## A block drafter's layers on a card run on the models' own kernels (2027-01-02)

One launch for the convolution (`block_drafter::card`), for heads (`heads_first::on_the_card`), for attention (`decode_attn::gqa_tree_attention_cuda`) and for a residual with its norm: a launch
costs the processor what it costs the card to read a megabyte. Its cache is halves on a card and floats on a processor, and **`block_drafter::cache_kept_in`** says so to the cache AND its price
(`charged_in(path, on_a_card)`). A/B `SWARMLLM_BLOCK_KERNELS=0`; `cuda_the_cards_drafter_reads_as_the_composed_one` counts the launches, or a kernel that stands aside passes.

→ `docs/invariants/inference.md` § "A block drafter's draft on a card is some thirty launches a layer fewer"

## A split's next guesses are made where it ENDS, and cross with the answer (#745, #751)

The last segment has the final state, the head and the words kept: **`far_guesses::sent_with`** puts a rated tree after its answer's rows,
**`far_guesses::read_from`** refuses what no honest segment sends. Asked by a number among `BlockRowsWanted::layers` that is no layer, so an older
peer ignores it: two answers without guesses and the reply asks no more (`FarSource::take_in`). On a processor Gemma's helper grows its own small tree whatever is
asked (`SharedKvHead::shape_here`) and reads the cache's rows in place (`Seen::attended_by`). The asking side is
**`pipeline::far_source::FarSource`**; every path that asks goes through `beside_the_layers`, every answer through `note_answer`. A/B
`SWARMLLM_FAR_GUESSES=0`.

→ `docs/invariants/inference.md` § "A split's next guesses are made where it ends"

## A block drafter on the processor starts from 64 of a prompt's rows and its last record

**`block_drafter::prompt_rows`** (2,048 on a card, where the rows cost 15-30 ms and pay; 64 on a processor, where they cost seconds and slow every draft) is the one
answer, cut in `BlockGuesses::take_the_prompt`. A draft that took in a prompt is never recorded as a draft's price. `BlockDrafter::last_record` starts a reply on the processor
from what the last one's rounds wrote. Work on a prompt's rows runs in `cpu_pools::in_phase_pool`. A/B `SWARMLLM_BLOCK_PROMPT_ROWS`, `SWARMLLM_BLOCK_RECORD=0`.

→ `docs/invariants/inference.md` § "In system memory beside a card with no room for it"

## A fine-tune takes its base's drafter, by the shape it kept (2027-01-02)

**`huggingface::block_drafter::pinned_for_header`** is the one way from a header to a pin: by name, then by `of_the_same_shape` (architecture, width, layers, `rope.freq_base`; of several the one
whose words the name or file shares, then the first of the table). A new pin states its `target_blocks` and `target_rope` off a REAL header, and stands after the model most are made from. Turned weights never match.

→ `docs/invariants/inference.md` § "A fine-tune takes its base's drafter"

## A block drafter sits where a split ENDS too, short of the near layers' rows (#772)

**`SplitModel::attach_end_drafter`** (`split::end_drafter`), on a card or a processor, after Gemma's helper and before the reply learner: file `end_drafter.gguf`, never
`block_drafter.gguf`, which whole loads and first segments take. A layer another computer runs adds nothing (`BlockGuesses::make_rows`); the token table is read
off the disk, from a part held here or `token_table.bin`, and never kept in memory. A reply's state is **`model_worker::EndDrafts`**: only the walked path's
rows go in, and after a round it did not see it starts again (`rows_for_an_end_drafter`). Pinned per model measured there (`huggingface::block_drafter::AT_THE_END`).
A full disk makes it room through prune (`ModelMgmt::guesser_room`): only from spare copies of models nobody is known to run. On a processor, where a draft takes 110-290 ms, the word table follows
the reply beside it and answers the rounds it drafts nothing in (`the_guesses_that_go`). A/B `SWARMLLM_END_DRAFTER=0`, `=card`.

**An answer says who guessed** (`far_guesses::Who`, `far_by` and `far_drafter` in the asker's closing line): two bytes ahead of the guesses, which a reader
from before them skips. New guesser or drafter state: append to its table, never renumber.

→ `docs/invariants/inference.md` § "A block drafter where a split ends"

## A far end is asked for one guess while more do not pay (#783)

**`far_source::AskedFor`** weighs what making them held each answer back against the rounds the kept ones saved, a round WITHOUT the making in it: the check's
measured time holds it. Its verdict outlives the reply (`FarSource`'s drop, by `pipeline::plan_key`). One, never none: the guesser there follows
the reply answer by answer. A/B `SWARMLLM_FAR_GUESSES_WEIGHED=0`.

→ `docs/invariants/inference.md` § "A split's next guesses are made where it ends" (**What they cost**)

## What guesses beside a split's first segment is read only where the reply is led (#782)

**`model_worker::LoadFor::leads`** says it at every load: a forward no peer sent (`IpcForward::leads`), or the owner's load ahead. For another computer's
reply the guess head, its output head and the block drafter stay on the disk (`SplitModel::guessers_left_out`), the state stays `Unknown`, and the first
reply led from here reads the range again (`loaded_without_its_guessers`), never under a running conversation. Never infer it from the rows a forward asks for: a
long prompt's first piece asks for none. A warm-up's ask says `asker_leads` unless the asked peer would lead (`remote_generate::a_question_would_be_led_there`). A guesser added beside a first segment goes through `with_guessers`.

→ `docs/invariants/inference.md` § "A first segment read for another computer's reply"

## Where both ends guess, the round goes to the end whose rounds write faster (#786)

**`pipeline::whose_round::WhoseRound`** is the one choice between the far end's guesses and those of the guessers beside the first segment: words a millisecond
of whole rounds, a figure each, the loser tried again after 16, 32, 64 rounds; the near ones dropped for the reply (their rows stop crossing) after two lost
verdicts. A guesser priced against a one-token round must be LEFT one (`SplitBlockDrafter::waits_for_a_step`): a source that always has something fills
them all. A/B `SWARMLLM_WHOSE_ROUND=0`.

**What a reply showed is kept for the next** (`whose_round::the_guessers_here_sit_out`, #808): where the far end won, or a guesser is made for the model's end, the
near ones sit out whole replies, because their rows cross with the first word (900 KB) and every round. An end that guesses nothing gives the next reply back
(`the_far_end_guessed_alone`). A/B `SWARMLLM_NEAR_SITS_OUT=0`.

→ `docs/invariants/inference.md` § "Where both ends of a split guess"

## The prompt's rows go behind the first word (#814)

**`pipeline::rows_behind`**: an asker names `BlockRowsWanted::BEHIND` among the layers, the segment answers with the word at once and sends the rows in a
second `LayerResult`, for which the asker keeps a waiter of its own (`WaiterKey::rows_of`: that computer, that step, dropped with the ask). Until they are here
the guessers beside the first segment are asked NOTHING (a gap stops them for the reply) and no round is timed for anybody (it
shares the line with the rows: timed, it chose the wrong guesser). A new prompt pass to a peer goes through `let_rows_come_behind`, which asks and waits in one place. An older segment
sends them along; no feature bit. A/B `SWARMLLM_ROWS_BEHIND=0` on the asker.

→ `docs/invariants/inference.md` § "The rows a guesser reads of the prompt go behind the first word"

## Every reply teaches its own guesser (#751)

**`reply_learner::ReplyLearner`** is the ONE feeder of `split::learned::LearnedGuesser`: a pair is (the final state before a word, the word, the
state at it), a refused guess's row a pair as good as a kept one's, each after the state on its OWN path (`taught_by`). It follows a reply by
position; a forward that does not go on from the last ends the learner, never the reply. One learner a reply, never carried to another (its pairs
are the conversation). Rows are taken in together (`MOST_WAITING`), so rounds that carry no guess are not slowed. Its pairs fit the room beside the
layers (`LearnedShape::within`). **`SplitModel::a_reply_teaches_from`** is the one answer to where: what keeps the rows, what makes the guesses and
what a captured step copies out all ask it. Its price is **`reply_learner::pays_on`**: the END of a split, on
a card. Never where the final norm runs on the processor (twice the step it saves), nor for a model whole on this computer, on the card, with expert banks or cut (the card's
own guesses keep three times as many). A/B `SWARMLLM_LEARNED_PAIRS=0`, `SWARMLLM_LEARNED_ON_PROCESSOR=1`, `SWARMLLM_LEARNED_WHOLE=1`.

→ `docs/invariants/inference.md` § "Every reply teaches its own guesser"

## Where a reply ends on a processor, its guesses come from a table of its own words (#763)

**`word_followers::ReplyTables`**: the 8 likeliest words after each word, and each two, that a check judged, refused guesses included; a lookup a
guess, no layer. Asked for where neither #745's helper nor #751's learner sits (`SplitModel::guesses_from_a_replys_table`), sent by the same
`far_guesses`. It is one CONVERSATION's: between turns it waits under the first kept block that holds words of the REPLY (`kept_as`), a key only the
asking computer can name; never under a block that may be other conversations' opening, never for a tree sent in parts. A/B `SWARMLLM_WORD_FOLLOWERS=0`.

**A tree's rows are priced by `CheckCost::fit_for_rows`, never `fit`**, which reads a forgotten slope as a free row; and each source keeps its own rating
where two share a tree (`TreeRounds::beside_a_copied_run`). A row costs a last segment on a processor 4-10 ms.

→ `docs/invariants/inference.md` § "A reply that ends on a processor is guessed from a table of its own words"

## Copies and a guesser's tree go in ONE check

**`GrownTree::joined`**: a path both guess is one row, rated by the surer; `TreeRounds::check` keeps the rows worth their cost. Never one source
instead of the other where the layers read a tree. **Never more rows than the family reads in one check**
(`ModelArch::most_tree_rows`: 32 where a layer is recurrent, or the reply ends there): cut in `check`, and the far end guesses only for an asker that keeps
to it (`far_guesses::made_for`).

→ `docs/invariants/inference.md` § "Every reply teaches its own guesser"

## A small model of another vocabulary guesses in the TARGET's words (#752)

**`SplitModel::guessing_in`** is the one door: inside it every word in (`guess_tensor`) and every row out (`step_rows`, `spelled_chain`) of
`split::draft` is the target's, so trees, flow, noise and positions never learn of it: a row a word of the target's. A new read or score in
`draft.rs` goes through those. A word the target writes in pieces goes on from row to row (`Begun`), following a row's PARENT, over a rebase and
into the next call. **`split::spelled::SpelledWords`** is the one match; a raw byte (`<0x5F>`) is named only where no word spells it. Saved prompts are kept by the small model's OWN words. The family's own drafter always comes first
(`engine_drafter::own_words_first`); from outside only the lines measured (`GUESS_FOR_ANY_FAMILY`). A/B `SWARMLLM_SPELLED_DRAFTER=0`.

→ `docs/invariants/inference.md` § "A small model guesses for one of another vocabulary"

## The small model that guesses loads while the owner types (#755)

**`engine_drafter::load_the_helper_ahead`** for a split led from here, `DaemonMsg::LoadRange.sibling_drafter` for a model run whole here: the reply's own choice, loaded as the reply would load it — a guest, evicting nothing. A/B `SWARMLLM_HELPER_PRELOAD=0`.

→ `docs/invariants/memory.md` § "A split's peers are asked about room before the pass too" (**The small model that guesses is loaded with it**)

## A guesser leaves a conversation the room admission will ask for, and a placement leaves the guesser its own (#816)

**`SplitModel::one_conversation_in(home)`** is the one price of the conversation that must fit beside a guesser: a sliding-window cache holds the widest prompt
forward too. Never multiply `kv_growth` out at an attach. **`process_pool::card_split`** keeps the helper's room beside a PART of a model
(`helper_charged_in`), while a step takes at most a quarter longer (`layers_moved_for_a_guesser`). Guard `one_conversation_beside_a_guesser_has_one_price`; A/B `SWARMLLM_PLACED_BESIDE_GUESSER=0`.

→ `docs/invariants/memory.md` § "A guesser leaves a conversation the room admission will ask for"

## A computer without a card takes the helper that reads least, and grows a few rows at a time (#756)

On a processor the reply waits for every guess: **`largest_that_can_draft`** takes the least `DrafterSize::reads` of those in system memory, the download pass fetches by the same rule (`place_unweighed`, `HeldDrafter::beaten_by`), and the tree flows from there only to peers all on cards (**`dsd_tree::flows_from_a_processor`**), at **`dsd_flow::flow_size`**'s 3 rows × 1 level under 16; a recurrent target's too (#758), 1 row, by **`dsd_flow::flows_from_this_processor`**, its pace against the loop's measured per run. A/B `SWARMLLM_PROCESSOR_GUESSING=0`.

→ `docs/invariants/inference.md` § "A computer without a card guesses with the quickest helper, a few rows at a time"
