# Frontend

The evidence behind the rules in `.claude/rules/arch-frontend.md`: what each
rule replaced, what it was measured at, and what a change must keep.

Every entry here was paid for. **Read the entry before changing the code it
names** — the rule statement in `architecture.md` is the summary, this is the
reasoning, and several of these describe a fix that looked obviously correct
and was not.

## "Is the empty chat state showing?" is a question about the DOM

**`App.chat.refreshEmptyState()`** rebuilds `#chat-empty` in place when that is
what is on screen, and no-ops otherwise. Every caller that needs the empty state
to reflect changed data goes through it: the `stats_update` tick, the model list
loading, a model being picked, and entering the Chat tab.

**Why.** The empty state is a live view — it names the picked model and renders
the swarm catalogue out of `App.data.cache.stats` — but it is built once, from a
cache that is still empty at first render. Four separate callers refreshed it,
and all four asked whether to by the SESSION: `currentSessionId` set, the
session exists, `messages.length === 0`. That proxy is false in the commonest
case there is — the very first render, before any session has been created — so
opening the app on Chat gave a state frozen at page load. Measured on a node
with 6 peers, 11 ready models and 4h50m of uptime: "no models available yet ·
looking for other computers", indefinitely (report #027). One of those callers
carried a comment naming that precise failure as the thing it existed to
prevent.

Three things a change here must keep.

- **A hidden `#chat-empty` means a conversation is on screen.**
  `appendMessageToDOM` hides it rather than removing it, so rebuilding it
  unconditionally puts a fresh, visible "type a message below to start" above a
  live reply — verified by running the unguarded version against a streaming
  conversation.
- **`chat.js` may still ask a session question.** `newSession` asks whether to
  reuse an empty session rather than create a second one, which is not about
  what is rendered. That is why the guard exempts the file rather than the
  pattern.
- **Entering the tab refreshes.** Every other tab reloads something on entry and
  chat reloaded nothing, so the WS tick was the only repair path and it only ran
  while the tab was already open.

`the_chat_empty_state_is_not_refreshed_on_a_session_shaped_guard` in
`tests/repo_consistency.rs` fails the build on a fifth occurrence, with a
self-test that plants the multi-line form all four real ones were written in.

## Every surface that shows a model's reply renders it the same way

**`utils.renderReplyInto(el, text, opts)`** is the one place a reply becomes
rendered HTML: it adds `md-body`, runs `renderMarkdown`, and keeps the source on
`el._rawText` so Copy hands back what the model actually wrote rather than the
markup stripped of its markdown. `chat.js::_renderReply` is now a thin wrapper
over it.

**Why.** It lived on `App.chat`, so the Compare tab did not have it and wrote
replies with `.textContent`: bold, lists, code blocks and tables all arrived as
literal asterisks, dashes and pipes — on the one screen built for judging
replies side by side (report #026). The same tab also forced `stream: false`
and sat on a spinner until the whole reply landed, so the model running on a
processor-only peer, exactly the one a comparison exists to identify, was the
one that showed nothing for 30-60 s and could not be told apart from a stall.
Both were omissions rather than decisions: no comment weighed either, and the
long comment above the request is about the backstop timeout, which has nothing
to do with whether the reply streams while it is produced.

Four things a change here must keep.

- **A stream is re-assembled into the shape the renderer already reads.**
  Compare accumulates `content_block_delta` text and `message_delta` usage into
  the same `{content:[{type:'text',text}],usage}` object the non-streaming reply
  produced — what the official SDKs' `.accumulate()` does, and what
  `renderHistory` was already building by hand. One result shape, whichever way
  the text arrived.
- **`flush` for a final render.** The rAF coalescing that keeps a streaming
  reply from re-rendering the document per token is suspended in a backgrounded
  tab (gotcha #471), so a reply that finished while the user was elsewhere would
  sit on its last frame.
- **An error is not markdown.** It is a message from this node, so it stays
  `textContent` with `.error` and never goes through the renderer.
- **An unknown token count is not zero.** The Anthropic encoder omits
  `input_tokens` rather than sending a confident zero; the card omits the chip
  for the same reason, and `null` survives into the stored history entry so a
  restored card says what the live one said.

## Frequency decides the nav — and frequency is a question about real users

The nav went from seven tabs to three plus a "More" menu on 2026-09-12, on the
principle that a destination earns a permanent seat by how OFTEN it is wanted,
never by how expert you must be to want it. That principle is right and stands.
**The frequency judgement inside it was wrong**, and only a user could say so:

> "the 2 link i use the most is ranking and the map to see what happening,
> who's there, and now there are burried."

Both had gone into the overflow. The trap is that the ranking was made for a
NEW user's first hour — the audience the round was explicitly optimising for —
and then applied to everybody, including the people who keep a node running and
are the reason the swarm has capacity at all. Two real audiences, one ordering.

**What fixed it was merging rather than promoting.** The map and the
leaderboard are one question asked twice — who is on this network, and what are
they contributing — so they became one primary destination ("Network") instead
of two competing for a slot. The nav is four wide, not five, and nothing went
back into a menu.

Rules that follow:

- **A destination removed from the nav keeps its URL.** `/admin/leaderboard`
  resolves to the Network view; it is in people's bookmarks and history, and
  landing on the dashboard instead reads as "the page was deleted".
- **Before promoting two things, ask whether they are one thing.** A nav slot
  is the scarcest surface in the product; merging costs none.
- **A frequency claim about users is checkable by asking them.** This one was
  wrong for four days and cost a daily user their two most-used links.

## A control in persistent chrome earns its seat, and says its own name

The header carried seven icon-only buttons — share peer address, auto-manage
status, private mode, Settings, language, theme, node id, stop — on every page,
chat included. Each explained itself only through `title=`.

**The research is the reason this is a rule and not a preference.** NN/g's icon
guidance is explicit: *"Don't rely on hover to reveal text labels: not only does
it increase the interaction cost, but it also fails to translate well on touch
devices."* It also puts the set of near-universally recognised icons at roughly
home, print and the magnifying glass — none of the seven. Microsoft's
icon-only Outlook toolbar is the worked example of what that costs: users could
not tell what the icons did until labels were added. Separately, the guidance on
destructive controls is that they get separation and friction rather than
sharing a row of same-weight buttons with everything else — the stop control sat
flush against the node id in a row of identical ghost buttons.

**What changed, and the rule each move follows.**

- **Group by where a thing belongs, never by how expert you must be to want
  it** — the same principle as the nav change, and the reason there is still no
  "Advanced mode" (Home Assistant is removing theirs; see the nav entry).
  Node operation went to the Dashboard, which is the page that answers "how is
  my node doing": node id and **Stop** into the Node panel header, auto-manage
  status beside the models it manages, "Connect a node" into the Network panel.
- **A duplicated control has one home.** Language was already in Settings and is
  now only there. Theme was NOT — it existed solely as a header toggle cycling
  dark → light → system, so the glyph was the only reading of which of three
  states was in force. It is a named select in Settings → Preferences now, which
  also makes `welcome.card4_body` true: the tour had been promising "the gear
  icon opens Settings — language, theme, contribution caps" for months.
- **A state indicator renders when the state is on, not always.** Private mode
  was a padlock that was always present and so said nothing about whether
  anything was locked. It is a labelled chip shown only while private mode is
  on, and clicking it navigates to My Devices rather than toggling — a one-click
  disable of a privacy guarantee from permanent chrome is exactly the accidental
  destructive click. Same reasoning as the trust column's em dash: a default
  rendered as a measurement is worse than nothing.

**Three things a change here must keep**, each of which broke during the move
and was caught only by driving the page:

1. **`#auto-manage-dot`'s base styling lives on the ID selector.**
   `auto-manage-status.js::render` does `dot.className = state`, which REPLACES
   the class list — any base styling carried by a class is wiped on the first
   render. Its geometry used to be inline because the dot was absolutely
   positioned over an icon; it is inline-before-a-label now.
2. **A control inside a `data-collapse` panel header must not collapse it.**
   The Network header now carries the connect popover, so typing an address
   would have folded the panel away mid-edit. The handler ignores clicks that
   land on anything interactive — and a click on the header's own empty area
   must still collapse, which is the null control for that guard.
3. **Opening a popover from a delegated click handler happens on the next
   tick.** The `data-goto-network-code` CTA and the "close the share popover
   when the click landed outside `.share-btn-wrap`" listener are both document
   click handlers on the SAME event, and the CTA is always outside that
   wrapper — so opening it inline opened and immediately closed it. The visible
   symptom was simply that nothing happened.

**Method note.** Every one of those three was invisible in the diff and green in
`node -c`; all three were found by driving the real page. And the first attempt
to verify the third read a STALE frontend: `cargo test` and `cargo clippy` run
with default features and overwrite `target/debug/swarmllm` with an `embedded`
build, so the dev node silently went back to serving a baked-in snapshot of the
frontend (gotcha #573). Confirm with
`curl -s :PORT/static/js/<file> | grep <your edit>` before doubting the browser.

## A narrow header folds its tabs into More; More never leaves the screen (2026-12-18)

**What this replaced.** #036 stopped the header making the whole page drag
sideways on iOS by letting the tab row scroll inside itself, its scrollbar
hidden. That fixed the page and hid the tabs: at 390px (English) the header
wanted ~500px — the menu button 44, the logo with its word 92, five tabs 271,
the labelled Settings 83 — and More, the ONLY way to Compare and My Devices,
sat at x 390-432 with nothing on screen to say the row went on (field report
2026-12-18, on Chat; measured the same on Dashboard).

**Prior art.** Priority+ navigation (Brad Frost, Michael Scharnagl's
`priority-nav`): show what fits, put the rest in an overflow menu that is always
visible — the pattern behind GitHub's repository nav and Material's tab
overflow. Not a bottom bar: five destinations and a menu fit a phone's header
once three of them can fold.

**What it is.** `App.ui.fitNav` folds Network, then Dashboard, then Models
(`data-fold` 1-3; Chat never) into More, where a copy of each waits hidden
(`data-fold-twin`), until the row and the header both fit; when even Chat and
More do not (320px), the header goes `nav-tight` and the logo drops its word.
`watchNavFit` re-runs it on a resize, on a change of the chips beside it, of
the language, and when the fonts arrive. Measured in the page: 390px English
keeps Chat, Models, More; 390px Italian Chat, Altro; 320px Chat, More with the
logo's mark only; 1400px folds nothing.

**What a change must keep.** A header tab is one line (`white-space: nowrap`):
a wrapping label lets the row look as if it fits and nothing folds — "More"
over its arrow did exactly that. The More trigger is lit from the buttons' own
`active` class and counts a folded tab's copy only while it is shown
(`_lightMoreTrigger`): `switchTab` asks it before `S.activeTab` is written.
#036's in-row scroll stays as the last resort; removing it brings the sideways
page drag back.

## Advice on an empty state must be advice the reader can take

`utils.js`'s chat empty state chooses its privacy line from
`modelData.has_first_shard && modelData.has_last_shard`, because the two
audiences need opposite sentences and only one of them can act.

**What it replaced.** It said, unconditionally: *Use the "Enable prompt privacy"
button in the bar above to encrypt your prompts end-to-end.* On a new node's
very first screen that was wrong three separate ways:

1. **The bar is not there.** "The bar above" is the session header's encryption
   banner, built by `chat.js::_renderSessionHeader` — which needs a SESSION. On
   the empty state no chat has been started, so the element it names does not
   exist yet.
2. **The button is not called that.** The control in that banner is
   `enc.enable_privacy` — "Turn on end-to-end encryption". Nothing in the
   product has ever been labelled "Enable prompt privacy".
3. **The reader usually cannot have it at all.** The enable button requires
   this device to hold the model's FIRST and LAST pieces (the boomerang's two
   ends). A new node holds nothing, so the action was unreachable — the first
   screen a new user reads told them to do something impossible.

The condition is the fix, not the wording: with both ends present the line
points at the Models tab (a control that exists on every page); without them it
states the requirement instead — *"this device needs the model's first and last
pieces. It does not have them yet."* Both were driven and asserted to differ,
which is the null control: a condition that changes nothing is the same bug in
a new coat.

**The general rule.** An instruction naming a control names three things that
can each be false independently — that the control exists, that it is called
that, and that it is reachable in this state. A string that hard-codes all
three goes stale silently, because nothing compiles it against the UI. Prefer
naming a PLACE that always exists over a button that sometimes does.

## A key must cover every colour the thing it explains can paint

`dashboard-shards.js::buildShardLegend` lists all six `data-loc` values the
route strip can emit — `live`, `disk`, `swarm`, `thin`, `moving`, `absent` —
and its swatches ARE `.avail-seg` elements, so they inherit the strip's own
colour rules and cannot drift from it.

The first cut left `moving` out as "transient". That is the original defect in
miniature: a pulsing segment with no entry in the key leaves the reader exactly
where the hover-only titles did, for that one state. If a colour can appear, it
is in the key.

Two things a change must keep: the swatch inherits `data-loc` rather than
restating any colour (only geometry and the pulse are overridden), and
`absent` — which has no background COLOUR at all, being a 45° hatch plus a
border — keeps its legend-size override, or it renders as an invisible swatch
next to the words "No computer has this".

The key renders in the EXPANDED view only. Details on demand (Shneiderman
1996): collapsed rows keep their density, and anyone who opens a model to look
at its pieces gets the key beside them.

## A panel that could not READ its settings must not be able to WRITE them

`App.settings._loadedConfig` is the baseline `save` diffs against, and `null`
means the form was never populated from a real config. Three states, set by
`_setSaveable`: `'loading'` (disabled, nothing said), `'ok'` (enabled), and
`'unreadable'` (disabled, `settings.unreadable` shown beside the button). The
Save button carries `disabled` in the markup so the gap between opening the
panel and the config arriving is not a window in which it can be pressed.

**What this replaced.** `load` did `if (!data) return;` — on a 401 from a
rotated key or a 503 from a node still starting, the panel was left showing its
static HTML defaults (10 concurrent requests, unlimited bandwidth, 50 GB of
disk) and `save` read all eight fields out of the DOM and PUT every one. Change
one setting during a hiccup and the other seven were overwritten with values the
user never chose, under a toast saying "Settings saved". Measured on an isolated
dev node: the node held `max_disk_mb = 120000`, and the old save would have
written `50000`.

**What a change must keep.** `save` sends only fields that DIFFER from the
baseline. This is not an optimisation — `api/admin.rs::update_config` builds on
the live config and applies only the fields a request names, so an omitted field
is deliberately left alone. That is what stops this panel reverting a setting
changed through another endpoint while the modal sat open, and it is the
handler's own design: its comment records that building from the boot snapshot
instead made two sequential saves undo each other. A client that always sends a
full document throws that away. `_readForm` is shared by the baseline and the
send so a field cannot be read one way in one and another way in the other.

→ gotcha #595

## A periodic refresher may repaint a display; it may not repaint an input

`dashboard.js::loadInitial` does NOT populate the Settings form.
`App.settings.load()` owns those fields and runs on every open.

**What this replaced.** `loadInitial` wrote four settings fields, and
`notifications.js` runs it on a **30-second poll** — so it fired while the panel
was open and in use, reverting the fields to the node's stored values. Measured:
drag Max Disk from 120 GB to 300 GB, wait one poll, and the slider reads 120 GB
again with nothing said. Every settings change not saved within thirty seconds
was silently discarded, which reads to the user as a setting that will not
stick. The dashboard copy was pure redundancy — there were no readers of those
elements outside `settings.js`, and the panel still opens showing the node's
real values without it.

**What a change must keep.** Before adding a poll or a live updater that touches
the DOM, ask which of the elements it writes are INPUTS. Repainting a display
costs nothing; repainting an input discards what the user was in the middle of
doing, and leaves no trace.

→ gotcha #596

## Settings closes through ONE function, and that function asks before discarding

Report (2026-11): the Settings popup closed without warning when it had unsaved
changes, and a click outside it did nothing. The close button and Escape both
hid the popup directly, so there was no single place a guard could live.
`App.ui.closeSettings()` is now the choke point (button, Escape, backdrop,
"Run setup again", and Save's own close) and returns whether the panel closed,
so "Run setup again" does not open the wizard when the user kept editing.

"Unsaved" is what Save would write: `_changedFields` is shared with `save`, so
the two cannot disagree; the nickname, its visibility and the health interval
load asynchronously with no baseline and are recorded by a trusted `input` /
`change` event instead; a typed provider key counts until saved. Language and
appearance apply on change and are not "unsaved". Discarding clears the
provider keys and puts the nickname and health interval back, because the next
`load` repopulates only the node's config.

The backdrop closes only if `mousedown` AND `click` both hit it: a drag that
selects text in an input and ends outside fires `click` on the backdrop (the
common ancestor). `welcome.js` checks the click target only; it has no form to
lose, so it was left.

Prior art: the dirty-form modal convention (every close request through one
handler, then "Discard unsaved changes?"), and the mousedown-plus-click
backdrop rule (Dialpad dialtone PR 1322).

## A write whose response is never read reports failure as success

`U.apiAction(url, opts, onSuccess, { fallback })` is how the dashboard performs
a write. It checks `resp.ok`, shows the daemon's own reason through
`getApiErrorMessage`, and returns a boolean the caller can act on.

**What this replaced.** `App.authFetch` resolves for a 401 and a 500 exactly as
it does for a 200 — `fetch` rejects only on a network-level failure — so
`await authFetch(...)` followed by a success banner announced every refusal as a
success. Five paths did it: provider API keys (which also **cleared the input**,
leaving nothing to retry with), the provider key-source dropdown, the Claude
subscription toggle, the first-run nickname (swallowed entirely), and Shut Down
— which replaced the whole page with "shutting down…" against a 403 from a
still-running node, turning the dashboard into a dead end. That last one is the
`LocalOnly` split of gotcha #309 seen from the other side: the variant exists so
the message can name the machine the command must be run from, and the frontend
discarded it by never reading the body.

**What a change must keep.** A control that stays where the user put it is a
claim the node agreed: on failure the subscription toggle reverts and the
key-source dropdown reloads from the daemon, so neither shows a state the node
is not in. To find a regression of this class, grep for
`method: '(PUT|POST|DELETE|PATCH)'` with no `.ok`, `apiAction`,
`getApiErrorMessage` or `throw` within about fourteen lines.

→ gotcha #597

## Text that sits next to a control goes in a span, never on its wrapper

`I18n.translatePage` does `el.textContent = t(key)` for every `[data-i18n]`
element, and `textContent` replaces everything inside that element. So a
translated element that CONTAINS a control deletes the control on every page
load, in every language including English.
`a_translated_element_never_wraps_a_control_it_would_delete` in
`tests/repo_consistency.rs` fails the build on one.

**What this replaced.** `<label data-i18n="settings.key_source_label">` wrapped
the `provider-key-source` `<select>`, so the Cloud Providers "Key source"
setting (Auto / .env only / Dashboard only) was not in the DOM for any user:
`init.js` bound its change handler to `null`, `settings.js` wrote its value
behind an `if (sel)` that was never true, and three translated options across 21
locales were strings nobody could see. The markup was valid and the translations
correct; the control was simply absent, and no test that asks whether a feature
*works* can see a feature that is not *there*. The whole-file scan found exactly
one instance, which is why it survived so long.

**What a change must keep.** The scan's self-test plants the defect and requires
it to fire, and also asserts the corrected shape does not — a guard that goes
off on correct markup is one somebody will delete rather than satisfy.

→ gotcha #598

## A partial writer writes its part, never a shorter whole

`shardWhereText` is the one place a shard row's "where" sentence is composed —
locality plus, for a part this computer holds, how many others have a copy.
`_patchShardRow` renders through it whenever the caller passes the shard object,
sets the swatch from `loc` independently of the text (the swatch is the locality;
the sentence is locality *plus* replica count), and **leaves the sentence alone
when the caller passes neither** — which is how a caller says "I know where this
part is, but not how many copies exist".

**What this replaced.** `updateShardsLive` has two patch sources. The
shardRegistry branch passed the shard object and was correct. The acquisitions
branch open-coded `whereText: I18n.t('shard.loc.disk')` on completion — but
`shard_details` carries index, state, progress and bytes and **no `holders`**, so
it could not know the replica count and wrote the sentence without it. The
registry branch normally repaired that on the same tick, except it is skipped
when the registry has not changed, while the acquisition keeps reporting
`complete`. Measured: the tick that completed a download said "· also on 4 other
computers", the next tick dropped it, and on a quiet swarm it never came back —
losing precisely the fact the docstring calls "the fact that decides whether
losing this machine loses the model".

**What a change must keep.** The acquisitions branch still sets the row STATE on
completion: leaving the row on `downloading` is what makes the registry branch
skip it entirely (`if (current === 'downloading') return;`). The tell for this
class of bug is a caller passing a pre-rendered string where a sibling passes the
object — that caller has less information and is about to flatten it.

**Known and left:** the role badges ("Reads your prompt", "Removed",
"Disagrees") are build-time only. The live tick's source does not carry
`disputed` or `removed_by_user`, so a badge can outlive its fact for one refresh
cycle.

→ gotcha #599

## The app shell never page-scrolls, and on iOS that needs both halves

**Rule:** `.claude/rules/arch-frontend.md` § "The app shell never page-scrolls".

### What this replaced

`body` already said `overflow: hidden` and `.app-layout` was sized to the
viewport, so the design was always "the page does not scroll; each long region
scrolls inside itself". That held in every desktop browser and nowhere on
iPad/iPhone Safari, where the whole dashboard scrolled as one block — sidebar,
chat header and message list drifting together, the input reachable only by
scrolling past everything above it (report #034, 2026-09-14).

### Why neither half works alone

1. **`overflow: hidden` on `body` is not enough on iOS.** The scrolling element
   there is the documentElement, so it is set on `html` too — and the height is
   FIXED rather than a minimum, because a minimum lets content grow the page
   out from under the lock.
2. **`100vh` on iOS is the chrome-COLLAPSED viewport**, taller than what is on
   screen, so the shell rendered larger than the space it had.

And the order is not free: **Safari measures `dvh` against that same larger
viewport for as long as the page is itself scrollable.** So switching units
alone changes nothing — the lock is what makes the unit correct. The report that
found this said the two fixes were both needed; what it did not have is *why*,
which is also what says the lock is the load-bearing half.

### What a change must keep

- Every `vh` length paired with a `dvh` one, `vh` first so a browser that does
  not know the unit keeps today's behaviour. Guarded by
  `every_viewport_height_in_css_has_a_dynamic_fallback_beside_it`, which fails
  on a new bare `vh` AND on a removed `dvh` sibling.
- **Check the inner scrollers before locking anything.** `.container`,
  `.chat-messages` and `.session-list` all scroll internally; locking a page
  where some long region does not makes it unreachable, which is far worse than
  the bug being fixed.
- A `touchmove` guard in JS is the other commonly-cited remedy and is
  deliberately unused: it is easy to write one that also kills the inner
  scrolling this layout depends on, and with nothing taller than the viewport
  there is nowhere left to scroll to.

⚠ **Verified by mechanism, not on the device** — no WebKit engine here, and this
machine's window manager ignores resize, so narrow-viewport rendering is still
unverified. The null control reproduces the symptom in Chrome by restoring
exactly the two conditions and shows it gone with them. FUTURE_WORK #82 is the
open follow-up: the on-screen keyboard has never been exercised against the
now-locked shell.

## One word per thing, in the UI, in every language

**Rule:** `.claude/rules/arch-frontend.md` § "One word per thing".

### What this replaced

The interface called a piece of a model a "shard", a "part" AND a "piece", and a
machine a "peer", a "node", a "computer" AND a "device" — not by area, but
mixed: `dashboard.info_shards` read "Parts" while the tip beside it read "All
shards available", and one activity feed carried two spellings two lines apart.
Every locale had inherited the split, several having added a third word of their
own (Spanish used *fragmento*, *parte* and *pieza* for one thing).

### The five surfaces

Only the first is findable by searching for the old word, which is why the job
was repeatedly estimated as smaller than it was:

1. `frontend/i18n/*.json` — 21 locales.
2. `frontend/index.html` fallback text inside `data-i18n` elements, which had
   also DRIFTED from `en.json` independently.
3. Rust `ActivityEvent` messages — shown verbatim when a `kind` has no
   `activity.*` key.
4. Labels assembled in a variable and only later interpolated into one of those
   (`scan.rs`'s `shard_label`, four in `admin_models/shards.rs`).
5. A helper that RETURNS the word: `ShardId::display_index` → `"part 15"`. This
   one also explained a defect on screen the whole time and never reported —
   "P2P: downloading shard shard 15 from peer", two callers writing the noun the
   helper already supplied.

### What a change must keep

- The guard checks `en.json` only. Translations are prose in another language;
  pinning their vocabulary from a Rust test would be guessing.
- Two strings mean units of WORK rather than parts of a model
  (`perf.served_detail`, `dashboard.stat_forwards_tip`) and keep "pieces"; they
  are allowlisted by name.
- **Identifiers, `shard_NNN.bin`, `ShardId`, `hosted_shards` and wire fields are
  NOT renamed.** This is a change to what the UI says.
- A **duplicated-word scan** is the detector for the failure a leftover scan
  cannot see: when two source words map to one target nothing old remains, so
  "is the old word gone?" answers yes while the sentence reads "computers
  computers". Exclude grammatical reduplication ("vous vous").

## One choice is shown by every control that shows it, and a model by its id

**Rule:** `.claude/rules/arch-frontend.md` § "One choice is shown by every
control that shows it, and a model by its id".

### What happened (report #007, fixed 2026-10-08, FUTURE_WORK #243)

Below 768 px the chat's model control is `#mobile-model-select`. Every
selection passes through `App.models.selectDropdown`, which set the desktop
`#model-select` and the dropdown label but not this one. Only the model-list
refresh (`syncMobile`) set it. So after switching to an older chat
(`switchSession` → `selectDropdown(s.model, {silent})`) the narrow picker kept
naming the last model picked, while the header badge, the reply tag and `send`
(`session.model`) used the chat's own. A tester read the picker as the model
answering. Reproduced in Chrome emulating 590 px on the v0.3.230 frontend
(picker TinyLlama, badge and send Llama 3.2 3B) and fixed on the new one.

The picker named a model from the FILE's `name` (GGUF `general.name`), the
header and the reply tag from its id. The file's name is whatever the uploader
wrote and never names the quantisation: four Qwen2.5 0.5B quantisations shared
"Qwen2.5 0.5B Instruct", and a Q8_0 file called itself "…AWQ". The same model
was named two ways on one screen. Gotcha #208 is the same fact on the daemon
side: the id carries the quant suffix and the display name lacks it.

### What a change must keep

- **A second control for the same choice is set where the choice is MADE**, in
  `selectDropdown`, not by a refresher (guard
  `every_model_selection_sets_both_pickers`).
- **A local model is named `formatModelDisplayName(m.id)`** on the picker and
  the dashboard card (guard `a_local_model_is_named_from_its_id`). Cloud models
  keep the provider's name. The formatter writes a quantisation as llama.cpp
  does (`Q4_K_M`, `Q8_0`, `IQ4_XS`) and keeps it: the picker's 40-character
  JS clip, which would have cut it off, is gone, and the list clips with CSS.
- In the same report: the word count is updated where `send` clears the box,
  since a value set from code fires no `input`; the header's message count is
  updated in `saveSessions`, where every change to a conversation passes, and
  only that span (redrawing the header ends a rename); a touch-screen label is
  the button's translated `aria-label` (`content: ' ' attr(aria-label)`), never
  literal CSS text; and below 768 px toasts drop from the top, because the
  bottom-right corner there is the Send button.

## A failed load answers with the last good value, and says it failed (2026-10-09, #69)

`App.data`'s `load*` helpers return the CACHE, so a load that failed answers
with the last value that resolved — never with an empty one — and
`App.data.loadReachedDaemon(key)` says it failed. A caller asks it when it has
nothing to show. The cache has ONE writer, `remember(key, value)` in `data.js`,
which writes only a value the daemon delivered; a value the WebSocket pushes is
handed to `App.data.acceptPushed(key, value, merge)`, which also records that
the daemon answered. This is TanStack Query's refetch-error result: its `data`
stays "the last successfully resolved data for the query" and `isError` reports
the failure beside it.

### What this replaced

`loadReachedDaemon` (2026-09-14) stopped a failed fetch overwriting the cache,
and the three consumers that ACTED on one were fixed. The helpers still returned
what the fetch produced, so every other caller had to remember the difference,
and seven did not:

- **Compare** said "No models available yet. Download a model or add a cloud
  provider" to a node it could not ask.
- **Settings → Providers** left every badge at the markup's "Not set", a
  configured provider included; the banner written for a failed load sat in a
  `catch` that could never run, because `loadProviders` does not throw.
- **The header status panel** wiped the provider data it held on a failed
  load: the cloud providers dropped out of its count, a node with nothing else
  read "Offline", and the Claude Code badge disappeared. With no stats yet it
  said "Looking for other computers" — a claim about a node the page had not
  heard from.
- **The model picker**: a guard covered BOTH lists failing; a failed cloud list
  beside a good local one emptied the picker of cloud models, and disabled chat
  on a node that had nothing else.
- **The cloud-model reload** (`models_changed`) emptied `cache.cloudModels`
  before the fetch — a leftover from when the loader returned a fresh cache
  without fetching. Now a failure there emptied the list for everyone.
- **The peer list** read its wording from the last REST load, so an empty list
  the WebSocket had just delivered was shown as "Couldn't reach SwarmLLM"; and
  a closed WebSocket blanked the list into "No other computers connected yet.
  Share your Swarm Address…", advice about a swarm the page could no longer see.
  The empty list's wording was outside the render signature, so a change in it
  alone never repainted.
- **The pool panel** took this node's id from a separate stats load; when that
  failed it compared the pool's owner with `null` and showed the owner their own
  pool as a member. `/api/pool/state` now carries `node_id` and `is_owner`.

The guard that was meant to hold the line read `data.js` alone, line by line,
and matched only lines STARTING with `cache.`: it could not see
`App.data.cache.cloudModels = []` in `notifications.js`.

### What a change must keep

- **A new consumer of a `load*` helper inherits the last good value** and needs
  `loadReachedDaemon` only for its empty state. An empty state worded for "the
  node answered none" is wrong for "the page could not ask" — say which.
- **Nothing outside `data.js` writes `App.data.cache`.** Guard
  `a_failed_fetch_never_overwrites_the_frontend_cache` scans every frontend file
  by STATEMENT (assignment, compound assignment, `delete`, in-place
  `Object.assign`, a mutating array method); inside `data.js` a write must sit on
  a statement that asks `loadReachedDaemon` — the inline form, which is
  `remember`. Its self-test is `the_frontend_cache_guard_sees_every_form_of_a_write`.
- **The Settings form is still never populated from a held config**: it reads
  `loadReachedDaemon('config')` too, because that read is the baseline Save
  diffs against (§ "A panel that could not READ its settings").

## A country's mark is its label point, never its outline's middle (2026-11-13)

The Network map put each country's dot, and the end of every route arc, at the
middle of the bounding box of the country's outline (`getBBox`), on a plate
carrée projection. A new user reported the map did not look accurate. Measured
over the 166 outlines it could name, **20 of those middles fell outside the
country**: Russia's and Fiji's outlines reach both sides of the 180th meridian,
so their middle was 0° (Russia's dot in Norway, Fiji's in Africa); France's box
takes in French Guiana (a dot in the Atlantic off West Africa); Japan, Norway,
Vietnam, Croatia, Malaysia, the Philippines, Indonesia, Israel and the UAE were
all off their own land. Nine outlines had no code at all in the hand-typed
numeric-id table (Slovenia, Serbia, Armenia, Azerbaijan, North Macedonia,
Montenegro, Kosovo, Eswatini, Puerto Rico), so a computer there never lit the
map, and a country too small for 1:110m outlines (Singapore, Hong Kong, Malta,
Bahrain) had no dot.

Prior art: Natural Earth publishes `LABEL_X` / `LABEL_Y` on every admin-0
feature, placed by hand for exactly this, a point label inside the main body
(the alternative, Mapbox's polylabel, computes a pole of inaccessibility, and
d3's `geoCentroid` has the same far-territory problem as a bounding box). The
projection is Equal Earth (Šavrič, Patterson & Jenny 2018, EPSG:1078, the
equations of d3-geo's `geoEqualEarth`): equal-area and closed-form, where plate
carrée drew Russia, Canada and Greenland several times their size.

What it is now: ONE file, `frontend/data/countries.json`, built by
`examples/build_map_data.sh` from Natural Earth v5.1.2 (mapshaper 0.6.121, both
pinned) and **already projected**: TopoJSON in the pixels of a 1000-wide frame,
origin top left, drawn as it is. Objects: `default` and `IN`, the outlines in two
border views (below), each carrying `c`, its two-letter code from `ISO_A2_EH`
(Northern Cyprus and Somaliland have none and are drawn with Cyprus and Somalia,
as an address lookup answers for a computer there; a piece Natural Earth counts in
a country but an address lookup names on its own takes its own code, below);
`points`, each code's label
point from the 1:50m countries and map units (246 codes); `frame`, `grid`,
`equator`. `network-map.js::regionCenter` is the ONE place a code becomes a point:
dots, recent routes, the planned path, the "This computer" ring.

**Why pre-projected, not projected in the browser** (2026-11-13, after the user
asked for the common way to do it). A first version projected each point in
`network-map.js` by hand and started a new piece of a ring wherever two points
lay more than 180° apart — the classic antimeridian hack, wrong for a FILLED ring
(the piece is left open and its fill runs a chord across the map). Prior art: the
standard browser answer is d3-geo (`geoEqualEarth` + `geoPath`, which cuts on the
sphere with `geoClipAntimeridian`), ~36 KB + d3-array for a map that never moves;
for a static map Bostock's "Command-Line Cartography" and us-atlas v3 ship
PRE-PROJECTED TopoJSON drawn with no projection at all, which mapshaper's
`-o width=` writes. Its `-proj` cuts and closes rings at the antimeridian,
`densify` bends a straight edge as the projection does, `clip-bbox` cuts the
frame at 84° N / 58° S (Antarctica is not drawn), and simplifying AFTER the
projection keeps the added points only where a line bends (Equal Earth keeps
areas true, so the 300 km² island cut is in real km²). The graticule is projected
in a run of its own: in the outlines' topology every crossing of a grid line and
a border split both, and the file grew by half; the same frame in both runs gives
both the same fit and quantization, so its arcs are appended as they are. At
quantization 10000 (0.1 px) the file is 126.5 KB, 28.5 KB gzipped.

**An outline with no shape.** Vatican City is too small to survive the
quantization and came out as a geometry with no type; topojson-client hands that
back as `geometry: null` (its documented answer), the drawing threw on it, the
`try` around the loop swallowed it, and every outline after it in the file —
Australia, Japan, New Zealand, Iceland, Greenland and ~30 more — went undrawn,
silently. The build now drops such an outline (and fails if its country has no
label point), and `geomToPath(null)` draws nothing.

**A place an address lookup names on its own is an outline of its own, and a code
names ONE outline** (2026-12-02). The label points above fixed France's DOT, but
its OUTLINE still held French Guiana: two computers an address lookup placed in
France (FR) lit the north coast of South America too (user report: "france nodes
seem to also appear in south africa?" — the patch was French Guiana). A computer
there is placed under GF, never FR. The build now cuts each country's outline
into its pieces and gives a piece the code of the Natural Earth MAP UNIT its
inner point lies in (`ne_10m_admin_0_map_units`, the edition Natural Earth keeps
for exactly this split), where that unit's code differs from its country's. The
inner point is the piece's centroid, or a point between it and a vertex where the
centroid falls outside: a vertex lies on the unit's border as on the piece's, and
a ray-casting test reads it either way. The same step merges the outlines that end
under one code: the dashboard lights `region-<code>` by `getElementById`, which
finds the first of two, and the file had four such pairs — CY and SO (Northern
Cyprus and Somaliland, drawn with them by design), KZ and BR — so one of each pair
had never lit. Guard `every_country_the_map_draws_has_a_code_and_a_marker` asserts
one outline a code and GF drawn on its own in both views; both failed on the file
before the rebuild.

**Border views.** A new user in India reported the map overlapped into Myanmar.
Two causes: the de facto borders cut India short of its official boundaries (all
of Jammu and Kashmir and Aksai Chin as India), and a lit country's thick centred
stroke and glow lay over the border it shares (a lit India spilled into Myanmar
and Bangladesh). Prior art: Natural Earth 5.0 ships point-of-view editions of its
admin-0 countries (31, India's among them); Google Maps shows a viewer in India
India's borders (google.co.in) and a de facto view elsewhere; Mapbox calls it a
`worldview` filter, HERE a geopolitical view; Highcharts keeps de facto by default
with a separate India-disputed map. India's 2021 geospatial guidelines name Survey
of India boundaries as the standard for political maps. So `worldviewFor` draws
the `IN` view where this computer is placed in India (`self_region`) or the
browser's locale region is IN, else `default`; and a lit country is lit by its
FILL, its border 0.7 like its neighbours', no glow.

### What a change must keep

- **A mark on the map goes through `regionCenter`**, never an element's
  `getBBox` (wrong for a country in pieces, and zero while the tab is hidden).
- **Every outline has a code and a shape, and every code a point.** Guard
  `every_country_the_map_draws_has_a_code_and_a_marker`, which also fails if the
  India edition is not built in.
- **The browser does no map arithmetic.** A new mark is projected by the build;
  never re-add a projection or an antimeridian rule to `network-map.js`.
- **A country with no outline still gets its dot**, which then answers the
  pointer for its tooltip (`.map-node-dot.alone`).
- **A highlight stays inside its border**: fill, not a thick stroke or a filter,
  on a line two countries share.

## A burst of events is one row with a count (2026-12-11, FUTURE_WORK #578)

**Why.** The owner found the Activity and Network logs poor. The last 100 events of the live node (the whole ring,
read over the dashboard socket) held 29 "model promoted", 23 "model loaded" and 19 "quantization auto-switched":
71 of 100 lines were three kinds in bursts, each "loaded" line differing only by its part numbers. The one dedup
matched exact text in the last 10 entries within 30 s and dropped the repeat silently. And the daemon replays its
100-event ring on every connect while events carried no time of their own, so a reconnect re-added old events
stamped with the time they arrived: they read "just now".

**What it does.** `ActivityEvent::new` stamps every event with `at_ms` and a process-wide `seq`; the page shows
`at_ms` (never later than the page's own now) and skips an event it has already shown by its identity
(`_alreadyShown`: `at_ms:seq` in a set kept for twice the replayed ring, cleared on a page's first connect) — never
by the newest stamp shown: an event is stamped when made and sent when its task emits it, so two finishing together
can arrive out of stamp order, and the first build's high-water mark dropped the later-stamped one with its toast and
side effects (the pre-release review, 2026-12-11; prior art: the Idempotent Receiver, Hohpe & Woolf). A
new event joins a row among the newest ten with the same key (category, kind, model, computer) whose last event is
under a minute before it: the row counts it (×N), moves to the top at its time, keeps its first time and, where the
words differ, the earlier texts (up to 20), shown on demand (`toggleGroup`). Category chips filter the Activity
panel (`setCategory`, `CATEGORY_CHIPS`; `system` is every category no other chip names). Rows are kept in order of
their own time (`_insertByTime`), not arrival: the page's own "Connected" line is written before the replayed ring,
whose events are older; the page's own lines group too (a reconnect reads "Connected ×2").

**Checked on a running node** (2026-12-11, an isolated dev node with Qwen2.5 0.5B, three requests): the three
requests one row ×3 with first and last time; two UPnP lines with different addresses one row ×2 whose earlier text
opens on demand; a dropped socket's replay added no row; the Requests chip showed the request row alone.

**Prior art.** Kubernetes' `EventAggregator` (`client-go/tools/record/events_cache.go`) keys "similar" events
without the message and keeps a count with the first and last time; Firefox's console counts a repeated line;
rsyslog's "last message repeated N times" and journald's rate limit are the traps (what is dropped is lost, and its
times with it); Syncthing's events carry rising ids so a reader knows what it has seen.

**What a change must keep.** A key without the message; a count, never a silent drop; a replayed event told apart
by its stamp, never by its text (two events with the same words are both counted). Test:
`every_event_carries_when_it_was_made_and_its_place_in_order`.

## Written text reads in its own direction, and a new language reaches the whole page (2026-12-24, #726)

**Why.** Seen on the live dashboard in Arabic. A reply in English was laid out right to left, so every line's full stop stood at
its left end; an Arabic or Hebrew reply on an English page had the mirror fault. And choosing a language in Settings redrew only the
text marked `data-i18n`: the dashboard (about sixty of its strings), the chat's header, its counts and every reply's timing line kept the old
language until their own data changed.

**What it does.** `utils.renderReplyInto` sets `dir="auto"` on every reply it draws, as does the history's markup; a paragraph, a
heading, a list item, a user's message and the message box take theirs line by line (`unicode-bidi: plaintext`); a label (a chat's
title, the setup's hardware lines) reads in its own direction and stays on its neighbours' side (`text-align: match-parent`); code
stays left to right. Settings loads the page again once the new strings are in, unless a reply is being written (`S.streaming`: a
reload ends it) or a setting is not saved yet (`hasUnsavedChanges`); there, and behind the setup, `dashboard.loadInitial` redraws.
**`I18n.setLang` answers before the strings are there**: whatever is redrawn goes in its callback. The setup redrew its language
button at once, so it went on naming the old language.

**Prior art.** HTML's `dir="auto"` is specified for text whose direction is not known beforehand; ChatGPT and Open WebUI put it on
each message. Redrawing every component from an event was weighed: nine components draw their own text, and one that forgets to
listen is the same fault again.

## A list drawn again is drawn from the choice, and a reply's line from what was saved (2026-12-24, #727)

**Why.** Compare drew its list afresh on every visit, with no box ticked, while `App.compare.selected` kept the earlier choice: the
page showed nothing chosen and "Compare" asked two models (reproduced on the live node). The line under a chat reply lost its speed,
the computer that wrote it and "stopped" when the page was loaded again: only the seconds were kept with the message.

**What it does.** A chip's box is set from `selected`, which is then read back, so a model that has left the list leaves the choice; the
filter in force is applied to the new list. A run asks `asked`, the choice as it was at the click, and its history entry names those.
`App.compare.stop` aborts each reply; what a model had written stays, a card with nothing says so and is not an error, and a count
that never arrived is not shown as 0. `App.chat._timerLine(message)` is the one writer of the line under a reply, live and restored;
a new fact in it is saved with the message (`told`). A reply without a count of its own (stopped) clears `session.context_used`, so the
context bar estimates instead of showing the count from before it.

**The chat follows what is written, not each place that writes** (same day). Every writer called `scrollToBottom` itself, before the
frame its text was drawn in, so the page stood one step behind and never reached a reply's last lines, the line under it, or a
failure's text (a too-long message's refusal was half hidden). `_bindScrollTracking` now watches the list (`MutationObserver`) and its
height (`ResizeObserver`) and scrolls while the reader is at the end; a reader who scrolled up is left there. Measured on the live
node: 0 px from the end at every one of 16 samples of a streamed reply and after it; 1144 px kept over 1.5 s for a reader who had
scrolled up. Prior art: `use-stick-to-bottom`.

## A panel's header takes the lines it needs, and a table on a phone is stacked (2026-12-24, #731)

Scanned at 390 px in English, German, Russian and Arabic: every page's `.container` was `overflow-x: auto`, so what did not fit was no
visible fault, only a page that slid sideways. A `.panel-header` was one flex line: on Models it held five tabs (456 px in a 310 px
panel), on My Devices the Private Mode switch, on the Dashboard the mode badge and "Connect a computer", and it pushed the fold arrow
(`::after`) out of the panel. At ≤ 768 px the header and its control groups wrap and the arrow keeps the top corner. The computers' table
(1,038 px) is stacked at ≤ 600 px: `td[data-label]::before` names each figure, `_cell` in `dashboard.js` writes the label from the
column's own key, and the headings stay as the sort buttons they are.

**The check, for the next layout change**: at 390 px, in German (the longest words) and Arabic (the other direction), no element that
scrolls sideways may be wider than itself except the leaderboard's table: `scrollWidth <= clientWidth + 2` over every
`overflow-x: auto|scroll` element. Skip what `checkVisibility()` says is hidden: a closed `<details>` still has rectangles.

## A picture is sent as the daemon reads it, and a purpose is a question of its own (2026-12-24, #732, #734)

**`pictureToSend` in `chat.js` is the one way a picked, pasted or dropped picture becomes what is sent**: at most 2,048 pixels a side, PNG
or JPEG. The daemon decodes those two formats and refuses more than 16 megapixels from anyone but its owner; the browser decodes every
format it can show and applies the orientation, so nothing new is compiled into the daemon. Checked in Chrome: WebP → JPEG, 8064 × 6048 →
2048 × 1536, a small PNG untouched.

**Pictures are kept with the conversation while they fit** (`MOST_KEPT_PICTURE_CHARS`, the open conversation's newest first) and dropped
before the words when the browser's store is full. They were always dropped: after a reload "Regenerate" asked about a picture the model
was never shown.

**The purpose tiles and the search box are two questions, never one filtered by the other.** A tile clears the box, a typed name puts the
tile out. A tile alone used to be sent as a filter over an empty search, which `hf_search` answered with `[]`: all five said "No results"
from the day they shipped. Test a control by what it SHOWS, not by the request it sends.

**A list drawn again keeps the search over it** (`renderDropdown` runs `filterDropdown` at its end), and the phone's model list is not
filled again under an open finger (`syncMobile` waits for `blur`).
