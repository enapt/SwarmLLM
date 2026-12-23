---
paths:
  - "frontend/**"
  - "crates/swarmllm-frontend/**"
---

# Frontend

Invariants this codebase has paid to learn. Each heading is the rule; the text
under it is what to do. The evidence — what the rule replaced, what it was
measured at, and what a change must keep — lives in `docs/invariants/`.

**This file loads only when you touch the code it governs.** Read the linked
`docs/invariants/` section before changing code a rule names.

## The app shell never page-scrolls, and on iOS that needs both halves

`html` AND `body` are locked (`height: 100dvh` with a `100vh` fallback first,
`overflow: hidden`), because every long region already scrolls inside itself —
`.container`, `.chat-messages`, `.session-list`. Two WebKit behaviours defeat
the lock and they are **entangled**: `overflow: hidden` on `body` alone does not
stop the page scrolling on iOS, and `100vh` there is the chrome-COLLAPSED
viewport. Safari measures `dvh` against that larger viewport for as long as the
page is itself scrollable, so **the lock is what makes the unit correct** — a
`dvh`-only change does nothing.

Every `vh` length is paired with a `dvh` one, guarded by
`every_viewport_height_in_css_has_a_dynamic_fallback_beside_it`. Before locking
a page, check every long region scrolls internally: locking one that does not
makes it unreachable, which is worse than the bug.

→ `docs/invariants/frontend.md`

## One word per thing, in the UI, in every language

A piece of a model is a **part**; a machine is a **computer**. Not "shard",
"piece", "peer" or "node" — all four were in use at once, sometimes two in one
sentence. The pool feature is the single exception and keeps **device**:
machines you own and link are a different idea from anyone's computer on the
swarm, and "My Devices" is a nav destination named for the first.

`the_english_ui_uses_one_word_for_a_model_part_and_one_for_a_machine` fails the
build on either old word in `en.json`. **The vocabulary lives on five surfaces**
and only the first is findable by searching for the old word: the locale files,
the markup's `data-i18n` fallback text, Rust `ActivityEvent` messages, labels
assembled in a variable and only later interpolated into one, and a helper that
RETURNS the word (`ShardId::display_index`). Identifiers, `shard_NNN.bin` and
wire fields are deliberately NOT renamed.

→ `docs/invariants/frontend.md`

## "Is the empty chat state showing?" is a question about the DOM

**`App.chat.refreshEmptyState()`** rebuilds `#chat-empty` in place when that is
what is on screen, and no-ops otherwise. Every caller that needs the empty state
to reflect changed data goes through it: the `stats_update` tick, the model list
loading, a model being picked, and entering the Chat tab.

→ `docs/invariants/frontend.md`

## Frequency decides the nav, and a frequency claim is checkable by asking

A destination earns a permanent seat by how OFTEN it is wanted, never by how
expert you must be to want it. The ranking made for a new user's first hour was
applied to everybody and buried the two links a daily node operator used most.
Fixed by MERGING rather than promoting — the map and the leaderboard are one
question asked twice, so they are one destination. A destination removed from
the nav keeps its URL.

→ `docs/invariants/frontend.md`

## A control in persistent chrome earns its seat, and says its own name

Anything that sits in the header is on EVERY page. Node operation (node id,
Stop, connect-a-node, auto-manage status) lives on the Dashboard; a preference
set once (language, appearance) lives in Settings, once; a state indicator
renders only while its state is on (the private-mode chip). An icon whose only
explanation is `title=` is not labelled — NN/g rules out hover for this, and
only home/print/search are near-universal.

Three things that broke during the move and must be kept: `#auto-manage-dot`'s
base styling is on the ID selector because `render()` replaces `className`; a
control inside a `data-collapse` header must not collapse it (and the header's
own empty area must still collapse); and a popover opened from a delegated click
handler opens on the NEXT TICK, or the same event's outside-click listener
closes it immediately.

→ `docs/invariants/frontend.md`

## A narrow header folds tabs into More, and More stays on the screen

**`App.ui.fitNav`** (Priority+) folds Network, Dashboard, then Models into More until the header fits, then drops the logo's word; header tabs never wrap. A new header item is checked at 320 and 390px, in a long language.

→ `docs/invariants/frontend.md` § "A narrow header folds its tabs into More"

## A panel that could not READ its settings must not be able to WRITE them

`App.settings._loadedConfig` is the baseline `save` diffs against; `null` means
the form was never populated from a real config and Save is refused. Three
states via `_setSaveable`: `'loading'`, `'ok'`, `'unreadable'`. The Save button
carries `disabled` in the markup, so the gap before the config arrives is not a
window in which it can be pressed.

**`save` sends only the fields that CHANGED.** `api/admin.rs::update_config`
builds on the live config and applies only the fields a request names — an
omitted field is deliberately left alone. A client that always sends a full
document throws that away, and turns a failed read into a write of the markup's
defaults over the user's real settings.

**And a periodic refresher may repaint a display, never an input.**
`dashboard.js::loadInitial` does not populate the Settings form;
`App.settings.load()` owns it. `loadInitial` is on a 30-second poll, so its copy
discarded every settings change not saved within thirty seconds.

→ `docs/invariants/frontend.md`

## Settings closes through ONE function, and that function asks before discarding

**`App.ui.closeSettings()`** is the only way the Settings popup closes: the close
button, Escape, a click on the backdrop, "Run setup again" and a finished Save
all call it, and it returns `false` when the user chose to keep editing. It
asks (native `confirm`, as the rest of the dashboard) only when
`App.settings.hasUnsavedChanges()` — the form differs from what `load` read
(`_changedFields`, the same diff `save` sends), a nickname / visibility /
health-interval edit, or a provider key typed and not saved. A backdrop click
closes only when the press STARTED on the backdrop too: selecting text in an
input and releasing outside fires `click` on the backdrop. Hiding
`#settings-modal` anywhere else skips the guard. Key boxes are found by id
(`_providerKeyInputs`), never `type="password"`: "Show" makes one `text`.

→ `docs/invariants/frontend.md`

## A write whose response is never read reports failure as success

**`U.apiAction(url, opts, onSuccess, { fallback })`** is how the dashboard
performs a write. `App.authFetch` resolves for a 401 and a 500 exactly as for a
200 — `fetch` rejects only on a network failure — so `await authFetch(...)`
followed by a success banner announces every refusal as a success. Five paths
did it, including one that cleared the API-key input the daemon had just
rejected. A control that stays where the user put it is a claim the node agreed:
revert it, or reload it, when the write fails.

→ `docs/invariants/frontend.md`

## Text that sits next to a control goes in a span, never on its wrapper

`I18n.translatePage` sets `textContent` on every `[data-i18n]` element, which
deletes whatever that element contains. A translated element wrapping a control
removes it on every page load, in every language — that is how the "Key source"
setting came to exist in the markup and in 21 locales but in no user's DOM.
`a_translated_element_never_wraps_a_control_it_would_delete` in
`tests/repo_consistency.rs` fails the build on one.

→ `docs/invariants/frontend.md`

## A partial writer writes its part, never a shorter whole

`shardWhereText` composes a shard row's "where" sentence — locality plus, for a
part this computer holds, how many others have a copy. `_patchShardRow` renders
through it when given the shard object, sets the swatch from `loc`
independently of the text, and leaves the sentence alone when given neither.
The acquisitions branch of `updateShardsLive` knows the locality but not the
replica count, so it writes no sentence on completion rather than a truncated
one — it had been dropping "· also on N other computers" permanently on a quiet
swarm. The tell is a caller passing a pre-rendered string where a sibling passes
the object.

→ `docs/invariants/frontend.md`

## Advice on an empty state must be advice the reader can take

An instruction naming a control asserts three things that can each be false on
their own: that the control exists, that it is called that, and that it is
reachable in this state. Nothing compiles a string against the UI, so all three
go stale silently. The chat empty state now picks its privacy line from
`has_first_shard && has_last_shard`, and a key/legend lists EVERY value the
thing it explains can paint (`buildShardLegend`, whose swatches are
`.avail-seg` so they cannot drift from the strip).

→ `docs/invariants/frontend.md`

## Every surface that shows a model's reply renders it the same way

**`utils.renderReplyInto(el, text, opts)`** is the one place a reply becomes
rendered HTML: it adds `md-body`, runs `renderMarkdown`, and keeps the source on
`el._rawText` so Copy hands back what the model actually wrote rather than the
markup stripped of its markdown. `chat.js::_renderReply` is now a thin wrapper
over it. It also sets `dir="auto"`: a reply, a title or a typed line reads in its
OWN direction (`unicode-bidi: plaintext` in the stylesheet), never the page's (#726).

→ `docs/invariants/frontend.md`

## One choice is shown by every control that shows it, and a model by its id

**`App.models.selectDropdown`** sets BOTH model pickers (`#model-select`, `#mobile-model-select`): the narrow one was set only by a refresher, so after a chat switch it named a model that was not answering (report #007). A local model is named **`formatModelDisplayName(m.id)`** everywhere, never from the file's own `name`. CSS never carries visible words: use `attr(aria-label)`.

→ `docs/invariants/frontend.md` § "One choice is shown by every control that shows it, and a model by its id"

## A country's mark on the map is its label point (2026-11-13)

**`network-map.js::regionCenter`** is the one place a two-letter code becomes a point on the map (dots, route arcs, the planned path, the "This computer" ring): Natural Earth's label point, the `points` object of `data/countries.json`. Never an outline's `getBBox` middle — 20 of 166 fell outside their country (Russia's at 0°, France's in the Atlantic). That file is built ALREADY PROJECTED by `examples/build_map_data.sh` (mapshaper `-proj` + `-o width=`, us-atlas's approach): the browser does no map arithmetic — a hand-written antimeridian rule is wrong for a filled ring. Each outline carries its code (`c`) in two border views, `default` and `IN` (India's official boundaries, `worldviewFor`): ONE outline a code, and a piece an address lookup names on its own (French Guiana, GF) under its own code, from Natural Earth's map units — France once lit South America; an outline with no shape is dropped in the build and drawn as its dot (read as a shape, one stopped every later outline being drawn). A lit country is lit by its fill, never a stroke or glow that lies over the shared border. Guard `every_country_the_map_draws_has_a_code_and_a_marker`.

→ `docs/invariants/frontend.md` § "A country's mark is its label point, never its outline's middle"

## Frontend Event Handling

All WS events are handled by `_handleActivityEvent()` in notifications.js. Do NOT:
- Add new WS message types (use activity_event with a new `kind`)
- Add direct `showToast()` calls for backend events (set `toast_level` on the ActivityEvent instead)
- Add direct `logActivity()` calls from WS handlers (everything goes through `_handleActivityEvent`)

Repeats are grouped by (category, kind, model, computer), never by the message, and counted, never dropped; an event already shown is skipped only by its stamp (`ActivityEvent::at_ms`, `seq`, set by `new`) as an identity in a set (`_alreadyShown`), never as a high-water mark: events arrive out of stamp order (#578).

→ `docs/invariants/frontend.md` § "A burst of events is one row with a count"

## Frontend Storage

All storage keys are registered as constants on `App` in state.js (e.g., `App.MODEL_SORT_KEY`). Do NOT use raw string literals for localStorage/sessionStorage keys.

## Frontend Data Fetching

Use `App.data.loadModels()` and `App.data.loadStats()` for model/stats data. Do NOT make independent `authFetch('/api/admin/models')` calls from components — this bypasses the dedup cache.

**A failed load answers with the last good value** (the `load*` helpers return the cache); **`App.data.loadReachedDaemon(key)`** says it failed — ask it for an EMPTY state, and word "could not ask" differently from "none". The cache's one writer is `remember` in `data.js`; a WebSocket value goes through **`App.data.acceptPushed`**. Guard: `a_failed_fetch_never_overwrites_the_frontend_cache` (#69).

→ `docs/invariants/frontend.md` § "A failed load answers with the last good value"

## Frontend Component IIFE Boilerplate

Every `frontend/js/components/*.js` file opens with the same boilerplate
inside its IIFE:

```js
(function () {
  if (!window.App) return;
  var U = App.utils;   // <-- mandatory if the component calls escapeHtml / formatBytes / etc.
  // ...
})();
```

`U.escapeHtml`, `U.formatBytes`, `U.formatMB`, etc. are pulled off
`App.utils`, which is populated by `core/utils.js`. Components that
reference `U.*` without declaring `var U = App.utils` first will throw
`ReferenceError: U is not defined` at the call site — the R111
swarm-tab regression hid behind this until the Capacity Plan view
rendered for the first time. When adding a new component, copy the
existing boilerplate from a sibling file (e.g. `chat.js`).

## After touching frontend JS: two checks by hand

A doubled sub-struct path (`.events.events.`) and console output in
`frontend/js/` are guards in `tests/repo_consistency.rs` since 2026-10-02.
What is still by hand, after touching frontend JS:
```
find frontend/js -name '*.js' -exec node -c {} \;         # JS syntax
node examples/frontend_load_check.js                     # JS actually LOADS
```

`node -c` is a syntax check and **nothing more** (gotcha #568): a reference to
a name that is out of scope inside a function body passes it, and so does a
component whose IIFE throws the moment it runs. `frontend_load_check.js` loads
every module in `index.html`'s order and reports what throws — run it after
deleting or renaming anything a component exports. It is not a substitute for
looking at the page: what it catches and what it deliberately does not are
listed at the top of the file.
