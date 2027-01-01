'use strict';

// ============================================================================
// SwarmLLM — Utility Functions
// Format helpers, DOM builders, shared pure functions
// ============================================================================

(function() {
  var S = App.state;

  function escapeHtml(str) {
    // SEC: Must escape quotes for safe use in HTML attribute values.
    // The textContent/innerHTML trick only escapes <, >, & — not " or '.
    return (str || '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  // SEC: CSS-escape a string for safe use in querySelector attribute selectors.
  // Prevents CSS selector injection via model IDs containing " [ ] etc.
  function cssSafeAttr(str) {
    return (str || '').replace(/(["\\\[\](){}|^$*+?.#>~=!:,;])/g, '\\$1');
  }

  // SEC: Safe DOM ID from arbitrary string (for element IDs derived from model IDs etc.)
  function safeId(str) {
    return (str || '').replace(/[^a-zA-Z0-9_-]/g, '_');
  }

  function formatUptime(seconds) {
    if (seconds < 60) return seconds + 's';
    if (seconds < 3600) return Math.floor(seconds / 60) + 'm';
    var h = Math.floor(seconds / 3600);
    var m = Math.floor((seconds % 3600) / 60);
    if (h >= 24) { return Math.floor(h / 24) + 'd ' + (h % 24) + 'h'; }
    return h + 'h ' + m + 'm';
  }

  // An operating-system family as a person names it. The node sends only the
  // family (`NodeCapability::os`, Rust's `std::env::consts::OS`); product names
  // are not translated. One answer for every screen that shows it (peer list,
  // leaderboard); an unknown family is shown as sent, an absent one as ''.
  var OS_NAMES = { linux: 'Linux', windows: 'Windows', macos: 'macOS', freebsd: 'FreeBSD', android: 'Android', ios: 'iOS' };
  function osName(os) {
    if (!os) return '';
    return Object.prototype.hasOwnProperty.call(OS_NAMES, os) ? OS_NAMES[os] : String(os);
  }

  function formatMB(mb) {
    if (!mb || mb === 0) return '\u2014';
    if (mb >= 1024) return formatDecimal(mb / 1024, 1) + ' GB';
    return mb + ' MB';
  }

  // Precise size formatter \u2014 used where 0/sub-MB are meaningful values
  // (model size, VRAM requirement, capacity plan shortfall) rather than
  // "unknown". Supports the TB range that formatMB doesn't. Sibling of
  // formatBytes for the megabyte-scale inputs the dashboard works in.
  function formatSize(mb) {
    if (mb < 1) return '< 1 MB';
    if (mb < 1024) return Math.round(mb) + ' MB';
    if (mb < 1024 * 1024) return formatDecimal(mb / 1024, 1) + ' GB';
    return formatDecimal(mb / (1024 * 1024), 2) + ' TB';
  }

  // The locale the dashboard writes numbers and dates in: its own language,
  // never the browser's — a dashboard set to Italian in an English browser
  // showed `8,192` and `1.5` beside Italian text (field report 2026-12-11).
  // Arabic keeps Latin digits, as the figures the dashboard builds itself do,
  // so one line never mixes two digit systems. Every `toLocale*String` call
  // passes it (guard: `the_dashboard_formats_numbers_and_dates_in_its_own_language`).
  function uiLocale() {
    var lang = (window.I18n && I18n.getLang && I18n.getLang()) || undefined;
    return lang === 'ar' ? 'ar-u-nu-latn' : lang;
  }

  // One formatter per (locale, decimals): building an Intl.NumberFormat costs
  // far more than using one, and the dashboard formats on every tick.
  var _numberFormats = {};
  function _numberFormat(maxDigits, minDigits) {
    var key = uiLocale() + '|' + maxDigits + '|' + minDigits;
    if (!_numberFormats[key]) {
      _numberFormats[key] = new Intl.NumberFormat(uiLocale(), {
        maximumFractionDigits: maxDigits,
        minimumFractionDigits: minDigits,
      });
    }
    return _numberFormats[key];
  }

  // A number with `digits` decimals (at least `minDigits`, default `digits`)
  // in the dashboard's language: `1,5` in Italian where `toFixed` wrote `1.5`.
  function formatDecimal(n, digits, minDigits) {
    try {
      return _numberFormat(digits, minDigits === undefined ? digits : minDigits).format(n);
    } catch (_) {
      return Number(n).toFixed(digits);
    }
  }

  // A whole number in the dashboard's language — `8.192` in Italian, `8,192`
  // in English.
  function formatWholeNumber(n) {
    return formatDecimal(n, 0);
  }

  function formatCompact(n) {
    if (!n || n === 0) return '0';
    if (n >= 1000000) return formatDecimal(n / 1000000, 1) + 'M';
    if (n >= 1000) return formatDecimal(n / 1000, 1) + 'K';
    return String(n);
  }

  function formatBytes(bytes) {
    if (!bytes || bytes === 0) return '\u2014';
    if (bytes >= 1073741824) return formatDecimal(bytes / 1073741824, 1) + ' GB';
    if (bytes >= 1048576) return formatDecimal(bytes / 1048576, 1) + ' MB';
    return Math.round(bytes / 1024) + ' KB';
  }

  // A plain count, shortened past a thousand. Used for the star count in the
  // header, where "2.5k" reads at a glance and "2483" invites you to read it
  // digit by digit.
  function formatCount(n) {
    if (n === null || n === undefined) return '';
    if (n >= 1000000) return formatDecimal(n / 1000000, 1, 0) + 'M';
    if (n >= 1000) return formatDecimal(n / 1000, 1, 0) + 'k';
    return String(n);
  }

  // A transfer rate in the unit an internet plan is sold in — megaBITS per
  // second. Bytes per second is the number the daemon counts and the number
  // nobody compares their connection against, and showing it unconverted makes
  // the figure read as eight times smaller than it is.
  function formatBitrate(bytesPerSec) {
    if (bytesPerSec === null || bytesPerSec === undefined) return '\u2014';
    var mbps = bytesPerSec * 8 / 1000000;
    if (mbps < 0.1) return Math.round(bytesPerSec * 8 / 1000) + ' kbps';
    return formatDecimal(mbps, 2) + ' Mbps';
  }

  // A download's percent, for an acquisition status or a download-queue entry:
  // the daemon's `overall_pct` where it sent one, else the bytes held to the
  // total over the total, never past 100.
  function dlPct(s) {
    if (s.overall_pct != null) return s.overall_pct;
    var total = s.total_bytes || 0;
    if (total <= 0) return 0;
    return Math.min(100, Math.round(Math.min(s.downloaded_bytes || 0, total) / total * 100));
  }

  // The one wording of a download's progress: "X / Y (pct%) · speed · ETA t".
  // The time left is the daemon's `eta_secs` where it sent one, else the bytes
  // left over the speed. `opts.pct === false` leaves the percent out, for a row
  // that shows it elsewhere. Three dashboard writers of the same element had
  // drifted apart (one separator, one ETA, one clamp each; sweep 2026-11-02).
  function formatDlStatus(s, opts) {
    var total = s.total_bytes || 0;
    // Clamped to a known total; with none yet (a download starting), the
    // bytes so far still show.
    var dl = total > 0 ? Math.min(s.downloaded_bytes || 0, total) : s.downloaded_bytes || 0;
    var speed = s.speed_bytes_per_sec || 0;
    var txt = formatBytes(dl) + ' / ' + formatBytes(total);
    if (!opts || opts.pct !== false) txt += ' (' + dlPct(s) + '%)';
    if (speed > 0) txt += ' · ' + formatSpeed(speed);
    var eta = s.eta_secs || (speed > 0 && total > dl ? (total - dl) / speed : 0);
    if (eta > 0) txt += I18n.t('dashboard.eta', { eta: formatEta(eta) });
    return txt;
  }

  function resourceBarClass(pct, healthyColor) {
    if (pct > 90) return 'fill red';
    if (pct > 70) return 'fill orange';
    return 'fill ' + healthyColor;
  }

  function formatSpeed(bytesPerSec) {
    if (bytesPerSec >= 1048576) return formatDecimal(bytesPerSec / 1048576, 1) + ' MB/s';
    if (bytesPerSec >= 1024) return Math.round(bytesPerSec / 1024) + ' KB/s';
    return bytesPerSec + ' B/s';
  }

  function formatEta(seconds) {
    var s = Math.round(seconds);
    if (s >= 3600) return Math.floor(s / 3600) + 'h ' + Math.floor((s % 3600) / 60) + 'm';
    if (s >= 60) return Math.floor(s / 60) + 'm ' + (s % 60) + 's';
    return s + 's';
  }

  function timeAgo(ts) {
    var secs = Math.round((Date.now() - ts) / 1000);
    if (secs < 5) return I18n.t('time.just_now');
    if (secs < 60) return I18n.t('time.seconds_ago', { n: secs });
    var mins = Math.floor(secs / 60);
    if (mins < 60) return I18n.t('time.minutes_ago', { n: mins });
    var hrs = Math.floor(mins / 60);
    if (hrs < 24) return I18n.t('time.hours_minutes_ago', { h: hrs, m: mins % 60 });
    return I18n.t('time.days_ago', { n: Math.floor(hrs / 24) });
  }

  function capitalize(s) { return s.charAt(0).toUpperCase() + s.slice(1); }

  // The model picker's entry for `modelId` (its group, name, encrypted flag),
  // or null — the one lookup; it was written out at seven sites.
  function dropdownModel(modelId) {
    if (!modelId) return null;
    return S._modelDropdownData.find(function(m) { return m.id === modelId; }) || null;
  }

  // The loaded model list's entry for `modelId` (App.data.cache.models), or null —
  // the one lookup; it was written out at six sites.
  function cachedModel(modelId) {
    if (!modelId) return null;
    return (App.data.cache.models || []).find(function(m) { return m.id === modelId; }) || null;
  }

  // Is a picture sent to this model answered? The daemon's own word
  // (`PictureSupport`); a cloud model, which it does not judge, is taken to.
  function modelReadsPictures(modelId) {
    var m = cachedModel(modelId);
    return !(m && (m.pictures === 'text_only' || m.pictures === 'no_reader'));
  }

  function getModelSource(modelId) {
    if (!modelId) return 'local';
    var match = dropdownModel(modelId);
    if (!match) return 'local';
    if (match.group === 'local') return 'local';
    if (match.group === 'swarm') return 'swarm';
    if (typeof isSubscriptionProvider === 'function' && isSubscriptionProvider(match.group)) return 'subscription';
    return 'cloud';
  }

  // What can follow `q4` in a quantisation's name: q4-k-m, q8-0, iq4-xs, iq4-nl.
  var QUANT_PARTS = /^(k|m|s|l|xs|xxs|xl|nl|0|1)$/i;
  // Words a model's name spells in capitals that capitalising one letter gets
  // wrong: Gemma's "it" (instruction-tuned), xLAM's "fc" (function calling).
  var NAME_WORDS = { it: 'IT', fc: 'FC', xlam: 'xLAM' };

  // Tokens a second while a reply was being WRITTEN: from its first piece to
  // its last, the first token not counted — it ends the wait, not the writing.
  // llama.cpp's server reports the same (`predicted_per_second`, the prompt's
  // reading left out). Both screens divided by the whole wait, so a two-word
  // reply after 20 s on a peer read "0.0 tok/s" (field report 2026-12-18).
  // Null where nothing can be measured: under two tokens, or a reply that
  // arrived in one piece (a peer that hands it over whole).
  function writingSpeed(tokens, writingMs, pieces) {
    if (!(tokens > 1) || !(writingMs > 0) || !(pieces > 1)) return null;
    return (tokens - 1) / (writingMs / 1000);
  }

  // "Runs A, B, C +N" — the models the swarm can serve, as escaped HTML. ONE
  // count of names for every screen that says it: the dashboard named 3 and
  // the network map 4, so their "+N" never matched (field report
  // 2026-12-18). Named from the id: two quantisations share a file's name.
  var RUNS_NAMED = 3;
  function swarmRunsLine(serveable) {
    var models = serveable || [];
    var names = models.slice(0, RUNS_NAMED).map(function(m) {
      return escapeHtml(formatModelDisplayName(m.model_id || m.display_name || ''));
    }).join(', ');
    var more = models.length > RUNS_NAMED ? ' +' + (models.length - RUNS_NAMED) : '';
    return escapeHtml(I18n.t('netstatus.runs')) + ' ' + names + more;
  }

  // Format a raw model ID into a friendly display name
  function formatModelDisplayName(id, opts) {
    if (!id) return I18n.t('utils.unknown_model');
    var name = id;
    name = name.replace(/\.gguf$/i, '').replace(/-gguf$/i, '');
    var parts = name.split(/[_]/);
    if (parts.length >= 2) {
      var prefix = parts[0].toLowerCase();
      var rest = parts.slice(1).join('_').toLowerCase();
      if (rest.indexOf(prefix) === 0) {
        name = parts.slice(1).join('_');
      }
    }
    name = name.replace(/(\d)\.(\d)/g, '$1\x00$2');
    var hideQuant = (opts && opts.hideQuant) || false;
    var words = name.split(/[-_.]/).filter(Boolean).map(function(s) { return s.replace(/\x00/g, '.'); });
    var out = [];
    for (var i = 0; i < words.length; i++) {
      var s = words[i];
      if (/^(q\d|iq\d|pt?q\d|f16|f32|bf16|fp16|fp32|nvfp4|mxfp4)/i.test(s)) {
        // A quantisation is written as llama.cpp names it — Q4_K_M, Q8_0,
        // IQ4_XS — where the id spells it q4-k-m and word by word it read
        // "Q4 K M" (report #007).
        var quant = s.toUpperCase();
        if (/^(i|pt?)?q\d+$/i.test(s)) {
          while (i + 1 < words.length && QUANT_PARTS.test(words[i + 1])) quant += '_' + words[++i].toUpperCase();
        }
        if (!hideQuant) out.push(quant);
        continue;
      }
      if (/^v\d/i.test(s)) { out.push(s); continue; }
      // A size, or a mixture of experts' ACTIVE size: 2B, 0.5B, A3B.
      if (/^a?\d+\.?\d*[bBmM]$/i.test(s)) { out.push(s.toUpperCase()); continue; }
      var known = NAME_WORDS[s.toLowerCase()];
      out.push(known || s.charAt(0).toUpperCase() + s.slice(1));
    }
    return out.join(' ');
  }

  function applyMessageGrouping(container) {
    var msgs = Array.prototype.slice.call(container.querySelectorAll('.chat-msg'));
    if (!msgs.length) return;
    var i = 0;
    while (i < msgs.length) {
      var role = msgs[i].classList.contains('user') ? 'user' : 'assistant';
      var j = i;
      while (j + 1 < msgs.length) {
        var nextRole = msgs[j + 1].classList.contains('user') ? 'user' : 'assistant';
        if (nextRole !== role) break;
        j++;
      }
      var size = j - i + 1;
      for (var k = i; k <= j; k++) {
        msgs[k].classList.remove('group-solo', 'group-first', 'group-mid', 'group-last');
        if (size === 1) msgs[k].classList.add('group-solo');
        else if (k === i) msgs[k].classList.add('group-first');
        else if (k === j) msgs[k].classList.add('group-last');
        else msgs[k].classList.add('group-mid');
      }
      i = j + 1;
    }
  }

  function appendMessageToDOM(role, content, isHtml, opts) {
    opts = opts || {};
    var container = document.getElementById('chat-messages');
    var empty = document.getElementById('chat-empty');
    if (empty) empty.style.display = 'none';

    var tmpl = document.getElementById('tmpl-chat-message');
    var div = tmpl.content.cloneNode(true).firstElementChild;
    div.classList.add(role);

    // Avatar
    var avatarEl = div.querySelector('.msg-avatar');
    if (role === 'assistant') {
      var _sess = S.currentSessionId && S.sessions[S.currentSessionId] ? S.sessions[S.currentSessionId] : null;
      var modelId = opts.model || (_sess ? _sess.model : '') || S.currentModel || '';
      var source = getModelSource(modelId);
      div.classList.add('source-' + source);
      var _avatarProvider = (dropdownModel(modelId) || {}).group || null;
      // Claude Code sessions always use the CC icon
      if (_sess && _sess.claude_code) _avatarProvider = 'claude_subscription';
      var _iconKey = modelIconKeyFor(modelId, _avatarProvider);
      if (_iconKey) div.classList.add('provider-' + _iconKey.replace(/_/g, '-'));
      var _iconUrl = _iconKey ? providerIconUrl(_iconKey) : null;
      if (_iconUrl) {
        var img = document.createElement('img');
        img.src = _iconUrl; img.width = 16; img.height = 16; img.alt = '';
        img.className = 'provider-icon provider-avatar-icon'; img.style.display = 'block';
        avatarEl.appendChild(img);
      } else {
        avatarEl.textContent = I18n.t('chat.avatar_ai');
      }
    } else {
      var userImg = document.createElement('img');
      userImg.src = '/static/icons/swarm.svg'; userImg.alt = '';
      userImg.style.cssText = 'width:16px;height:16px;display:block';
      avatarEl.appendChild(userImg);
    }

    // Role label + model badge
    var roleEl = div.querySelector('.msg-role');
    if (role === 'user') {
      roleEl.textContent = I18n.t('chat.role_user');
    } else {
      // Show model name instead of generic "Assistant".
      //
      // Reuses the `modelId` the avatar block above already resolved — it is
      // the SAME variable, because `var` is function-scoped, and redeclaring it
      // here as `opts.model` alone threw away that block's session and
      // current-model fallbacks. A message whose model came from the session
      // rather than from `opts` — every message restored from a saved
      // conversation, which is how older ones are stored — then drew the right
      // provider icon beside a generic "AI" label. `source` a few lines below
      // is read across the same boundary for the same reason.
      var modelDisplay = modelId ? formatModelDisplayName(modelId) : I18n.t('chat.avatar_ai');
      roleEl.textContent = modelDisplay;
      // Source badge — only for non-obvious sources (skip local + cloud)
      if (source === 'subscription') {
        var subBadge = document.createElement('span');
        subBadge.className = 'msg-source-badge source-subscription';
        subBadge.textContent = I18n.t('dashboard.chip_subscription');
        roleEl.appendChild(subBadge);
      } else if (source === 'swarm') {
        var netBadge = document.createElement('span');
        netBadge.className = 'msg-source-badge source-swarm';
        netBadge.textContent = I18n.t('chat.source_network');
        roleEl.appendChild(netBadge);
      }
    }
    if (opts && opts.encrypted) {
      var lockSpan = document.createElement('span');
      lockSpan.className = 'msg-enc-lock';
      lockSpan.title = I18n.t('chat.encrypted_title');
      lockSpan.innerHTML = '&#128274;';
      roleEl.appendChild(lockSpan);
    }

    // Content
    var contentEl = div.querySelector('.msg-content');
    if (isHtml) { contentEl.innerHTML = content; }
    else { contentEl.textContent = content; }

    // Assistant action icons (inline in role bar)
    if (role === 'assistant') {
      var actions = document.createElement('span');
      actions.className = 'msg-actions';
      var copyBtn = document.createElement('button');
      copyBtn.className = 'msg-action-btn'; copyBtn.dataset.action = 'copy';
      copyBtn.title = I18n.t('chat.copy_response');
      copyBtn.innerHTML = '&#128203;';
      var compareBtn = document.createElement('button');
      compareBtn.className = 'msg-action-btn'; compareBtn.dataset.action = 'compare';
      compareBtn.title = I18n.t('chat.compare_question');
      compareBtn.innerHTML = '&#8644;';
      var regenBtn = document.createElement('button');
      regenBtn.className = 'msg-action-btn'; regenBtn.dataset.action = 'regenerate';
      regenBtn.title = I18n.t('chat.regenerate');
      regenBtn.innerHTML = '&#8635;';
      // An icon is not a name: each says what it does to a screen reader too.
      [copyBtn, compareBtn, regenBtn].forEach(function(b) {
        b.type = 'button';
        b.setAttribute('aria-label', b.title);
      });
      actions.appendChild(copyBtn);
      actions.appendChild(compareBtn);
      actions.appendChild(regenBtn);
      roleEl.appendChild(actions);
    }

    container.appendChild(div);
    applyMessageGrouping(container);
    App.chat.scrollToBottom();
    return div;
  }

  /// Will a request for this model actually be ANSWERED by this machine?
  ///
  /// Holding every shard is not the same fact (gotcha #484). The router
  /// deliberately stands the local path aside when this node would run the
  /// model on its processor and has peers to ask, so a fully-held model can be
  /// answered by a peer — and the privacy banner was reading inventory and
  /// telling the user "your prompts and outputs never leave this device".
  ///
  /// The backend answers this with the same predicate the router uses. An
  /// older payload has no such field, which reads false — the weaker claim,
  /// which is the safe direction for an assurance.
  function modelRunsHere(modelData) {
    return !!(modelData && modelData.runs_here);
  }

  function createEmptyState() {
    var div = document.createElement('div');
    div.className = 'chat-empty';
    div.id = 'chat-empty';

    var modelName = '';
    var modelData = null;
    var item = null;
    if (S.currentModel) {
      item = dropdownModel(S.currentModel);
      modelName = item ? item.name : S.currentModel;
      modelData = cachedModel(S.currentModel);
    }

    var title = modelName ? I18n.t('chat.title_with_model', { model: escapeHtml(modelName) }) : I18n.t('chat.empty_title');
    var _emIconKey = S.currentModel ? modelIconKeyFor(S.currentModel, item && item.group) : null;
    var _emIconUrl = _emIconKey ? providerIconUrl(_emIconKey) : null;
    var icon = _emIconUrl
      ? '<img src="' + _emIconUrl + '" width="48" height="48" alt="" style="opacity:0.55;border-radius:10px;">'
      : '&#11088;';

    var encHint = '';
    if (modelData && modelData.encrypted_pipeline && modelData.shard_count > 1) {
      var isFullLocal = modelRunsHere(modelData);
      if (isFullLocal) {
        encHint = '<div class="chat-empty-hint text-sm text-green" style="margin:6px 0">' +
          '&#128274; ' + escapeHtml(I18n.t('enc.running_locally')) + '</div>';
      } else {
        encHint = '<div class="chat-empty-hint text-sm" style="margin:6px 0;color:var(--cyan)">' +
          '&#128274; ' + escapeHtml(I18n.t('enc.full_e2e')) +
          '<br><span class="field-hint text-muted">' + escapeHtml(I18n.t('chat.enc_e2e_latency')) + '</span></div>';
      }
    } else if (modelData && modelData.shard_count > 1 && modelData.hosted_shards < modelData.shard_count) {
      // The follow-up line has to depend on whether the reader can ACT on it.
      // It used to say, unconditionally, to use "the Enable prompt privacy
      // button in the bar above" — and on this screen that was wrong three
      // times over: the bar is the session header's encryption banner, which
      // does not exist until a chat has been started; the button in it is
      // labelled "Start and finish on this computer" (it said "Turn on
      // end-to-end encryption" until 2026-09-23), not that; and it is only
      // offered when this device holds the model's FIRST and LAST pieces, so
      // on a new node with no pieces at all the advice could never be
      // followed. A new user's very first screen told them to do something
      // impossible.
      var canE2E = !!(modelData.has_first_shard && modelData.has_last_shard);
      encHint = '<div class="chat-empty-hint text-sm text-muted" style="margin:6px 0">' +
        '&#127760; ' + escapeHtml(I18n.t('chat.enc_distributed_hint')) +
        '<br><span class="field-hint">' +
        escapeHtml(I18n.t(canE2E ? 'chat.enc_enable_hint' : 'chat.enc_needs_ends_hint')) +
        '</span></div>';
    }

    div.innerHTML = '<div class="chat-empty-icon">' + icon + '</div>' +
      '<div class="chat-empty-title">' + title + '</div>' +
      encHint +
      '<div class="chat-empty-hint" style="margin:8px 0">' + I18n.t('chat.type_to_send') + '</div>' +
      '<div class="chat-empty-hint text-sm mt-0">' +
        (modelName ? '' : escapeHtml(I18n.t('chat.pick_model_hint')) + ' \u2022 ') +
        '<kbd>' + escapeHtml(I18n.t('chat.shift_enter')) + '</kbd></div>';

    // When the user hasn't picked a model yet, render the live "what's on
    // the swarm right now" catalog underneath the empty state so they can
    // one-click into any serveable model. This is the cold-start fix: a
    // fresh node sees concrete options instead of "no models available".
    if (!modelName) {
      var catalog = buildSwarmCatalog();
      if (catalog) {
        div.appendChild(catalog);
      } else {
        // Nothing on the swarm to offer. A brand-new node with no peers
        // yet lands here, and "no models available" is a dead end — so
        // offer a pinned model that is guaranteed to exist.
        var fallback = buildReferenceFallback();
        if (fallback) div.appendChild(fallback);
      }
    }

    return div;
  }

  // Cold-start fallback: the swarm has nothing to suggest.
  //
  // "No models available" on its own is a dead end — it tells someone that
  // something is wrong without saying what, or what to do about it. There are
  // three genuinely different reasons to be here and they want different
  // answers, so say which one it is and always leave a way forward.
  //
  // Always returns an element. The previous version returned null when the
  // pinned list had not loaded or the model was already held, which put the
  // user back at the bare dead end in exactly the cases they most needed help.
  function buildReferenceFallback() {
    var stats = (App.data && App.data.cache && App.data.cache.stats) || null;
    var peers = stats ? (stats.peers || 0) : 0;

    var wrap = document.createElement('div');
    wrap.className = 'chat-empty-catalog';

    var title = document.createElement('div');
    title.className = 'chat-empty-catalog-title';
    title.textContent = I18n.t('reference.cold_start_title');
    wrap.appendChild(title);

    // Why is this empty? Distinguish "still looking" from "found nobody" from
    // "found people, nobody is sharing" — the first resolves itself, the other
    // two do not, and only the user can act on them.
    var why = document.createElement('div');
    why.className = 'chat-empty-hint text-sm';
    if (!stats && App.data && !App.data.loadReachedDaemon('stats')) {
      // Not "still looking": the page could not ask its own node (#69).
      why.textContent = I18n.t('errors.server_unreachable');
    } else if (!stats) {
      why.textContent = I18n.t('reference.cold_start_connecting');
    } else if (peers === 0) {
      why.textContent = I18n.t('reference.cold_start_no_peers');
    } else {
      why.textContent = I18n.t('reference.cold_start_peers_no_models', { count: peers });
    }
    wrap.appendChild(why);

    var actions = document.createElement('div');
    actions.className = 'chat-empty-actions mt-1';

    // Offer the pinned model when we know about one and do not have it. It is
    // the only option guaranteed to exist regardless of what the swarm is
    // doing, which is the point of it being pinned.
    var std = null;
    if (App.referenceModels && App.referenceModels._cache) {
      var list = App.referenceModels._cache;
      for (var i = 0; i < list.length; i++) {
        if (list[i].tier === 'standard') { std = list[i]; break; }
      }
    }
    if (std && !std.held) {
      var get = document.createElement('button');
      get.type = 'button';
      get.className = 'btn btn-sm';
      get.textContent = I18n.t('reference.cold_start_cta');
      get.title = I18n.t('reference.cold_start_hint', { size: formatSize(std.size_mb) });
      // The WHOLE model: this button only exists when nothing on the swarm
      // can answer, and its hint promises chatting straight away at the
      // model's full size. A fair share is one part, which cannot answer
      // anything alone — so the promise could not come true (2026-09-23).
      get.addEventListener('click', function () {
        App.referenceModels.acquire('standard', false);
      });
      actions.appendChild(get);
    }

    // Browsing always works, including when the pinned model is already held
    // or the list has not arrived — so there is never a state with no action.
    var browse = document.createElement('button');
    browse.type = 'button';
    browse.className = 'btn btn-sm btn-ghost';
    browse.textContent = I18n.t('reference.cold_start_browse');
    browse.addEventListener('click', function () {
      if (App.swarmTab && App.swarmTab.openSearch) App.swarmTab.openSearch('');
      else if (App.ui && App.ui.switchTab) App.ui.switchTab('swarm');
    });
    actions.appendChild(browse);

    // No peers is its own problem with its own fix, and no amount of model
    // browsing solves it.
    if (peers === 0 && stats) {
      var invite = document.createElement('button');
      invite.type = 'button';
      invite.className = 'btn btn-sm btn-ghost';
      invite.textContent = I18n.t('reference.cold_start_connect');
      invite.addEventListener('click', function () {
        // "devices" is the tab id; the label is "My Devices". Pool has no
        // modal entry point, so the tab is the way in.
        if (App.ui && App.ui.switchTab) App.ui.switchTab('devices');
      });
      actions.appendChild(invite);
    }

    wrap.appendChild(actions);
    return wrap;
  }

  // Build the swarm-catalog block rendered inside the empty chat state.
  // Reads from `App.data.cache.stats.wishlist` (populated by the WS
  // stats_update \u2014 already broadcast every ~2s, no extra fetch needed).
  // Returns null if there's nothing useful to show so the caller can
  // skip the wrapper entirely.
  function buildSwarmCatalog() {
    var stats = (App.data && App.data.cache && App.data.cache.stats) || null;
    var wishlist = stats && stats.wishlist && Array.isArray(stats.wishlist.entries)
      ? stats.wishlist.entries
      : [];
    if (wishlist.length === 0) return null;

    var serveable = [];
    var aspirational = [];
    var candidates = [];
    for (var i = 0; i < wishlist.length; i++) {
      var e = wishlist[i];
      // Hosting + Serveable are both runnable RIGHT NOW.
      if (e.status === 'hosting' || e.status === 'serveable') {
        serveable.push(e);
      } else if (e.status === 'aspirational') {
        aspirational.push(e);
      } else if (e.status === 'candidate') {
        candidates.push(e);
      }
    }

    // Cap per row so the empty state doesn't become a wall of chips.
    var MAX_PER_ROW = 8;
    serveable = serveable.slice(0, MAX_PER_ROW);
    aspirational = aspirational.slice(0, MAX_PER_ROW);
    candidates = candidates.slice(0, MAX_PER_ROW);

    if (serveable.length === 0 && aspirational.length === 0 && candidates.length === 0) {
      return null;
    }

    var wrap = document.createElement('div');
    wrap.className = 'chat-empty-catalog';

    if (serveable.length > 0) {
      wrap.appendChild(_buildCatalogRow(
        I18n.t('chat.swarm_available_title'),
        I18n.t('chat.swarm_available_hint'),
        serveable,
        'serveable'
      ));
    }
    if (aspirational.length > 0) {
      wrap.appendChild(_buildCatalogRow(
        I18n.t('chat.swarm_aspirational_title'),
        I18n.t('chat.swarm_aspirational_hint'),
        aspirational,
        'aspirational'
      ));
    }
    // Candidates only render when there are NO runnable models to avoid
    // pushing actionable serveable chips below "add this to swarm"
    // suggestions that take a download cycle to materialise.
    if (candidates.length > 0 && serveable.length === 0 && aspirational.length === 0) {
      wrap.appendChild(_buildCatalogRow(
        I18n.t('chat.swarm_candidate_title'),
        I18n.t('chat.swarm_candidate_hint'),
        candidates,
        'candidate'
      ));
    }

    return wrap;
  }

  function _buildCatalogRow(title, hint, entries, kind) {
    var row = document.createElement('div');
    row.className = 'chat-empty-catalog-row chat-empty-catalog-' + kind;

    var head = document.createElement('div');
    head.className = 'chat-empty-catalog-head';
    var titleEl = document.createElement('div');
    titleEl.className = 'chat-empty-catalog-title';
    titleEl.textContent = title;
    head.appendChild(titleEl);
    if (hint) {
      var hintEl = document.createElement('div');
      hintEl.className = 'chat-empty-catalog-hint text-muted text-sm';
      hintEl.textContent = hint;
      head.appendChild(hintEl);
    }
    row.appendChild(head);

    var chips = document.createElement('div');
    chips.className = 'chat-empty-catalog-chips';
    entries.forEach(function(entry) {
      chips.appendChild(_buildCatalogChip(entry, kind));
    });
    row.appendChild(chips);

    return row;
  }

  function _buildCatalogChip(entry, kind) {
    var chip = document.createElement('button');
    chip.type = 'button';
    chip.className = 'chat-empty-catalog-chip chat-empty-catalog-chip-' + kind;
    chip.setAttribute('data-status', entry.status);

    var name = document.createElement('span');
    name.className = 'chat-empty-catalog-chip-name';
    name.textContent = formatModelDisplayName(entry.display_name || entry.model_id || '');
    chip.appendChild(name);

    // Compact meta: size + replica count for real models; "popular on HF"
    // for candidates that have no manifest yet.
    var meta = document.createElement('span');
    meta.className = 'chat-empty-catalog-chip-meta text-muted text-2xs';
    if (kind === 'candidate') {
      meta.textContent = I18n.t('chat.swarm_candidate_chip_meta');
    } else {
      var bits = [];
      if (entry.size_mb > 0) bits.push(formatSize(entry.size_mb));
      if (entry.swarm_replicas > 0) {
        bits.push(I18n.t(entry.swarm_replicas === 1
          ? 'chat.swarm_chip_replicas_one'
          : 'chat.swarm_chip_replicas_other', { n: entry.swarm_replicas }));
      } else if (kind === 'aspirational' && entry.total_shards > 0) {
        bits.push(I18n.t('chat.swarm_chip_partial', {
          covered: entry.shards_covered,
          total: entry.total_shards
        }));
      }
      meta.textContent = bits.join(' \u00b7 ');
    }
    chip.appendChild(meta);

    chip.addEventListener('click', function() {
      _handleCatalogChipClick(entry, kind);
    });

    return chip;
  }

  function _handleCatalogChipClick(entry, kind) {
    // Candidate: route to HF browse pre-filtered to this repo so the
    // user picks the quant variant (we never auto-pick \u2014 preserves the
    // existing user-controlled adoption flow).
    if (kind === 'candidate' && entry.hf_repo_id) {
      if (App.ui && App.ui.openModelBrowser) {
        App.ui.openModelBrowser(entry.hf_repo_id);
      }
      return;
    }
    // Serveable / Aspirational: select the model. Aspirational fires
    // the same path but the inference will queue while the missing
    // shards download (or surfaces a clearer error if they're not yet
    // available). The session creates lazily on first send.
    var modelId = entry.model_id;
    if (!modelId) return;
    if (App.models && App.models.chatWith) App.models.chatWith(modelId);
  }

  function autoResizeInput() {
    if (!S.inputEl) S.inputEl = document.getElementById('chat-input');
    if (!S.inputEl) return;
    S.inputEl.style.height = 'auto';
    S.inputEl.style.height = Math.min(S.inputEl.scrollHeight, 200) + 'px';
  }

  function updateTokenCounter() {
    var el = document.getElementById('token-counter');
    if (!el) return;
    var input = document.getElementById('chat-input');
    if (!input) return;
    var text = input.value;
    // The context bar's lighter segment is the message being written.
    if (App.chat && App.chat.refreshContextBar) App.chat.refreshContextBar();
    if (!text) { el.textContent = ''; el.className = 'token-counter'; return; }
    var tokens = Math.ceil(text.length / 4);
    var words = text.trim().split(/\s+/).length;
    el.textContent = I18n.t('chat.word_count', { count: words });
    if (tokens > 7000) { el.className = 'token-counter danger'; el.title = I18n.t('chat.length_very_long'); }
    else if (tokens > 3000) { el.className = 'token-counter warn'; el.title = I18n.t('chat.length_long'); }
    else { el.className = 'token-counter'; el.title = I18n.t('chat.length_normal'); }
  }

  function updateChatAvailability(hasModels) {
    var sendBtn = document.getElementById('send-btn');
    var chatInput = document.getElementById('chat-input');
    var emptyState = document.querySelector('#chat-messages .chat-empty');

    if (sendBtn) sendBtn.disabled = !hasModels;
    if (chatInput) {
      chatInput.disabled = !hasModels;
      if (hasModels) {
        chatInput.placeholder = I18n.t('chat.placeholder');
      } else {
        var dlInfo = document.getElementById('chat-dl-progress');
        if (!dlInfo) chatInput.placeholder = I18n.t('chat.no_models_placeholder');
      }
    }
    if (emptyState && !hasModels) {
      // Check if we have peers — different message for connected vs isolated
      var peerCount = (App.data.cache && App.data.cache.stats) ? (App.data.cache.stats.peers || 0) : 0;
      if (peerCount > 0) {
        // Connected to peers but no models ready yet — they're coming
        emptyState.innerHTML = '<div class="chat-empty-icon text-xl">' +
          '<div class="spinner" style="width:24px;height:24px;display:inline-block"></div></div>' +
          '<div class="chat-empty-title text-lg">' + I18n.t('chat.discovering') + '</div>' +
          '<div class="chat-empty-hint" style="margin:8px 0">' + I18n.t('chat.discovering_hint', { count: peerCount }) + '</div>';
      } else {
        // No peers, no models — need to connect or add cloud provider
        emptyState.innerHTML = '<div class="chat-empty-icon">&#11203;</div>' +
          '<div class="chat-empty-title text-lg">' + I18n.t('chat.getting_started') + '</div>' +
          '<div class="chat-empty-hint" style="margin:8px 0">' + I18n.t('chat.getting_started_hint') + '</div>' +
          '<div class="flex justify-center gap-1 mt-2">' +
            '<button class="btn btn-primary" data-goto-network-code="1">' + I18n.t('chat.connect_peers') + '</button>' +
            '<button class="btn btn-outline" data-goto-settings="1">' + I18n.t('chat.add_provider') + '</button>' +
          '</div>';
      }
    }
  }

  function updateChatDownloadProgress(acquisitions) {
    var container = document.querySelector('.chat-input-area');
    if (!container) return;
    var existing = document.getElementById('chat-dl-progress');

    var chatInput = document.getElementById('chat-input');
    if (chatInput && !chatInput.disabled) {
      if (existing) existing.remove();
      return;
    }

    if (!acquisitions || acquisitions.length === 0) {
      if (existing) existing.remove();
      return;
    }

    var active = acquisitions.find(function(a) {
      return !!(App.downloads && App.downloads.isActiveDlState(a.state));
    });
    if (!active) {
      if (existing) existing.remove();
      return;
    }

    var pct = dlPct(active);
    var speed = active.speed_bytes_per_sec || 0;
    var name = formatModelDisplayName(active.model_name || active.model_id || '');
    var text = I18n.t('chat.downloading_progress', { name: name, pct: pct });
    if (speed > 0) text += ' (' + formatSpeed(speed) + ')';

    if (!existing) {
      existing = document.createElement('div');
      existing.id = 'chat-dl-progress';
      existing.className = 'chat-dl-progress';
      container.insertBefore(existing, container.firstChild);
    }
    existing.innerHTML = '<div class="chat-dl-bar"><div class="chat-dl-fill" style="width:' + pct + '%"></div></div>' +
      '<span class="chat-dl-text">' + escapeHtml(text) + '</span>';
  }

  // --- Extract error message string from a failed response ---
  // Parses the JSON body and returns the error message string, or fallback.
  // Appends the `hint` field if the backend supplied one — these hints
  // are the only recovery direction non-technical users get when an
  // error surfaces (see src/error.rs::error_hint).
  // Usage: var msg = App.utils.extractErrorMessage(data, 'Fallback');
  // Single place an API error becomes text a person reads.
  //
  // The backend sends `hint` (English prose) and, since the hints were given
  // stable identifiers, `hint_key`. Prefer the translation for the key; fall
  // back to the English the backend already sent when the key is unknown to
  // this locale — the same shape activity events use. Without this the hints
  // were the one piece of user-facing text that ignored the language setting
  // entirely, in a dashboard that ships 21 of them.
  function extractErrorMessage(data, fallback) {
    if (data && data.error) {
      // `error` is an object (`{message, hint, hint_key}`) from this daemon
      // and a bare string from some older paths. `message || error` returned
      // the OBJECT when an object carried no message, and a caller printed
      // "[object Object]".
      var err = data.error;
      var msg = typeof err === 'string' ? err
        : (typeof err.message === 'string' && err.message) ? err.message : fallback;
      var hint = errorHint(err);
      if (hint && typeof msg === 'string') {
        return msg + ' — ' + hint;
      }
      return msg;
    }
    return fallback;
  }

  // A THROWN failure — fetch could not reach the daemon, timed out, or the
  // reply was not JSON — as a sentence in the reader's language. The browser's
  // own `e.message` ("Failed to fetch", "NetworkError when attempting to fetch
  // resource.", "Load failed", "Unexpected token '<'") is English whatever the
  // page's language and names the mechanism, not what to do; it was pasted
  // into translated sentences at ~15 sites. A fetch failure is a TypeError
  // whose wording each browser chooses, so it is matched by name AND wording:
  // a TypeError from a bug in our own code is not "can't reach SwarmLLM".
  // Usage: I18n.t('models.save_error', { error: U.failureText(e) })
  function failureText(e) {
    var name = e && e.name;
    if (name === 'TimeoutError' || name === 'AbortError') return I18n.t('errors.request_timeout');
    if (name === 'TypeError' && /fetch|network|load failed/i.test(String(e.message || ''))) {
      return I18n.t('errors.server_unreachable');
    }
    return I18n.t('common.request_failed');
  }

  // What to tell the reader about a caught failure: the daemon's OWN reason
  // where our code threw it as a plain Error
  // (`throw new Error(await getApiErrorMessage(resp))`), else `failureText` —
  // never the browser's English. The one rule; it was written out at four
  // sites (Responses tab, chat retry, Claude Code session, diagnostics copy).
  function reasonText(e) {
    return (e && e.name === 'Error' && e.message) ? e.message : failureText(e);
  }

  // The reader's-language text for an error's `hint_key`, or '' where this
  // locale has none. The ONE place the `error_hint.` prefix is applied: the
  // daemon sends a bare key (`holders_declined`), and the chat bubble's own
  // copy looked it up without the prefix, so every chat error hint showed in
  // English in all 21 languages.
  function translatedHint(key) {
    if (typeof key !== 'string' || key.length === 0) return '';
    var lookup = 'error_hint.' + key;
    var translated = I18n.t(lookup);
    // I18n.t returns the key itself when it has no entry.
    return (translated && translated !== lookup) ? translated : '';
  }

  // An error object's hint (`{message, hint, hint_key}`): translated where the
  // locale has it, else the English the daemon sent, else ''.
  function errorHint(err) {
    if (!err || typeof err !== 'object') return '';
    return translatedHint(err.hint_key) || (typeof err.hint === 'string' ? err.hint : '');
  }

  // A cloud model's context window in tokens, or 0. Providers name it
  // differently (OpenRouter `context_length`, Groq `context_window`, vLLM
  // `max_model_len`) and `/api/admin/provider-models` passes them through
  // under `meta`; read only at the top level, the Compare tab never found one.
  function contextLength(model) {
    if (!model) return 0;
    var m = model.meta || {};
    var v = m.context_length || m.context_window || m.max_model_len || model.context_length;
    var n = Number(v);
    return (isFinite(n) && n > 0) ? n : 0;
  }

  // Usage: var msg = await App.utils.getApiErrorMessage(resp, 'Action failed');
  async function getApiErrorMessage(resp, fallback) {
    var msg = fallback || I18n.t('common.request_failed');
    try {
      var body = await resp.json();
      msg = extractErrorMessage(body, msg);
    } catch (e) {}
    return msg;
  }

  /**
   * Run a mutating API call with uniform error handling.
   *
   * - fetches `url` with `opts` via App.authFetch
   * - on resp.ok: calls onSuccess(resp) if provided; resolves to true
   * - on !resp.ok: shows an error via the chosen sink; resolves to false
   * - on thrown exception: shows an error via the chosen sink; resolves to false
   *
   * Options:
   *   fallback  — error message prefix when no API error is parseable
   *   display   — 'banner' (default, used by models/downloads/identity) or 'toast'
   *
   * Single source of truth for the try/fetch/checkOk/showError pattern
   * repeated across models.js / downloads.js / identity.js.
   */
  async function apiAction(url, fetchOpts, onSuccess, displayOpts) {
    displayOpts = displayOpts || {};
    var fallback = displayOpts.fallback || I18n.t('common.request_failed');
    var useToast = displayOpts.display === 'toast';
    function showErr(msg) {
      if (useToast) App.notifications.showToast(msg, 'error');
      else App.ui.showBanner('error', msg);
    }
    var resp;
    try {
      resp = await App.authFetch(url, fetchOpts);
    } catch (e) {
      showErr(fallback + ': ' + failureText(e));
      return false;
    }
    if (!resp.ok) {
      showErr(await getApiErrorMessage(resp, fallback));
      return false;
    }
    // Outside the try: the write SUCCEEDED, so a fault in what the caller
    // does next must not be announced as the write failing.
    if (onSuccess) await onSuccess(resp);
    return true;
  }

  // Copy text to the clipboard with an optional temporary button flash.
  //
  // opts: {
  //   btn?:         HTMLElement to flash (textContent + color + borderColor)
  //   successLabel?: label shown on the button on success (default: leave text alone)
  //   failLabel?:   label shown on the button on failure (default: leave text alone)
  //   resetLabel?:  label restored after `duration` ms (default: leave text alone)
  //   duration?:    flash duration in ms (default 2000)
  //   onSuccess?:   called on successful write
  //   onFailure?:   called with the error on write failure
  // }
  //
  // borderColor is set/reset unconditionally; for buttons without a border this
  // is a harmless no-op, for bordered buttons (e.g. the settings API key copy)
  // it matches the existing green-border flash.
  // Returns a Promise<boolean> — true on success, false on failure.
  async function copyToClipboard(text, opts) {
    opts = opts || {};
    if (!text) return false;
    var btn = opts.btn || null;
    var duration = opts.duration || 2000;
    var resetLabel = opts.resetLabel;
    try {
      await navigator.clipboard.writeText(text);
      if (btn) {
        if (opts.successLabel) btn.textContent = opts.successLabel;
        btn.style.color = 'var(--green)';
        btn.style.borderColor = 'var(--green)';
        setTimeout(function() {
          if (resetLabel) btn.textContent = resetLabel;
          btn.style.color = '';
          btn.style.borderColor = '';
        }, duration);
      }
      if (opts.onSuccess) opts.onSuccess();
      return true;
    } catch (e) {
      if (btn && opts.failLabel) {
        btn.textContent = opts.failLabel;
        setTimeout(function() {
          if (resetLabel) btn.textContent = resetLabel;
        }, duration);
      }
      if (opts.onFailure) opts.onFailure(e);
      return false;
    }
  }

  // Read a Server-Sent Events stream and invoke onChunk for each parsed JSON event.
  // Handles the standard SSE boilerplate: UTF-8 decode, line buffering, `data:` prefix
  // stripping, `[DONE]` sentinel skip, and per-line JSON parse with silent failure
  // (matching the fault-tolerant behavior expected by our chat streams).
  // Usage: await U.readSseStream(resp.body.getReader(), onChunk[, onComment]);
  //
  // `onComment` receives each SSE comment line (the `:`-prefixed ones), with
  // the marker stripped. They were dropped here for as long as this function
  // has existed, which is how the daemon came to compute a full progress
  // snapshot for every streamed request — phase, percent, ETA — put it on the
  // wire, and have the one client that could show it throw it away while
  // displaying a fixed "Thinking…". Comments are exactly the right carrier for
  // this: every conforming SSE reader ignores them, so nothing on
  // /v1/chat/completions is affected by their presence.
  async function readSseStream(reader, onChunk, onComment) {
    var decoder = new TextDecoder();
    var buffer = '';
    while (true) {
      var result = await reader.read();
      if (result.done) break;
      buffer += decoder.decode(result.value, { stream: true });
      var lines = buffer.split('\n');
      buffer = lines.pop() || '';
      for (var i = 0; i < lines.length; i++) {
        var line = lines[i].trim();
        if (line.startsWith(':')) {
          if (onComment) {
            // A bad comment must never take down the reply it is annotating.
            try { onComment(line.substring(1).trim()); } catch (e) {}
          }
          continue;
        }
        if (!line.startsWith('data:')) continue;
        var payload = line.substring(5).trim();
        if (payload === '[DONE]') continue;
        try {
          onChunk(JSON.parse(payload));
        } catch (e) {}
      }
    }
  }

  // The marker the daemon puts on the machine-readable half of a keep-alive
  // (`api::sse::STATUS_COMMENT_PREFIX`). Kept here so the one place that knows
  // the wire contract is the one place that parses it.
  var STATUS_COMMENT_PREFIX = 'swarmllm-status ';

  // Parse one SSE comment into a live status, or null if it is the prose half
  // (or anything else we do not recognise).
  function parseStatusComment(comment) {
    if (!comment || comment.indexOf(STATUS_COMMENT_PREFIX) !== 0) return null;
    try {
      return JSON.parse(comment.substring(STATUS_COMMENT_PREFIX.length));
    } catch (e) {
      return null;
    }
  }

  // Submit a code/invite form: POST to endpoint, update status element with i18n messages.
  // opts: { emptyMsg, pendingMsg, successMsg, failMsg, errorMsg, body, onSuccess }
  async function submitCodeForm(endpoint, code, statusEl, opts) {
    opts = opts || {};
    if (!code) {
      if (statusEl) { statusEl.textContent = opts.emptyMsg || ''; statusEl.style.color = 'var(--text-muted)'; }
      return false;
    }
    if (statusEl) { statusEl.textContent = opts.pendingMsg || I18n.t('dashboard.connecting'); statusEl.style.color = 'var(--text-muted)'; }
    try {
      var resp = await App.authFetch(endpoint, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(opts.body || { code: code })
      });
      var data = await resp.json();
      if (resp.ok && !data.error) {
        if (statusEl) { statusEl.textContent = opts.successMsg || I18n.t('identity.connected'); statusEl.style.color = 'var(--green)'; }
        if (opts.onSuccess) opts.onSuccess(data);
        return true;
      } else {
        if (statusEl) { statusEl.textContent = extractErrorMessage(data, opts.failMsg || I18n.t('identity.failed_to_join')); statusEl.style.color = 'var(--red)'; }
        return false;
      }
    } catch (e) {
      if (statusEl) { statusEl.textContent = opts.errorMsg || I18n.t('identity.network_error'); statusEl.style.color = 'var(--red)'; }
      return false;
    }
  }

  // Stable peer color — deterministic HSL from the first 3 hex chars of a node_id.
  // Used by shard-row piece-bars and matrix-view peer swatches so any given peer
  // shows the same color everywhere in the dashboard. Fixed saturation/lightness
  // values tuned to read against both dark and light panel backgrounds.
  function peerColor(nodeId) {
    if (!nodeId) return 'hsl(0, 0%, 45%)';
    var s = String(nodeId);
    var h = 0;
    for (var i = 0; i < Math.min(s.length, 6); i++) {
      h = (h * 31 + s.charCodeAt(i)) >>> 0;
    }
    var hue = h % 360;
    return 'hsl(' + hue + ', 60%, 55%)';
  }

  // Read the x-swarm-* routing headers off a fetch Response.
  //
  // Must be called BEFORE the body is consumed on a streaming response. Returns
  // null when the response carries no route at all — a cloud-proxied request or
  // one rejected before dispatch — so callers can distinguish "served locally"
  // from "we don't know", which a default of 'local' would erase.
  function readRouteHeaders(resp) {
    if (!resp || !resp.headers) return null;
    var route = resp.headers.get('x-swarm-route');
    if (!route) return null;
    var peers = parseInt(resp.headers.get('x-swarm-peers') || '0', 10) || 0;
    return {
      route: route,
      segments: parseInt(resp.headers.get('x-swarm-segments') || '0', 10) || 0,
      peers: peers,
      nodes: resp.headers.get('x-swarm-nodes') || '',
      regions: resp.headers.get('x-swarm-regions') || '',
      // Every computer any attempt reached (#302); an older node sends none,
      // which reads as "the route it finished on" — what it reported then.
      allPeers: parseInt(resp.headers.get('x-swarm-all-peers') || String(peers), 10) || peers,
      serverTiming: resp.headers.get('server-timing') || '',
    };
  }

  // The same object from a reply's BODY — `swarmllm.route`, which a streamed
  // reply carries on its finish chunk because its headers flushed before a
  // route existed. Returns null for a reply with none (a cloud model).
  function routeFromBody(route) {
    if (!route || !route.route) return null;
    var peers = route.peers || 0;
    return {
      route: route.route,
      segments: route.segments || 0,
      peers: peers,
      nodes: (route.nodes || []).join(','),
      regions: (route.regions || []).join(','),
      allPeers: typeof route.all_peers === 'number' ? route.all_peers : peers,
      serverTiming: '',
    };
  }

  // Short human phrase for a route: "on this device", "via 1 peer", "relayed
  // via 2 peers". Uses the peer count the server sends rather than counting
  // node ids, because the node list includes this machine when a local segment
  // took part. A request that reached other computers before the route it
  // finished on says so (#302): "on this computer · tried 1 other computer
  // first" — a peer that failed may still have been handed the request.
  function routeSummary(info) {
    if (!info || !info.route) return '';
    var label;
    if (info.route === 'local' || info.route === 'split') {
      label = I18n.t('chat.route_local');
    } else if (info.route === 'cloud') {
      return I18n.t('chat.route_cloud');
    } else {
      var remote = Math.max(info.peers, 1);
      var key = info.route === 'relayed' ? 'chat.route_relayed' : 'chat.route_distributed';
      label = I18n.t(remote === 1 ? key + '_one' : key + '_other', { count: remote });
    }
    var tried = Math.max(0, (info.allPeers || 0) - (info.peers || 0));
    if (tried > 0) {
      label += ' · ' + I18n.t(tried === 1 ? 'chat.route_tried_first_one' : 'chat.route_tried_first_other', { count: tried });
    }
    return label;
  }

  function metaContent(name) {
    var el = document.querySelector('meta[name="' + name + '"]');
    var v = el && el.getAttribute('content');
    // Unsubstituted placeholder = the page wasn't rendered by the daemon
    // (a raw file open, or a dev server). Treat as unknown, not as a value.
    if (!v || v.indexOf('__SWARMLLM_') === 0) return '';
    return v;
  }

  // The source address the daemon saw for this page load, e.g. "100.101.102.103".
  //
  // Deliberately taken from the server rather than inferred from `location`:
  // behind a NAT, a container publish, or a Tailscale subnet router the address
  // the daemon sees is NOT the one in the address bar, and it is the address
  // that decides whether the key handout is allowed.
  function clientAddr() {
    return metaContent('client-addr');
  }

  // How the daemon classified this page load — 'loopback', 'overlay',
  // 'local-network' or 'untrusted' (see src/api/dashboard_trust.rs). Anything
  // other than 'untrusted' means the dashboard is handed its API key
  // automatically; 'untrusted' means the user must supply it.
  function clientTrust() {
    return metaContent('client-trust') || 'loopback';
  }

  // An allowlist, mirroring `DashboardTrust::is_trusted`: 'proxied' was added
  // after this was written as `!== 'untrusted'`, which would have read a proxy
  // as trusted. A value this build does not know is untrusted.
  function isTrustedOrigin() {
    var t = clientTrust();
    return t === 'loopback' || t === 'overlay' || t === 'local-network';
  }

  // Export utilities
  // Render a reply into `el` as markdown, coalescing re-renders.
  //
  // The one place a model's reply becomes rendered HTML, so every surface
  // showing one is formatted the same way and keeps the same source beside it
  // for Copy. It lived on `App.chat` and the Compare tab therefore did not have
  // it: comparisons showed literal asterisks, dashes and pipes, on the one
  // screen built for judging replies side by side (report #026).
  //
  // Coalesced on rAF because a streaming reply would otherwise re-render the
  // whole document on every token. `flush` skips that for a final render: a
  // backgrounded tab suspends rAF, so a reply that finished while the user was
  // elsewhere must not be left holding its last frame (gotcha #471).
  function renderReplyInto(el, text, opts) {
    if (!el) return;
    el._pendingMd = text;
    var run = function() {
      el._mdQueued = false;
      el.classList.add('md-body');
      // The reply's own words say which way it reads, not the page's language.
      el.dir = 'auto';
      var src = el._pendingMd.replace(/^\n+/, '');
      // Keep the source beside the rendering: Copy hands back what the model
      // actually wrote, not the markup stripped of its markdown.
      el._rawText = src;
      el.innerHTML = renderMarkdown(src);
    };
    if (opts && opts.flush) { el._mdQueued = false; run(); return; }
    if (el._mdQueued) return;
    el._mdQueued = true;
    if (typeof requestAnimationFrame === 'function') requestAnimationFrame(run);
    else run();
  }

  // ── Markdown ──────────────────────────────────────────────────────────
  // A small, deliberately partial renderer: headings, fenced code, tables,
  // lists, bold/italic/inline code. Every fragment goes through `escapeHtml`
  // first, so the output is safe to assign to innerHTML.
  //
  // It lives here rather than in a component because two surfaces want it.
  // It was written inside claude-code.js and never called from anywhere — dead
  // from the day it landed, and its class names had no CSS at all — so the
  // chat tab rendered every reply as raw markup instead (report #012).
  function renderMarkdown(text) {
    var lines = text.split('\n');
    var html = '';
    var inTable = false;
    var inList = false;
    // Close with the tag we opened. Ordered lists used to be emitted as <ul>,
    // and the numbers have already been stripped from the text by that point,
    // so the reader lost them altogether.
    var listTag = 'ul';
    var inCode = false;
    var codeLang = '';

    for (var i = 0; i < lines.length; i++) {
      var line = lines[i];

      // Fenced code blocks
      if (line.match(/^```/)) {
        if (inCode) {
          html += '</code></pre>';
          inCode = false;
        } else {
          if (inTable) { html += '</tbody></table>'; inTable = false; }
          if (inList) { html += '</' + listTag + '>'; inList = false; }
          codeLang = line.substring(3).trim();
          html += '<pre class="md-code"><code' + (codeLang ? ' data-lang="' + escapeHtml(codeLang) + '"' : '') + '>';
          inCode = true;
        }
        continue;
      }
      if (inCode) {
        html += escapeHtml(line) + '\n';
        continue;
      }

      // Table rows (| col | col |)
      if (line.match(/^\|(.+)\|$/)) {
        // Skip separator rows (| --- | --- |). `|` has to be in the class:
        // without it this matched only a ONE-column table, so every real
        // table rendered its separator as a row of literal dashes.
        if (line.match(/^\|[\s\-:|]+\|$/)) continue;
        if (inList) { html += '</' + listTag + '>'; inList = false; }
        var cells = line.split('|').slice(1, -1);
        if (!inTable) {
          html += '<table class="md-table"><thead><tr>';
          cells.forEach(function(c) { html += '<th>' + inlineMarkdown(c.trim()) + '</th>'; });
          html += '</tr></thead><tbody>';
          inTable = true;
        } else {
          html += '<tr>';
          cells.forEach(function(c) { html += '<td>' + inlineMarkdown(c.trim()) + '</td>'; });
          html += '</tr>';
        }
        continue;
      }
      if (inTable) { html += '</tbody></table>'; inTable = false; }

      // Unordered list items (* item, - item)
      if (line.match(/^[\s]*[\*\-]\s+/)) {
        if (inList && listTag !== 'ul') { html += '</' + listTag + '>'; inList = false; }
        if (!inList) { html += '<ul class="md-list">'; inList = true; listTag = 'ul'; }
        html += '<li>' + inlineMarkdown(line.replace(/^[\s]*[\*\-]\s+/, '')) + '</li>';
        continue;
      }
      // Ordered list items (1. item)
      var olMatch = line.match(/^[\s]*(\d+)\.\s+/);
      if (olMatch) {
        if (inList && listTag !== 'ol') { html += '</' + listTag + '>'; inList = false; }
        // A list STARTS at its first item's number (CommonMark's rule). Models
        // write "loose" lists — a blank line, or an indented explanation,
        // between items — and each of those closes the list above, so every
        // item after the first opened a new <ol> the browser numbered from 1
        // again: "1. 1. 1." for a three-step answer.
        if (!inList) {
          var start = parseInt(olMatch[1], 10);
          html += '<ol class="md-list md-ol"' + (start > 1 ? ' start="' + start + '"' : '') + '>';
          inList = true;
          listTag = 'ol';
        }
        html += '<li>' + inlineMarkdown(line.replace(/^[\s]*\d+\.\s+/, '')) + '</li>';
        continue;
      }
      if (inList) { html += '</' + listTag + '>'; inList = false; }

      // Headers
      var hMatch = line.match(/^(#{1,3})\s+(.+)/);
      if (hMatch) {
        var lvl = hMatch[1].length;
        html += '<h' + (lvl + 2) + ' class="md-heading">' + inlineMarkdown(hMatch[2]) + '</h' + (lvl + 2) + '>';
        continue;
      }

      // Regular line
      html += (line ? '<p>' + inlineMarkdown(line) + '</p>' : '<br>');
    }
    if (inTable) html += '</tbody></table>';
    if (inList) html += '</' + listTag + '>';
    if (inCode) html += '</code></pre>';
    return html;
  }

  // Inline markdown: bold, italic, inline code.
  function inlineMarkdown(text) {
    var s = escapeHtml(text);
    s = s.replace(/`([^`]+)`/g, '<code class="md-inline-code">$1</code>');
    s = s.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
    s = s.replace(/\*([^*]+)\*/g, '<em>$1</em>');
    return s;
  }

  // ── Top banners must not cover the header ─────────────────────────────
  // A banner pinned to `top: 0` at z-index 10000 renders straight over
  // `.app-header` (also fixed, `top: 0`, z-index 100), hiding the controls in
  // `.header-right` for as long as it is up. For the update banner that is not
  // brief: `POST /api/admin/update/apply` returns immediately and the restart
  // then waits for in-flight work to drain, up to ten minutes, so on a busy
  // node the header stays covered for that whole window (report #011).
  //
  // The page therefore carries a `--top-banner-height`, and everything pinned
  // below the banners measures from `--chrome-top`. It is recomputed FROM THE
  // DOM rather than pushed by whoever created a banner: there are two banner
  // types living in two different components today, and a third would
  // otherwise have to remember. A MutationObserver sees them arrive and leave,
  // a ResizeObserver sees them re-wrap, so no caller has an obligation it can
  // forget.
  var _topBannerRO = null;
  var _topBannerInit = false;

  function measureTopBanners() {
    var els = document.querySelectorAll('.top-banner');
    var total = 0;
    for (var i = 0; i < els.length; i++) {
      // `isConnected` covers the gap between a banner being detached and the
      // observer running, so a stale entry can never hold the page down.
      if (els[i].isConnected) total += els[i].offsetHeight;
      if (_topBannerRO) _topBannerRO.observe(els[i]);
    }
    document.documentElement.style.setProperty('--top-banner-height', total + 'px');
  }

  function initTopBannerOffset() {
    if (_topBannerInit || !document.body) return;
    _topBannerInit = true;
    if (window.ResizeObserver) {
      _topBannerRO = new ResizeObserver(function() { measureTopBanners(); });
    }
    if (window.MutationObserver) {
      new MutationObserver(function() { measureTopBanners(); })
        .observe(document.body, { childList: true });
    }
    window.addEventListener('resize', measureTopBanners);
    measureTopBanners();
  }

  // The software keyboard is the OTHER way the visible viewport shrinks, and
  // `dvh` does NOT track it. On iOS Safari the layout viewport — and every
  // viewport unit with it — keeps its full height when the keyboard opens;
  // only `window.visualViewport` reports what is actually on screen. The shell
  // is `100dvh` tall, so with a keyboard up it is taller than the screen: the
  // content slides up and a strip opens at the bottom where the accessory bar
  // sits (report #036, symptom 2, seen on iPad). Android is unaffected because
  // it resizes the layout viewport instead.
  //
  // Deliberately NARROW, because no iOS device is available here to verify it
  // on. Two conditions must BOTH hold before the property is set — an editable
  // element has focus, and the visual viewport is meaningfully shorter than the
  // layout one — and it is removed the moment either stops holding. A browser
  // that never shrinks its visual viewport therefore never takes this path at
  // all, so if the reasoning about iOS is wrong the failure mode is "no
  // change", never a mis-sized shell for everybody.
  //
  // The threshold separates a keyboard (~260-350px, ~150px for an iPad
  // floating one) from Safari's collapsing address bar (~60-90px), which `dvh`
  // already handles correctly and which must NOT trigger this.
  var VV_KEYBOARD_MIN_SHRINK_PX = 120;

  function editableHasFocus() {
    var el = document.activeElement;
    if (!el) return false;
    return el.tagName === 'INPUT' || el.tagName === 'TEXTAREA' || el.isContentEditable === true;
  }

  function applyVisualViewportHeight() {
    var vv = window.visualViewport;
    if (!vv) return;
    var root = document.documentElement;
    var shrink = window.innerHeight - vv.height;
    if (editableHasFocus() && shrink >= VV_KEYBOARD_MIN_SHRINK_PX) {
      root.style.setProperty('--visual-viewport-height', vv.height + 'px');
    } else {
      root.style.removeProperty('--visual-viewport-height');
      // Safari scrolls the window to reveal the focused input and does not put
      // it back, which leaves the locked shell offset by whatever it scrolled.
      if (window.scrollY !== 0) window.scrollTo(0, 0);
    }
  }

  function initVisualViewportHeight() {
    var vv = window.visualViewport;
    if (!vv) return;
    vv.addEventListener('resize', applyVisualViewportHeight);
    vv.addEventListener('scroll', applyVisualViewportHeight);
    // focus/blur change the first condition without changing the second.
    document.addEventListener('focusin', applyVisualViewportHeight);
    document.addEventListener('focusout', applyVisualViewportHeight);
    applyVisualViewportHeight();
  }

  // Label each contribution level with what it actually uses on this kind of
  // machine (src/config/node.rs): on a processor-only machine a share of the
  // cores and system memory, on one whose graphics card runs the models how
  // much of the card it always leaves free. One wording cannot be true of both
  // — the old "≤ 25% CPU / GPU" was true of neither, and Settings overwrote it
  // with untranslated English.
  //
  // The key goes on the element as well as the text, so a language switch
  // (`I18n.translatePage` re-applies `data-i18n`) keeps this machine's wording.
  function labelContributionLevels(segmentedSelector, isGpu) {
    var suffix = isGpu ? '_gpu' : '_cpu';
    document.querySelectorAll(segmentedSelector + ' .segmented-btn').forEach(function(btn) {
      var level = btn.getAttribute('data-value');
      var sub = btn.querySelector('.segmented-sub');
      if (!sub || !level) return;
      var key = 'settings.contrib_' + level + suffix;
      sub.setAttribute('data-i18n', key);
      sub.textContent = I18n.t(key);
    });
  }

  App.utils = {
    labelContributionLevels: labelContributionLevels,
    clientAddr: clientAddr,
    clientTrust: clientTrust,
    isTrustedOrigin: isTrustedOrigin,
    readRouteHeaders: readRouteHeaders,
    routeFromBody: routeFromBody,
    routeSummary: routeSummary,
    escapeHtml: escapeHtml,
    modelRunsHere: modelRunsHere,
    cssSafeAttr: cssSafeAttr,
    safeId: safeId,
    formatUptime: formatUptime,
    osName: osName,
    formatMB: formatMB,
    formatSize: formatSize,
    formatBytes: formatBytes,
    formatCount: formatCount,
    formatBitrate: formatBitrate,
    formatCompact: formatCompact,
    dlPct: dlPct,
    formatDlStatus: formatDlStatus,
    resourceBarClass: resourceBarClass,
    formatSpeed: formatSpeed,
    formatEta: formatEta,
    timeAgo: timeAgo,
    getModelSource: getModelSource,
    dropdownModel: dropdownModel,
    modelReadsPictures: modelReadsPictures,
    cachedModel: cachedModel,
    formatModelDisplayName: formatModelDisplayName,
    swarmRunsLine: swarmRunsLine,
    writingSpeed: writingSpeed,
    applyMessageGrouping: applyMessageGrouping,
    appendMessageToDOM: appendMessageToDOM,
    createEmptyState: createEmptyState,
    autoResizeInput: autoResizeInput,
    updateTokenCounter: updateTokenCounter,
    updateChatAvailability: updateChatAvailability,
    updateChatDownloadProgress: updateChatDownloadProgress,
    extractErrorMessage: extractErrorMessage,
    failureText: failureText,
    reasonText: reasonText,
    translatedHint: translatedHint,
    errorHint: errorHint,
    contextLength: contextLength,
    formatWholeNumber: formatWholeNumber,
    formatDecimal: formatDecimal,
    uiLocale: uiLocale,
    capitalize: capitalize,
    apiAction: apiAction,
    submitCodeForm: submitCodeForm,
    copyToClipboard: copyToClipboard,
    readSseStream: readSseStream,
    parseStatusComment: parseStatusComment,
    getApiErrorMessage: getApiErrorMessage,
    peerColor: peerColor,
    renderMarkdown: renderMarkdown,
    renderReplyInto: renderReplyInto,
    inlineMarkdown: inlineMarkdown,
    measureTopBanners: measureTopBanners,
    initTopBannerOffset: initTopBannerOffset,
    initVisualViewportHeight: initVisualViewportHeight,
    modelApiUrl: function(modelId) {
      var parts = Array.prototype.slice.call(arguments, 1);
      var base = '/api/admin/models/' + encodeURIComponent(modelId);
      return parts.length ? base + '/' + parts.join('/') : base;
    },
  };

  // Scripts sit at the end of <body>, so the body exists here and a banner
  // shown during startup is covered from the first paint.
  initTopBannerOffset();
  initVisualViewportHeight();
})();
