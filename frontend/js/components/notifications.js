'use strict';

// ============================================================================
// SwarmLLM — Notifications Component
// Toasts, banners, WebSocket, polling, provider health, prune, schedule
// ============================================================================

(function() {
  var S = App.state;
  var U = App.utils;

  // --- Activity + Network Logs (persisted to sessionStorage) ---
  var ACTIVITY_STORAGE_KEY = App.ACTIVITY_KEY;
  var NETWORK_STORAGE_KEY = App.NETWORK_LOG_KEY;
  var _modelsChangedTimer = null;
  var _suppressToasts = true; // suppress toasts during WS history replay
  var _activityEntries = (function() {
    try { var s = sessionStorage.getItem(ACTIVITY_STORAGE_KEY); if (s) return JSON.parse(s); } catch (e) {}
    return [];
  })();
  var _networkEntries = (function() {
    try { var s = sessionStorage.getItem(NETWORK_STORAGE_KEY); if (s) return JSON.parse(s); } catch (e) {}
    return [];
  })();
  var MAX_ACTIVITY = 200;
  var MAX_DISPLAY = 40;
  // Events of one kind, about one model and one computer, arriving within a
  // minute of each other are ONE row with a count and its first and last
  // time (#578) — the last 100 events of a busy node were 71 lines of three
  // kinds. The key leaves the message out, so "parts 13-14" and "parts 23-25"
  // of one model's load are one row, and the earlier texts stay readable
  // under it. Prior art: Kubernetes' EventAggregator keys "similar" events
  // without the message and keeps a count with the first and last time; a
  // repeat is counted, never dropped (rsyslog's "last message repeated" and
  // journald's rate limit lose what they drop).
  var GROUP_WINDOW_MS = 60000;
  var GROUP_SCAN = 10;
  var GROUP_TEXTS_KEPT = 20;
  // Which row groups show their earlier texts (by `_groupId`), this page only.
  var _expanded = {};
  // Events already shown, by their identity — the daemon's (`at_ms`, `seq`):
  // `seq` counts up within one run of the daemon, `at_ms` tells two runs apart.
  // The server replays its whole ring (`ACTIVITY_HISTORY_KEPT`, 100) on every
  // connect, and a replayed event is skipped here, never by its text. A set, not
  // the newest stamp shown: an event is stamped when it is made and sent when
  // its task emits it, so one stamped earlier can arrive after one stamped
  // later, and a high-water mark dropped it — its toast and its side effects
  // with it (pre-release review, 2026-12-11). Kept for twice the ring. Prior
  // art: the Idempotent Receiver (Hohpe & Woolf, Enterprise Integration
  // Patterns) deduplicates by message id in a bounded store.
  var SEEN_KEPT = 200;
  var _seen = Object.create(null);
  var _seenOrder = [];

  // Has this event been shown already (a replay)? Records it if not.
  function _alreadyShown(data) {
    if (!data.at_ms) return false;
    var id = data.at_ms + ':' + (data.seq || 0);
    if (_seen[id]) return true;
    _seen[id] = true;
    _seenOrder.push(id);
    if (_seenOrder.length > SEEN_KEPT) delete _seen[_seenOrder.shift()];
    return false;
  }

  // The Activity panel's category chips: each names the event categories it
  // shows; `system` is everything no other chip names.
  var CATEGORY_CHIPS = [
    { id: 'all', key: 'activity.filter_all', cats: null },
    { id: 'requests', key: 'activity.filter_requests', cats: ['inference', 'claude_code', 'provider'] },
    { id: 'models', key: 'activity.filter_models', cats: ['model', 'models', 'capacity'] },
    { id: 'downloads', key: 'activity.filter_downloads', cats: ['download'] },
    { id: 'auto', key: 'activity.filter_auto', cats: ['auto_manage'] },
    { id: 'system', key: 'activity.filter_system', cats: null },
  ];
  var _categoryFilter = (function() {
    try {
      var v = localStorage.getItem(App.ACTIVITY_FILTER_KEY);
      for (var i = 0; i < CATEGORY_CHIPS.length; i++) if (CATEGORY_CHIPS[i].id === v) return v;
    } catch (e) {}
    return 'all';
  })();

  // Events that go to the Network panel instead of Activity
  var NETWORK_KINDS = {
    'peer_connected': true, 'peer_disconnected': true,
    'shard_announced': true, 'lan_peer_discovered': true,
    'rebalance_peer_left': true,
  };

  // Debounce sessionStorage writes — _pushEntry can fire many times per
  // second during inference. Synchronous setItem + JSON.stringify of up to
  // 100 entries on every event was measurable main-thread cost. The data
  // is only used for page-reload recovery, so a 1-second flush delay is
  // not user-visible.
  var _persistActivityRef = { t: null };
  var _persistNetworkRef = { t: null };
  // Debounce sessionStorage writes — coalesce bursts of activity/network
  // events into one write per second per stream.
  function _debouncedPersist(ref, key, getEntries) {
    if (ref.t) return;
    ref.t = setTimeout(function() {
      ref.t = null;
      try { sessionStorage.setItem(key, JSON.stringify(getEntries().slice(0, 100))); } catch (e) {}
    }, 1000);
  }
  function _persistActivity() {
    _debouncedPersist(_persistActivityRef, ACTIVITY_STORAGE_KEY, function() { return _activityEntries; });
  }
  function _persistNetwork() {
    _debouncedPersist(_persistNetworkRef, NETWORK_STORAGE_KEY, function() { return _networkEntries; });
  }

  // Category → icon mapping for backend activity events
  var ACTIVITY_ICONS = {
    'peer_connected': '\uD83D\uDD17',      // 🔗
    'peer_disconnected': '\u26D4',          // ⛔
    'peer_model_load': '\uD83D\uDCE5',      // 📥 another computer's request loads a model here
    'peer_model_load_card': '\uD83D\uDCE5', // 📥
    'model_discovered': '\u2728',           // ✨
    'shard_announced': '\uD83D\uDCE1',     // 📡
    'shard_download_started': '\u2B07\uFE0F', // ⬇️
    'shard_download_complete': '\u2705',    // ✅
    'hf_download_complete': '\u2705',       // ✅
    'inference_completed': '\u26A1',        // ⚡
    'inference_failed': '\u274C',           // ❌
    'model_unloaded': '\uD83D\uDCE4',      // 📤
    'shard_loaded_memory': '\uD83D\uDCE5', // 📥
    'shard_unloaded_memory': '\uD83D\uDCE4', // 📤
    'shard_deleted': '\uD83D\uDDD1',       // 🗑
    'shard_pruned': '\u2702\uFE0F',        // ✂️
    'pool_device_joined': '\uD83D\uDD17', // 🔗
    'pool_device_left': '\u26D4',         // ⛔
    'shard_scan_found': '\uD83D\uDD0D',  // 🔍
    'rebalance_peer_left': '\u2696\uFE0F', // ⚖️
    'inference_request': '\u2728',         // ✨
    'daemon_started': '\uD83D\uDE80',     // 🚀
    'shard_verified': '\u2705',           // ✅
    'shard_verification_failed': '\u274C',      // ❌
    'shard_download_failed': '\u274C',    // ❌
    'shard_download_p2p': '\uD83D\uDD17', // 🔗
    'shard_no_source': '\u26A0\uFE0F',   // ⚠️
    'model_download_complete': '\uD83C\uDF89', // 🎉
    'shard_transfer_failed': '\u274C',    // ❌
    'shard_p2p_complete': '\u2705',       // ✅
    'model_loaded': '\uD83E\uDDE0',      // 🧠
    'model_load_skipped': '\u26A0\uFE0F', // ⚠️
    'lan_peer_discovered': '\uD83C\uDF10', // 🌐
    'hf_download_failed': '\u274C',      // ❌
    'shard_write_failed': '\u274C',      // ❌
    'shard_finalize_failed': '\u274C',   // ❌
    'pool_created': '\u2795',            // ➕
    'pool_member_removed': '\u26D4',     // ⛔
    'config_updated': '\u2699\uFE0F',    // ⚙️
    'download_slow': '\u26A0\uFE0F',    // ⚠️
    'heat_paused': '\uD83C\uDF21\uFE0F', // 🌡️ work for other computers paused while this one cools (#440)
    'card_unresponsive_paused': '\u26A0\uFE0F', // ⚠️
    'heat_resumed': '\u2705',            // ✅
    'hf_sources_cap_reached': '\u26A0\uFE0F', // ⚠️ R141 (peer-gossip cap drops)
    'manifest_rejected': '\u274C',       // ❌ R126 (bad manifest from peer)
    'manifest_rejected_backup': '\u274C', // backup-copy model name refused from a peer
    'card_slow_restart_windows': '\u26A0\uFE0F', // \u26A0\uFE0F fresh card memory slow \u2014 restart Windows (#762)
    'card_stalled_restart_windows': '\u26A0\uFE0F', // \u26A0\uFE0F short card steps stalling \u2014 restart Windows (#146 (4))
    'clock_fast': '\u26A0\uFE0F',        // \u26A0\uFE0F this computer's clock is fast (#416)
    'clock_slow': '\u26A0\uFE0F',        // \u26A0\uFE0F this computer's clock is slow (#416)
  };

  // Category CSS class for color coding
  var ACTIVITY_CATEGORY_CLASS = {
    'network': 'activity-cat-network',
    'model': 'activity-cat-model',
    'download': 'activity-cat-download',
    'inference': 'activity-cat-inference',
    'auto_manage': 'activity-cat-automanage',
    'pool': 'activity-cat-network',
    'system': 'activity-cat-model',
  };

  // The row `entry` joins: one of the newest GROUP_SCAN with its key, whose
  // last event is under GROUP_WINDOW_MS before it; -1 for none.
  function _groupFor(list, entry) {
    var scan = Math.min(list.length, GROUP_SCAN);
    for (var i = 0; i < scan; i++) {
      var e = list[i];
      if (e.key === entry.key && entry.ts - e.ts < GROUP_WINDOW_MS) return i;
    }
    return -1;
  }

  function _groupId(e) { return (e.first || e.ts) + '|' + (e.key || e.text); }

  // Rows are kept newest first by their own time, not by arrival: the page's
  // own "Connected" line is written before the daemon's replayed ring, whose
  // events carry the older times they were made at.
  function _insertByTime(list, e) {
    var i = 0;
    while (i < list.length && list[i].ts > e.ts) i++;
    list.splice(i, 0, e);
  }

  function _pushEntry(entry, isNetwork) {
    var list = isNetwork ? _networkEntries : _activityEntries;
    var into = entry.key ? _groupFor(list, entry) : -1;
    if (into >= 0) {
      // Counted, moved to the top at its newest time; the text it replaces
      // is kept beneath it.
      var g = list.splice(into, 1)[0];
      g.earlier = g.earlier || [];
      if (g.text !== entry.text && g.earlier.indexOf(g.text) < 0) {
        g.earlier.unshift(g.text);
        if (g.earlier.length > GROUP_TEXTS_KEPT) g.earlier.pop();
      }
      g.text = entry.text;
      g.icon = entry.icon;
      g.ts = entry.ts;
      g.first = g.first || entry.ts;
      g.count = (g.count || 1) + 1;
      _insertByTime(list, g);
    } else {
      _insertByTime(list, entry);
      if (list.length > MAX_ACTIVITY) list.pop();
    }
    if (isNetwork) { _persistNetwork(); _renderNetworkLog(); }
    else { _persistActivity(); _renderActivityLog(); }
  }

  function logActivity(icon, text, category, modelId) {
    var ts = Date.now();
    var entry = {
      icon: icon, text: text, ts: ts, first: ts, count: 1, category: category || '', modelId: modelId || '',
      key: 'page|' + (category || '') + '|' + text,
    };
    _pushEntry(entry, category === 'network');
  }

  // Format activity event text — try i18n key, fall back to backend English message
  function _formatEventText(data) {
    var key = 'activity.' + data.kind;
    var params = {
      model: data.model_name || data.model_id || '',
      node: data.node_id ? data.node_id.substring(0, 8) : '',
      shard: data.shard_index != null ? (data.shard_index === App.MMPROJ_SHARD_INDEX ? 'mmproj' : String(data.shard_index + 1)) : (data.detail_num != null ? String(data.detail_num) : ''),
      detail: data.detail_str || '',
      count: data.detail_num != null ? String(data.detail_num) : '',
    };
    var translated = I18n.t(key, params);
    // If i18n returned the key itself (no translation), fall back to backend message
    return (translated !== key) ? translated : (data.message || data.kind);
  }

  function _handleActivityEvent(data) {
    var icon = ACTIVITY_ICONS[data.kind] || '\uD83D\uDD35'; // 🔵 default
    var text = _formatEventText(data);
    var category = data.category || '';
    var modelId = data.model_id || '';
    // The time the daemon made it, so a replayed event keeps its own — never
    // later than now on this page's clock: a daemon whose clock runs ahead of
    // the browser's would show its events as still to come.
    var ts = data.at_ms ? Math.min(data.at_ms, Date.now()) : Date.now();

    // Already shown: the ring replayed on a reconnect. Skipped by the
    // daemon's stamp, never by its text — a repeat with the same words is
    // a new event, counted on its row.
    if (_alreadyShown(data)) return;

    var entry = {
      icon: icon, text: text, ts: ts, first: ts, count: 1, category: category, modelId: modelId,
      key: [category, data.kind || '', modelId, data.node_id || ''].join('|'),
    };

    _pushEntry(entry, !!NETWORK_KINDS[data.kind]);

    // --- Unified toast: backend controls when toasts appear via toast_level ---
    // Suppress toasts during WS reconnect history replay (first 2s after connect)
    if (data.toast_level && !_suppressToasts) {
      var toastType = data.toast_level === 'warn' ? 'warning' : (data.toast_level || 'info');
      var toastMs = data.toast_duration_ms || 5000;
      showToast(text, toastType, toastMs);
    }

    // --- Prune history: shard_pruned events carry structured prune data ---
    if (data.kind === 'shard_pruned' && App.pruneSchedule && App.pruneSchedule.prependHistory) {
      App.pruneSchedule.prependHistory({
        model_id: data.model_id,
        model_name: data.model_name,
        shard_index: data.shard_index,
        freed_bytes: data.freed_bytes || data.detail_num || 0,
        holder_count_before: data.holder_count_before,
        holder_count_after: data.holder_count_after,
        remaining_local_shards: data.remaining_local_shards,
        timestamp: data.timestamp,
      });
    }

    // Forward auto-manage events to the header status indicator
    if (App.autoManageStatus && App.autoManageStatus.onEvent) {
      App.autoManageStatus.onEvent(data);
    }

    // Auto-refresh pool tab when pool events arrive
    if (data.kind === 'pool_device_joined' || data.kind === 'pool_device_left') {
      if (App.pool && App.pool.load) App.pool.load();
    }
  }

  // Per-log signature of last render — top-entry ts + length. If neither
  // changed since the last render of this log, skip the full innerHTML
  // rebuild entirely (the visible state is already correct).
  var _renderSig = {};
  // Which model the two event logs are narrowed to, or '' for everything.
  //
  // This is what replaced the per-model ticker inside each model card: a log
  // inside a card, duplicating a panel the page already has. The events always
  // reached both — `_pushEntry` runs before the ticker was fed — so the ticker
  // was a second rendering of the same data with its own store, its own
  // signature cache and its own "ago" refresh loop.
  var _modelFilter = '';

  function _inCategory(e) {
    if (_categoryFilter === 'all') return true;
    var named = false;
    for (var i = 0; i < CATEGORY_CHIPS.length; i++) {
      var chip = CATEGORY_CHIPS[i];
      if (!chip.cats) continue;
      var hit = chip.cats.indexOf(e.category) >= 0;
      if (chip.id === _categoryFilter) return hit;
      named = named || hit;
    }
    return !named; // `system`: what no other chip names
  }

  function _categoryChipsHtml() {
    var html = '<div class="activity-filters" role="group" aria-label="'
      + U.escapeHtml(I18n.t('activity.filter_label')) + '">';
    for (var i = 0; i < CATEGORY_CHIPS.length; i++) {
      var chip = CATEGORY_CHIPS[i];
      html += '<button type="button" data-activity-cat="' + chip.id + '" aria-pressed="'
        + (chip.id === _categoryFilter) + '">' + U.escapeHtml(I18n.t(chip.key)) + '</button>';
    }
    return html + '</div>';
  }

  function _clockOf(ts) {
    var d = new Date(ts);
    return ('0' + d.getHours()).slice(-2) + ':' + ('0' + d.getMinutes()).slice(-2) + ':' + ('0' + d.getSeconds()).slice(-2);
  }

  var _renderVersion = 0; // bumped by a chip or a group opened or closed

  function _renderEventLog(entries, logId, countId, emptyText, withChips) {
    var log = document.getElementById(logId);
    if (!log) return;
    // Filter FIRST, then count. A filtered log whose header still counts every
    // entry says "42" over four visible rows.
    if (_modelFilter) {
      entries = entries.filter(function(e) { return e.modelId === _modelFilter; });
    }
    if (withChips) entries = entries.filter(_inCategory);
    var countEl = document.getElementById(countId);
    if (countEl) countEl.textContent = I18n.t('activity.count', { count: entries.length });

    // The filter is part of what is being rendered, so it is part of the
    // signature — otherwise setting or clearing it changes nothing on screen
    // until the next event happens to arrive.
    var topTs = entries.length > 0 ? entries[0].ts + ':' + (entries[0].count || 1) : 0;
    var sig = topTs + ':' + entries.length + '|' + _modelFilter + '|' + (withChips ? _categoryFilter : '') + '|' + _renderVersion;
    if (_renderSig[logId] === sig) return;
    _renderSig[logId] = sig;

    var html = withChips ? _categoryChipsHtml() : '';
    if (_modelFilter) {
      html += '<div class="activity-filter-chip">'
        + '<span>' + U.escapeHtml(I18n.t('activity.filtered_to', {
            model: U.formatModelDisplayName(_modelFilter),
          })) + '</span>'
        + '<button type="button" class="btn-link" data-activity-filter-clear>'
        + U.escapeHtml(I18n.t('activity.show_all')) + '</button></div>';
    }
    var show = entries.slice(0, MAX_DISPLAY);
    for (var i = 0; i < show.length; i++) {
      var e = show[i];
      var catClass = ACTIVITY_CATEGORY_CLASS[e.category] || '';
      var clock = _clockOf(e.ts);
      var ago = U.timeAgo(e.ts);
      var timeHtml = i === 0
        ? '<span class="activity-time" title="' + clock + '">' + ago + '</span>'
        : '<span class="activity-time">' + clock + ' <span class="activity-ago">' + ago + '</span></span>';
      // A row standing for several events: its count, its first and last
      // time, and — where their words differed — the earlier texts on demand.
      var repeatHtml = '';
      var gid = _groupId(e);
      var open = !!_expanded[gid];
      if ((e.count || 1) > 1) {
        var span = I18n.t('activity.repeated_span', { first: _clockOf(e.first || e.ts), last: clock });
        repeatHtml = (e.earlier && e.earlier.length)
          ? '<button type="button" class="activity-repeat" data-activity-group="' + U.escapeHtml(gid)
            + '" aria-expanded="' + open + '" title="' + U.escapeHtml(span) + '" aria-label="'
            + U.escapeHtml(span + ' — ' + I18n.t('activity.repeated_toggle')) + '">\u00D7' + e.count + '</button>'
          : '<span class="activity-repeat" title="' + U.escapeHtml(span) + '">\u00D7' + e.count + '</span>';
      }
      html += '<div class="activity-entry ' + catClass + '"><span class="activity-icon">' + U.escapeHtml(e.icon) + '</span>' +
        '<span class="activity-text">' + U.escapeHtml(e.text) + '</span>' +
        repeatHtml + timeHtml + '</div>';
      if (open && e.earlier && e.earlier.length) {
        html += '<div class="activity-earlier">';
        for (var j = 0; j < e.earlier.length; j++) html += '<div>' + U.escapeHtml(e.earlier[j]) + '</div>';
        html += '</div>';
      }
    }
    if (entries.length > MAX_DISPLAY) {
      html += '<div class="activity-overflow text-muted" style="font-size:0.7rem;padding:4px 0;text-align:center">' +
        U.escapeHtml(I18n.t('activity.overflow', { count: entries.length - MAX_DISPLAY })) + '</div>';
    }
    if (show.length === 0) {
      // A filtered log with no matches is a different statement from an empty
      // one, and saying "no activity yet" over a model that simply has none
      // reads as though the whole node is idle.
      html += '<div class="text-muted text-sm" style="padding:8px 0">'
        + U.escapeHtml(_modelFilter ? I18n.t('activity.none_for_model') : emptyText) + '</div>';
    }
    log.innerHTML = html;
  }

  /// Narrow both event logs to one model, or pass '' to show everything.
  function filterByModel(modelId) {
    _modelFilter = modelId || '';
    _renderSig = {};
    _renderActivityLog();
    _renderNetworkLog();
    var panel = document.getElementById('activity-log');
    if (panel && _modelFilter) {
      // Open the panel if the user had collapsed it — scrolling to a closed
      // panel lands them on a header with nothing under it.
      var body = document.getElementById('activity-body');
      if (body) {
        var header = document.querySelector('[data-collapse="activity-body"]');
        if (header && header.classList.contains('collapsed')) header.click();
      }
      panel.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }
  }

  /// Show one category of Activity ('all', 'requests', 'models', 'downloads',
  /// 'auto' or 'system'); the choice is kept for the next visit.
  function setCategory(id) {
    var known = CATEGORY_CHIPS.some(function(c) { return c.id === id; });
    _categoryFilter = known ? id : 'all';
    try { localStorage.setItem(App.ACTIVITY_FILTER_KEY, _categoryFilter); } catch (e) {}
    _renderVersion++;
    _renderActivityLog();
  }

  /// Show or hide the earlier texts of the row group `gid`.
  function toggleGroup(gid) {
    if (_expanded[gid]) delete _expanded[gid]; else _expanded[gid] = true;
    _renderVersion++;
    _renderActivityLog();
    _renderNetworkLog();
  }

  function _renderActivityLog() { _renderEventLog(_activityEntries, 'activity-log', 'activity-count', I18n.t('activity.none'), true); }
  function _renderNetworkLog() { _renderEventLog(_networkEntries, 'network-log', 'network-log-count', I18n.t('activity.none_network')); }

  // --- Toast System ---
  function showToast(text, type, duration) {
    type = type || 'info';
    duration = duration || 5000;
    var container = document.getElementById('toast-container');
    if (!container) {
      container = document.createElement('div');
      container.id = 'toast-container';
      container.className = 'toast-container';
      document.body.appendChild(container);
    }
    var icons = { success: '\u2713', error: '\u2717', warning: '\u26A0', info: '\u2139' };
    var tmpl = document.getElementById('tmpl-toast');
    if (!tmpl) return;
    var toast = tmpl.content.cloneNode(true).firstElementChild;
    toast.className = 'toast toast-' + type;
    toast.querySelector('.toast-icon').textContent = icons[type] || icons.info;
    toast.querySelector('.toast-text').textContent = text;
    toast.querySelector('.toast-close').addEventListener('click', function() { toast.remove(); });
    container.appendChild(toast);
    requestAnimationFrame(function() { toast.classList.add('toast-show'); });
    var timer = setTimeout(function() {
      toast.classList.remove('toast-show');
      setTimeout(function() { toast.remove(); }, 300);
    }, duration);
    toast.addEventListener('click', function() { clearTimeout(timer); toast.remove(); });
  }

  // --- Update Banner ---
  function showUpdateBanner(data) {
    if (document.getElementById('update-banner')) return;
    var banner = document.createElement('div');
    banner.id = 'update-banner';
    // `top-banner` is what `measureTopBanners` counts, so the header is
    // pushed down instead of covered.
    banner.className = 'update-banner top-banner';
    var text = I18n.t('update.available', { from: data.current_version, to: data.latest_version });
    banner.innerHTML = '<span>' + U.escapeHtml(text) + '</span>';

    // This node cannot replace its own binary. An Install button here fails
    // every time, so say how this node actually updates instead of offering
    // one — and say it for the RIGHT reason. This used to be one sentence
    // about a package manager, which is right for a `.deb` under
    // `ProtectSystem=strict` and useless to someone on a Mac whose binary
    // sits in /Applications, a folder needing administrator rights (reported
    // 2026-09-03). The daemon now sends a stable key plus the folder.
    if (data.self_update_supported === false) {
      var note = document.createElement('span');
      note.className = 'update-banner-note';
      var reasonKeys = {
        packaged: 'update.managed',
        install_dir_not_writable: 'update.blocked_not_writable',
        other: 'update.blocked_other'
      };
      var key = reasonKeys[data.self_update_blocked] || 'update.managed';
      note.textContent = I18n.t(key, { dir: data.install_dir || '' });
      banner.appendChild(note);
      document.body.prepend(banner);
      return;
    }

    // Both buttons end in the same apply, and every way it can end is SAID —
    // a write whose answer is never read reports a refusal as nothing at all
    // (the Download button's copy went quiet on a refused apply, 2026-10-30).
    function sayAndReset(btn, key, resetKey) {
      btn.textContent = I18n.t(key);
      setTimeout(function() { btn.textContent = I18n.t(resetKey); btn.disabled = false; }, 3000);
    }
    async function applyDownloaded(btn) {
      btn.textContent = I18n.t('update.applying');
      var resp = await App.authFetch('/api/admin/update/apply', { method: 'POST' });
      if (!resp.ok) return false;
      // The node now drains in-flight work and restarts itself, so the page
      // is about to lose its connection. Say that rather than "restart it
      // yourself", which is what the old copy said while the button claimed
      // it would restart.
      banner.querySelector('span').textContent = I18n.t('update.restarting', { version: data.latest_version });
      btn.style.display = 'none';
      return true;
    }

    if (data.downloaded) {
      var applyBtn = document.createElement('button');
      applyBtn.textContent = I18n.t('update.apply_restart');
      applyBtn.className = 'update-banner-btn';
      applyBtn.onclick = async function() {
        applyBtn.disabled = true;
        try {
          if (!(await applyDownloaded(applyBtn))) sayAndReset(applyBtn, 'update.failed', 'actions.retry');
        } catch (e) {
          sayAndReset(applyBtn, 'update.error', 'actions.retry');
        }
      };
      banner.appendChild(applyBtn);
    } else {
      var dlBtn = document.createElement('button');
      dlBtn.textContent = I18n.t('update.download_apply');
      dlBtn.className = 'update-banner-btn';
      dlBtn.onclick = async function() {
        dlBtn.disabled = true;
        dlBtn.textContent = I18n.t('update.checking');
        try {
          // `download=1`: this press IS the ask a `notify` node waits for —
          // without it the check stages nothing there, ever.
          var resp = await App.authFetch('/api/admin/update/check?download=1', { method: 'POST' });
          var result = resp.ok ? await resp.json() : null;
          if (result && result.status === 'up_to_date') {
            banner.remove();
            return;
          }
          var ready = result && result.status === 'update_available' && result.info && result.info.downloaded;
          if (ready && (await applyDownloaded(dlBtn))) return;
          sayAndReset(dlBtn, 'update.failed', 'update.download_apply');
        } catch (e) {
          sayAndReset(dlBtn, 'update.error', 'update.download_apply');
        }
      };
      banner.appendChild(dlBtn);
    }
    document.body.prepend(banner);
  }

  // --- WebSocket ---
  function showWsBanner(type, text) {
    var banner = document.getElementById('ws-banner');
    if (!banner) return;
    if (S.wsBannerTimer) { clearTimeout(S.wsBannerTimer); S.wsBannerTimer = null; }
    banner.innerHTML = '<div class="ws-banner-' + U.escapeHtml(type) + '">' + U.escapeHtml(text) + '</div>';
    banner.classList.add('show');
    setDashboardCover(type !== 'connected');
  }

  function hideWsBanner(delay) {
    var banner = document.getElementById('ws-banner');
    if (!banner) return;
    if (S.wsBannerTimer) clearTimeout(S.wsBannerTimer);
    S.wsBannerTimer = setTimeout(function() {
      banner.classList.remove('show');
      setDashboardCover(false);
    }, delay || 0);
  }

  function setDashboardCover(show) {
    var cover = document.getElementById('dashboard-offline-cover');
    if (!cover) return;
    if (show) {
      cover.classList.add('visible');
      var msg = S.wsWasConnected ? I18n.t('connection.reconnecting') : I18n.t('connection.connecting');
      var sub = S.wsWasConnected ? I18n.t('connection.lost') : I18n.t('connection.waiting');
      cover.querySelector('.cover-msg').textContent = msg;
      cover.querySelector('.cover-sub').textContent = sub;
    } else {
      cover.classList.remove('visible');
    }
  }

  // Reconnect backoff. A fixed 3s retry is ~20 attempts/minute, and
  // /api/admin/ws-ticket is deliberately bucketed with the other sensitive
  // endpoints at 5 requests/minute — so a dashboard left open across a daemon
  // restart burned that budget continuously and starved the endpoints sharing
  // it: saving a provider key, rotating the API key, and the auto-updater all
  // returned 429 for as long as the tab stayed open, and could never recover
  // because the retry rate exceeded the refill rate.
  var WS_RETRY_MIN_MS = 3000;
  var WS_RETRY_MAX_MS = 30000;
  var _wsRetryMs = WS_RETRY_MIN_MS;

  function scheduleReconnect() {
    var delay = _wsRetryMs;
    _wsRetryMs = Math.min(_wsRetryMs * 2, WS_RETRY_MAX_MS);
    setTimeout(connectWebSocket, delay);
  }

  async function connectWebSocket() {
    // Guard against stacking parallel reconnects
    if (S.ws && (S.ws.readyState === WebSocket.CONNECTING || S.ws.readyState === WebSocket.OPEN)) return;
    if (!S.wsWasConnected) setDashboardCover(true);
    // Obtain a short-lived single-use ticket (Bearer-authed POST) — the
    // browser can't set an Authorization header on the WS upgrade, so we
    // pass the ticket as ?t=<hex>. The ticket is atomically consumed and
    // expires in 30 seconds server-side.
    var ticket = '';
    try {
      var tr = await App.authFetch('/api/admin/ws-ticket', { method: 'POST' });
      if (tr.ok) {
        var tj = await tr.json();
        ticket = tj && tj.ticket ? tj.ticket : '';
      }
    } catch (_e) {
      // Fall through — WS will be rejected 401 and the reconnect loop
      // will retry, which surfaces the connection-lost banner via the
      // onclose path. Don't log: this fires on every transient network
      // blip and the user-visible banner is the right surface.
    }
    if (!ticket) {
      // Reconnect path will try again after backoff. Don't hard-error the
      // dashboard — stats_update + activity_event just won't arrive.
      scheduleReconnect();
      return;
    }
    var protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    S.ws = new WebSocket(protocol + '//' + window.location.host + '/api/admin/ws?t=' + encodeURIComponent(ticket));

    S.ws.onopen = function() {
      _suppressToasts = true;
      setTimeout(function() { _suppressToasts = false; }, 2000);
      setDashboardCover(false);
      if (typeof NeuralBg !== 'undefined') NeuralBg.setHealth(1.0);
      S.pollTimers.forEach(function(t) { clearInterval(t); });
      S.pollTimers = [];
      if (S.wsWasConnected) {
        showWsBanner('connected', I18n.t('connection.connected'));
        hideWsBanner(2000);
        // Reload ALL data on reconnect, past the polls' debounce.
        App.dashboard.loadInitial({ force: true });
        App.providerHealth.startHealthPolling();
      } else {
        // First connect this page load — clear stale events from previous session
        _activityEntries = [];
        _networkEntries = [];
        _seen = Object.create(null);
        _seenOrder = [];
        _persistActivity();
        _persistNetwork();
        _renderActivityLog();
        _renderNetworkLog();
      }
      S.wsWasConnected = true;
      _wsRetryMs = WS_RETRY_MIN_MS;
      logActivity('\u{1F4E1}', I18n.t('activity.connected'), 'system');
    };

    S.ws.onmessage = function(event) {
      try {
        var msg = JSON.parse(event.data);
        if (msg.type === 'stats_update') {
          // Merge the WS payload into `App.data.cache.stats` so consumers
          // that read the cache (e.g. pool.js maturity-fade check on
          // `peers`, chat empty-state catalog reading `wishlist`,
          // dashboard reads after-load) see the live values. Without
          // this merge, REST-only fields (the /api/admin/stats response
          // body, fetched once by loadStats) were the only thing in
          // the cache and WS-only fields (wishlist, swarm_capacity)
          // were silently missing. Through `acceptPushed`, so a tick also
          // counts as the daemon answering.
          if (App.data) App.data.acceptPushed('stats', msg.data, true);
          // Download activity logging is handled by activity_event messages —
          // stats_update only drives UI progress bars and data refreshes.
          App.dashboard.updateStats(msg.data);
          if (msg.data.acquisitions) App.dashboard.updateAcquisitionProgress(msg.data.acquisitions);
          if (App.autoManageStatus) App.autoManageStatus.updateFromStats(msg.data.acquisitions || []);
          App.dashboard.updateShardsLive(msg.data.acquisitions, msg.data.shard_registry || null, msg.data.peer_downloads || null);
          App.downloads.updateFromWs(msg.data.acquisitions);
          U.updateChatDownloadProgress(msg.data.acquisitions);
          if (msg.data.region_summary && S.activeTab === 'network-map') {
            App.networkMap.updateFromWs(msg.data.region_summary);
          }
          // R111: feed wishlist + capacity into the Swarm tab.
          if (App.swarmTab && typeof App.swarmTab.onStats === 'function') {
            App.swarmTab.onStats(msg.data);
          }
          // R141: re-render the chat empty state so the swarm catalog
          // (Available / Aspirational / Candidate chips) appears the
          // moment fresh stats arrive — without this the empty state
          // is frozen with whatever was cached at first render.
          //
          // The guard used to be session-shaped and so could not see the
          // first render, which is the case the line above describes
          // (report #027). `refreshEmptyState` asks the DOM instead, and
          // no-ops when a conversation is on screen. Still cheap.
          if (S.activeTab === 'chat' && App.chat && App.chat.refreshEmptyState) {
            App.chat.refreshEmptyState();
          }
        } else if (msg.type === 'update_available') {
          showUpdateBanner(msg.data);
        } else if (msg.type === 'peer_list') {
          App.dashboard.renderPeers(App.data.acceptPushed('peers', (msg.data && msg.data.peers) || []));
        } else if (msg.type === 'activity_event') {
          _handleActivityEvent(msg.data || {});
        } else if (msg.type === 'models_changed') {
          // Refresh model list — activity logging is handled by activity_event messages
          if (_modelsChangedTimer) clearTimeout(_modelsChangedTimer);
          _modelsChangedTimer = setTimeout(function() {
            App.data.invalidateDedup('models');
            App.data.invalidateDedup('providers');
            App.models.load();
            App.networkStatus.load();
          }, 1000);
        }
      } catch (e) {}
    };

    S.ws.onclose = function() {
      
      if (typeof NeuralBg !== 'undefined') NeuralBg.setHealth(0.3);
      // The peer list and count stay as they were: the banner says the page
      // lost its node, and blanking them claimed instead that the node had lost
      // its peers — "No other computers connected yet. Share your Swarm
      // Address…", advice about a swarm the page could no longer see (#69).
      if (S.wsWasConnected) {
        showWsBanner('disconnected', I18n.t('errors.connection_lost'));
      }
      startPolling();
      scheduleReconnect();
    };
    S.ws.onerror = function() { S.ws.close(); };
  }

  function startPolling() {
    if (S.pollTimers.length > 0) return;
    S.pollTimers.push(setInterval(function() { App.dashboard.loadInitial(); }, 30000));
  }

  // --- Provider Health ---
  function getHealthInterval() {
    try { var v = parseInt(localStorage.getItem(App.HEALTH_INTERVAL_KEY)); return v > 0 ? v : 30; } catch(e) { return 30; }
  }

  /// Resolves true once the dashboard holds an API key. Waits on the bootstrap
  /// exchange started in init.js rather than sampling it, so a caller running
  /// during page load is not mistaken for an unauthenticated one.
  async function hasCredentials() {
    if (!App.settings) return false;
    if (!App.settings._apiKeyFull && App.settings.ensureApiKey) {
      try { await App.settings.ensureApiKey(); } catch (e) {}
    }
    return !!App.settings._apiKeyFull;
  }

  async function fetchProviderHealth() {
    // Without credentials there is nothing to fetch and every attempt costs a
    // 401. This runs on each WebSocket reconnect, and a page that cannot
    // authenticate reconnects continuously — which turned such a visit into a
    // request storm that rate-limited the endpoint against itself.
    //
    // Await the bootstrap exchange first, exactly as `authFetch` does. Reading
    // `_apiKeyFull` synchronously would skip this call on every NORMAL load too,
    // because on page load the key is still in flight.
    if (!await hasCredentials()) return;
    try {
      var resp = await App.authFetch('/api/admin/provider-health');
      if (!resp.ok) return;
      var data = await resp.json();
      var now = Date.now();
      (data.providers || []).forEach(function(p) {
        S.providerHealth[p.provider] = {
          status: p.status, latency_ms: p.latency_ms,
          detail: p.detail || '', last_checked: now
        };
      });
      App.providerHealth.updateBadges();
      App.networkStatus.load();
    } catch (e) {}
  }

  function startHealthPolling() {
    if (S.healthTimer) clearInterval(S.healthTimer);
    var intervalSec = getHealthInterval();
    if (intervalSec <= 0) return;
    fetchProviderHealth();
    S.healthTimer = setInterval(fetchProviderHealth, intervalSec * 1000);
  }

  // --- Provider Health Badges ---
  // Latency-tier class helpers. Three call sites previously inlined the
  // same 500ms / 2000ms thresholds. Two distinct class systems are in use:
  //   - `dot-ok / dot-slow / dot-down` for the integrated health bar
  //   - `health-fast / health-ok / health-slow` for card + dropdown badges
  // The non-up status mapping diverges across sites and stays inline.
  function _dotLatencyTier(ms) {
    if (ms < 500) return 'dot-ok';
    if (ms < 2000) return 'dot-slow';
    return 'dot-down';
  }
  function _healthLatencyTier(ms) {
    if (ms < 500) return 'health-fast';
    if (ms < 2000) return 'health-ok';
    return 'health-slow';
  }
  // Map a raw backend health status string to a human-readable label
  // for tooltip text. Falls back to the raw status if no translation
  // exists (defensive — new backend states won't render as "undefined").
  function _statusLabel(status) {
    if (status === 'up') return I18n.t('provider.up') || 'OK';
    if (status === 'rate_limited') return I18n.t('provider.rate_limited');
    if (status === 'timeout') return I18n.t('provider.timeout');
    if (status === 'auth_error') return I18n.t('provider.auth_error');
    if (status === 'overloaded') return I18n.t('provider.overloaded');
    if (status === 'down') return I18n.t('provider.down');
    return status;
  }
  App.providerHealth = {
    // Render the integrated provider health bar
    updateHealthBar: function() {
      var bar = document.getElementById('provider-health-bar');
      if (!bar) return;
      var configured = Object.keys(S.providerHealth);

      // Remove old dynamic items (keep #ph-claude-code)
      var oldItems = bar.querySelectorAll('.ph-item.ph-dynamic');
      for (var i = 0; i < oldItems.length; i++) oldItems[i].remove();

      if (configured.length === 0 && bar.querySelector('#ph-claude-code.hidden')) {
        bar.classList.add('hidden');
        return;
      }
      bar.classList.remove('hidden');

      configured.sort().forEach(function(p) {
        var h = S.providerHealth[p];
        var item = document.createElement('div');
        item.className = 'ph-item ph-dynamic';
        var dotClass = 'dot-down';
        var latencyText = '';
        if (h.status === 'up') {
          dotClass = _dotLatencyTier(h.latency_ms);
          latencyText = h.latency_ms + 'ms';
        } else if (h.status === 'rate_limited') { dotClass = 'dot-slow'; latencyText = I18n.t('provider.limited'); }
        else if (h.status === 'timeout') { dotClass = 'dot-down'; latencyText = I18n.t('provider.timeout'); }
        else if (h.status === 'auth_error') { dotClass = 'dot-error'; latencyText = I18n.t('provider.key_invalid'); }
        else { dotClass = 'dot-error'; latencyText = I18n.t('provider.down'); }
        var name = PROVIDER_NAMES[p] || p;
        item.innerHTML =
          '<span class="ph-icon">' + providerIconHtml(p, 14) + '</span>' +
          '<span class="ph-name">' + U.escapeHtml(name) + '</span>' +
          '<span class="ph-dot ' + dotClass + '"></span>' +
          (latencyText ? '<span class="ph-latency">' + U.escapeHtml(latencyText) + '</span>' : '') +
          (typeof isSubscriptionProvider === 'function' && isSubscriptionProvider(p)
            ? '<span class="ph-tag tag-sub">' + I18n.t('dashboard.chip_subscription') + '</span>'
            : '<span class="ph-tag tag-api">' + I18n.t('mode.api') + '</span>');
        item.title = name + ': ' + _statusLabel(h.status) + (h.detail ? ' \u2014 ' + h.detail : '');
        bar.appendChild(item);
      });
    },

    updateBadges: function() {
      App.providerHealth.updateHealthBar();
      // A provider's card shows health per model row (`updateModelBadges`). A
      // card-level badge here looked for a `.model-header` the cards no longer
      // have (they use `.cloud-card-header`) and never appeared, so it is gone.
      Object.keys(S.providerHealth).forEach(function(p) {
        var h = S.providerHealth[p];
        // Dropdown group badge
        var groupEl = document.querySelector('.model-dropdown-group[data-group="' + p + '"]');
        if (!groupEl) return;
        var existingBadge = groupEl.querySelector('.provider-health-badge');
        if (!existingBadge) {
          var ghead = groupEl.querySelector('.model-dropdown-group-header');
          if (!ghead) return;
          existingBadge = document.createElement('span');
          existingBadge.className = 'provider-health-badge';
          ghead.appendChild(existingBadge);
        }
        if (h.status === 'up') {
          existingBadge.className = 'provider-health-badge ' + _healthLatencyTier(h.latency_ms);
          existingBadge.textContent = h.latency_ms + 'ms';
        } else {
          existingBadge.className = 'provider-health-badge health-down';
          existingBadge.textContent = h.status === 'rate_limited' ? I18n.t('provider.limited') : h.status === 'timeout' ? I18n.t('provider.timeout') : I18n.t('provider.down');
        }
      });
    },

    // Callers ask per provider card, so a dashboard load fires one of these per
    // cloud provider — nine providers meant nine POSTs, and the endpoint is
    // deliberately capped tightly because each one makes external API calls. The
    // result was that most of a page load's probes were rejected with 429.
    // Requests are collected for a moment and sent as one batch; every caller
    // benefits without having to know to do this itself.
    _probeQueue: {},
    _probeTimer: null,
    // Until when the node asked us not to probe (its 429's Retry-After).
    _probeHeldUntil: 0,

    probe: function(modelIds) {
      var self = this;
      modelIds.forEach(function(id) { self._probeQueue[id] = true; });
      if (this._probeTimer) return;
      this._probeTimer = setTimeout(function() {
        self._probeTimer = null;
        // Armed before a 429 arrived: wait out the rest of its hold.
        if (Date.now() < self._probeHeldUntil) { self.probe([]); return; }
        var queued = Object.keys(self._probeQueue);
        self._probeQueue = {};
        if (queued.length) self._probeNow(queued);
      }, Math.max(400, this._probeHeldUntil - Date.now()));
    },

    _probeNow: async function(modelIds) {
      if (!await hasCredentials()) return;
      var now = Date.now();
      var toProbe = modelIds.filter(function(id) {
        if (S._modelStatusPending[id]) return false;
        var cached = S.modelStatus[id];
        if (cached && (now - cached.ts) < 60000) return false;
        return true;
      });
      if (toProbe.length === 0) return;
      toProbe = toProbe.slice(0, 20);
      toProbe.forEach(function(id) { S._modelStatusPending[id] = true; });

      var self = this;
      App.authFetch('/api/admin/provider-model-status', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ models: toProbe }),
      }).then(function(resp) {
        if (!resp.ok) {
          // Left pending, these models were never asked about again in this
          // tab: a refusal is an answer about the request, not the models.
          toProbe.forEach(function(id) { delete S._modelStatusPending[id]; });
          if (resp.status === 429) {
            // The node rations these probes (each one calls the provider).
            // Ask again once its Retry-After has passed, not on the next
            // keystroke in the filter box.
            var secs = parseInt(resp.headers.get('retry-after'), 10);
            self._probeHeldUntil = Date.now() + (secs > 0 ? secs : 60) * 1000;
            self.probe(toProbe);
          }
          return;
        }
        return resp.json();
      }).then(function(data) {
        if (!data || !data.models) return;
        var ts = Date.now();
        data.models.forEach(function(m) {
          S.modelStatus[m.model] = { status: m.status, latency_ms: m.latency_ms, ts: ts };
          delete S._modelStatusPending[m.model];
        });
        try { sessionStorage.setItem(App.MODEL_STATUS_KEY, JSON.stringify(S.modelStatus)); } catch (e) {}
        App.providerHealth.updateModelBadges();
      }).catch(function() {
        toProbe.forEach(function(id) { delete S._modelStatusPending[id]; });
      });
    },

    modelBadgeHtml: function(modelId) {
      var s = S.modelStatus[modelId];
      if (!s) return '';
      function badge(cls, title, text) {
        return '<span class="model-status-badge ' + cls + '" title="' + U.escapeHtml(title) + '">' + U.escapeHtml(text) + '</span>';
      }
      if (s.status === 'up') {
        var cls = s.latency_ms < 1000 ? 'health-fast' : s.latency_ms < 3000 ? 'health-ok' : 'health-slow';
        return badge(cls, I18n.t('provider.responded_in', { ms: s.latency_ms }), String(s.latency_ms) + 'ms');
      }
      if (s.status === 'timeout') return badge('health-slow', I18n.t('provider.model_timeout'), I18n.t('provider.slow'));
      if (s.status === 'unavailable') return badge('health-down', I18n.t('provider.model_unavailable'), I18n.t('provider.down'));
      if (s.status === 'not_found') return badge('health-down', I18n.t('provider.model_not_found'), I18n.t('provider.not_available'));
      if (s.status === 'rate_limited') return badge('health-warn', I18n.t('provider.rate_limited'), I18n.t('provider.limited'));
      return badge('health-down', I18n.t('provider.error'), I18n.t('provider.err'));
    },

    updateModelBadges: function() {
      document.querySelectorAll('.cloud-model-row[data-select-cloud]').forEach(function(row) {
        var modelId = row.getAttribute('data-select-cloud');
        var pingEl = row.querySelector('.cloud-model-row-ping');
        if (pingEl) pingEl.innerHTML = App.providerHealth.modelBadgeHtml(modelId);
      });
      document.querySelectorAll('.model-dropdown-item[data-value]').forEach(function(item) {
        var modelId = item.getAttribute('data-value');
        var existing = item.querySelector('.model-status-badge');
        var html = App.providerHealth.modelBadgeHtml(modelId);
        if (html) {
          if (existing) { existing.outerHTML = html; } else { item.insertAdjacentHTML('beforeend', ' ' + html); }
        }
      });
    },

    startHealthPolling: startHealthPolling,
  };

  // Render restored logs from sessionStorage immediately
  if (_activityEntries.length > 0) setTimeout(_renderActivityLog, 0);
  if (_networkEntries.length > 0) setTimeout(_renderNetworkLog, 0);

  // Refresh "ago" timestamps every 30 seconds. Force a full rerender of
  // activity / network logs (the per-event signature skip would otherwise
  // leave the in-row "ago" text stale until the next activity event).
  setInterval(function() {
    _renderSig = {};
    _renderActivityLog();
    _renderNetworkLog();
  }, 30000);

  App.notifications = {
    showToast: showToast,
    showUpdateBanner: showUpdateBanner,
    connectWebSocket: connectWebSocket,
    startPolling: startPolling,
    logActivity: logActivity,
    filterByModel: filterByModel,
    setCategory: setCategory,
    toggleGroup: toggleGroup,
  };
})();
