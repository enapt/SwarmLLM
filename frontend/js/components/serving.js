'use strict';

// =============================================================================
// SwarmLLM — work done for other people (#748)
// The Dashboard's "Working for others" panel and the Performance view's list of
// finished jobs. An owner whose memory was busy saw a counter rise and nothing
// else: this says which model, which part of it, for whom, how far and how fast.
//
// Pulled from /api/admin/serving while one of the two is on screen, never pushed
// on the stats tick: a panel nobody looks at costs nothing.
// =============================================================================

(function () {
  if (!window.App) return;

  var U = App.utils;
  var EVERY_MS = 3000;

  var STATES = {
    loading: ['info', 'serving.state_loading'],
    reading: ['info', 'serving.state_reading'],
    writing: ['ok', 'serving.state_writing'],
    waiting: ['os', 'serving.state_waiting', 'serving.state_waiting_tip'],
  };
  var OUTCOMES = {
    done: ['ok', 'serving.outcome_done'],
    stopped: ['os', 'serving.outcome_stopped', 'serving.outcome_stopped_tip'],
    failed: ['warning', 'serving.outcome_failed'],
  };

  var askedAt = 0;
  var asking = false;

  function _shown(id) {
    var el = document.getElementById(id);
    return el && el.offsetParent !== null ? el : null;
  }

  function _badge(kinds, name) {
    // A word a newer daemon says and this page has none for shows as sent.
    var k = Object.prototype.hasOwnProperty.call(kinds, name) ? kinds[name] : ['os', null];
    var tip = k[2] ? ' title="' + U.escapeHtml(I18n.t(k[2])) + '"' : '';
    return '<span class="badge badge-' + k[0] + '"' + tip + '>'
      + U.escapeHtml(k[1] ? I18n.t(k[1]) : String(name)) + '</span>';
  }

  function _part(job) {
    if (job.part === 'whole') return I18n.t('serving.part_whole');
    if (job.part === 'leads') return I18n.t('serving.part_leads');
    if (job.part === 'picture') return I18n.t('serving.part_picture');
    // Counted from 1, last one included, as a person counts.
    return I18n.t('serving.part_layers', {
      start: job.layer_start + 1, end: job.layer_end, total: job.of_layers,
    });
  }

  function _asker(job) {
    var who = I18n.t('serving.for', { computer: job.computer || I18n.t('serving.unknown_computer') });
    return job.region ? who + ' (' + App.networkMap.countryName(job.region) + ')' : who;
  }

  function _n(v) { return (v || 0).toLocaleString(U.uiLocale()); }

  function _job(job, badge, speedTip, last) {
    var how = [
      U.escapeHtml(_asker(job)),
      U.escapeHtml(U.formatEta(job.elapsed_ms / 1000)),
    ];
    // A whole reply's prompt is counted when it ends: until then the size is
    // unknown, not 0.
    if (job.prompt_tokens || job.reply_tokens) {
      how.push(U.escapeHtml(I18n.t(job.prompt_tokens ? 'serving.tokens' : 'serving.tokens_written', {
        read: _n(job.prompt_tokens), written: _n(job.reply_tokens),
      })));
    }
    if (job.tokens_per_sec) {
      how.push('<span title="' + U.escapeHtml(I18n.t(speedTip)) + '">'
        + U.escapeHtml(U.formatDecimal(job.tokens_per_sec, 1) + ' ' + I18n.t('compare.tok_per_sec')) + '</span>');
    }
    if (last) how.push(U.escapeHtml(last));
    return '<div class="serving-job"><div>' + badge
      + '<strong>' + U.escapeHtml(U.formatModelDisplayName(job.model)) + '</strong> · '
      + U.escapeHtml(_part(job)) + '</div>'
      + '<div class="serving-job-how">' + how.join(' · ') + '</div></div>';
  }

  function _quiet(text) {
    return '<div class="text-muted text-sm">' + U.escapeHtml(text) + '</div>';
  }

  // Only when it changed: a tooltip being read, or text being selected, stays.
  function _put(el, html) {
    if (el && el._servingHtml !== html) {
      el._servingHtml = html;
      el.innerHTML = html;
    }
  }

  function _render(data) {
    var now = data.now || [];
    var recent = data.recent || [];
    var idle = recent.length
      ? I18n.t('serving.idle_last', {
        model: U.formatModelDisplayName(recent[0].model),
        when: U.timeAgo(recent[0].started_at_ms + recent[0].elapsed_ms),
      })
      : I18n.t('serving.idle');
    _put(_shown('serving-now'), now.length ? now.map(function (j) {
      return _job(j, _badge(STATES, j.state), 'serving.speed_now_tip',
        j.memory_mb ? I18n.t('serving.memory', { size: U.formatMB(j.memory_mb) }) : '');
    }).join('') : _quiet(idle));
    _put(_shown('serving-recent'), recent.length ? recent.map(function (j) {
      return _job(j, _badge(OUTCOMES, j.outcome), 'serving.speed_tip',
        U.timeAgo(j.started_at_ms + j.elapsed_ms));
    }).join('') : _quiet(I18n.t('serving.recent_none')));
  }

  function _failed() {
    ['serving-now', 'serving-recent'].forEach(function (id) {
      _put(_shown(id), _quiet(I18n.t('serving.load_failed')));
    });
  }

  function refresh() {
    if (asking || !App.authFetch) return;
    asking = true;
    askedAt = Date.now();
    App.authFetch('/api/admin/serving')
      .then(function (r) { return r.ok ? r.json() : null; })
      .then(function (data) { if (data) _render(data); else _failed(); })
      .catch(_failed)
      .finally(function () { asking = false; });
  }

  App.serving = {
    refresh: refresh,

    /** Called once from init.js. */
    bind: function () {
      var more = document.getElementById('serving-more');
      if (more) more.addEventListener('click', function () { App.swarmTab.openPerformance(); });
      var wasShown = false;
      var lang = I18n.getLang();
      setInterval(function () {
        var shown = !document.hidden && !!(_shown('serving-now') || _shown('serving-recent'));
        // At once when it comes on screen or the language changes, then every
        // few seconds.
        var stale = !wasShown || lang !== I18n.getLang() || Date.now() - askedAt >= EVERY_MS;
        if (shown && stale) {
          lang = I18n.getLang();
          refresh();
        }
        wasShown = shown;
      }, 500);
    },
  };
})();
