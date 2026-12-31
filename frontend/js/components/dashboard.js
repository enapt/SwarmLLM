'use strict';

// ============================================================================
// SwarmLLM — Dashboard Component
// Stats, model cards, peer list, shard grid, acquisition progress
// ============================================================================

(function() {
  // `credit::trust::DEFAULT_TRUST` as a whole percent: the score a peer we
  // have never observed carries. Kept here, not inlined, so the reason the
  // peer table hides this value is findable from the value itself.
  var DEFAULT_TRUST_PCT = 50;
  // Requests run for a computer, none returned, before the peer list tags it
  // "Takes only" — enough that it is not one visit's worth.
  var TAKES_ONLY_AFTER = 10;
  // Round trips measured before the computers table shows their least rather
  // than the last one (`_rttFromMinimum`, #578).
  var RTT_MIN_SAMPLES = 3;

  var S = App.state;
  var U = App.utils;

  // Shard rendering helpers live in App.dashboardShards (dashboard-shards.js).
  // Alias to local names for tight call-site rewrites.
  var DS = App.dashboardShards;
  var _buildProgressBar    = DS.buildProgressBar;
  var _shardState          = DS.shardState;
  var _shardWhereText      = DS.shardWhereText;
  var _buildPieceBar       = DS.buildPieceBar;
  var _buildShardMatrix    = DS.buildShardMatrix;
  var _buildShardDetailBody = DS.buildShardDetailBody;
  var _buildShardViewToggle = DS.buildShardViewToggle;
  var _buildShardLegend = DS.buildShardLegend;
  var _buildCoverageRibbon = DS.buildCoverageRibbon;

  App.dashboard = {
    _lastPeers: [],

    // Swap all expanded model cards' right-column bodies between list and matrix.
    // Called by the delegated click handler on .shard-view-toggle buttons.
    setShardView: function(mode) {
      if (mode !== 'list' && mode !== 'matrix') return;
      S._shardView = mode;
      try { localStorage.setItem(App.SHARD_VIEW_KEY, mode); } catch (e) {}
      var cached = (App.data && App.data.cache && App.data.cache.models) || [];
      var byId = {};
      cached.forEach(function(m) { byId[m.id] = m; });
      document.querySelectorAll('[data-shard-detail]').forEach(function(rightEl) {
        var safeId = rightEl.getAttribute('data-shard-detail');
        var card = rightEl.closest('.model-card');
        var modelId = card ? card.getAttribute('data-model-id') : null;
        var model = modelId ? byId[modelId] : null;
        if (!model) return;
        var body = rightEl.querySelector('.mce-right-body');
        if (body) body.innerHTML = _buildShardDetailBody(model, model.shards || [], safeId);
        // Update toggle active states
        rightEl.querySelectorAll('.shard-view-toggle button').forEach(function(btn) {
          var v = btn.getAttribute('data-shard-view');
          if (v === mode) btn.classList.add('active'); else btn.classList.remove('active');
        });
        // Re-draw the plan overlay — its anchors changed (rows ↔ columns)
        // with the view switch.
        if (card) {
          requestAnimationFrame(function() {
            App.dashboard._applyPipelinePlan(card);
          });
        }
      });
    },

    // Inline shard-row action dispatcher. Maps each data-shard-act value to its
    // existing per-shard API endpoint. Replaces the old shard-menu.js popup flow.
    shardRowAction: function(action, modelId, shardIndex, rowEl) {
      var url = U.modelApiUrl(modelId, 'shards', shardIndex);
      var rowReload = function() { App.models.load(); };

      if (action === 'toggle-lock') {
        var wasLocked = rowEl && rowEl.getAttribute('data-shard-locked') === '1';
        var newLocked = !wasLocked;
        App.authFetch(url + '/lock', {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ locked: newLocked }),
        }).then(function(resp) {
          if (resp.ok) {
            App.notifications.showToast(I18n.t(newLocked ? 'shard.locked' : 'shard.unlocked', { idx: shardIndex + 1 }), 'success');
            rowReload();
          } else {
            U.getApiErrorMessage(resp, I18n.t('shard.lock_failed')).then(function(msg) { App.notifications.showToast(msg, 'error'); });
          }
        }).catch(function(err) {
          App.notifications.showToast(I18n.t('shard.lock_error', { error: U.failureText(err) }), 'error');
        });
        return;
      }

      if (action === 'expand') {
        App.dashboard.toggleShardRowExpand(rowEl);
        return;
      }

      if (action === 'load') {
        App.authFetch(url + '/load', { method: 'POST' }).then(function(resp) {
          return resp.ok
            ? App.notifications.showToast(I18n.t('shard.loading', { idx: shardIndex + 1 }), 'success')
            : U.getApiErrorMessage(resp, I18n.t('shard.load_failed')).then(function(msg) { App.notifications.showToast(msg, 'error'); });
        }).then(rowReload).catch(function(err) {
          App.notifications.showToast(I18n.t('shard.load_error', { error: U.failureText(err) }), 'error');
        });
        return;
      }

      if (action === 'unload') {
        if (!confirm(I18n.t('shard.confirm_unload', { idx: shardIndex + 1 }))) return;
        App.authFetch(url + '/unload', { method: 'POST' }).then(function(resp) {
          if (resp.ok) {
            var name = U.formatModelDisplayName(modelId);
            App.notifications.showToast(I18n.t('shard.unloaded', { idx: shardIndex + 1, model: name }), 'success');
            rowReload();
          } else {
            U.getApiErrorMessage(resp, I18n.t('shard.unload_failed')).then(function(msg) { App.notifications.showToast(msg, 'error'); });
          }
        }).catch(function(err) {
          App.notifications.showToast(I18n.t('shard.unload_error', { error: U.failureText(err) }), 'error');
        });
        return;
      }

      if (action === 'delete') {
        if (!confirm(I18n.t('actions.confirm_remove_shard', { index: shardIndex + 1, model: modelId }))) return;
        App.authFetch(url, { method: 'DELETE' }).then(function(resp) {
          if (resp.ok) {
            App.ui.showBanner('success', I18n.t('shard.removed', { idx: shardIndex + 1 }));
            rowReload();
          } else {
            U.getApiErrorMessage(resp, I18n.t('shard.remove_failed')).then(function(msg) { App.ui.showBanner('error', msg); });
          }
        }).catch(function(err) {
          App.ui.showBanner('error', I18n.t('shard.remove_error', { error: U.failureText(err) }));
        });
        return;
      }

      if (action === 'cancel') {
        App.models.cancelDownload(modelId);
        return;
      }

      if (action === 'download') {
        // An error reply is JSON too: it has no `status`, so it lands in the
        // last branch, which reads its `error`.
        App.authFetch(url + '/download', { method: 'POST' }).then(function(resp) {
          return resp.json();
        }).then(function(data) {
          if (data.status === 'downloading') {
            App.ui.showBanner('success', I18n.t('shard.downloading_from', {
              idx: shardIndex + 1,
              source: data.source === 'p2p' ? I18n.t('shard.source_peer', { id: data.peer || '' }) : I18n.t('shard.source_peers'),
            }));
            rowReload();
          } else if (data.status === 'use_hf') {
            // Returned, so a failure to reach the node lands in the `.catch`
            // below with a banner rather than as an unhandled rejection.
            return App.hf.downloadShards({ repo_id: data.repo_id, filename: data.filename, shards: [shardIndex], model_id: modelId }).then(function(r) {
              if (r.ok) {
                App.ui.showBanner('success', I18n.t('shard.downloading_hf', { idx: shardIndex + 1 }));
                rowReload();
              } else {
                App.ui.showBanner('error', r.errorMsg || I18n.t('shard.hf_download_failed'));
              }
            });
          } else if (data.status === 'already_local') {
            App.ui.showBanner('info', I18n.t('shard.already_local', { idx: shardIndex + 1 }));
          } else {
            App.ui.showBanner('error', U.extractErrorMessage(data, I18n.t('shard.download_unavailable')));
          }
        }).catch(function(err) {
          App.ui.showBanner('error', I18n.t('shard.download_failed', { error: U.failureText(err) }));
        });
        return;
      }
    },

    // Accordion expand/collapse. Only one row per model expanded at a time.
    toggleShardRowExpand: function(rowEl) {
      if (!rowEl) return;
      var isExpanded = rowEl.classList.contains('expanded');
      var list = rowEl.parentElement;
      if (list) {
        list.querySelectorAll('.shard-row.expanded').forEach(function(other) {
          if (other !== rowEl) {
            other.classList.remove('expanded');
            var panel = other.querySelector('.shard-row-expanded-panel');
            if (panel) panel.remove();
          }
        });
      }
      if (isExpanded) {
        rowEl.classList.remove('expanded');
        var ep = rowEl.querySelector('.shard-row-expanded-panel');
        if (ep) ep.remove();
        return;
      }
      // Build detail panel using cached model data
      var modelId = rowEl.getAttribute('data-shard-model');
      var idx = parseInt(rowEl.getAttribute('data-shard-index'), 10);
      var model = U.cachedModel(modelId);
      if (!model) return;
      var shard = (model.shards || []).find(function(s) { return s.index === idx; });
      if (!shard) return;

      var state = _shardState(shard);
      var holders = shard.holder_ids || [];
      var holdersHtml = holders.length === 0
        ? '<span class="text-muted">' + U.escapeHtml(I18n.t('shard.row.no_other_holders')) + '</span>'
        : holders.slice(0, 16).map(function(pid) {
            var short = pid.length > 12 ? pid.substring(0, 12) : pid;
            return '<span class="srep-holder-chip"><span class="srep-holder-swatch" style="background:' + U.peerColor(pid) + '"></span>' + U.escapeHtml(short) + '</span>';
          }).join('');

      var destructive = [];
      if (state === 'disk') destructive.push('<button data-shard-act="load">' + U.escapeHtml(I18n.t('shard.row.action_load')) + '</button>');
      if (state === 'vram') destructive.push('<button data-shard-act="unload">' + U.escapeHtml(I18n.t('shard.row.action_unload')) + '</button>');
      if (state === 'peer' || state === 'missing' || state === 'gossip') destructive.push('<button data-shard-act="download">' + U.escapeHtml(I18n.t('shard.download')) + '</button>');
      if (shard.local) destructive.push('<button class="danger" data-shard-act="delete">' + U.escapeHtml(I18n.t('shard.row.action_delete')) + '</button>');

      var panelHtml = '<div class="shard-row-expanded-panel">' +
        '<div class="srep-section">' +
          '<div class="srep-section-label">' + U.escapeHtml(I18n.t('shard.row.holders_title')) + '</div>' +
          '<div class="srep-holders">' + holdersHtml + '</div>' +
        '</div>' +
        (shard.size_bytes ? '<div class="srep-section"><span class="srep-section-label">' + U.escapeHtml(I18n.t('shard.row.size_label')) + '</span> ' + U.formatBytes(shard.size_bytes) + '</div>' : '') +
        '<div class="srep-destructive">' + destructive.join('') + '</div>' +
        '</div>';
      rowEl.insertAdjacentHTML('beforeend', panelHtml);
      rowEl.classList.add('expanded');
    },

    expandMatrixAllPeers: function(safeId) {
      var mx = document.querySelector('[data-shard-matrix="' + U.cssSafeAttr(safeId) + '"]');
      if (!mx) return;
      var card = mx.closest('.model-card');
      var modelId = card ? card.getAttribute('data-model-id') : null;
      var model = U.cachedModel(modelId);
      if (!model) return;
      var body = mx.parentElement;
      if (body) body.innerHTML = _buildShardMatrix(model, model.shards || [], safeId, true);
    },

    _setGauge: function(id, pct) {
      var el = document.getElementById(id);
      if (!el) return;
      var p = Math.max(0, Math.min(100, pct || 0));
      el.style.setProperty('--pct', p.toFixed(1));
      el.setAttribute('data-pct', Math.round(p));
      el.classList.remove('gauge-warn', 'gauge-crit');
      if (p > 90) el.classList.add('gauge-crit');
      else if (p > 70) el.classList.add('gauge-warn');
    },
    // What SwarmLLM holds of the memory its work uses, then the level the
    // owner set, in Settings' own word. The bar is what is IN USE; the level
    // is a ceiling. It used to name the use in the level's words ("6% RAM ·
    // minimal" on a node set to maximum) over Min/Mod/Max ticks at 25/50/75%,
    // which matched no limit any level sets (field report 2026-12-18).
    _updateContribution: function(pct, memKind) {
      var el = document.getElementById('contribution-pct');
      if (!el) return;
      var memLabel = memKind === 'vram' ? I18n.t('hw.vram') : I18n.t('hw.ram');
      var text = I18n.t('dashboard.contribution_in_use', { pct: pct.toFixed(0), memory: memLabel });
      var cfg = App.data && App.data.cache && App.data.cache.config;
      var level = cfg && cfg.contribution;
      if (level === 'minimal' || level === 'moderate' || level === 'maximum') {
        text += ' · ' + I18n.t('dashboard.contribution_set_to', { level: I18n.t('setup.contrib_' + level) });
      } else if (App.data && App.data.loadConfig) {
        App.data.loadConfig().catch(function() {});
      }
      el.textContent = text;
    },

    _applyPipelinePlan: function(card) {
      if (!card) return;
      var modelId = card.getAttribute('data-model-id');
      if (!modelId) return;
      var matrix = card.querySelector('[data-shard-matrix]');
      if (!matrix) return;
      var table = matrix.querySelector('table');
      var svg = matrix.querySelector('.shard-matrix-path');
      if (!table || !svg) return;
      // Clear previous plan state
      matrix.removeAttribute('data-has-plan');
      matrix.querySelectorAll('.planned-cell').forEach(function(el) { el.classList.remove('planned-cell'); });
      matrix.querySelectorAll('.planned-row').forEach(function(el) { el.classList.remove('planned-row'); });
      matrix.querySelectorAll('.shard-matrix-noroute').forEach(function(el) { el.remove(); });
      svg.innerHTML = '';

      App.data.loadPipelinePlan(modelId)
        .then(function(plan) {
          // "No route right now" is an ANSWER, and the daemon sends the reason
          // with it. Drawing nothing was indistinguishable from the fetch
          // having failed, and on a node with few peers — every new one — that
          // is what most model cards showed.
          if (plan && plan.routable === false && plan.reason) {
            App.dashboard._showNoRouteReason(matrix, plan.reason);
            return;
          }
          if (!plan || !plan.segments || plan.segments.length === 0) return;
          // Cache plan on the matrix so resize-driven redraws can reuse it
          // without re-fetching from the server.
          matrix._pipelinePlan = plan;
          // Retry on rAF until the table has real dimensions. On initial card
          // expand the fetch can resolve before layout settles; without this
          // the line stays invisible until the user toggles views.
          var attempts = 0;
          var tryDraw = function() {
            if (!matrix.isConnected) return;
            var tbl = matrix.querySelector('table');
            if (tbl && tbl.clientWidth > 0 && tbl.clientHeight > 0) {
              App.dashboard._drawPipelinePath(matrix);
              return;
            }
            if (++attempts < 30) requestAnimationFrame(tryDraw);
          };
          tryDraw();
          // Redraw on later layout changes (peers-list expand, window resize).
          if (!matrix._pipelineRO && typeof ResizeObserver !== 'undefined') {
            var ro = new ResizeObserver(function() { App.dashboard._drawPipelinePath(matrix); });
            ro.observe(table);
            matrix._pipelineRO = ro;
          }
          // Also redraw when the matrix itself becomes visible (display:none →
          // block on view switch). ResizeObserver misses this transition on
          // some browsers when the node is inserted already hidden.
          if (!matrix._pipelineIO && typeof IntersectionObserver !== 'undefined') {
            var io = new IntersectionObserver(function(entries) {
              entries.forEach(function(e) {
                if (e.isIntersecting) App.dashboard._drawPipelinePath(matrix);
              });
            });
            io.observe(matrix);
            matrix._pipelineIO = io;
          }
        })
        .catch(function() { /* quiet: the fetch itself failed (node unreachable) */ });
    },

    // Say why the route line is missing, in the reader's own language.
    //
    // The daemon sends the same `message` / `hint` / `hint_key` a real request
    // for this model would have been given, so this reuses
    // `U.extractErrorMessage` rather than composing a second explanation of the
    // same condition. The HINT is what a person can act on ("download the parts
    // yourself from the Models tab"); the message names the model id and is
    // English, so it is only the fallback when a hint key is missing.
    _showNoRouteReason: function(matrix, reason) {
      if (!matrix || !reason) return;
      var text = U.translatedHint(reason.hint_key) || U.extractErrorMessage({ error: reason }, '');
      if (!text) return;
      var el = document.createElement('div');
      el.className = 'shard-matrix-empty shard-matrix-noroute';
      el.textContent = text;
      matrix.appendChild(el);
    },

    _drawPipelinePath: function(matrix) {
      if (!matrix) return;
      var plan = matrix._pipelinePlan;
      var table = matrix.querySelector('table');
      var svg = matrix.querySelector('.shard-matrix-path');
      if (!plan || !table || !svg) return;
      if (table.clientWidth === 0 || table.clientHeight === 0) return;
      svg.innerHTML = '';
      // Reset row highlights from any previous draw.
      matrix.querySelectorAll('.planned-cell').forEach(function(el) {
        el.classList.remove('planned-cell');
        el.removeAttribute('data-plan-order');
      });
      matrix.querySelectorAll('tbody tr').forEach(function(tr) {
        tr.classList.remove('planned-row');
        tr.classList.add('unplanned-row');
      });
      matrix.setAttribute('data-has-plan', '1');

      var localId = plan.local_node_id;
      var U = App.utils;
      var points = [];
      var tblRect = table.getBoundingClientRect();
      plan.segments.forEach(function(seg, i) {
            var peerId = seg.node_id;
            var row = peerId === localId
              ? matrix.querySelector('tr.srm-row-self')
              : matrix.querySelector('tr.srm-row-peer[data-peer-id="' + U.cssSafeAttr(peerId) + '"]');
            if (!row) return;
            row.classList.remove('unplanned-row');
            row.classList.add('planned-row');
            // Mark every cell this segment covers (a peer may serve multiple
            // contiguous shards as one segment).
            var indices = (seg.shard_indices && seg.shard_indices.length)
              ? seg.shard_indices.slice().sort(function(a, b) { return a - b; })
              : [seg.shard_index];
            var segCells = [];
            indices.forEach(function(idx) {
              var td = row.querySelector('td[data-shard-col="' + idx + '"]');
              if (!td) return;
              td.classList.add('planned-cell');
              segCells.push(td);
            });
            if (segCells.length === 0) return;
            // Route the polyline along the chosen cells: enter at the first,
            // traverse to the last. The hop label sits on the first cell.
            segCells[0].setAttribute('data-plan-order', String(i + 1));
            segCells.forEach(function(td, k) {
              var r = td.getBoundingClientRect();
              points.push({
                x: (r.left + r.width / 2) - tblRect.left,
                y: (r.top + r.height / 2) - tblRect.top,
                local: seg.is_local,
                anchor: k === 0,
                label: k === 0 ? String(i + 1) : '',
              });
            });
          });
          if (points.length < 1) return;

          var w = table.clientWidth;
          var h = table.clientHeight;
          svg.setAttribute('viewBox', '0 0 ' + w + ' ' + h);
          svg.setAttribute('width', w);
          svg.setAttribute('height', h);
          var ns = 'http://www.w3.org/2000/svg';
          var d = points.map(function(p, i) { return (i === 0 ? 'M' : 'L') + p.x + ' ' + p.y; }).join(' ');
          var path = document.createElementNS(ns, 'path');
          path.setAttribute('d', d);
          path.setAttribute('class', 'shard-matrix-path-line');
          svg.appendChild(path);
          // Draw a dot on every cell along the path so the traversal is
          // visible end-to-end. Number only the segment anchors (1, 2, 3...).
          points.forEach(function(p) {
            var c = document.createElementNS(ns, 'circle');
            c.setAttribute('cx', p.x);
            c.setAttribute('cy', p.y);
            c.setAttribute('r', p.anchor ? '6' : '3');
            c.setAttribute('class', 'shard-matrix-path-dot' + (p.local ? ' local' : '') + (p.anchor ? ' anchor' : ''));
            svg.appendChild(c);
            if (p.label) {
              var t = document.createElementNS(ns, 'text');
              t.setAttribute('x', p.x);
              t.setAttribute('y', p.y + 3);
              t.setAttribute('class', 'shard-matrix-path-label');
              t.textContent = p.label;
              svg.appendChild(t);
            }
          });
    },
    // `opts.force`: a reload asked for after a write (a removal, a cancel, a
    // finished download, saved settings). The 5-second debounce is for the
    // polls; it used to swallow these too, so the page showed the old state
    // until the next 30-second poll. A forced call during a load runs once
    // after it rather than being dropped (a trailing call, as lodash's
    // `debounce` keeps one).
    loadInitial: async function(opts) {
      var force = !!(opts && opts.force);
      if (App.dashboard._loading) {
        if (force) App.dashboard._reloadAfter = true;
        return;
      }
      var now = Date.now();
      if (!force && now - (App.dashboard._lastLoadTime || 0) < 5000) return;
      App.dashboard._loading = true;
      App.dashboard._lastLoadTime = now;
      // `finally`, not a reset on each exit: a throw in any renderer below
      // used to leave `_loading` set, and every later poll returned at the
      // top without a word — the dashboard froze until a reload.
      try {
        await App.dashboard._loadInitialOnce();
      } finally {
        App.dashboard._loading = false;
        if (App.dashboard._reloadAfter) {
          App.dashboard._reloadAfter = false;
          App.dashboard.loadInitial({ force: true });
        }
      }
    },

    _loadInitialOnce: async function() {
      var statsResult;
      try {
        var results = await Promise.all([App.data.loadStats(), App.models.load()]);
        statsResult = results[0];
      } catch (e) {
        App.ui.showBanner('error', I18n.t('errors.server_unreachable'));
        return;
      }

      // `loadStats` answers a failed load with the last stats it had, so the
      // page keeps them — and says it could not refresh them.
      if (statsResult.stats) App.dashboard.updateFull(statsResult.stats);
      if (!App.data.loadReachedDaemon('stats')) {
        App.ui.showBanner('error', I18n.t('errors.server_unreachable'));
      }

      // The Settings form is NOT populated from here. `App.settings.load()`
      // owns it and runs on every open, so this was a second writer of the
      // same four fields — and `loadInitial` is on a 30-second poll
      // (notifications.js), so it ran while the panel was open and in use.
      // Measured on a dev node: drag Max Disk from 120 GB to 300 GB, wait for
      // one poll, and the slider is back at 120 GB with nothing said. Every
      // settings change not saved within thirty seconds was silently thrown
      // away, which reads to the user as a setting that will not stick.

      App.downloads.load();
      App.dashboard.loadNetworkData();
      App.networkCode.load();
    },

    // What this computer's upload since its start carried (#578 (3)): parts
    // of models for other computers, questions and answers, and the news
    // computers gossip, out of the same total the tile shows. "The rest" is
    // the remainder, named as one: finding computers, relaying for others and
    // the framing and encryption around every message (gossip's own figure is
    // its messages' lengths, a floor). Null when the daemon sent no categories
    // or nothing has been sent, so the hover never shows a breakdown of zero.
    _uploadBreakdown: function(traffic) {
      var total = traffic.out_bytes || 0;
      var parts = traffic.shard_served_bytes;
      var inference = traffic.inference_out_bytes;
      if (!total || typeof parts !== 'number' || typeof inference !== 'number') return null;
      var gossip = typeof traffic.gossip_sent_bytes === 'number' ? traffic.gossip_sent_bytes : 0;
      var counted = App.dashboard._countedBytes;
      return I18n.t('hw.network_sent_breakdown', {
        parts: counted(parts),
        inference: counted(inference),
        gossip: counted(gossip),
        rest: counted(Math.max(0, total - parts - inference - gossip))
      });
    },

    // An amount this node COUNTED: zero is "0 KB". `formatBytes` shows a dash
    // for zero, its sign for a size nobody knows, which in a sentence read
    // "— in model parts" and "— passed on so far".
    _countedBytes: function(bytes) {
      return bytes > 0 ? U.formatBytes(bytes) : '0 KB';
    },

    // The hardware panel, rendered from whichever payload carried it.
    //
    // Extracted so the 2-second live tick can render it too. It used to
    // live inside `updateFull`, which only runs on an explicit REST fetch,
    // so every other figure on the dashboard updated live and this panel
    // sat still until something happened to refetch (report #016).
    _renderHardware: function(hw, traffic) {
      if (!hw) return;
        S._gpuInference = !!hw.gpu_inference;
        if (App.settings && App.settings.renderHwModeNote) {
          App.settings.renderHwModeNote(document.getElementById('hw-mode-note'), S._gpuInference);
        }
        var gpuEl = document.getElementById('node-gpu');
        var gpuBadge = document.getElementById('node-gpu-badge');
        if (hw.gpu_name) {
          gpuEl.textContent = hw.gpu_name;
          if (gpuBadge) {
            if (hw.gpu_inference) {
              var backendLabel = hw.inference_backend || 'GPU';
              gpuBadge.textContent = I18n.t('hw.gpu_mode_label', { backend: backendLabel });
              gpuBadge.className = 'node-mode-badge node-mode-badge-interactive node-mode-gpu';
              gpuBadge.removeAttribute('title');
            } else {
              gpuBadge.textContent = I18n.t('hw.mode_cpu');
              gpuBadge.className = 'node-mode-badge node-mode-badge-interactive node-mode-cpu';
              // The card is here and unused, and "CPU mode" alone does not say
              // why. When the reason is that this build has no way to drive it,
              // say so — otherwise the owner is left to conclude their card is
              // broken or their settings wrong. Same distinction as the "None"
              // case below (report #019); the difference is only that here we
              // can see the card.
              if (hw.gpu_backend_in_build === false) {
                gpuBadge.title = I18n.t('hw.no_gpu_backend_tip');
              } else {
                gpuBadge.removeAttribute('title');
              }
            }
          }
          if (hw.gpu_vram_mb) {
            // `null` is a reading that failed: nvidia-smi gives up after 10 s
            // and answers nothing while the driver resets the card. The node
            // reports that as unknown, and it stays unknown here — `|| 0`
            // drew "0 MB … (measured live)" through a reset.
            var vramKnown = hw.gpu_vram_used_mb != null;
            var vramUsed = vramKnown ? hw.gpu_vram_used_mb : 0;
            var vramUsedText = vramKnown ? U.formatMB(vramUsed) : '—';
            var vramTotal = hw.gpu_vram_mb;
            var vramEl = document.getElementById('node-vram');

            var vramLabel = document.getElementById('vram-label');
            // The VRAM gauge always shows the card, whether or not inference is
            // bound to it. What the card is doing is a separate question from
            // what this node is contributing, which is decided once below.
            App.dashboard._setGauge('vram-gauge', vramTotal > 0 ? (vramUsed / vramTotal * 100) : 0);
            if (hw.gpu_inference) {
              if (vramLabel) vramLabel.textContent = I18n.t('hw.vram');
              // ALWAYS show live VRAM (hw.gpu_vram_used_mb, read from
              // nvidia-smi by the backend) as the primary number and as the
              // gauge input.
              //
              // This used to display the SUM of every loaded model's
              // estimated_vram_mb instead, whenever any model was "loaded".
              // That estimate is derived from model size, not from the device,
              // and it only got a clarifying tooltip when real usage EXCEEDED
              // it. In the other direction it was silently wrong: the
              // 2026-07-21 report had 5 loaded models estimating ~5.3 GB
              // rendering as "5.3 GB / 5.7 GB — 93% VRAM" on a red gauge while
              // nvidia-smi and the API agreed the real figure was ~1 GB (17%).
              // An idle machine looked like it was about to OOM, and the
              // reporter spent time chasing it as a sixth bug.
              var activeVramMb = 0;
              if (App.data.cache.models && App.data.cache.models.length) {
                App.data.cache.models.forEach(function(m) {
                  if (m.status === 'loaded' && m.estimated_vram_mb) activeVramMb += m.estimated_vram_mb;
                });
              }
              vramEl.textContent = vramUsedText + ' / ' + U.formatMB(vramTotal);
              // The committed estimate is still worth surfacing — it's what
              // auto-manage budgets against — but only ever as clearly
              // labelled secondary context, never as the headline figure.
              if (!vramKnown) {
                vramEl.removeAttribute('title');
              } else if (activeVramMb > 0) {
                vramEl.title = I18n.t('hw.vram_live_tip', {
                  used: U.formatMB(vramUsed),
                  committed: U.formatMB(activeVramMb)
                });
              } else {
                vramEl.title = I18n.t('hw.vram_live_only_tip', { used: U.formatMB(vramUsed) });
              }
            } else {
              // The card is present but not running our models: what is on it
              // is every other program's (nvidia-smi `memory.used`).
              if (vramLabel) vramLabel.textContent = I18n.t('hw.vram_idle');
              vramEl.textContent = vramUsedText + ' / ' + U.formatMB(vramTotal);
              vramEl.title = I18n.t('hw.vram_idle_tip');
            }
          }
        } else {
          // No card was DETECTED — which is two different facts, and saying
          // the wrong one misinforms the person who can least check it. With
          // no GPU backend compiled into this build there is nothing that
          // could have detected a card, so "None" would be a claim about
          // hardware made by a binary that never looked. The Mac artifact
          // ships neither backend, so every Apple machine read "None / CPU
          // only" while its GPU sat there, real and simply unaddressed
          // (report #019).
          var backendCanSeeAGpu = hw.gpu_backend_in_build !== false;
          // A Mac with an Apple chip: no backend drives a card there, its
          // graphics read prompts, and a model worker says when they do not.
          var isAppleChip = !backendCanSeeAGpu && hw.unified_memory;
          var macReads = isAppleChip && (hw.mac_graphics || {}).state !== 'off';
          if (isAppleChip) {
            gpuEl.textContent = I18n.t(macReads ? 'hw.mac_graphics' : 'hw.mode_cpu_only');
            gpuEl.title = I18n.t(macReads ? 'hw.mac_graphics_tip' : 'hw.mac_graphics_off_tip');
          } else {
            gpuEl.textContent = backendCanSeeAGpu
              ? I18n.t('hw.none')
              : I18n.t('hw.no_gpu_backend');
            gpuEl.title = backendCanSeeAGpu ? '' : I18n.t('hw.no_gpu_backend_tip');
          }
          if (gpuBadge) {
            gpuBadge.textContent = I18n.t(macReads ? 'hw.mode_cpu' : 'hw.mode_cpu_only');
            gpuBadge.className = 'node-mode-badge node-mode-badge-interactive node-mode-cpu';
            gpuBadge.removeAttribute('title');
          }
          // On unified memory there is no second pool to report. An em dash
          // reads as "unknown"; the truth is that the figure in the other
          // card already covers this one.
          var vramCell = document.getElementById('node-vram');
          if (hw.unified_memory) {
            vramCell.textContent = I18n.t('hw.unified_memory');
            vramCell.title = I18n.t('hw.unified_memory_tip');
          } else {
            vramCell.textContent = '\u2014';
            vramCell.title = '';
          }
        }

        // ── Your contribution ─────────────────────────────────────────────
        // ONE decision, taken after the readouts above rather than inside
        // them. It used to be made in two of the three display branches, and
        // the branch it was missing from is the one a machine with no
        // graphics card takes — so a processor-only node, the hardware this
        // project explicitly supports, showed a flat 0% however hard it was
        // working, and `_updateContribution` was never called at all
        // (report #011).
        //
        // The bar tracks whichever memory the work actually uses: the card
        // when inference is bound to it, otherwise everything SwarmLLM has
        // resident — daemon plus its model workers — against total RAM.
        var contribPct = 0;
        var contribKind = 'ram';
        if (hw.gpu_inference && hw.gpu_vram_mb) {
          contribKind = 'vram';
          contribPct = (hw.gpu_vram_used_mb || 0) / hw.gpu_vram_mb * 100;
        } else if (hw.total_ram_mb > 0) {
          contribPct = (hw.process_rss_mb || 0) / hw.total_ram_mb * 100;
        }
        contribPct = Math.max(0, Math.min(100, contribPct));
        var contribBar = document.getElementById('vram-bar');
        if (contribBar) {
          contribBar.style.width = contribPct.toFixed(1) + '%';
          contribBar.className = U.resourceBarClass(contribPct, 'cyan');
        }
        App.dashboard._updateContribution(contribPct, contribKind);
        document.getElementById('node-cpu').textContent = hw.cpu_name ? hw.cpu_name + ' ' + I18n.t('hw.cores', { cores: hw.cpu_cores }) : I18n.t('hw.unknown_cpu');

        if (hw.total_ram_mb) {
          document.getElementById('ram-total').textContent = '/ ' + U.formatMB(hw.total_ram_mb);
          // Show per-process RSS (this node's actual memory) rather than system-wide
          var processRss = hw.process_rss_mb || 0;
          var ramUsed = processRss > 0 ? processRss : (hw.used_ram_mb || 0);
          var ramEl = document.getElementById('ram-used');
          ramEl.textContent = U.formatMB(ramUsed);
          if (processRss > 0) {
            // Name the two parts. This figure is the daemon PLUS every model
            // worker; until report #011 it was the daemon alone, so anyone who
            // remembers the old number needs to see where the rest came from.
            var ramLines = [U.formatMB(processRss)];
            if (hw.worker_count) {
              ramLines.push(I18n.t('hw.ram_split', {
                count: hw.worker_count,
                daemon: U.formatMB(hw.daemon_rss_mb || 0),
                workers: U.formatMB(hw.worker_rss_mb || 0)
              }));
            }
            ramLines.push(I18n.t(S._gpuInference ? 'hw.ram_tip_gpu' : 'hw.ram_tip_cpu'));
            ramLines.push(U.formatMB(hw.used_ram_mb || 0) + ' / ' + U.formatMB(hw.total_ram_mb));
            ramEl.title = ramLines.join('\n\n');
          }
          var ramPct = hw.total_ram_mb > 0 ? (ramUsed / hw.total_ram_mb * 100) : 0;
          document.getElementById('ram-bar').style.width = ramPct.toFixed(1) + '%';
          document.getElementById('ram-bar').className = U.resourceBarClass(ramPct, 'green');
          App.dashboard._setGauge('ram-gauge', ramPct);
        }
        // What this node is sending and receiving. Absent until the daemon has
        // taken two readings — the tile stays hidden rather than showing a zero
        // that would be read as "SwarmLLM is not the thing using my
        // connection" when the truth is that nothing has been measured.
        var netCell = document.getElementById('hw-device-network');
        if (netCell) {
          if (traffic) {
            netCell.hidden = false;
            var rateEl = document.getElementById('net-rate');
            var totalEl = document.getElementById('net-total');
            if (rateEl) {
              rateEl.textContent = (traffic.out_bytes_per_sec === null || traffic.out_bytes_per_sec === undefined)
                ? I18n.t('hw.network_measuring')
                : '\u2191' + U.formatBitrate(traffic.out_bytes_per_sec) + '  \u2193' + U.formatBitrate(traffic.in_bytes_per_sec);
            }
            if (totalEl) {
              totalEl.textContent = '\u2191' + U.formatBytes(traffic.out_bytes || 0) +
                '  \u2193' + U.formatBytes(traffic.in_bytes || 0);
            }
            // Some of that may be other people's traffic passing through. This
            // node starts donating upload the moment it becomes reachable from
            // the internet, and until now nothing said so anywhere a person
            // looks \u2014 an operator found out months later from their own logs.
            var tip = I18n.t('hw.network_tip');
            var sentTo = App.dashboard._uploadBreakdown(traffic);
            if (sentTo) tip += '\n\n' + sentTo;
            var relayEl = document.getElementById('net-relaying');
            if (relayEl) {
              relayEl.hidden = !traffic.relaying_for_others;
              if (traffic.relaying_for_others) {
                relayEl.textContent = I18n.t('hw.network_relaying_badge');
                tip += '\n\n' + I18n.t('hw.network_relaying_tip')
                  .replace('{bytes}', App.dashboard._countedBytes(traffic.relay_bytes_forwarded || 0));
              }
            }
            netCell.setAttribute('data-tooltip', tip);
          } else {
            netCell.hidden = true;
          }
        }

        if (hw.total_disk_mb) {
          document.getElementById('disk-total').textContent = '/ ' + U.formatMB(hw.total_disk_mb);
          var diskUsed = hw.used_disk_mb || 0;
          document.getElementById('disk-used').textContent = U.formatMB(diskUsed);
          var diskPct = hw.total_disk_mb > 0 ? (diskUsed / hw.total_disk_mb * 100) : 0;
          var diskBar = document.getElementById('disk-bar');
          diskBar.style.width = diskPct.toFixed(1) + '%';
          diskBar.className = U.resourceBarClass(diskPct, 'accent');
          App.dashboard._setGauge('disk-gauge', diskPct);
        }
    },
    // THE HEADER'S PROJECT CLUSTER — version, stars, Discord.
    //
    // `_communityLinks` is fetched once (the version endpoint), because none
    // of it moves on the 2-second tick and there are TWO stats builders that
    // would each have had to carry it. The version itself DOES arrive on the
    // tick, so the two setters that used to write it are one function now —
    // they had already drifted, one of them re-writing the DOM every 2s.
    _setHeaderVersion: function(version) {
      var el = document.getElementById('app-version');
      if (!el || el.getAttribute('data-v') === version) return;
      el.textContent = 'v' + version;
      el.setAttribute('data-v', version);
      el.removeAttribute('hidden');
      var repo = App.state._communityLinks && App.state._communityLinks.repo_url;
      if (repo) el.href = repo.replace(/\/$/, '') + '/releases/tag/v' + version;
    },

    loadCommunityLinks: async function() {
      try {
        var resp = await App.authFetch('/api/admin/version');
        if (!resp.ok) return;
        var d = await resp.json();
        App.state._communityLinks = d;

        var gh = document.getElementById('header-github');
        if (gh && d.repo_url) {
          gh.href = d.repo_url;
          // No count until an update check has succeeded — show the link
          // anyway rather than hiding the project behind a missing number.
          var stars = document.getElementById('header-stars');
          if (stars) stars.textContent = d.github_stars ? U.formatCount(d.github_stars) : '';
          gh.removeAttribute('hidden');
        }
        var dc = document.getElementById('header-discord');
        if (dc && d.discord_url) {
          dc.href = d.discord_url;
          dc.removeAttribute('hidden');
        }
        if (d.current_version) App.dashboard._setHeaderVersion(d.current_version);
      } catch (e) { /* links are decoration; a failure must not break the header */ }
    },

    updateFull: function(data) {
      if (data.version) App.dashboard._setHeaderVersion(data.version);
      if (data.node_id) {
        var el = document.getElementById('node-id');
        var short = data.node_id.substring(0, 8);
        el.textContent = short;
        el.title = data.node_id;
        el.dataset.fullId = data.node_id;
        el.style.cursor = 'pointer';
        if (!el.dataset.bound) {
          el.dataset.bound = '1';
          el.addEventListener('click', function() {
            var fullId = el.dataset.fullId;
            var short = el.textContent;
            U.copyToClipboard(fullId, {
              btn: el,
              successLabel: I18n.t('actions.copied'),
              resetLabel: short,
              duration: 1200,
            });
          });
        }
      }
      if (data.version) document.getElementById('version').textContent = 'v' + data.version;

      // The uptime and the hardware panel are `updateStats`'s (the 2-second
      // tick renders them too); rendering them here as well did each twice.
      App.dashboard.updateStats(data);

      if (data.hosted_shards !== undefined) document.getElementById('hosted-shards').textContent = data.hosted_shards;
    },

    updateStats: function(data) {
      // The live 2-second tick carries the hardware panel now (report #016).
      // It used to be rendered only by `updateFull`, which runs on an explicit
      // fetch, so RAM and the graphics gauge sat still while every other figure
      // on the dashboard moved. The backend kept it off the tick because
      // measuring it cost 182 ms — that was fixed on 2026-09-06 and is now
      // 0.43 ms, so the reason no longer applies.
      if (data && data.hardware) App.dashboard._renderHardware(data.hardware, data.network_traffic);
      // Node version in the header, next to the logo. Guarded so the every-2s
      // WS tick doesn't rewrite the DOM when the (static) version is unchanged.
      if (data.version) App.dashboard._setHeaderVersion(data.version);
      if (data.uptime_seconds !== undefined) {
        // The whole phrase is translated — "Up" sat in the markup in English.
        document.getElementById('uptime').textContent =
          I18n.t('dashboard.peer_uptime', { time: U.formatUptime(data.uptime_seconds) });
      }

      // Helper: track stat history & render sparkline + trend arrow
      function _trackStat(key, value, elId) {
        if (value === undefined) return;
        var hist = S.statHistory[key];
        if (!hist) { S.statHistory[key] = []; hist = S.statHistory[key]; }
        hist.push(value);
        if (hist.length > 20) hist.shift();

        // Update value display
        var valEl = document.getElementById(elId);
        if (valEl) valEl.textContent = typeof value === 'number' ? value.toLocaleString(U.uiLocale()) : value;

        // Trend arrow
        var trendEl = document.getElementById(elId + '-trend');
        if (trendEl && hist.length >= 2) {
          var prev = hist[hist.length - 2], cur = hist[hist.length - 1];
          if (cur > prev) {
            trendEl.className = 'stat-trend trend-up';
            trendEl.textContent = '\u25B2';
          } else if (cur < prev) {
            trendEl.className = 'stat-trend trend-down';
            trendEl.textContent = '\u25BC';
          } else {
            trendEl.className = 'stat-trend trend-flat';
            trendEl.textContent = '\u2192';
          }
        }

        // Mini sparkline
        var sparkEl = document.getElementById(elId + '-spark');
        if (sparkEl && hist.length >= 2) {
          var min = Math.min.apply(null, hist);
          var max = Math.max.apply(null, hist);
          var range = max - min;
          var isFlat = range === 0;
          sparkEl.innerHTML = '';
          hist.forEach(function(v, i) {
            var bar = document.createElement('div');
            bar.className = 'spark-bar';
            // Flat data: show a centered 6px line; varied data: scale to 16px
            var h = isFlat ? 6 : Math.max(2, ((v - min) / range) * 16);
            bar.style.height = h + 'px';
            if (isFlat) bar.style.opacity = '0.25';
            sparkEl.appendChild(bar);
          });
        }
      }

      if (data.peers !== undefined) {
        _trackStat('peers', data.peers, 'stat-peers');
        var lanBadge = document.getElementById('lan-peer-badge');
        if (lanBadge) {
          if (data.lan_peers && data.lan_peers > 0) {
            lanBadge.textContent = data.lan_peers + ' ' + I18n.t('dashboard.lan_badge');
            lanBadge.style.display = 'inline-block';
          } else {
            lanBadge.style.display = 'none';
          }
        }
      }
      // The credit balance is deliberately not rendered. Every element this
      // block used to write to is gone from the dashboard: the figure is
      // self-minted and reconciled with nobody, so presenting it as earnings
      // was a claim the product could not stand behind
      // (`docs/CREDITS_DESIGN.md`). The daemon still reports `data.credits`
      // and still keeps the books; nothing shows them to the user.
      if (data.requests_served !== undefined) _trackStat('served', data.requests_served, 'stat-served');
      if (data.requests_made !== undefined) _trackStat('requests', data.requests_made, 'stat-requests-made');
      if (data.forwards_served !== undefined) _trackStat('forwards', data.forwards_served, 'stat-forwards');
      if (data.active_requests !== undefined) _trackStat('active', data.active_requests, 'stat-active');

      // Capacity facts and connection state are now rendered together
      // by App.networkStatus (replaced the R110 swarm-capacity-banner +
      // the older mode-indicator strip with a single status panel).
      App.networkStatus.update(data, App.data.cache.providers);

      if (typeof NeuralBg !== 'undefined') NeuralBg.updateState(data);
    },


    // The model list is rebuilt whole on every `models_changed` (1 s debounce)
    // and every 30-second poll. What the USER put on a card survives it: an
    // open settings panel is carried into the new card as the same live
    // element — its inputs as the user left them, focus and cursor too — and
    // an open part row is opened again from the fresh data. Before this, a
    // poll landing mid-edit closed the panel and threw the edit away ("a
    // periodic refresher may repaint a display, never an input",
    // arch-frontend.md). Prior art: Turbo's `data-turbo-permanent` and htmx's
    // `hx-preserve` keep a marked element across a swap the same way, by id.
    renderModels: function(models, cloudModels) {
      var list = document.getElementById('models-list');
      if (!list) return;
      function modelOf(el) {
        var card = el.closest('[data-model-id]');
        return card ? card.getAttribute('data-model-id') : null;
      }
      var panels = [];
      list.querySelectorAll('.auto-manage-panel').forEach(function(panel) {
        var id = modelOf(panel);
        if (id) panels.push({ id: id, el: panel });
      });
      var openRows = [];
      list.querySelectorAll('.shard-row.expanded').forEach(function(row) {
        openRows.push({ model: row.getAttribute('data-shard-model'), index: row.getAttribute('data-shard-index') });
      });
      var active = document.activeElement;
      var focusIn = null;
      panels.forEach(function(p) { if (active && p.el.contains(active)) focusIn = active; });
      var selection = null;
      if (focusIn) {
        try { selection = [focusIn.selectionStart, focusIn.selectionEnd]; } catch (e) { /* a checkbox has none */ }
      }

      try {
        App.dashboard._renderModelsNow(models, cloudModels);
      } finally {
        panels.forEach(function(p) {
          var card = list.querySelector('[data-model-id="' + U.cssSafeAttr(p.id) + '"]');
          // A model that left the list takes its panel with it.
          if (card && !card.querySelector('.auto-manage-panel')) card.appendChild(p.el);
        });
        if (focusIn && focusIn.isConnected) {
          focusIn.focus({ preventScroll: true });
          if (selection && selection[0] != null) {
            try { focusIn.setSelectionRange(selection[0], selection[1]); } catch (e) { /* not a text field */ }
          }
        }
        openRows.forEach(function(r) {
          var row = list.querySelector('.shard-row[data-shard-model="' + U.cssSafeAttr(r.model) +
            '"][data-shard-index="' + U.cssSafeAttr(r.index) + '"]');
          if (row && !row.classList.contains('expanded')) App.dashboard.toggleShardRowExpand(row);
        });
      }
    },

    _renderModelsNow: function(models, cloudModels) {
      // models cached in App.data.cache.models
      var list = document.getElementById('models-list');
      var empty = document.getElementById('models-empty');
      var loading = document.getElementById('models-loading');
      if (loading) loading.remove();

      // Keep the empty-state copy honest about connection state. Once we have
      // any swarm peer, "Connecting to the network…" is wrong — we're already
      // connected, there just aren't any shared models yet. Update data-i18n
      // too so a later language switch keeps the right variant.
      (function () {
        var txt = document.getElementById('models-empty-text');
        if (!txt) return;
        var st = (App.data && App.data.cache && App.data.cache.stats) || null;
        var connected = !!(st && (st.peers || 0) > 0);
        var key = connected ? 'models.empty_connected' : 'models.empty_state';
        txt.setAttribute('data-i18n', key);
        txt.textContent = I18n.t(key);
      })();

      // Split cloud models into API-key providers vs subscription providers
      var apiModels = [];
      var subscriptionModels = [];
      if (cloudModels && cloudModels.length > 0) {
        cloudModels.forEach(function(cm) {
          if (typeof isSubscriptionProvider === 'function' && isSubscriptionProvider(cm.provider)) {
            subscriptionModels.push(cm);
          } else {
            apiModels.push(cm);
          }
        });
      }
      var hasCloud = apiModels.length > 0;
      var hasSubscription = subscriptionModels.length > 0;

      // Disconnect any per-card observers (Resize/Intersection) before
      // wiping the DOM. Otherwise the observers keep firing on detached
      // nodes and accumulate across each models_changed re-render —
      // observable as a slow leak on a long-running dashboard tab.
      function _disconnectMatrixObservers(root) {
        if (!root) return;
        var matrices = root.querySelectorAll('[data-shard-matrix]');
        for (var i = 0; i < matrices.length; i++) {
          var m = matrices[i];
          if (m._pipelineRO) { try { m._pipelineRO.disconnect(); } catch (e) {} m._pipelineRO = null; }
          if (m._pipelineIO) { try { m._pipelineIO.disconnect(); } catch (e) {} m._pipelineIO = null; }
        }
      }

      if ((!models || models.length === 0) && !hasCloud && !hasSubscription) {
        _disconnectMatrixObservers(list);
        list.innerHTML = '';
        empty.style.display = '';
        var _sb = document.getElementById('models-stats-bar');
        if (_sb) _sb.style.display = 'none';
        return;
      }

      // Filter out ghost models — but not one every computer gave back because
      // nobody ran it (#452, `held_before`): no part of it is anywhere, yet the
      // node can still run it, so it is listed in its own folded group below
      // the rest while that give-back is remembered, never dropped.
      var heldBefore = [];
      models = models.filter(function(m) {
        if (m.held_before && !(m.local || m.hosted_shards > 0) && m.acquisition !== 'downloading') {
          heldBefore.push(m);
          return false;
        }
        if (m.local || m.hosted_shards > 0) return true;
        if (m.peers_hosting > 0) return true;
        // A model everyone else has in a DIFFERENT version still exists, and
        // the card now says so. `peers_hosting` counts only computers we could
        // fetch from, so without this line a model we hold a manifest for but
        // no parts of — where every holder is on another build — would vanish
        // from the list rather than appear with its explanation. Narrow, but it
        // is a case this filter's own purpose (hide models that are nowhere)
        // gets wrong: this one is somewhere.
        if (m.peers_other_build > 0) return true;
        if (m.acquisition === 'downloading') return true;
        var anyHolder = (m.shards || []).some(function(s) { return s.holders > 0; });
        return anyHolder;
      });

      if (models.length === 0 && heldBefore.length === 0 && !hasCloud && !hasSubscription) {
        _disconnectMatrixObservers(list);
        list.innerHTML = '';
        empty.style.display = '';
        var _sb2 = document.getElementById('models-stats-bar');
        if (_sb2) _sb2.style.display = 'none';
        return;
      }

      empty.style.display = 'none';
      _disconnectMatrixObservers(list);
      list.innerHTML = '';

      // Quick stats
      var statsBar = document.getElementById('models-stats-bar');
      if (statsBar) {
        var statLocal = models.filter(function(m) { return m.local || m.hosted_shards > 0; }).length;
        var statReady = models.filter(function(m) {
          var hc = m.hosted_shards || 0, sc = m.shard_count || (m.shards || []).length;
          return m.status === 'loaded' || m.status === 'ready' || (hc === sc && sc > 0);
        }).length;
        var statNet = models.filter(function(m) { return !m.local && !(m.hosted_shards > 0) && m.peers_hosting > 0; }).length;
        var statCloudTotal = hasCloud ? apiModels.length : 0;
        var statProviders = 0;
        if (hasCloud) {
          var _pset = {};
          apiModels.forEach(function(cm) { _pset[cm.provider || 'cloud'] = 1; });
          statProviders = Object.keys(_pset).length;
        }
        document.getElementById('stat-chip-ready-val').textContent = statReady;
        document.getElementById('stat-chip-network-val').textContent = statNet;
        document.getElementById('stat-chip-cloud-val').textContent = statCloudTotal;
        document.getElementById('stat-chip-providers-val').textContent = statProviders;
        statsBar.style.display = '';
        var netChip = document.getElementById('stat-chip-network');
        if (netChip) netChip.style.display = statNet > 0 ? '' : 'none';
        var cloudGroup = document.getElementById('stat-group-cloud');
        var sep = statsBar.querySelector('.models-stat-sep');
        if (cloudGroup) cloudGroup.style.display = hasCloud ? '' : 'none';
        if (sep) sep.style.display = hasCloud ? '' : 'none';
        // Subscription stats chip
        var subGroup = document.getElementById('stat-group-subscription');
        var subSep = document.getElementById('models-stat-sep-sub');
        if (subGroup) subGroup.style.display = hasSubscription ? '' : 'none';
        if (subSep) subSep.style.display = hasSubscription ? '' : 'none';
        var subValEl = document.getElementById('stat-chip-subscription-val');
        if (subValEl && hasSubscription) subValEl.textContent = subscriptionModels.length;
      }

      // Sort swarm models
      var swarmSort = S._swarmModelSort || 'problems';
      function _modelProblemScore(m) {
        var shards = m.shards || [];
        var shardCount = m.shard_count || shards.length || 0;
        var hostedShards = m.hosted_shards || 0;
        var globalAvail = m.global_available || hostedShards;
        var isReady = m.status === 'loaded' || m.status === 'ready' || (globalAvail === shardCount && shardCount > 0);
        var isDownloading = m.acquisition === 'downloading';
        // Lower = more urgent (sort ascending)
        if (m.status === 'loaded') return 10; // active — show near top
        if (isDownloading && !isReady) return 20; // downloading, not ready
        var fragile = shards.filter(function(s) { return (s.holders || 0) === 1; }).length;
        var missing = shards.filter(function(s) { return !s.local && (s.holders || 0) === 0; }).length;
        if (missing > 0) return 30; // incomplete
        if (fragile > 0) return 40; // fragile
        if (isReady) return 80; // healthy
        return 60;
      }
      function _sortModels(arr, mode) {
        var sorted = arr.slice();
        if (mode === 'problems') {
          sorted.sort(function(a, b) {
            var sa = _modelProblemScore(a), sb = _modelProblemScore(b);
            if (sa !== sb) return sa - sb;
            var na = (a.name || a.id).toLowerCase(), nb = (b.name || b.id).toLowerCase();
            return na < nb ? -1 : na > nb ? 1 : 0;
          });
        } else if (mode === 'az') {
          sorted.sort(function(a, b) {
            var na = (a.name || a.id).toLowerCase(), nb = (b.name || b.id).toLowerCase();
            return na < nb ? -1 : na > nb ? 1 : 0;
          });
        } else if (mode === 'size') {
          sorted.sort(function(a, b) { return (b.total_size_bytes || 0) - (a.total_size_bytes || 0); });
        }
        return sorted;
      }
      // WHOSE MODELS ARE THESE — grouping comes before sorting.
      //
      // Fifteen identical rows, the three you host at the top because
      // `loaded` sorts first, and nothing saying where the boundary is: the
      // page reads as "only the models I have", and the other twelve look
      // missing. They were never missing. Partition first, sort inside each
      // group, and put a heading on each so the answer to "where are the
      // rest?" is on screen rather than inferred from a colour.
      var modelsMine = [], modelsSwarm = [];
      models.forEach(function(m) {
        ((m.local || (m.hosted_shards || 0) > 0) ? modelsMine : modelsSwarm).push(m);
      });
      modelsMine = _sortModels(modelsMine, swarmSort);
      modelsSwarm = _sortModels(modelsSwarm, swarmSort);
      // Index of the first row of each group, so the headings can be inserted
      // while the cards are appended.
      var groupStarts = {};
      if (modelsMine.length) groupStarts[0] = ['mine', modelsMine.length];
      if (modelsSwarm.length) groupStarts[modelsMine.length] = ['swarm', modelsSwarm.length];
      models = modelsMine.concat(modelsSwarm);

      // Swarm models section
      var swarmBody;
      if (models.length > 0 || heldBefore.length > 0) {
        var swarmSection = document.createElement('details');
        swarmSection.className = 'models-section';
        swarmSection.open = true;
        var swarmReadyCount = models.filter(function(m) {
          var hc = m.hosted_shards || 0, sc = m.shard_count || (m.shards || []).length;
          return m.status === 'loaded' || m.status === 'ready' || (hc === sc && sc > 0);
        }).length;
        var swarmMeta = I18n.t('dashboard.models_count', { count: models.length, ready: swarmReadyCount });
        swarmSection.innerHTML = '<summary class="models-section-header">' +
          '<img src="/static/icons/swarm.svg" width="16" height="16" alt="" aria-hidden="true" class="models-section-logo">' +
          '<span class="models-section-title">' + U.escapeHtml(I18n.t('dashboard.swarm_models')) + '</span>' +
          '<span class="models-section-count">' + swarmMeta + '</span>' +
          '<select class="swarm-model-sort" id="swarm-model-sort" title="' + U.escapeHtml(I18n.t('dashboard.sort_title')) + '">' +
            // Three modes, not six. "Z–A" is a way of reading fifteen rows
            // nobody asks for; "Status" ranked the same six states "Problems
            // first" already ranks; and "Local shards" sorted by a fact that
            // was invisible until the row started stating it outright.
            '<option value="problems"' + (swarmSort === 'problems' ? ' selected' : '') + '>' + U.escapeHtml(I18n.t('dashboard.sort_problems')) + '</option>' +
            '<option value="az"' + (swarmSort === 'az' ? ' selected' : '') + '>' + U.escapeHtml(I18n.t('dashboard.sort_az')) + '</option>' +
            '<option value="size"' + (swarmSort === 'size' ? ' selected' : '') + '>' + U.escapeHtml(I18n.t('dashboard.sort_size')) + '</option>' +
          '</select>' +
          '</summary>';
        swarmBody = document.createElement('div');
        swarmBody.className = 'models-section-body';
        // The colour key sits ONCE above the rows, not inside each expanded
        // card. Every collapsed row paints a route strip, so the strips that
        // most needed explaining were the ones a reader saw first and could
        // only decode by opening a card — and a reader with several cards open
        // got the same six swatches repeated at them. One key, above the
        // things it describes.
        var legendRow = document.createElement('div');
        legendRow.className = 'models-section-legend';
        legendRow.innerHTML = _buildShardLegend();
        swarmBody.appendChild(legendRow);
        swarmSection.appendChild(swarmBody);
        list.appendChild(swarmSection);

        // Wire sort change handler
        var sortEl = document.getElementById('swarm-model-sort');
        if (sortEl) {
          sortEl.addEventListener('change', function(e) {
            e.stopPropagation(); // Don't toggle the <details>
            S._swarmModelSort = this.value;
            try { localStorage.setItem(App.MODEL_SORT_KEY, this.value); } catch(e2) {}
            App.models.load();
          });
          sortEl.addEventListener('click', function(e) { e.stopPropagation(); });
        }
      }

      models.forEach(function(m, modelIndex) {
        // Group heading, where this row starts a group.
        var groupHere = groupStarts[modelIndex];
        if (groupHere && swarmBody) {
          var gh = document.createElement('div');
          gh.className = 'models-group-head';
          gh.innerHTML =
            '<span class="models-group-title">' +
              U.escapeHtml(I18n.t(groupHere[0] === 'mine'
                ? 'dashboard.group_on_this_computer'
                : 'dashboard.group_on_other_computers')) +
            '</span>' +
            '<span class="models-group-count">' + groupHere[1] + '</span>';
          swarmBody.appendChild(gh);
        }
        var shards = m.shards || [];
        var shardCount = m.shard_count || shards.length || 0;
        var hostedShards = m.hosted_shards || 0;
        var globalAvail = m.global_available || hostedShards;
        var isDownloading = m.acquisition === 'downloading';
        var isReady = m.status === 'loaded' || m.status === 'ready' || (globalAvail === shardCount && shardCount > 0);
        // Auto-manage may download local copies of a model that is already READY via peers.
        // In that case, show as Ready (not Downloading) — the download is just local caching.
        var isCachingLocally = isDownloading && isReady;
        var isPartial = !isReady && hostedShards > 0 && hostedShards < shardCount;
        var safeId = U.safeId(m.id || '');

        var card = document.createElement('div');
        var isCompact = !S._expandedModels[m.id];
        // Any shard with zero network replicas → the model can't run anywhere.
        var unusable = shards.some(function(s) { return !s.local && (s.holders || 0) === 0; });
        card.className = 'model-card' + (isReady ? ' ready' : (isDownloading ? ' downloading' : (isPartial ? ' partial' : ''))) + (isCompact ? ' compact' : '') + (unusable ? ' cb-unusable' : '');
        card.setAttribute('data-model-id', m.id);

        // --- Composite health badge (single badge replacing 4 separate indicators) ---
        var compositeBadgeClass, compositeBadgeLabel, compositeBadgeTitle;
        var fragileCount = shards.filter(function(s) { return (s.holders || 0) === 1; }).length;
        var networkMissingCount = shards.filter(function(s) { return !s.local && (s.holders || 0) === 0; }).length;
        if (m.status === 'loaded') {
          compositeBadgeClass = 'cb-active';
          compositeBadgeLabel = I18n.t('dashboard.status_active');
          compositeBadgeTitle = I18n.t('dashboard.cb_active_tip');
        } else if (isReady && !isDownloading) {
          compositeBadgeClass = 'cb-ready';
          compositeBadgeLabel = I18n.t('dashboard.status_ready');
          compositeBadgeTitle = I18n.t('dashboard.cb_ready_tip');
        } else if (isCachingLocally) {
          compositeBadgeClass = 'cb-ready';
          compositeBadgeLabel = I18n.t('dashboard.status_ready');
          compositeBadgeTitle = I18n.t('dashboard.cb_caching_tip');
        } else if (isDownloading) {
          compositeBadgeClass = 'cb-downloading';
          compositeBadgeLabel = I18n.t('dashboard.status_downloading');
          compositeBadgeTitle = I18n.t('dashboard.cb_downloading_tip');
        } else if (networkMissingCount > 0) {
          compositeBadgeClass = 'cb-incomplete';
          compositeBadgeLabel = I18n.t('dashboard.cb_incomplete', { count: networkMissingCount });
          compositeBadgeTitle = I18n.t('dashboard.cb_incomplete_tip', { count: networkMissingCount, total: shardCount });
        } else if (fragileCount > 0) {
          compositeBadgeClass = 'cb-fragile';
          compositeBadgeLabel = I18n.t('dashboard.cb_fragile', { count: fragileCount });
          compositeBadgeTitle = I18n.t('dashboard.cb_fragile_tip', { count: fragileCount });
        } else if (isPartial) {
          compositeBadgeClass = 'cb-incomplete';
          compositeBadgeLabel = I18n.t('dashboard.local_status', { hosted: hostedShards, total: shardCount });
          compositeBadgeTitle = I18n.t('dashboard.cb_partial_tip');
        } else {
          compositeBadgeClass = 'cb-network';
          compositeBadgeLabel = I18n.t('dashboard.status_on_network');
          compositeBadgeTitle = I18n.t('dashboard.cb_network_tip');
        }
        var compositeBadgeHtml = '<span class="composite-badge ' + compositeBadgeClass + '" title="' + U.escapeHtml(compositeBadgeTitle) + '">' +
          '<span class="cb-dot"></span>' + U.escapeHtml(compositeBadgeLabel) + '</span>';

        // --- Detail badges (shown only in expanded mode) ---
        var detailBadgesHtml = '';
        var detailParts = [];
        // Trust badge
        if (m.trust_level === 'network_popular') {
          detailParts.push('<span class="badge-trust badge-trust-popular" title="' + U.escapeHtml(I18n.t('dashboard.trust_popular')) + '">' + U.escapeHtml(I18n.t('dashboard.badge_popular')) + '</span>');
        } else if (m.trust_level === 'demand_verified') {
          detailParts.push('<span class="badge-trust badge-trust-verified" title="' + U.escapeHtml(I18n.t('dashboard.trust_verified')) + '">' + U.escapeHtml(I18n.t('dashboard.badge_verified')) + '</span>');
        } else if (m.trust_level === 'pinned') {
          detailParts.push('<span class="badge-trust badge-trust-pinned" title="' + U.escapeHtml(I18n.t('dashboard.trust_pinned')) + '">' + U.escapeHtml(I18n.t('dashboard.badge_pinned')) + '</span>');
        }
        // (Encrypted pipeline badge is rendered as an integrated toggle inside the
        //  .mce-pipeline chip below — no standalone floating lock icon anymore.)
        // Source label
        if (m.source === 'network' && hostedShards === 0) {
          detailParts.push('<span class="badge badge-orange" title="' + U.escapeHtml(I18n.t('dashboard.badge_remote')) + '">' + U.escapeHtml(I18n.t('dashboard.badge_remote_label')) + '</span>');
        }
        if (detailParts.length > 0) {
          detailBadgesHtml = '<div class="model-card-detail-badges">' + detailParts.join('') + '</div>';
        }

        // Gear stays on the row — it is this model's own settings. The raw
        // GGUF metadata is no longer a button at all: the expanded card shows
        // it beside the parts.
        var gearHtml = '<button class="model-gear-btn" data-am-gear="' + U.escapeHtml(m.id) + '" title="' + U.escapeHtml(I18n.t('dashboard.gear_title')) + '">&#9881;</button>';

        // Swarm health summary badge — shown in the left column of the expanded card.
        // Derived from per-shard holder counts across the network.
        var healthBadgeHtml = '';
        var healthSentence = '';
        var healthDetail = '';
        if (shards.length > 0) {
          var totalShards = shards.length;
          var totalHolders = 0;
          var wellReplicated = 0, adequate = 0, fragile = 0, networkMissing = 0;
          shards.forEach(function(s) {
            var holders = s.holders || 0;
            totalHolders += holders;
            if (holders >= 3) wellReplicated++;
            else if (holders === 2) adequate++;
            else if (holders === 1) fragile++;
            else networkMissing++;
          });
          var avgHolders = totalShards > 0 ? (totalHolders / totalShards) : 0;
          var healthLabel, healthClass;
          if (networkMissing === totalShards) { healthLabel = I18n.t('dashboard.health_unavailable_label'); healthClass = 'health-low'; }
          else if (networkMissing > 0) { healthLabel = I18n.t('dashboard.health_incomplete'); healthClass = 'health-low'; }
          else if (fragile > 0) { healthLabel = I18n.t('dashboard.health_fragile'); healthClass = 'health-partial'; }
          else if (avgHolders >= 2) { healthLabel = I18n.t('dashboard.health_healthy'); healthClass = 'health-full'; }
          else { healthLabel = I18n.t('dashboard.health_good'); healthClass = 'health-good'; }
          // WHAT THIS MEANS FOR THE READER, as a sentence.
          //
          // The badge used to be followed by a fragment — "2.0× replicated
          // across the swarm", "3 part(s) under-replicated" — which states a
          // measurement and leaves the consequence to the reader. What someone
          // opening a model wants to know is whether it keeps working, and if
          // not, what would fix it. The counts are the same; only the telling
          // changed.
          // `holders` counts THIS node too, so a model nobody else has reads
          // as fragile rather than missing. That case gets its own sentence:
          // "one computer" is yours, and saying so is what makes the
          // consequence land — it is also the state that motivates anyone
          // else to host a copy.
          var otherHolders = Math.max(0, (m.peers_hosting || 0));
          if (networkMissing === totalShards) {
            healthDetail = I18n.t('dashboard.say_unavailable');
          } else if (networkMissing > 0) {
            healthDetail = I18n.t('dashboard.say_incomplete', { count: networkMissing });
          } else if (hostedShards > 0 && otherHolders === 0) {
            healthDetail = I18n.t('dashboard.say_only_you');
          } else if (fragile > 0) {
            healthDetail = I18n.t('dashboard.say_at_risk', { count: fragile });
          } else {
            healthDetail = I18n.t('dashboard.say_safe', { count: otherHolders });
          }
          healthBadgeHtml = '<div class="mce-health ' + healthClass + '">' +
            '<span class="mce-health-label">' + U.escapeHtml(healthLabel) + '</span>' +
            '</div>';
          healthSentence = '<p class="mce-say">' + U.escapeHtml(healthDetail) + '</p>';
          // Computers that have this model in a different version are NOT in
          // `peers_hosting` — their parts would fail our check, so they cannot
          // share with us. Say so rather than letting the count be quietly
          // smaller: without this the sentence above reads as "hardly anyone
          // has this", when in fact plenty of people do and none of their
          // copies fits ours.
          var otherBuild = Math.max(0, (m.peers_other_build || 0));
          if (otherBuild > 0) {
            healthSentence += '<p class="mce-say mce-say-aside">' +
              U.escapeHtml(I18n.t('dashboard.say_other_version', { count: otherBuild })) +
              '</p>';
          }
        }
        // This computer's own copy against the one the swarm uses
        // (`shared_copy`, `model::canonical`): say so while parts of it that
        // are not that copy wait to be deleted and fetched again (the model is
        // in use, or the original source cannot be reached). The fetch itself
        // shows as an ordinary download. Nothing is shown once it matches.
        var mine = m.shared_copy && m.shared_copy.this_computer;
        if (mine && mine.state === 'replacing') {
          healthSentence += '<p class="mce-say mce-say-aside">' +
            U.escapeHtml(I18n.t('dashboard.copy_replacing', { parts: mine.parts })) + '</p>';
        }

        // Pipeline encryption status — SwarmLLM requires the user to locally hold
        // BOTH the first and last shard to fully encrypt the inference pipeline.
        // Chip surfaces whether the guarantee is currently met, merely available
        // (both endpoints local), or unprotected (one/both endpoints missing).
        // Pipeline encryption — rendered as a standard .mce-section with a
        // state modifier (green/blue/amber) so it shares the panel language
        // with STATUS and CONFIG. Computes the data once, section markup is
        // assembled later alongside the other sections.
        var privacySectionHtml = '';
        if (shardCount > 1) {
          var hasFirst = !!m.has_first_shard;
          var hasLast  = !!m.has_last_shard;
          var encActive = !!m.encrypted_pipeline;
          // The setting is ON but this node cannot satisfy it, so every request
          // for this model fails at pipeline assembly. Without its own state it
          // fell through to the amber "unprotected" branch below, which told the
          // user their prompts were unprotected when the truth was that nothing
          // worked at all — and offered no way to switch the setting back off.
          var encBlocked = !!m.encrypted_pipeline_blocked;
          // Blocked must stay toggleable: turning the setting OFF is the fix,
          // and disabling has no shard precondition (only enabling does).
          var canToggle = (hasFirst && hasLast) || encBlocked;
          var encState; // { stateMod, badgeCls, icon, label, detail, tip, action }
          if (encBlocked) {
            var blockedParts = [];
            if (!hasFirst) blockedParts.push(I18n.t('dashboard.enc_missing_first'));
            if (!hasLast)  blockedParts.push(I18n.t('dashboard.enc_missing_last', { n: shardCount }));
            var blockedMissing = blockedParts.length === 2
              ? I18n.t('enc.missing_both')
              : (blockedParts.length === 1 ? I18n.t('enc.missing_the', { which: blockedParts[0] }) : '');
            encState = {
              stateMod: 'mce-section-state-red', badgeCls: 'cb-incomplete',
              icon: '⚠', label: I18n.t('enc.blocked'),
              detail: I18n.t('enc.blocked_detail', { missing: blockedMissing }),
              tip: I18n.t('enc.blocked_tip'),
              action: I18n.t('enc.disable'),
              // The detail says "until you turn it off or download the missing
              // part", and this state offered only the first: every request for
              // the model was failing and the one fix that keeps privacy on had
              // no button. `enable-privacy` fetches exactly the missing end parts
              // and leaves an explicit ON alone, so it is safe to offer here.
              fetchMissing: true
            };
          } else if (encActive) {
            encState = {
              stateMod: 'mce-section-state-green', badgeCls: 'cb-active',
              icon: '\uD83D\uDD12', label: I18n.t('enc.active'),
              detail: I18n.t('enc.active_detail'), tip: I18n.t('enc.active_tip'),
              action: I18n.t('enc.disable')
            };
          } else if (canToggle) {
            encState = {
              stateMod: 'mce-section-state-blue', badgeCls: 'cb-downloading',
              icon: '\uD83D\uDD0F', label: I18n.t('enc.available'),
              detail: I18n.t('enc.ready_detail'),
              tip: I18n.t('enc.ready_tip') + ' ' + I18n.t('enc.cost_detail'),
              action: I18n.t('enc.enable_privacy'),
              recommended: true
            };
          } else {
            var missingParts2 = [];
            if (!hasFirst) missingParts2.push(I18n.t('dashboard.enc_missing_first'));
            if (!hasLast)  missingParts2.push(I18n.t('dashboard.enc_missing_last', { n: shardCount }));
            var missingText = missingParts2.length === 2
              ? I18n.t('enc.missing_both')
              : (missingParts2.length === 1 ? I18n.t('enc.missing_the', { which: missingParts2[0] }) : '');
            encState = {
              stateMod: 'mce-section-state-amber', badgeCls: 'cb-fragile',
              icon: '\uD83D\uDD13', label: I18n.t('enc.unavailable'),
              detail: I18n.t('enc.unprotected_detail', { missing: missingText }),
              tip: I18n.t('enc.unprotected_tip') + ' ' + I18n.t('enc.cost_detail'),
              // Previously a dead end: it told you which pieces you lacked and
              // left you to find and download them yourself.
              action: '',
              fetchMissing: true
            };
          }
          var toggleAttrs = canToggle
            ? ' data-enc-toggle="' + U.escapeHtml(m.id) + '" data-enc-ready="1" role="switch" aria-checked="' + (encActive ? 'true' : 'false') + '"'
            : '';
          var toggleCls = canToggle ? ' mce-section-toggleable' : '';
          // Blocked keeps its "turn it off" label beside the fetch button —
          // both are real ways out, and the toggle is still live there.
          if (encState.fetchMissing && !encBlocked) {
            encState.action = '';
          }
          var fetchHtml2 = encState.fetchMissing
            ? '<button class="btn btn-xs enc-banner-btn enc-banner-btn-enable" data-enc-fetch="' + U.escapeHtml(m.id) + '" title="' + U.escapeHtml(I18n.t('enc.cost_detail')) + '">' +
              U.escapeHtml(I18n.t('enc.fetch_missing')) +
              ' <span class="enc-recommended-badge">' + U.escapeHtml(I18n.t('enc.recommended')) + '</span></button>'
            : '';
          var actionHtml2 = canToggle && encState.action
            ? '<span class="mce-section-action">' + U.escapeHtml(encState.action) +
              (encState.recommended ? ' <span class="enc-recommended-badge">' + U.escapeHtml(I18n.t('enc.recommended')) + '</span>' : '') + '</span>'
            : '';
          // PRIVACY, as a line rather than a panel. It was the tallest block
          // in the card — a title, a badge, and a wrapped paragraph — for a
          // fact that is one sentence and one switch.
          privacySectionHtml =
            '<div class="mce-line mce-line-privacy ' + encState.stateMod + toggleCls + '"' + toggleAttrs + ' title="' + U.escapeHtml(encState.tip) + '">' +
              '<span class="mce-line-icon">' + encState.icon + '</span>' +
              '<span class="mce-line-text">' +
                '<b>' + U.escapeHtml(encState.label) + '</b> — ' + U.escapeHtml(encState.detail) +
              '</span>' +
              actionHtml2 + fetchHtml2 +
            '</div>';
        }

        // WHY THIS MODEL IS NOT ON THE GRAPHICS CARD.
        //
        // Rendered only when it is not, and only when this node holds shards —
        // a model served entirely by peers has no local placement to explain.
        // The backend already distinguishes the three causes
        // (`cpu_placement_reason`); before this the only place that answer
        // existed was one log line written at the moment the worker spawned,
        // which is no use to someone looking at a dashboard hours later. A
        // tester spent a session on exactly this question (2026-08-10).
        var placementSectionHtml = '';
        var cpuReason = m.cpu_placement_reason;
        // What OTHER programs held of the card when this model was placed
        // short of it (`card_held_by_other_programs_mb`), said only where it
        // is enough to matter: "free up graphics memory" told the owner what,
        // never whose — a chat program's 630 MB cost a 14B 13 of its 48 card
        // layers and its owner found it by hand (field report 2026-11-19).
        var othersOnCard = (typeof m.card_held_by_other_programs_mb === 'number' &&
                            m.card_held_by_other_programs_mb >= 256)
          ? ' ' + I18n.t('placement.others_on_card', { size: U.formatSize(m.card_held_by_other_programs_mb) })
          : '';
        // A HYBRID split: part of the model on the card, the rest on the
        // processor. Reported by the daemon from the worker it actually spawned
        // (`gpu_layers_on_card`); until this existed the only trace of the
        // split was one log line at spawn, and the card showed `fits_on_gpu:
        // true` for a model running 13 of its 28 layers on the card — so a
        // user could not tell why it was slower than the number promised.
        // A mixture-of-experts model can instead keep EVERY layer on the card
        // and the bulk of some of them — their experts — in this computer's
        // memory (`expert_layers_in_ram`, #138 (3)); "N of N layers on the
        // card, the rest on the processor" would contradict itself. Placed BY
        // USE (`expert_slots`, #366 (5)) the card keeps each layer's recently
        // used experts too and the processor works on none of them, so the
        // experts-in-RAM line ("where the processor works on it… slower")
        // would be wrong about it.
        if (!cpuReason && hostedShards > 0 && typeof m.expert_slots === 'number' && m.num_layers > 0) {
          placementSectionHtml =
            '<div class="mce-line mce-section-state-amber" title="' + U.escapeHtml(I18n.t('placement.tip')) + '">' +
              '<span class="mce-line-icon">🖥</span>' +
              '<span class="mce-line-text"><b>' +
                U.escapeHtml(I18n.t('placement.experts_banked', { total: m.num_layers })) +
              '</b> — ' + U.escapeHtml(I18n.t('placement.experts_banked_detail') + othersOnCard) + '</span>' +
            '</div>';
        } else if (!cpuReason && hostedShards > 0 && typeof m.expert_layers_in_ram === 'number' && m.num_layers > 0) {
          placementSectionHtml =
            '<div class="mce-line mce-section-state-amber" title="' + U.escapeHtml(I18n.t('placement.tip')) + '">' +
              '<span class="mce-line-icon">🖥</span>' +
              '<span class="mce-line-text"><b>' +
                U.escapeHtml(I18n.t('placement.experts_in_ram', { total: m.num_layers, in_ram: m.expert_layers_in_ram })) +
              '</b> — ' + U.escapeHtml(I18n.t('placement.experts_in_ram_detail', { in_ram: m.expert_layers_in_ram }) + othersOnCard) + '</span>' +
            '</div>';
        } else if (!cpuReason && hostedShards > 0 && typeof m.gpu_layers_on_card === 'number' && m.num_layers > 0) {
          placementSectionHtml =
            '<div class="mce-line mce-section-state-amber" title="' + U.escapeHtml(I18n.t('placement.tip')) + '">' +
              '<span class="mce-line-icon">🖥</span>' +
              '<span class="mce-line-text"><b>' +
                U.escapeHtml(I18n.t('placement.hybrid', { on: m.gpu_layers_on_card, total: m.num_layers })) +
              '</b> — ' + U.escapeHtml(I18n.t('placement.hybrid_detail') + othersOnCard) + '</span>' +
            '</div>';
        }
        if (cpuReason && hostedShards > 0) {
          // `not_enough_vram` is the recoverable one and reads as amber; the
          // settled facts about this machine read plain or amber.
          // `gpu_stopped_responding` (a restart) and `cuda_libraries_missing`
          // (an install, then a restart) are the ones the owner can fix right
          // now, so they are the ones that read as red.
          var reasonKeys = {
            not_enough_vram:            { key: 'placement.not_enough_vram',  mod: 'mce-section-state-amber', badge: 'cb-fragile' },
            configured_cpu_only:        { key: 'placement.configured',       mod: '',                        badge: 'cb-ready' },
            gpu_too_old_for_this_build: { key: 'placement.gpu_too_old',      mod: 'mce-section-state-amber', badge: 'cb-fragile' },
            // A card reset in progress: clears by itself, so amber, not red.
            driver_not_answering:       { key: 'placement.driver_not_answering', mod: 'mce-section-state-amber', badge: 'cb-fragile' },
            gpu_stopped_responding:     { key: 'placement.gpu_unavailable',  mod: 'mce-section-state-red',   badge: 'cb-unusable' },
            cuda_libraries_missing:     { key: 'placement.cuda_libraries_missing', mod: 'mce-section-state-red', badge: 'cb-unusable' }
          };
          var r = reasonKeys[cpuReason];
          if (r) {
            placementSectionHtml =
              '<div class="mce-line ' + r.mod + '" title="' + U.escapeHtml(I18n.t('placement.tip')) + '">' +
                '<span class="mce-line-icon">🖥</span>' +
                '<span class="mce-line-text"><b>' + U.escapeHtml(I18n.t('placement.on_cpu')) + '</b> — ' +
                  U.escapeHtml(I18n.t(r.key) + (cpuReason === 'not_enough_vram' ? othersOnCard : '')) + '</span>' +
              '</div>';
          }
        }

        // An embedding model is left out of the chat picker (`cannot_chat`,
        // read off its header); this line says why it is missing there, where
        // the owner sees the files it took (field report 2026-10-15).
        if (m.cannot_chat === 'embedding_model') {
          placementSectionHtml =
            '<div class="mce-line mce-section-state-red">' +
              '<span class="mce-line-icon">⊘</span>' +
              '<span class="mce-line-text"><b>' + U.escapeHtml(I18n.t('models.not_a_chat_model')) + '</b> — ' +
                U.escapeHtml(I18n.t('models.embedding_model_detail')) + '</span>' +
            '</div>' + placementSectionHtml;
        }

        // YOUR own download progress is rendered exclusively by the global
        // Downloads panel (see frontend/js/components/downloads.js). The model
        // card never duplicates it — peer_downloads dots in the matrix view
        // already convey "swarm replication is active" via gossip from other
        // nodes.

        // --- Parse architecture + quantization from model ID ---
        var modelId = m.id || '';

        // --- Spec line (label/value pairs, rendered inline) ---
        //
        // Size and Parts are deliberately NOT here: the collapsed row states
        // both in words, and a titled two-column grid repeating them was the
        // single heaviest block in the card. What remains is what the row
        // cannot say — what kind of model it is, how it was compressed, and
        // where on this machine it runs.
        var configRows = [];
        // Architecture and quantization are NOT here: the Technical Details
        // column beside the parts reads them from the GGUF itself, while these
        // were guessed from the model's id — two sources for one fact, shown a
        // few centimetres apart. What stays is what that column cannot say,
        // because it is about THIS machine rather than the model.
        // Mode (CPU/GPU) — single word
        configRows.push(['dashboard.info_mode', S._gpuInference ? I18n.t('dashboard.gpu_label') : I18n.t('dashboard.cpu_label')]);
        // VRAM fit — only when GPU mode; in CPU mode the Mode row already conveys this.
        if (m.estimated_vram_mb && S._gpuInference) {
          // `fits_on_gpu` is the DAEMON's own verdict, judged against the
          // configured GPU budget. Prefer it: this panel used to re-derive the
          // answer from the card's TOTAL VRAM, which is a different and larger
          // number than admission uses, so the dashboard could show a
          // comfortable fit for a model the daemon had refused. Fall back to
          // the ratio only when the daemon cannot answer (no budget set, or the
          // model is held only by peers so there is no local geometry to read).
          var budget = m.gpu_budget_mb || (App.data.cache.stats && App.data.cache.stats.hardware && App.data.cache.stats.hardware.gpu_vram_mb) || 0;
          var fitClass = 'fit-no', fitLabel = U.formatMB(m.estimated_vram_mb);
          if (m.fits_on_gpu === true) { fitClass = 'fit-yes'; fitLabel = '\u2713 ' + fitLabel; }
          else if (m.fits_on_gpu === false) { fitClass = 'fit-no'; fitLabel = '\u2717 ' + fitLabel; }
          else if (budget > 0) {
            var ratio = m.estimated_vram_mb / budget;
            if (ratio <= 0.85) { fitClass = 'fit-yes'; fitLabel = '\u2713 ' + fitLabel; }
            else if (ratio <= 1.05) { fitClass = 'fit-tight'; fitLabel = '\u2248 ' + fitLabel; }
            else { fitClass = 'fit-no'; fitLabel = '\u2717 ' + fitLabel; }
          }
          configRows.push(['hw.vram', '<span class="vram-fit ' + fitClass + '" title="' + U.escapeHtml(I18n.t('dashboard.vram_fit_tip', { est: U.formatMB(m.estimated_vram_mb), total: budget > 0 ? U.formatMB(budget) : '?' })) + '">' + fitLabel + '</span>']);
        }
        // Trust is rendered in the CONFIG section header (top-right), not as
        // a grid row — frees a cell and surfaces trust next to "Config".
        var trustHeaderHtml = (detailBadgesHtml && m.trust_level) ? detailBadgesHtml : '';
        var configGridHtml = configRows.map(function(row) {
          return '<span class="mce-spec-item">' +
            '<span class="mce-spec-k">' + U.escapeHtml(I18n.t(row[0])) + '</span>' +
            '<span class="mce-spec-v">' + row[1] + '</span>' +
          '</span>';
        }).join('');

        // Peer count line for STATUS section
        // The peers line is gone: the health sentence says how many other
        // computers have a copy, in words, and "PEERS HOSTING" said it in the
        // vocabulary this panel stopped using.

        // Missing files warning
        var fileIndicators = '';
        if (hostedShards > 0 || isDownloading) {
          var hasManifest = m.has_manifest !== false;
          var hasHeader = m.has_header !== false;
          if (!hasManifest || !hasHeader) {
            var missingFiles = [];
            if (!hasManifest) missingFiles.push(I18n.t('dashboard.missing_manifest'));
            if (!hasHeader) missingFiles.push(I18n.t('dashboard.missing_header'));
            fileIndicators = '<span class="meta-sep">\u00B7</span><span class="meta-item meta-warn" title="' + U.escapeHtml(I18n.t('dashboard.missing_files', { files: missingFiles.join(', ') })) + '">\u26A0 ' + I18n.t('dashboard.missing_warning', { files: missingFiles.join(' + ') }) + '</span>';
          }
        }

        // --- Styled action buttons ---
        var actionHtml = '';
        if (m.status === 'loaded') {
          actionHtml = '<button class="btn-action" data-unload-model="' + U.escapeHtml(m.id) + '" title="' + U.escapeHtml(I18n.t('dashboard.unload_tip')) + '">' + U.escapeHtml(I18n.t('dashboard.btn_unload_all')) + '</button>';
        } else if (isReady) {
          actionHtml = '<button class="btn-action btn-primary-action" data-select-model="' + U.escapeHtml(m.id) + '">' + U.escapeHtml(I18n.t('dashboard.btn_use')) + '</button>';
        } else if (isDownloading) {
          actionHtml = '<button class="btn-action btn-danger" data-cancel-download="' + U.escapeHtml(m.id) + '" title="' + U.escapeHtml(I18n.t('shard.cancel_download')) + '">&times; ' + U.escapeHtml(I18n.t('actions.cancel')) + '</button>';
        } else if (m.source === 'network' || m.status === 'available' || m.status === 'partial') {
          actionHtml = '<button class="btn-action btn-download" data-request-model="' + U.escapeHtml(m.id) + '">' + U.escapeHtml(I18n.t('models.download')) + '</button>';
        }

        var removeHtml = '';
        if (hostedShards > 0 && !isDownloading) {
          // Two ways to let a model go: "Stop keeping it for me" hands one the
          // owner chose to the use rule (kept while people use it, given back
          // when nobody does); Delete removes it and does not download its
          // parts again.
          if (m.kept_for_you) {
            removeHtml += '<button class="btn-action" data-let-use-decide="' + U.escapeHtml(m.id) + '" title="' + U.escapeHtml(I18n.t('dashboard.btn_stop_keeping_tip')) + '">' + U.escapeHtml(I18n.t('dashboard.btn_stop_keeping')) + '</button>';
          }
          removeHtml += '<button class="btn-action btn-danger" data-remove-model="' + U.escapeHtml(m.id) + '">' + U.escapeHtml(I18n.t('dashboard.btn_remove_model')) + '</button>';
        }

        // WHAT THE ROW SAYS IN WORDS.
        //
        // Until this existed, a collapsed row carried the model's name, a
        // colour-coded strip and a coloured left edge — and nothing a reader
        // could read. "Is this one mine?" and "how big is it?" are the two
        // questions asked of a model list, and both were answered only by
        // opening the card. Colour alone carrying a state is the same defect
        // the route strip's key was added to fix; this is that fix applied to
        // the row itself.
        //
        // Hosting is phrased from the reader's side ("You host all 4 parts"),
        // never as a ratio, and the peer case reuses the strip's own
        // `shard.loc.swarm` string so the row and a segment's tooltip cannot
        // drift apart.
        var hostingText;
        if (shardCount > 0 && hostedShards >= shardCount) {
          hostingText = I18n.t('dashboard.row_host_all', { count: shardCount });
        } else if (hostedShards > 0) {
          hostingText = I18n.t('dashboard.row_host_some', { hosted: hostedShards, total: shardCount });
        } else if (m.peers_hosting > 0) {
          hostingText = I18n.t('shard.loc.swarm', { n: m.peers_hosting });
        } else {
          hostingText = I18n.t('shard.loc.absent');
        }
        var sublineParts = [hostingText];
        if (m.total_size_bytes) sublineParts.push(U.formatBytes(m.total_size_bytes));
        var sublineText = sublineParts.join(' · ');
        var sublineHtml =
          '<div class="model-card-subline">' +
            compositeBadgeHtml +
            // The column is a fixed width, so a locale with a longer sentence
            // truncates — carry the whole thing in the tooltip rather than
            // losing the end of it.
            '<span class="model-card-subline-text" title="' + U.escapeHtml(sublineText) + '">' +
              U.escapeHtml(sublineText) +
            '</span>' +
          '</div>';

        // From the id, as in the chat's picker and header (report #007).
        var name = U.formatModelDisplayName(m.id);
        var creatorIconHtml = providerIconHtml(modelIconKey(m.id), 20);
        var chevronHtml = '<span class="model-expand-chevron" title="' + U.escapeHtml(I18n.t('dashboard.expand_collapse')) + '">&#9662;</span>';

        // Active loaded class for pulsing border
        if (m.status === 'loaded') card.classList.add('active-loaded');

        // Card HTML — compact by default with availability bar, expand for full shard grid
        card.innerHTML =
          '<div class="model-card-title">' +
            '<div class="model-card-title-main">' +
              '<div class="model-card-name-row">' +
                creatorIconHtml +
                '<span class="model-name" title="' + U.escapeHtml(m.id) + '">' + U.escapeHtml(name) + '</span>' +
                // Mark pinned test models so they are not mistaken for a
                // recommendation — they exist to make speed results
                // comparable, not because they are the best choice to chat to.
                ((App.referenceModels && App.referenceModels.isReference(m.id))
                  ? '<span class="badge badge-purple" title="' +
                      U.escapeHtml(I18n.t('reference.badge_hint')) + '">' +
                      U.escapeHtml(I18n.t('reference.badge')) + '</span>'
                  : '') +
              '</div>' +
            '</div>' +
            // Coverage ribbon sits in the title row so it aligns horizontally
            // with the shard list / matrix columns below. Shown only in expanded
            // mode (compact mode uses the separate full-width availability bar).
            '<div class="model-card-title-health">' +
              (shards.length > 0 ? _buildCoverageRibbon(m, shards, safeId) : '') +
            '</div>' +
            // The row's sentence gets its own column, between the strip and
            // the controls. That space was empty at every width the dashboard
            // is actually read at, and putting the words there rather than
            // under the name keeps the row ONE line — the panel says more than
            // it did and is no taller for it.
            sublineHtml +
            '<div class="model-card-controls">' +
              gearHtml + chevronHtml +
            '</div>' +
          '</div>' +
          '<div class="model-card-shards">' +
            // SUMMARY FIRST, PARTS ON DEMAND.
            //
            // The card used to be two columns: five stacked boxes on the left
            // and a table of every part on the right, with a log under it. It
            // answered "where is each piece" at full volume and the three
            // questions someone actually opens a model for — is it safe, is it
            // private, what can I do — not at all, or in fragments.
            //
            // Now it says those three in sentences, and the per-part table is
            // a disclosure. That is Shneiderman's overview-first applied at the
            // right level: the table is the detail, not the overview.
            '<div class="model-card-expanded">' +
              '<div class="mce-summary">' +
                // The badge and the sentence share a line. The "3 PEERS
                // HOSTING" chip that used to sit beside them is gone: it said
                // the same number the sentence says, in the word the rest of
                // the panel stopped using.
                ((healthBadgeHtml || healthSentence)
                  ? '<div class="mce-headline">' + healthBadgeHtml + healthSentence + '</div>'
                  : '') +
                privacySectionHtml +
                placementSectionHtml +
                (fileIndicators ? '<div class="mce-file-warn">' + fileIndicators + '</div>' : '') +
                '<div class="mce-actions">' + actionHtml + removeHtml + '</div>' +
                '<div class="mce-spec">' + trustHeaderHtml + configGridHtml + '</div>' +
              '</div>' +
              // The reference half, both columns always shown. They were two
              // disclosure links; a link that only reveals what the card was
              // going to show anyway is a step the reader has to take for no
              // decision, and reads as a seam in the middle of the card.
              '<div class="mce-detail' + (m.has_header ? '' : ' mce-detail-noinfo') + '">' +
                (m.has_header
                  ? '<div class="mce-detail-info">' +
                      '<div class="gguf-metadata-panel" data-meta-panel="' + U.escapeHtml(m.id) + '"></div>' +
                    '</div>'
                  : '') +
                '<div class="mce-parts" data-shard-detail="' + safeId + '">' +
                  '<div class="mce-right-head">' +
                    _buildShardViewToggle() +
                  '</div>' +
                  '<div class="mce-right-body">' + _buildShardDetailBody(m, shards, safeId) + '</div>' +
                  // Was a live event log inside the card — a second rendering
                  // of what the Activity panel already holds, with its own
                  // store, signature cache and "ago" refresh loop. The panel
                  // takes a model filter now, so this points at it instead of
                  // duplicating it.
                  '<div class="mce-model-activity-link">' +
                    '<button type="button" class="btn-link" data-model-activity="' + U.escapeHtml(m.id) + '">' +
                    U.escapeHtml(I18n.t('activity.see_for_model')) + '</button>' +
                  '</div>' +
                '</div>' +
              '</div>' +
            '</div>' +
          '</div>' +
          '';

        if (swarmBody) swarmBody.appendChild(card);

        // A card that renders already-expanded (a re-render while the user has
        // it open) needs its technical details filled too — the click handler
        // that fills them on expand never runs in that case.
        if (!isCompact && m.has_header && App.models && App.models.loadMetadata) {
          App.models.loadMetadata(m.id);
        }

        // The pipeline-encrypted connector line is gone with the two-column
        // layout it was drawn across: it ran from the privacy panel on the
        // left to the first and last part rows on the right, and there is no
        // longer a left and a right. The privacy LINE says the same thing in
        // words, and the part rows keep their own 1ST / LAST badges.
        if (!isCompact) {
          requestAnimationFrame(function() {
            App.dashboard._applyPipelinePlan(card);
          });
        }
      });

      // Models no computer holds now (#452): every holder gave it back because
      // nobody ran it. Folded away below the rest, most recently run first —
      // this node can still run each one, so it stays listed while the
      // give-back is remembered (four weeks), with the one thing a reader can
      // do about it: get it again. Opened or not survives the 30 s re-render.
      if (heldBefore.length && swarmBody) {
        heldBefore.sort(function(a, b) {
          return ((b.held_before.last_ran || 0) - (a.held_before.last_ran || 0)) ||
            ((b.held_before.given_back || 0) - (a.held_before.given_back || 0));
        });
        var whenText = function(key, secs) {
          var days = Math.max(0, Math.floor((Date.now() / 1000 - secs) / 86400));
          return days === 0 ? I18n.t(key + '_today') : I18n.t(key, { count: days });
        };
        var heldRows = heldBefore.map(function(m) {
          var before = m.held_before;
          var facts = [];
          if (m.total_size_bytes) facts.push(U.formatBytes(m.total_size_bytes));
          facts.push(before.last_ran
            ? whenText('dashboard.held_before_ran', before.last_ran)
            : I18n.t('dashboard.held_before_never_ran'));
          facts.push(whenText('dashboard.held_before_given_back', before.given_back));
          return '<div class="held-before-row">' +
            '<div class="held-before-text">' +
              '<span class="held-before-name">' + U.escapeHtml(U.formatModelDisplayName(m.id)) + '</span>' +
              '<span class="held-before-facts">' + U.escapeHtml(facts.join(' · ')) + '</span>' +
            '</div>' +
            '<button type="button" class="btn-action btn-download" data-request-model="' + U.escapeHtml(m.id) + '">' +
              U.escapeHtml(I18n.t('dashboard.held_before_get_again')) + '</button>' +
          '</div>';
        }).join('');
        var heldGroup = document.createElement('details');
        heldGroup.className = 'models-held-before';
        heldGroup.open = !!S._heldBeforeOpen;
        heldGroup.innerHTML =
          '<summary class="models-group-head">' +
            '<span class="models-group-title">' + U.escapeHtml(I18n.t('dashboard.group_held_before')) + '</span>' +
            '<span class="models-group-count">' + heldBefore.length + '</span>' +
          '</summary>' +
          '<p class="held-before-note">' + U.escapeHtml(I18n.t('dashboard.held_before_note')) + '</p>' +
          heldRows;
        heldGroup.addEventListener('toggle', function() { S._heldBeforeOpen = heldGroup.open; });
        swarmBody.appendChild(heldGroup);
      }

      // --- Shared helpers for cloud + subscription card rendering ---
      function getCtxLen(cm) { return U.contextLength(cm); }
      var _nonChatPattern = /dall-e|tts|whisper|embed|moderation|davinci-\d|babbage-\d|text-embedding|audio/i;
      function sortCloudModels(models, sortBy) {
        var sorted = models.slice();
        if (sortBy === 'ctx-desc') sorted.sort(function(a, b) { return getCtxLen(b) - getCtxLen(a); });
        else if (sortBy === 'ctx-asc') sorted.sort(function(a, b) { return getCtxLen(a) - getCtxLen(b); });
        else if (sortBy === 'avail') sorted.sort(function(a, b) {
          var sa = S.modelStatus[a.id], sb = S.modelStatus[b.id];
          var rank = { up: 0, rate_limited: 1, timeout: 3, unavailable: 4, not_found: 5, error: 4 };
          var ra = sa ? (rank[sa.status] !== undefined ? rank[sa.status] : 2) : 2;
          var rb = sb ? (rank[sb.status] !== undefined ? rank[sb.status] : 2) : 2;
          if (ra !== rb) return ra - rb;
          return (sa ? sa.latency_ms : 99999) - (sb ? sb.latency_ms : 99999);
        });
        else if (sortBy === 'popular') sorted.sort(function(a, b) {
          var aNon = _nonChatPattern.test(a.id) ? 1 : 0, bNon = _nonChatPattern.test(b.id) ? 1 : 0;
          if (aNon !== bNon) return aNon - bNon;
          var ca = (a.meta && a.meta.created) || 0, cb = (b.meta && b.meta.created) || 0;
          if (ca !== cb) return cb - ca;
          var na = (a.name || a.id).toLowerCase(), nb = (b.name || b.id).toLowerCase();
          return na < nb ? -1 : na > nb ? 1 : 0;
        });
        else sorted.sort(function(a, b) {
          var na = (a.name || a.id).toLowerCase(), nb = (b.name || b.id).toLowerCase();
          return na < nb ? -1 : na > nb ? 1 : 0;
        });
        return sorted;
      }
      function renderCloudRow(cm) {
        var ctx = getCtxLen(cm);
        var ctxStr = ctx > 0 ? (ctx >= 1000000 ? (Math.round(ctx / 100000) / 10) + 'M' : ctx >= 1000 ? Math.round(ctx / 1000) + 'K' : ctx.toString()) : '';
        var pingHtml = App.providerHealth.modelBadgeHtml(cm.id);
        return '<div class="cloud-model-row" data-select-cloud="' + U.escapeHtml(cm.id) + '" title="' + U.escapeHtml(cm.id) + '">' +
          '<span class="cloud-model-row-name">' + U.escapeHtml(cm.name || cm.id) + '</span>' +
          (ctxStr ? '<span class="cloud-model-row-ctx">' + ctxStr + '</span>' : '<span class="cloud-model-row-ctx"></span>') +
          '<span class="cloud-model-row-ping">' + pingHtml + '</span></div>';
      }
      function renderRowsInto(container, models) {
        container.innerHTML = models.length > 0
          ? models.map(renderCloudRow).join('')
          : '<div class="cloud-model-empty">' + U.escapeHtml(I18n.t('dashboard.cloud_no_match')) + '</div>';
      }
      // Skip probing non-chat endpoints (DALL-E, Whisper, embeddings, moderation)
      // — they'd always 404 and add noise.
      function probableChatModels(models) {
        return models.filter(function(cm) { return !_nonChatPattern.test(cm.id); });
      }
      function renderProviderCard(opts) {
        var p = opts.provider, pLabel = PROVIDER_NAMES[p] || p, pModels = opts.models;
        var sorted = sortCloudModels(pModels, 'popular');
        var prefix = opts.idPrefix || 'cloud';
        var filterId = prefix + '-filter-' + p, sortId = prefix + '-sort-' + p, listId = prefix + '-list-wrap-' + p;
        var card = document.createElement('div');
        // Start collapsed by default
        card.className = 'model-card cloud-model cloud-card-collapsed' + (opts.cardClass ? ' ' + opts.cardClass : '');
        card.setAttribute('data-provider', p);
        var cardIconHtml = providerIconHtml(p, 18);
        var expandToggleHtml = '<span class="cloud-expand-toggle" data-cloud-expand="' + U.escapeHtml(p) + '">&#9662;</span>';
        var modelCountHtml = '<span class="cloud-provider-count" title="' +
          U.escapeHtml(I18n.t('dashboard.cloud_model_count', { count: pModels.length })) + '">' +
          pModels.length + '</span>';
        var isSub = typeof isSubscriptionProvider === 'function' && isSubscriptionProvider(p);
        // Auth-type pill — same styling as the top provider health bar
        // (tag-sub violet for subscription, tag-api neutral grey for API key).
        var authTagHtml = isSub
          ? '<span class="ph-tag tag-sub" title="' + U.escapeHtml(I18n.t('dashboard.cloud_sub_note')) + '">' + U.escapeHtml(I18n.t('dashboard.chip_subscription')) + '</span>'
          : '<span class="ph-tag tag-api" title="' + U.escapeHtml(I18n.t('dashboard.cloud_note', { provider: pLabel })) + '">' + U.escapeHtml(I18n.t('mode.api')) + '</span>';
        // Subscription cards put the auth-status badge into statusHtml (it gets
        // replaced by the CLI fetch). API-key cards have no separate status
        // badge — the tag-api pill alone conveys the auth mode.
        var statusHtml = opts.statusHtml || '';
        card.innerHTML =
          '<div class="cloud-card-header' + (opts.headerClass ? ' ' + opts.headerClass : '') + '">' +
            '<span class="cloud-provider-name">' + (cardIconHtml ? cardIconHtml + ' ' : '') + U.escapeHtml(pLabel) + modelCountHtml + '</span>' +
            '<span style="display:flex;align-items:center;gap:8px">' +
              statusHtml +
              authTagHtml +
              expandToggleHtml +
            '</span>' +
          '</div>' +
          '<div class="cloud-card-controls">' +
            '<input type="text" class="cloud-model-filter" id="' + filterId + '" placeholder="' + U.escapeHtml(I18n.t('dashboard.cloud_search')) + '" autocomplete="off">' +
            '<select class="cloud-model-sort" id="' + sortId + '">' +
              '<option value="popular">' + U.escapeHtml(I18n.t('dashboard.cloud_sort_newest')) + '</option>' +
              '<option value="az">' + U.escapeHtml(I18n.t('dashboard.sort_az')) + '</option>' +
              '<option value="ctx-desc">' + U.escapeHtml(I18n.t('dashboard.cloud_sort_ctx_desc')) + '</option>' +
              '<option value="ctx-asc">' + U.escapeHtml(I18n.t('dashboard.cloud_sort_ctx_asc')) + '</option>' +
              '<option value="avail">' + U.escapeHtml(I18n.t('dashboard.cloud_sort_ping')) + '</option>' +
            '</select>' +
          '</div>' +
          '<div class="cloud-model-list" id="' + listId + '"></div>' +
          '<div class="cloud-card-note">' + U.escapeHtml(opts.noteText || I18n.t('dashboard.cloud_note', { provider: pLabel })) + '</div>';
        opts.parentEl.appendChild(card);
        var listContainer = document.getElementById(listId);
        if (listContainer) renderRowsInto(listContainer, sorted);
        setTimeout(function() { App.providerHealth.probe(probableChatModels(sorted).slice(0, 20).map(function(cm) { return cm.id; })); }, 500);
        var filterEl = document.getElementById(filterId), sortEl = document.getElementById(sortId);
        var refreshRows = function() {
          var query = filterEl ? filterEl.value.toLowerCase().trim() : '';
          var sortBy = sortEl ? sortEl.value : 'popular';
          var filtered = query ? pModels.filter(function(cm) {
            return ((cm.name || '') + ' ' + cm.id + ' ' + (cm.meta && cm.meta.owned_by ? cm.meta.owned_by : '')).toLowerCase().indexOf(query) !== -1;
          }) : pModels;
          var s = sortCloudModels(filtered, sortBy);
          if (listContainer) renderRowsInto(listContainer, s);
          App.providerHealth.probe(probableChatModels(s).slice(0, 20).map(function(cm) { return cm.id; }));
        };
        if (filterEl) { filterEl.addEventListener('input', refreshRows); filterEl.addEventListener('paste', function() { setTimeout(refreshRows, 0); }); }
        if (sortEl) sortEl.addEventListener('change', function() {
          refreshRows();
          if (sortEl.value === 'avail') App.providerHealth.probe(probableChatModels(pModels).map(function(cm) { return cm.id; }).slice(0, 40));
        });
      }

      // --- Cloud providers (API-key + subscription unified) ---
      if (hasCloud || hasSubscription) {
        var byProvider = {};
        apiModels.forEach(function(cm) {
          var p = cm.provider || 'cloud';
          if (!byProvider[p]) byProvider[p] = [];
          byProvider[p].push(cm);
        });
        subscriptionModels.forEach(function(cm) {
          var p = cm.provider || 'subscription';
          if (!byProvider[p]) byProvider[p] = [];
          byProvider[p].push(cm);
        });

        var providerCount = Object.keys(byProvider).length;
        var totalModels = apiModels.length + subscriptionModels.length;
        var cloudSection = document.createElement('details');
        cloudSection.className = 'models-section';
        cloudSection.open = true;
        var cloudMeta = I18n.t('dashboard.providers_count', { count: providerCount, models: totalModels });
        cloudSection.innerHTML = '<summary class="models-section-header">' +
          '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" aria-hidden="true" class="models-section-logo" style="flex-shrink:0"><path d="M18 10h-1.26A8 8 0 1 0 9 20h9a5 5 0 0 0 0-10z" fill="var(--accent)"/></svg>' +
          '<span class="models-section-title">' + U.escapeHtml(I18n.t('settings.cloud_providers')) + '</span>' +
          '<span class="models-section-count">' + cloudMeta + '</span>' +
          '</summary>';
        var cloudBody = document.createElement('div');
        cloudBody.className = 'models-section-body';
        cloudSection.appendChild(cloudBody);
        list.appendChild(cloudSection);

        // Sort: subscription providers appear first (distinctive, usually fewer models)
        var providerOrder = Object.keys(byProvider).sort(function(a, b) {
          var aSub = typeof isSubscriptionProvider === 'function' && isSubscriptionProvider(a) ? 0 : 1;
          var bSub = typeof isSubscriptionProvider === 'function' && isSubscriptionProvider(b) ? 0 : 1;
          if (aSub !== bSub) return aSub - bSub;
          return a < b ? -1 : a > b ? 1 : 0;
        });

        providerOrder.forEach(function(p) {
          var isSub = typeof isSubscriptionProvider === 'function' && isSubscriptionProvider(p);
          if (isSub) {
            renderProviderCard({
              provider: p, models: byProvider[p], parentEl: cloudBody,
              cardClass: 'subscription-model-card', headerClass: 'subscription-card-header',
              statusHtml: '<span class="badge badge-claude" id="sub-status-' + p + '">' + U.escapeHtml(I18n.t('dashboard.chip_subscription')) + '</span>',
              noteText: I18n.t('dashboard.cloud_sub_note'),
              idPrefix: 'sub',
            });
          } else {
            renderProviderCard({ provider: p, models: byProvider[p], parentEl: cloudBody });
          }
        });

        if (hasSubscription) {
          // Fetch CLI status for subscription providers (dedup-coalesced across components)
          App.data.loadClaudeSubStatus().then(function(data) {
            if (!data || data.error) return;
            var statusEl = document.getElementById('sub-status-claude_subscription');
            if (!statusEl) return;
            var pills = [];
            if (data.authenticated) {
              pills.push('<span class="ph-tag tag-ok" title="' + U.escapeHtml(I18n.t('dashboard.sub_authenticated')) + '">\u2713 ' + U.escapeHtml(I18n.t('dashboard.sub_authenticated')) + '</span>');
              if (data.subscription_type) {
                var plan = U.capitalize(data.subscription_type);
                pills.push('<span class="ph-tag tag-plan">' + U.escapeHtml(plan) + '</span>');
              }
              if (data.cli_version) {
                // claude --version returns e.g. "2.0.5 (Claude Code)" — strip the suffix
                var ver = data.cli_version.replace(/\s*\(Claude Code\)\s*$/, '').trim();
                if (ver) pills.push('<span class="ph-tag tag-ver">v' + U.escapeHtml(ver) + '</span>');
              }
            } else {
              pills.push('<span class="ph-tag tag-down" title="' + U.escapeHtml(I18n.t('dashboard.sub_not_authenticated')) + '">\u26a0 ' + U.escapeHtml(I18n.t('dashboard.sub_not_authenticated')) + '</span>');
            }
            statusEl.outerHTML = pills.join('');
          }).catch(function() {});
        }

        if (Object.keys(S.modelStatus).length > 0) App.providerHealth.updateModelBadges();
      }
    },

    // Patch a single shard row in place. Returns true if state actually changed.
    _patchShardRow: function(row, opts) {
      if (!row) return false;
      var oldState = row.getAttribute('data-state');
      var newState = opts.state;
      var whereEl = row.querySelector('.shard-row-where');
      var swatchEl = row.querySelector('.shard-row-swatch');
      var existing = row.querySelector('.shard-row-piecebar');
      if (oldState !== newState) {
        row.setAttribute('data-state', newState);
        row.classList.add('shard-transitioning');
        setTimeout(function() { row.classList.remove('shard-transitioning'); }, 1500);
      }
      // The row says where the part is in words, so a live update rewrites
      // that sentence and the swatch beside it — it used to poke a glyph and
      // an abbreviation that no longer exist. `shard` is passed wherever the
      // caller has it, so the text comes from the SAME function the row was
      // built with rather than a second rendering of the same states.
      //
      // The swatch is the LOCALITY and the sentence is locality PLUS the
      // replica count, so they are set independently: a caller can know where
      // a part is without knowing how many other computers have a copy. When
      // it does not, it passes neither `shard` nor `whereText` and the
      // sentence is left alone rather than replaced by a shorter one.
      var loc = opts.loc || (opts.shard ? DS.shardLocality(opts.shard) : null);
      if (swatchEl && loc) swatchEl.setAttribute('data-loc', loc);
      if (whereEl) {
        var textNode = whereEl.lastChild;
        if (textNode && textNode.nodeType === 3) {
          if (opts.shard) textNode.nodeValue = _shardWhereText(opts.shard, loc);
          else if (opts.whereText !== undefined) textNode.nodeValue = opts.whereText;
        }
      }

      // The role badges — "Reads your prompt", "Removed", "Disagrees" — are
      // BUILD-TIME only. Nothing here refreshes them, and the live tick's
      // source (the stats shard registry) does not carry `disputed` or
      // `removed_by_user` to refresh them from. A badge can therefore outlive
      // its fact until the next full card rebuild: delete a disputed part and
      // the row keeps saying "Disagrees" for one refresh cycle. Narrow enough
      // to leave, documented so the next reader does not assume otherwise.

      // Piece-bar: add/update/remove to match current download state
      if (opts.peerDownloads && opts.peerDownloads.length > 0 && newState === 'downloading') {
        var newBar = _buildPieceBar(opts.peerDownloads, opts.dlPct || 0);
        if (existing) existing.outerHTML = newBar;
        else row.insertAdjacentHTML('beforeend', newBar);
      } else if (existing && newState !== 'downloading') {
        existing.remove();
      }
      return oldState !== newState;
    },

    updateShardsLive: function(acquisitions, shardRegistry, peerDownloads) {
      if (!acquisitions && !shardRegistry && !peerDownloads) return;
      var self = this;

      // Build a single rowId -> element map up front. The previous code
      // ran a fresh document.querySelector('[data-shard-row="..."]') per
      // shard per tick; with N models × M shards that's N×M tree scans
      // every 2 seconds. One querySelectorAll + map lookup is N×1 + O(N×M)
      // hash hits.
      var rowMap = {};
      var rows = document.querySelectorAll('[data-shard-row]');
      for (var ri = 0; ri < rows.length; ri++) {
        rowMap[rows[ri].getAttribute('data-shard-row')] = rows[ri];
      }
      function _findRow(rowId) {
        return rowMap[U.cssSafeAttr(rowId)] || null;
      }

      // Index peerDownloads by modelId/shardIndex for quick lookup during patches
      var pdIndex = {};
      if (peerDownloads && peerDownloads.length > 0) {
        peerDownloads.forEach(function(pd) {
          var k = pd.model_id + ':' + pd.shard_index;
          if (!pdIndex[k]) pdIndex[k] = [];
          pdIndex[k].push({ node_id: pd.node_id, progress_pct: pd.progress_pct || 0 });
        });
      }

      if (acquisitions) {
        acquisitions.forEach(function(acq) {
          var modelId = acq.model_id;
          if (!modelId) return;
          var safeId = U.safeId(modelId);

          var shardDetails = acq.shard_details || [];
          shardDetails.forEach(function(sd) {
            var rowId = safeId + '-' + sd.index;
            var row = _findRow(rowId);
            if (!row) return;

            // Same vocabulary the row was built with: a live update must not
            // flip "On this computer, ready now · also on 4 other computers"
            // into "MISSING". The download states resolve to the key's
            // `moving` wording plus the percentage.
            var dlPct = sd.progress_pct || 0;
            var newState = 'missing';
            var newLoc = 'absent';
            // `shard_details` carries index/state/progress only — it does NOT
            // know how many other computers hold this part. So this branch
            // writes the sentence only for the states it can describe in full.
            //
            // On `complete` it deliberately writes none: the finished row's
            // sentence is "On this computer, on disk · also on N other
            // computers", and only the shard registry knows N. Writing the
            // locality alone truncated it, and because the registry patch
            // below is SKIPPED on a tick where the registry has not changed,
            // the short version then stuck. Measured on a dev node: the tick
            // that completed the download said "· also on 4 other computers",
            // the very next tick dropped it, and it never came back — losing
            // exactly the fact that says whether losing this machine loses the
            // model. The state is still set, because leaving the row on
            // `downloading` is what makes the registry patch skip it.
            var statusText = I18n.t('shard.loc.absent');
            if (sd.state === 'complete') {
              newState = 'disk'; newLoc = 'disk';
              statusText = undefined;
            } else if (sd.state === 'verifying' || sd.state === 'downloading' || sd.state === 'pending') {
              newState = 'downloading'; newLoc = 'moving';
              statusText = I18n.t('shard.loc.moving') + (sd.state === 'pending' ? '' : ' \u2014 ' + dlPct + '%');
            }

            self._patchShardRow(row, {
              state: newState,
              loc: newLoc,
              whereText: statusText,
              peerDownloads: pdIndex[modelId + ':' + sd.index],
              dlPct: dlPct,
            });
          });

          // Update progress bar
          var progressEl = document.querySelector('[data-model-progress="' + safeId + '"]');
          if (progressEl && acq.total_bytes > 0) {
            var pct = U.dlPct(acq);
            var lastPct = parseInt(progressEl.getAttribute('data-last-pct') || '0', 10);
            if (pct >= lastPct) {
              progressEl.setAttribute('data-last-pct', '' + pct);
              var shardLabel = acq.downloaded_shards !== undefined ? I18n.t('dashboard.shard_progress_label', { dl: acq.downloaded_shards, total: acq.total_shards || shardDetails.length }) : I18n.t('dashboard.downloading_label');
              var textEl = progressEl.querySelector('.dl-progress-text');
              if (textEl) textEl.textContent = U.formatDlStatus(acq);
              var labelEl = progressEl.querySelector('.text-muted');
              if (labelEl) labelEl.textContent = shardLabel;
              var segs = progressEl.querySelectorAll('.dl-seg');
              if (segs.length > 0) {
                shardDetails.forEach(function(sd) {
                  if (segs[sd.index]) {
                    var segFill = segs[sd.index].querySelector('.dl-seg-fill');
                    var segPct = sd.state === 'complete' ? 100 : (sd.progress_pct || 0);
                    if (segFill) segFill.style.width = segPct + '%';
                  }
                });
              } else {
                var fillEl = progressEl.querySelector('.dl-fill');
                if (fillEl) fillEl.style.width = pct + '%';
              }
            }
          } else if (!progressEl && acq.total_bytes > 0 && acq.downloaded_bytes > 0) {
            var card = document.querySelector('[data-model-id="' + U.cssSafeAttr(modelId) + '"]');
            if (card && !card.querySelector('.dl-progress')) {
              var shardLabel2 = acq.downloaded_shards !== undefined ? I18n.t('dashboard.shard_progress_label', { dl: acq.downloaded_shards, total: acq.total_shards || '?' }) : I18n.t('dashboard.downloading_label');
              var progWrapper = document.createElement('div');
              progWrapper.innerHTML = _buildProgressBar({ safeId: safeId, pct: U.dlPct(acq), label: shardLabel2, rightText: U.formatDlStatus(acq) });
              var progDiv = progWrapper.firstChild;
              card.appendChild(progDiv);
              if (!card.classList.contains('downloading')) {
                card.classList.remove('partial');
                card.classList.add('downloading');
              }
            }
          }

        });
      }

      // Patch shard rows from shardRegistry (peer availability snapshot).
      // The backend stats cache ships the full registry on every 2s tick;
      // skip the DOM patch loop when the registry hasn't changed since the
      // previous tick so we don't burn the compositor on a static swarm.
      if (shardRegistry) {
        var regStr = JSON.stringify(shardRegistry);
        if (regStr === self._lastShardRegistryStr) {
          // Unchanged — skip the patch loop. Peer downloads block below still
          // runs to reflect in-flight state that comes from peer_downloads
          // (a separate field on the stats payload).
          shardRegistry = null;
        } else {
          self._lastShardRegistryStr = regStr;
        }
      }
      if (shardRegistry) {
        Object.keys(shardRegistry).forEach(function(modelId) {
          var safeId = U.safeId(modelId);
          var shards = shardRegistry[modelId] || [];
          shards.forEach(function(s) {
            var rowId = safeId + '-' + s.index;
            var row = _findRow(rowId);
            if (!row) return;
            var current = row.getAttribute('data-state') || 'missing';
            if (current === 'downloading') return;

            var pdKey = modelId + ':' + s.index;
            if (pdIndex[pdKey]) {
              // Active peer download — force downloading state
              var pct0 = pdIndex[pdKey][0] ? pdIndex[pdKey][0].progress_pct : 0;
              self._patchShardRow(row, {
                state: 'downloading',
                loc: 'moving',
                whereText: I18n.t('shard.loc.moving') + ' — ' + (pct0 || 0) + '%',
                peerDownloads: pdIndex[pdKey],
                dlPct: pct0,
              });
              return;
            }

            var newState;
            if (s.local && s.in_vram) newState = 'vram';
            else if (s.local) newState = 'disk';
            else if (s.holders > 0) newState = 'peer';
            else newState = 'missing';

            self._patchShardRow(row, { state: newState, shard: s });
          });
        });
      }

      // Peer downloads without accompanying registry entry — patch row as downloading
      if (peerDownloads && peerDownloads.length > 0) {
        peerDownloads.forEach(function(pd) {
          var safeId = U.safeId(pd.model_id);
          var rowId = safeId + '-' + pd.shard_index;
          var row = document.querySelector('[data-shard-row="' + U.cssSafeAttr(rowId) + '"]');
          if (!row) return;
          var cur = row.getAttribute('data-state');
          if (cur === 'vram' || cur === 'disk') return;
          var pct = pd.progress_pct || 0;
          self._patchShardRow(row, {
            state: 'downloading',
            loc: 'moving',
            whereText: I18n.t('shard.loc.moving') + ' — ' + pct + '%',
            peerDownloads: pdIndex[pd.model_id + ':' + pd.shard_index] || [pd],
            dlPct: pct,
          });
        });
      }
    },

    _peerSort: 'shards',
    _peerSortDir: 'desc',

    renderPeers: function(peers) {
      var list = document.getElementById('peers-list');
      var summary = document.getElementById('peers-summary');
      var pLoading = document.getElementById('peers-loading');
      if (pLoading) pLoading.remove();
      if (!list) return;

      // Skip the full <table> rebuild when none of the rendered fields
      // changed. peer_list bursts on swarm churn (multiple per second) —
      // each rebuild destroys ~20 rows and recreates them from a string.
      // The signature covers every field the row template uses; sort
      // direction is included so toggle clicks still trigger a rerender, and so
      // is whether the list came from the daemon: an empty list is worded by it.
      var reached = App.data.loadReachedDaemon('peers');
      var renderSig = (reached ? 'reached:' : 'unreached:') + (peers || []).map(function(p) {
        return (p.node_id || '') + '|' + (p.healthy ? 1 : 0) + '|' +
          (p.latency_ms || 0) + '|' + (p.hosted_shards || 0) + '|' +
          (p.trust_score || 0) + '|' + (p.is_lan_peer ? 1 : 0) + '|' +
          (p.is_pool_member ? 1 : 0) + '|' +
          (p.nickname || '') + '|' + (p.gpu || '') + '|' + (p.version || '') + '|' +
          (p.region || '') + '|' + (p.gpu_vram_mb || 0) + '|' +
          (p.hosted_models ? p.hosted_models.length : 0) + '|' +
          (p.swarm_use || '') + '|' + p.auto_manage + '|' + p.updates_itself + '|' +
          (p.inference_held_because || '') + '|' +
          (p.ran_for_them || 0) + '|' + (p.ran_for_us || 0) + '|' +
          (p.measured_min_rtt_ms || 0) + '|' + (p.rtt_samples || 0) + '|' +
          (p.reached || '') + '|' + (p.relayed_via || '') + '|' +
          (p.releases_behind == null ? '' : p.releases_behind) + '|' +
          (p.est_tokens_per_sec || 0) + '|' +
          // Uptime to the minute: the row shows it no finer, so a peer_list
          // burst inside the same minute still skips the rebuild.
          Math.floor((p.uptime_seconds || 0) / 60);
      }).sort().join('||') + '#' + App.dashboard._peerSort + ':' + App.dashboard._peerSortDir;
      if (App.dashboard._lastPeerRenderSig === renderSig) return;
      App.dashboard._lastPeerRenderSig = renderSig;

      // If the set of hosted shards changed since the last snapshot, refresh
      // pipeline plans on visible matrix cards. The initial card render often
      // 404s against /pipeline-plan because peers haven't announced shards
      // yet; without this the path stays invisible until the user toggles
      // list↔matrix views (which re-fetches the plan).
      var prev = App.dashboard._lastPeers || [];
      var shardSig = function(ps) {
        return (ps || []).map(function(p) {
          return (p.node_id || '') + ':' + (p.hosted_shards || 0);
        }).sort().join('|');
      };
      var changed = shardSig(prev) !== shardSig(peers);
      App.dashboard._lastPeers = peers || [];
      if (changed) {
        if (App.dashboard._pipelinePlanRefreshTimer) {
          clearTimeout(App.dashboard._pipelinePlanRefreshTimer);
        }
        App.dashboard._pipelinePlanRefreshTimer = setTimeout(function() {
          document.querySelectorAll('.model-card').forEach(function(card) {
            if (card.offsetParent === null) return;
            App.dashboard._applyPipelinePlan(card);
          });
        }, 500);
      }

      if (!peers || peers.length === 0) {
        if (summary) summary.textContent = '';
        // "No peers yet" is advice — share your address, wait for the swarm. It
        // is the wrong advice when the empty list came from a request that
        // FAILED rather than from a node that answered "none": nothing the
        // reader does about their swarm will help, because the page never
        // reached their own node.
        var msg = reached ? I18n.t('network.no_peers_yet') : I18n.t('network.peers_unreachable');
        list.innerHTML = '<div class="empty-state" style="padding:16px 0"><div class="empty-icon">\u{1F310}</div><p>' + U.escapeHtml(msg) + '</p></div>';
        return;
      }

      var lanCount = peers.filter(function(p) { return p.is_lan_peer; }).length;
      var healthyCount = peers.filter(function(p) { return p.healthy; }).length;
      if (summary) {
        summary.textContent = I18n.t('dashboard.peers_summary', { count: peers.length, lan: lanCount, healthy: healthyCount });
      }

      // A peer's region is a two-letter country code (the daemon passes on
      // nothing else); shown as the country's name in the reader's language,
      // through the same lookup the network map's tooltip uses. No flag: a
      // flag emoji renders as two bare letters on Windows.
      function _countryName(code) {
        return (App.networkMap && App.networkMap.countryName) ? App.networkMap.countryName(code) : code;
      }

      // The round trip a row shows: the least this node has measured to it
      // (`measured_min_rtt_ms`, the windowed minimum the network coordinates
      // are fed) where it has one — the last sample (`latency_ms`) carries
      // the far computer's scheduling delay and jumps between 5 and 150 ms
      // against one ~1 ms away (`api/admin.rs`) — else the last sample (#578).
      // A minimum is a claim only over a few samples, and never above the last
      // one: the window also takes forward acknowledgements, and a relayed
      // computer's first was a whole forward, 3,124 ms against a 578 ms last
      // sample (Proxmox, 2026-12-17).
      function _rttFromMinimum(p) {
        return typeof p.measured_min_rtt_ms === 'number' && (p.rtt_samples || 0) >= RTT_MIN_SAMPLES;
      }
      function _rttShown(p) {
        var last = p.latency_ms || null;
        if (!_rttFromMinimum(p)) return last;
        var least = Math.max(1, Math.round(p.measured_min_rtt_ms));
        return last ? Math.min(least, last) : least;
      }

      // Sort peers
      var sortKey = App.dashboard._peerSort;
      var sortDir = App.dashboard._peerSortDir;
      var sorted = peers.slice().sort(function(a, b) {
        var va, vb;
        if (sortKey === 'location') {
          // A computer that named no country goes last either way round.
          if (!a.region || !b.region) return (a.region ? 0 : 1) - (b.region ? 0 : 1);
          var c = _countryName(a.region).localeCompare(_countryName(b.region));
          return sortDir === 'asc' ? c : -c;
        }
        if (sortKey === 'name') {
          va = (a.nickname || a.node_id || '').toLowerCase();
          vb = (b.nickname || b.node_id || '').toLowerCase();
          return sortDir === 'asc' ? (va < vb ? -1 : va > vb ? 1 : 0) : (va > vb ? -1 : va < vb ? 1 : 0);
        }
        if (sortKey === 'latency') { va = _rttShown(a) || 99999; vb = _rttShown(b) || 99999; }
        else if (sortKey === 'shards') { va = a.hosted_shards || 0; vb = b.hosted_shards || 0; }
        else if (sortKey === 'trust') { va = a.trust_score || 0; vb = b.trust_score || 0; }
        else if (sortKey === 'for_you') { va = a.ran_for_us || 0; vb = b.ran_for_us || 0; }
        else if (sortKey === 'for_it') { va = a.ran_for_them || 0; vb = b.ran_for_them || 0; }
        else { va = a.healthy ? 1 : 0; vb = b.healthy ? 1 : 0; }
        return sortDir === 'asc' ? va - vb : vb - va;
      });

      // Render as sortable table
      function _sortArrow(key) {
        var isSorted = sortKey === key;
        var arrow = sortDir === 'asc' ? '\u25B2' : '\u25BC';
        return '<span class="sort-arrow">' + (isSorted ? arrow : '\u25B4') + '</span>';
      }
      function _thClass(key) { return sortKey === key ? ' class="sorted"' : ''; }

      var head = '<table class="peer-table"><thead><tr>' +
        '<th data-peer-sort="name"' + _thClass('name') + '>' + U.escapeHtml(I18n.t('dashboard.peer_col_name')) + _sortArrow('name') + '</th>' +
        '<th data-peer-sort="location"' + _thClass('location') + '>' + U.escapeHtml(I18n.t('dashboard.peer_col_location')) + _sortArrow('location') + '</th>' +
        '<th data-peer-sort="latency"' + _thClass('latency') + '>' + U.escapeHtml(I18n.t('dashboard.peer_col_latency')) + _sortArrow('latency') + '</th>' +
        '<th data-peer-sort="shards"' + _thClass('shards') + '>' + U.escapeHtml(I18n.t('dashboard.info_shards')) + _sortArrow('shards') + '</th>' +
        '<th data-peer-sort="trust"' + _thClass('trust') + '>' + U.escapeHtml(I18n.t('dashboard.peer_col_trust')) + _sortArrow('trust') + '</th>' +
        // What each computer and this one did for each other, in whole
        // requests, counted by THIS computer from what it saw itself
        // (`daemon::state::peer_exchange`) — not a balance, and it decides
        // nothing; it is here so a computer that only takes can be seen.
        '<th data-peer-sort="for_you"' + _thClass('for_you') + ' title="' + U.escapeHtml(I18n.t('dashboard.peer_col_did_for_you_tip')) + '">' + U.escapeHtml(I18n.t('dashboard.peer_col_did_for_you')) + _sortArrow('for_you') + '</th>' +
        '<th data-peer-sort="for_it"' + _thClass('for_it') + ' title="' + U.escapeHtml(I18n.t('dashboard.peer_col_you_did_for_it_tip')) + '">' + U.escapeHtml(I18n.t('dashboard.peer_col_you_did_for_it')) + _sortArrow('for_it') + '</th>' +
        '<th data-peer-sort="status"' + _thClass('status') + '>' + U.escapeHtml(I18n.t('dashboard.section_status')) + _sortArrow('status') + '</th>' +
        '</tr></thead><tbody>';

      // A figure and the name of its column: on a phone the row is stacked
      // under the computer's name and there is no column to look up at.
      function _cell(key, cls, html) {
        return '<td class="' + cls + '" data-label="' + U.escapeHtml(I18n.t(key)) + '">' + html + '</td>';
      }

      function _row(p) {
        var name = p.nickname || (p.node_id || 'unknown').substring(0, 12);
        var idSub = p.nickname ? '<span class="peer-id-sub">' + (p.node_id || '').substring(0, 8) + '</span>' : '';
        // Every peer says WHERE it is — on your local network or out on the
        // internet — and a device of your pool says so beside it: membership
        // and location are two facts (a pool device can be across the world,
        // a LAN computer need not be yours). Tailscale and Syncthing list a
        // machine's connection apart from its tags/folders the same way. The
        // header's counts stay one bucket each (Pool > LAN > Remote) so they
        // add up to the peers connected (`api/websocket.rs`).
        var lanBadge = (p.is_pool_member
          ? ' <span class="badge badge-green">' + U.escapeHtml(I18n.t('dashboard.peer_type_pool')) + '</span>'
          : '') +
          (p.is_lan_peer
            ? ' <span class="badge badge-purple lan-badge">' + U.escapeHtml(I18n.t('dashboard.peer_type_lan')) + '</span>'
            : ' <span class="badge badge-blue">' + U.escapeHtml(I18n.t('dashboard.peer_type_remote')) + '</span>');
        // Reached only through a relay (`reached`, `PeerLinks::reached`,
        // #578): every message to it goes through a third computer, named
        // from this same list where its circuit names one. A fact, not a
        // fault — the neutral tag; nothing is shown for a direct connection.
        if (p.reached === 'relayed') {
          var viaPeer = p.relayed_via
            ? peers.filter(function(q) { return q.node_id === p.relayed_via; })[0]
            : null;
          var viaName = viaPeer
            ? (viaPeer.nickname || (viaPeer.node_id || '').substring(0, 8))
            : (p.relayed_via ? p.relayed_via.substring(0, 8) : '');
          var relayTip = viaName
            ? I18n.t('dashboard.peer_relayed_tip', { via: viaName })
            : I18n.t('dashboard.peer_relayed_tip_unnamed');
          lanBadge += ' <span class="badge badge-os" title="' + U.escapeHtml(relayTip) + '">' +
            U.escapeHtml(I18n.t('dashboard.peer_relayed')) + '</span>';
        }
        // Its operating system, as the leaderboard names it (`U.osName`): the
        // family only, which is all a node sends. A computer on a build from
        // before the field sends none and gets no badge rather than a guess.
        var osLabel = U.osName(p.os);
        if (osLabel) {
          lanBadge += ' <span class="badge badge-os" title="' +
            U.escapeHtml(I18n.t('leaderboard.filter_os') + ': ' + osLabel) + '">' + U.escapeHtml(osLabel) + '</span>';
        }
        // An anchor holds no shards and serves no inference by design, so
        // without a label it reads as a broken peer. Shown in ADDITION to the
        // location tag rather than replacing it — where the anchor lives still
        // matters for latency.
        if (p.is_anchor) {
          lanBadge += ' <span class="badge badge-amber" title="' +
            U.escapeHtml(I18n.t('dashboard.peer_anchor_tip')) + '">' +
            U.escapeHtml(I18n.t('dashboard.peer_type_anchor')) + '</span>';
        }
        // Why the swarm will not run this computer's requests
        // (`daemon::state::swarm_use`), and the owner's settings behind it.
        // Not on an anchor: it holds no parts by design and its tag says so.
        function _flag(cls, label, tip) {
          lanBadge += ' <span class="badge ' + cls + '" title="' +
            U.escapeHtml(I18n.t(tip)) + '">' + U.escapeHtml(I18n.t(label)) + '</span>';
        }
        if (!p.is_anchor && p.swarm_use === 'too_few_parts') {
          _flag('badge-orange', 'dashboard.peer_shares_too_little', 'dashboard.peer_shares_too_little_tip');
        }
        if (p.swarm_use === 'too_far_behind') {
          _flag('badge-orange', 'dashboard.peer_out_of_date', 'dashboard.peer_out_of_date_tip');
        }
        if (!p.is_anchor && p.auto_manage === false) {
          _flag('badge-amber', 'dashboard.peer_auto_manage_off', 'dashboard.peer_auto_manage_off_tip');
        }
        if (p.updates_itself === false) {
          _flag('badge-amber', 'dashboard.peer_updates_off', 'dashboard.peer_updates_off_tip');
        }
        // Why it takes no work for other computers just now, in its own word
        // (`NodeCapability::inference_held_because`, #578): the table showed it
        // online and nothing more while it refused every request.
        var HELD_BECAUSE = {
          graphics_gone: ['badge-orange', 'dashboard.peer_held_graphics_gone', 'dashboard.peer_held_graphics_gone_tip'],
          stalled: ['badge-orange', 'dashboard.peer_held_stalled', 'dashboard.peer_held_stalled_tip'],
          metered: ['badge-amber', 'dashboard.peer_held_metered', 'dashboard.peer_held_metered_tip'],
          cooling: ['badge-amber', 'dashboard.peer_held_cooling', 'dashboard.peer_held_cooling_tip'],
          updating: ['badge-amber', 'dashboard.peer_held_updating', 'dashboard.peer_held_updating_tip'],
        };
        // Its own word, from another computer: only a key of the map itself
        // (a `constructor` would find the object's inherited one).
        var held = Object.prototype.hasOwnProperty.call(HELD_BECAUSE, p.inference_held_because)
          ? HELD_BECAUSE[p.inference_held_because] : null;
        if (held) _flag(held[0], held[1], held[2]);
        // At its storage limit with nothing it would give back for a new part
        // (`StorageRoom::full`, #400): the network hands it no part to fetch.
        // Not beside "Auto-download off", which already says it fetches none.
        if (!p.is_anchor && p.auto_manage !== false && p.storage_full === true) {
          _flag('badge-amber', 'dashboard.peer_storage_full', 'dashboard.peer_storage_full_tip');
        }
        // A computer this one has run many requests for, that has run none of
        // this one's. Not on your own devices or an anchor (which runs nothing
        // by design). Its tip says it may be serving others: only what passed
        // between these two computers is counted.
        var ranForThem = p.ran_for_them || 0;
        var ranForUs = p.ran_for_us || 0;
        if (!p.is_anchor && !p.is_pool_member && ranForThem >= TAKES_ONLY_AFTER && ranForUs === 0) {
          lanBadge += ' <span class="badge badge-orange" title="' +
            U.escapeHtml(I18n.t('dashboard.peer_takes_only_tip', { count: ranForThem })) + '">' +
            U.escapeHtml(I18n.t('dashboard.peer_takes_only')) + '</span>';
        }
        var dotClass = p.healthy ? 'online' : 'degraded';
        var rtt = _rttShown(p);
        var latency = rtt ? rtt + 'ms' : '\u2014';
        if (rtt && _rttFromMinimum(p)) {
          latency = '<span title="' + U.escapeHtml(I18n.t('dashboard.peer_rtt_tip', {
            count: p.rtt_samples, min: rtt, last: p.latency_ms || rtt
          })) + '">' + latency + '</span>';
        }
        var shards = p.hosted_shards || 0;
        // A peer that has never done work for us sits at the starting score,
        // so every peer on a quiet node reads "50%" — which says we measured
        // something when we measured nothing, and reads to anyone else as
        // "half of these machines are dodgy". Same rule the rest of this
        // codebase follows for an unknown quantity: unknown is not a number
        // (`PeerResidency::WarmAmountUnknown`, `bandwidth.totals()` answering
        // None). Shown only once it has moved off the default.
        var trustPct = p.trust_score !== undefined ? Math.round(p.trust_score * 100) : null;
        var trustObserved = trustPct !== null && trustPct !== DEFAULT_TRUST_PCT;
        var trust = trustObserved
          ? trustPct + '%'
          : '<span title="' + U.escapeHtml(I18n.t('dashboard.peer_trust_unobserved')) + '">\u2014</span>';
        var status = p.healthy ? I18n.t('dashboard.health_healthy') : I18n.t('dashboard.peer_degraded');
        // Meta line under the peer name: version + GPU. Version is gossiped by
        // every node and makes it obvious at a glance when a peer is on an older
        // build (a real help when a bug behaves differently across machines).
        var verText = p.version ? 'v' + U.escapeHtml(p.version) : '';
        // How many releases behind the newest this node knows of
        // (`releases_behind`, #578): one behind still takes part; two or more
        // set it aside, and its "Out of date" tag says why.
        var behindText = (typeof p.releases_behind === 'number' && p.releases_behind >= 1)
          ? U.escapeHtml(I18n.t('dashboard.peer_releases_behind', { count: p.releases_behind }))
          : '';
        // Its own estimate of a 7B model's speed (`est_tokens_per_sec`,
        // measured on a processor, read off the card's memory speed on a
        // card), on the hardware's tip: 0 from a computer that sent none.
        var speedTip = p.est_tokens_per_sec > 0
          ? '\n' + I18n.t('dashboard.peer_speed_tip', { rate: Math.round(p.est_tokens_per_sec) })
          : '';
        var hwText = '';
        if (p.gpu) {
          // Vendor marker from the reported adapter name. Purely cosmetic, and
          // the full name stays in the text, so an unrecognised vendor just
          // gets the neutral mark rather than a wrong one.
          var g = String(p.gpu).toLowerCase();
          var vendor = g.indexOf('nvidia') >= 0 || g.indexOf('geforce') >= 0 || g.indexOf('rtx') >= 0 || g.indexOf('quadro') >= 0 || g.indexOf('tesla') >= 0
            ? '\u25B2'
            : (g.indexOf('amd') >= 0 || g.indexOf('radeon') >= 0
                ? '\u25CF'
                : (g.indexOf('intel') >= 0 || g.indexOf('arc') >= 0
                    ? '\u25A0'
                    : (g.indexOf('apple') >= 0 ? '\u25C6' : '\u25AB')));
          // Its memory beside its name: that is what decides which models
          // the card can run, and two cards of one name can differ in it.
          var vram = p.gpu_vram_mb ? ' (' + U.formatMB(p.gpu_vram_mb) + ')' : '';
          hwText = '<span title="' + U.escapeHtml(I18n.t('dashboard.gpu_label') + ': ' + p.gpu + vram + speedTip) + '">' +
            vendor + ' ' + U.escapeHtml(p.gpu + vram) + '</span>';
        } else if (p.version) {
          // Only claim "CPU" once the peer has actually reported a capability
          // (version is part of it) — otherwise we would label a peer we simply
          // have not heard from yet.
          //
          // Name the processor when the peer sent one, the same way a graphics
          // card is named. "CPU" on its own said nothing — a fanless mini-PC
          // and a sixteen-core server were indistinguishable, and one of them
          // may be the fastest machine on the network. Older peers send no
          // processor details and keep the bare label.
          var cpuText = I18n.t('dashboard.cpu_label');
          var cpuTip = I18n.t('dashboard.peer_cpu_only_tip');
          if (p.cpu && p.cpu.name) {
            cpuText = U.escapeHtml(p.cpu.name);
            if (p.cpu.cores) cpuText += ' ' + U.escapeHtml(I18n.t('hw.cores', { cores: p.cpu.cores }));
            cpuTip += ' \u2014 ' + p.cpu.name;
          }
          hwText = '<span title="' + U.escapeHtml(cpuTip + speedTip) + '">\u2699 ' + cpuText + '</span>';
        }
        // How long it has been up (a computer that keeps restarting shows here
        // first) and how many models it holds parts of, named on hover.
        var upText = p.uptime_seconds
          ? U.escapeHtml(I18n.t('dashboard.peer_uptime', { time: U.formatUptime(p.uptime_seconds) }))
          : '';
        var models = p.hosted_models || [];
        var modelsText = models.length
          ? '<span title="' + U.escapeHtml(models.map(function(m) { return U.formatModelDisplayName(m); }).join(', ')) + '">' +
            U.escapeHtml(I18n.t('dashboard.peer_models', { count: models.length })) + '</span>'
          : '';
        var metaParts = [verText, behindText, hwText, upText, modelsText].filter(Boolean);
        var gpu = metaParts.length
          ? '<div class="text-muted peer-meta">' + metaParts.join(' · ') + '</div>'
          : '';
        var where = p.region
          ? '<span title="' + U.escapeHtml(I18n.t('dashboard.peer_location_tip')) + '">' + U.escapeHtml(_countryName(p.region)) + '</span>'
          : '<span class="text-muted">—</span>';

        return '<tr>' +
          '<td><div class="peer-name-cell"><span class="status-dot ' + dotClass + '"></span><span class="peer-nick">' + U.escapeHtml(name) + '</span>' + idSub + lanBadge + '</div>' + gpu + '</td>' +
          _cell('dashboard.peer_col_location', '', where) +
          _cell('dashboard.peer_col_latency', 'mono', latency) +
          _cell('dashboard.info_shards', 'mono', shards) +
          _cell('dashboard.peer_col_trust', 'mono', trust) +
          _cell('dashboard.peer_col_did_for_you', 'mono', ranForUs ? U.formatCount(ranForUs) : '\u2014') +
          _cell('dashboard.peer_col_you_did_for_it', 'mono', ranForThem ? U.formatCount(ranForThem) : '\u2014') +
          '<td><span class="status-dot ' + dotClass + '" style="display:inline-block;vertical-align:middle;margin-right:4px"></span>' + U.escapeHtml(status) + '</td>' +
          '</tr>';
      }

      // A computer whose requests the swarm does not run — too far behind the
      // newest release (cut off, it comes back to be judged again) or sharing
      // too few parts — is listed in its own section below, so the rows on
      // top are the computers taking part. Decided by the same verdicts as
      // the row's own tags (`swarm_use`; an anchor holds nothing by design).
      // One table, a second <tbody> under its own heading row, so the columns
      // line up and one header sorts both (two tables sized their columns
      // apart). Prior art: Bitcoin Core's peers window (`RPCConsole::
      // showOrHideBanTableIfRequired`) lists banned peers under the peer
      // table, with their own heading, shown only when there are any.
      function _setAside(p) {
        return p.swarm_use === 'too_far_behind' ||
          (!p.is_anchor && p.swarm_use === 'too_few_parts');
      }
      var taking = sorted.filter(function(p) { return !_setAside(p); });
      var setAside = sorted.filter(_setAside);
      var html = head + taking.map(_row).join('') + '</tbody>';
      if (setAside.length) {
        html += '<tbody class="peers-set-aside">' +
          '<tr class="peers-set-aside-head"><td colspan="8">' +
          '<div class="peers-set-aside-title">' + U.escapeHtml(I18n.t('dashboard.peers_set_aside', { count: setAside.length })) + '</div>' +
          '<div class="text-muted text-2xs">' + U.escapeHtml(I18n.t('dashboard.peers_set_aside_desc')) + '</div>' +
          '</td></tr>' + setAside.map(_row).join('') + '</tbody>';
      }
      list.innerHTML = html + '</table>';
    },

    loadNetworkData: async function() {
      // `loadPeers` does not reject — it records whether it reached the daemon
      // and returns what it has, so `renderPeers` above picks the right wording
      // for an empty list. This catch used to be the failure branch and could
      // never run; worse, it rendered the SAME "no peers yet" advice as
      // success, so the one place written to handle a failure said nothing
      // about it. Kept only for a genuine throw from the render itself.
      try {
        var peers = await App.data.loadPeers();
        App.dashboard.renderPeers(peers);
      } catch (e) {
        var list = document.getElementById('peers-list');
        var pLoading2 = document.getElementById('peers-loading');
        if (pLoading2) pLoading2.remove();
        if (list) {
          list.innerHTML = '<div class="empty-state" style="padding:16px 0"><div class="empty-icon">\u{1F310}</div><p>' +
            U.escapeHtml(I18n.t('network.peers_unreachable')) + '</p></div>';
        }
      }
    },

    updateAcquisitionProgress: function(acquisitions) {
      if (!acquisitions || acquisitions.length === 0) return;
      acquisitions.forEach(function(status) {
        var modelId = status.model_id;
        if (!modelId) return;
        if (!S.activeAcquisitions[modelId]) {
          // Skip stale complete/failed entries we aren't tracking
          var isFailed = status.state === 'failed' || (typeof status.state === 'object' && status.state && status.state.failed);
          if (status.state === 'complete' || isFailed || status.overall_pct >= 100) {
            return;
          }
          S.activeAcquisitions[modelId] = { started: Date.now() };
        }
        // Skip if already completed/failed — don't re-render the progress bar
        if (S.activeAcquisitions[modelId]._completeFired || S.activeAcquisitions[modelId]._failFired) {
          return;
        }
        App.dashboard.renderAcquisitionPanel(modelId, status);

        // Detect completion: explicit state OR all tracked shards at 100%
        var isComplete = status.state === 'complete';
        if (!isComplete && status.shard_details && status.shard_details.length > 0) {
          isComplete = status.shard_details.every(function(sd) { return sd.state === 'complete'; });
        }
        if (!isComplete && status.overall_pct >= 100) {
          isComplete = true;
        }

        // Remove download bar immediately on complete or fail
        function _removeDownloadBar(mid) {
          var safeId2 = U.safeId(mid);
          var progBar = document.querySelector('[data-model-progress="' + safeId2 + '"]');
          if (progBar) progBar.remove();
          var card2 = document.querySelector('[data-model-id="' + U.cssSafeAttr(mid) + '"]');
          if (card2) card2.classList.remove('downloading');
        }

        if (isComplete && !S.activeAcquisitions[modelId]._completeFired) {
          S.activeAcquisitions[modelId]._completeFired = true;
          // Flash "Download complete" then fade out
          var safeIdC = U.safeId(modelId);
          var progBarC = document.querySelector('[data-model-progress="' + safeIdC + '"]');
          if (progBarC) {
            progBarC.innerHTML = '<div class="dl-complete-flash">' + U.escapeHtml(I18n.t('dashboard.download_complete')) + '</div>';
            progBarC.classList.add('dl-complete');
            setTimeout(function() { _removeDownloadBar(modelId); }, 3000);
          }
          // Toast handled by backend activity_event (model_download_complete / hf_download_complete)
          // Keep activeAcquisitions entry with _completeFired flag for 30s so incoming
          // stats_update messages don't re-create the download bar (backend removes
          // acquisition_progress after 5s, but WS messages can arrive in between)
          setTimeout(function() { App.dashboard.loadInitial({ force: true }); }, 3500);
          setTimeout(function() { delete S.activeAcquisitions[modelId]; }, 30000);
        } else if (!isComplete && (status.state === 'failed' || (typeof status.state === 'object' && status.state && status.state.failed)) && !S.activeAcquisitions[modelId]._failFired) {
          S.activeAcquisitions[modelId]._failFired = true;
          _removeDownloadBar(modelId);
          // Toast handled by backend activity_event (shard_download_failed / hf_download_failed)
          setTimeout(function() { delete S.activeAcquisitions[modelId]; }, 5000);
        }
      });
    },

    renderAcquisitionPanel: function(modelId, status) {
      if (!status) return;
      if (!S.activeAcquisitions[modelId]) return;
      var safeId = U.safeId(modelId);
      var card = document.querySelector('[data-model-id="' + U.cssSafeAttr(modelId) + '"]');
      if (!card) {
        App.models.load();
        App.dashboard.loadInitial();
        return;
      }

      var stateName = typeof status.state === 'string' ? status.state : 'unknown';

      if (stateName === 'complete') {
        if (!card.classList.contains('ready')) {
          setTimeout(function() { App.dashboard.loadInitial(); }, 1500);
        }
        return;
      }

      if (!card.classList.contains('downloading')) {
        card.classList.remove('partial');
        card.classList.add('downloading');
      }

      var progressEl = card.querySelector('.dl-progress');
      if (!progressEl) {
        progressEl = document.createElement('div');
        progressEl.className = 'dl-progress';
        progressEl.setAttribute('data-model-progress', safeId);
        card.appendChild(progressEl);
      }

      var cancelBtn = '<button class="btn btn-sm" style="padding:1px 6px;font-size:0.7rem;line-height:1.2" data-cancel-download="' + U.escapeHtml(modelId) + '" title="' + U.escapeHtml(I18n.t('shard.cancel_download')) + '">&times; ' + U.escapeHtml(I18n.t('actions.cancel')) + '</button>';
      var wrapper = document.createElement('div');
      // `label` and `rightText` are text: buildProgressBar escapes them.
      wrapper.innerHTML = _buildProgressBar({ safeId: safeId, pct: U.dlPct(status), label: I18n.t('dashboard.downloading_data'), rightText: U.formatDlStatus(status), cancelBtn: cancelBtn });
      progressEl.innerHTML = wrapper.firstChild.innerHTML;
    }
  };
})();
