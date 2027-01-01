'use strict';

// ============================================================================
// SwarmLLM — Models Component
// Model loading, the model picker, the part-download request
// (App.hf.downloadShards), metadata, auto-manage, cancel/remove/unload,
// shutdown
// ============================================================================

(function() {
  var S = App.state;
  var U = App.utils;

  // ========================================================================
  // HuggingFace Module
  // Just download helpers now — the modal browser (search / sort /
  // _renderResults / toggleTaskChip) was replaced by the inline Models
  // tab browser in swarm-tab.js. Surface trimmed to the one function
  // still called externally: downloadShards.
  // ========================================================================
  App.hf = {
    /**
     * Centralized HF shard download request.
     * @param {Object} body - Request body (repo_id, filename, shards?, model_id?, peer_fair_share?)
     * @returns {Promise<{ok: boolean, data: Object, errorMsg: string|null}>}
     */
    downloadShards: async function(body) {
      var resp = await App.authFetch('/api/admin/hf/download-shards', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      // A gateway's HTML error page is not JSON: read as a refusal with no
      // body rather than thrown, so every caller's `r.ok` branch reports it.
      var data = await resp.json().catch(function () { return {}; });
      var errorMsg = null;
      if (!resp.ok) {
        errorMsg = U.extractErrorMessage(data, I18n.t('shard.download_failed', { error: '' }));
      }
      return { ok: resp.ok, data: data, errorMsg: errorMsg };
    }
  };

  // ========================================================================
  // Model loading + selection + dropdown
  // ========================================================================

  // A name as the picker's search compares it: letters and digits only.
  function searchable(text) {
    return text.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, '');
  }

  App.models = {
    // The models a chat can be had with, each with its name and where it runs
    // — the ONE reading the model picker and Compare share. Compare listed the
    // raw catalogue (an embedding model and a nameless entry among it) and
    // called "local" any model this computer held a part of, which the picker
    // put under the swarm (field report 2026-12-18).
    //
    // Ready: loaded, or every part reachable. A model whose header says it
    // cannot write replies (an embedding model, or a family this build has no
    // loader for) is not offered: it was, and answered with one word repeated
    // for 30 s (field report 2026-10-15); the daemon refuses it either way.
    // Named from the id, like the chat header and the reply tag: the file's
    // own `name` is whatever its uploader wrote (four Qwen2.5 0.5B
    // quantisations shared one, a Q8_0 file called itself "AWQ") and never
    // says which quantisation it is (report #007). `local` is a model a request
    // would be ANSWERED here (`runs_here`, the router's own predicate), not one
    // this computer merely holds: a node short of memory holds models whole that
    // a peer computes, and the picker listed them "on this computer" (field
    // report 2026-12-18; the privacy banner's gotcha #484 is the same mix-up).
    chatChoices: function(adminModels) {
      return (adminModels || []).filter(function(m) {
        var isReady = m.status === 'loaded' || m.status === 'ready' ||
          (m.global_available === m.shard_count && m.shard_count > 0);
        return isReady && !m.cannot_chat;
      }).map(function(m) {
        return {
          model: m,
          id: m.id,
          name: U.formatModelDisplayName(m.id),
          group: m.runs_here ? 'local' : 'swarm'
        };
      });
    },

    // What a reader chooses a model by, under its name in the picker: is it
    // loaded, how large is it, how much text can it take, which quantisation.
    // The name alone was the file's, ending in one word of jargon (field
    // report 2026-12-23, #711).
    factsLine: function(m) {
      var facts = [];
      if (m.status === 'loaded') facts.push(I18n.t('models.already_loaded'));
      // Measured on the last replies here; `showOutlook` adds an estimate to a
      // model that has none.
      if (m.wrote_tok_per_sec) facts.push(App.models.pace(m.wrote_tok_per_sec));
      if (m.total_size_bytes) facts.push(U.formatBytes(m.total_size_bytes));
      var ctx = U.contextLength(m);
      if (ctx) facts.push(I18n.t('models.context_k_abbr', { n: Math.round(ctx / 1024) }));
      var name = U.formatModelDisplayName(m.id);
      var plain = U.formatModelDisplayName(m.id, { hideQuant: true });
      // The words the short name leaves out: the quantisation.
      var left = name.split(' ').filter(function(w) { return plain.split(' ').indexOf(w) === -1; });
      if (left.length) facts.push(left.join(' '));
      return facts.join(' \u00b7 ');
    },

    // A writing speed, no finer than it is known.
    pace: function(tokPerSec) {
      var n = tokPerSec >= 20 ? Math.round(tokPerSec / 5) * 5 : Math.round(tokPerSec);
      return (n < 1 ? '<1' : '~' + n) + ' ' + I18n.t('compare.tok_per_sec');
    },

    load: async function() {
      try {
        await App.settings.ensureApiKey();
        var result = await App.data.loadModels();
        var adminModels = result.models;
        var providerModels = result.cloudModels;

        // An empty list because we could not ASK is not an empty list.
        //
        // `fetch` does not reject on an HTTP error status, so a 401 from a
        // rotated API key, a 500 or a 503 used to arrive here indistinguishable
        // from "this node has no models" — and everything below acts on that:
        // the dashboard list is replaced with the first-run empty state, and
        // `updateChatAvailability(hasAny)` DISABLES the chat box on a
        // fully-configured node.
        //
        // So when nothing came back AND we could not reach the daemon, leave
        // the page as it is. A model list one refresh out of date is a far
        // smaller lie than "you have no models", and the next tick fixes it.
        // A list that failed ALONE comes back as the last one held
        // (`App.data.loadModels`): before, a failed cloud list beside a good
        // local one emptied the picker of every cloud model, and chat with it
        // on a node that had nothing else (#69).
        var reachedDaemon = App.data.loadReachedDaemon('models') &&
          App.data.loadReachedDaemon('cloudModels');
        if (!reachedDaemon && adminModels.length === 0 && providerModels.length === 0) {
          return;
        }

        App.dashboard.renderModels(adminModels, providerModels);

        var readyModels = App.models.chatChoices(adminModels);
        var hasAny = readyModels.length > 0 || providerModels.length > 0;

        var groups = [];
        S._modelDropdownData = [];

        if (readyModels.length > 0) {
          var localItems = [];
          var swarmItems = [];
          readyModels.forEach(function(choice) {
            var m = choice.model;
            var item = { id: m.id, name: choice.name, facts: App.models.factsLine(m), group: choice.group, encrypted: !!m.encrypted_pipeline, neverDefault: !!m.never_default, pace: m.wrote_tok_per_sec ? App.models.pace(m.wrote_tok_per_sec) : '', readsPictures: m.pictures === 'now' || m.pictures === 'after_a_fetch' };
            if (choice.group === 'swarm') { swarmItems.push(item); } else { localItems.push(item); }
          });
          // By name, numbers as numbers: the daemon lists them in no order.
          [localItems, swarmItems].forEach(function(items) {
            items.sort(function(a, b) { return a.name.localeCompare(b.name, undefined, { numeric: true }); });
          });
          if (localItems.length > 0) {
            groups.push({ key: 'local', label: I18n.t('models.group_local'), items: localItems });
            S._modelDropdownData = S._modelDropdownData.concat(localItems);
          }
          if (swarmItems.length > 0) {
            groups.push({ key: 'swarm', label: I18n.t('models.group_network'), items: swarmItems });
            S._modelDropdownData = S._modelDropdownData.concat(swarmItems);
          }
        }

        if (providerModels.length > 0) {
          var byProvider = {};
          providerModels.forEach(function(m) {
            var p = m.provider || 'cloud';
            if (!byProvider[p]) byProvider[p] = [];
            byProvider[p].push(m);
          });
          Object.keys(byProvider).forEach(function(p) {
            var items = byProvider[p].map(function(m) {
              var item = { id: m.id, name: m.name || m.id, group: p, provider: p };
              if (m.meta) item.meta = m.meta;
              return item;
            });
            items.sort(function(a, b) {
              var na = a.name.toLowerCase(), nb = b.name.toLowerCase();
              return na < nb ? -1 : na > nb ? 1 : 0;
            });
            groups.push({ key: p, label: (PROVIDER_NAMES[p] || p) + I18n.t('models.cloud_suffix'), items: items });
            S._modelDropdownData = S._modelDropdownData.concat(items);
          });
        }

        App.models.renderDropdown(groups, hasAny);

        if (hasAny) {
          var allIds = S._modelDropdownData.map(function(m) { return m.id; });
          var sessionModel = S.currentSessionId && S.sessions[S.currentSessionId] ? S.sessions[S.currentSessionId].model : null;
          var savedModel = null;
          try { savedModel = localStorage.getItem(App.CURRENT_MODEL_KEY); } catch (e) {}
          // With no choice of the reader's own, never a model with its safety
          // training removed that the owner did not choose — a fresh node
          // pre-selected one (field report 2026-10-15). It stays in the list.
          // The remembered pick is not proof of a choice (a silent default is
          // remembered too); an open conversation on the model is, and so is
          // a pick made on this page.
          var neverDefault = {};
          S._modelDropdownData.forEach(function(m) { if (m.neverDefault) neverDefault[m.id] = true; });
          if (savedModel && neverDefault[savedModel] && savedModel !== S._readerPickedModel) savedModel = null;
          var preferred = sessionModel || savedModel || S._startWith;
          var found = preferred && allIds.indexOf(preferred) !== -1;
          var firstDefault = S._modelDropdownData.filter(function(m) { return !m.neverDefault; })[0];
          var pick = found ? preferred : (firstDefault && firstDefault.id);
          if (pick) {
            App.models.selectDropdown(pick, { silent: true, byDefault: !sessionModel && !savedModel });
          } else {
            S.currentModel = '';
            updateModelDropdownLabel(I18n.t('models.select_model'));
          }
          // Asked with nothing picked too: where every model listed is one never
          // opened on, the daemon still names the one it would answer with.
          if (!sessionModel && !savedModel && !S._startWithSettled) App.models.startWithTheBest(pick || '');
        } else {
          S.currentModel = '';
          updateModelDropdownLabel(I18n.t('models.select_model'));
        }

        App.models.syncMobile();
        U.updateChatAvailability(hasAny);
        if (App.chat && App.chat.updateChatHeader) App.chat.updateChatHeader();
        if (App.chat && App.chat.renderSessionList) App.chat.renderSessionList();
        // The empty state names the picked model and offers the swarm
        // catalogue, so a changed model list changes it. Asked of the DOM,
        // not of the session — see `App.chat.refreshEmptyState`.
        if (App.chat && App.chat.refreshEmptyState) App.chat.refreshEmptyState();
      } catch (e) {
        App.ui.showBanner('error', I18n.t('errors.server_unreachable'));
      }
    },

    renderDropdown: function(groups, hasAny) {
      var list = document.getElementById('model-dropdown-list');
      if (!list) return;
      list.innerHTML = '';

      if (!hasAny) {
        var peerCount = (App.data.cache && App.data.cache.stats) ? (App.data.cache.stats.peers || 0) : 0;
        if (peerCount > 0) {
          list.innerHTML = '<div class="model-dropdown-empty">' +
            I18n.t('models.discovering') +
            '<br><span style="font-size:0.72rem;color:var(--text-muted)">' +
            I18n.t('models.discovering_hint', { count: peerCount }) +
            '</span></div>';
        } else {
          list.innerHTML = '<div class="model-dropdown-empty">' +
            I18n.t('models.no_models') +
            '<br><span style="font-size:0.72rem;color:var(--text-muted)">' +
            I18n.t('models.no_models_hint') +
            '</span></div>';
        }
        return;
      }

      groups.forEach(function(g) {
        var groupEl = document.createElement('div');
        groupEl.className = 'model-dropdown-group';
        groupEl.setAttribute('data-group', g.key);

        var header = document.createElement('div');
        header.className = 'model-dropdown-group-header';
        var groupIconHtml = providerIconHtml(g.key, 14);
        header.innerHTML = '<span class="group-arrow">&#9662;</span>' + (groupIconHtml ? ' ' + groupIconHtml : '') + ' ' + U.escapeHtml(g.label) + ' <span style="opacity:0.5;font-weight:400">(' + g.items.length + ')</span>';
        header.addEventListener('click', function() {
          groupEl.classList.toggle('collapsed');
        });
        groupEl.appendChild(header);

        var itemsEl = document.createElement('div');
        itemsEl.className = 'model-dropdown-group-items';
        g.items.forEach(function(item) {
          var el = document.createElement('div');
          el.className = 'model-dropdown-item';
          el.setAttribute('data-value', item.id);
          el.setAttribute('data-search', searchable(item.name + ' ' + item.id));
          if (item.pace) el.setAttribute('data-timed', '1');
          var nameSpan = document.createElement('span');
          nameSpan.textContent = item.facts ? U.formatModelDisplayName(item.id, { hideQuant: true }) : item.name;
          if (item.id !== item.name) el.setAttribute('title', item.id);
          el.appendChild(nameSpan);
          if (item.readsPictures) {
            var mark = document.createElement('span');
            mark.textContent = '\uD83D\uDCF7';
            mark.title = I18n.t('models.reads_pictures');
            mark.setAttribute('role', 'img');
            mark.setAttribute('aria-label', mark.title);
            mark.style.marginInlineStart = '6px';
            el.appendChild(mark);
          }
          if (item.facts) {
            var facts = document.createElement('div');
            facts.className = 'model-dropdown-facts';
            facts.textContent = item.facts;
            el.appendChild(facts);
          }
          if (item.meta) {
            var metaParts = [];
            var m = item.meta;
            if (m.owned_by) metaParts.push(m.owned_by);
            var ctxLen = U.contextLength(item);
            if (ctxLen) metaParts.push(I18n.t('models.context_abbr', { n: ctxLen.toLocaleString(U.uiLocale()) }));
            if (m.max_tokens) metaParts.push(I18n.t('models.max_tokens_label', { n: m.max_tokens.toLocaleString(U.uiLocale()) }));
            if (m.pricing) {
              var p = m.pricing;
              if (p.prompt !== undefined) metaParts.push(I18n.t('models.pricing_in', { price: p.prompt }));
              if (p.completion !== undefined) metaParts.push(I18n.t('models.pricing_out', { price: p.completion }));
            }
            if (m.status && m.status !== 'available') metaParts.push(m.status);
            if (metaParts.length > 0) {
              var metaSpan = document.createElement('span');
              metaSpan.className = 'model-meta-chips';
              metaSpan.style.cssText = 'font-size:0.7rem;opacity:0.5;margin-left:6px';
              metaSpan.textContent = metaParts.join(' \u00b7 ');
              el.appendChild(metaSpan);
            }
            el.title = item.id + '\n' + JSON.stringify(item.meta, null, 2);
          } else {
            el.title = item.id;
          }
          el.addEventListener('click', function() {
            var prevM = S.currentModel;
            App.models.selectDropdown(item.id);
            App.models.closeDropdown();
            if (item.id !== prevM || !S.currentSessionId || !S.sessions[S.currentSessionId]) {
              App.chat.newSession();
            }
            App.ui.switchTab('chat');
          });
          itemsEl.appendChild(el);
        });
        groupEl.appendChild(itemsEl);
        list.appendChild(groupEl);
      });
      // Drawn again under someone searching it (the list is refreshed while a
      // model downloads): their search still holds, or Enter picks a model they
      // had filtered out.
      var search = document.getElementById('model-dropdown-search');
      if (search && search.value) App.models.filterDropdown(search.value);
      var dd = document.getElementById('model-dropdown');
      if (dd && dd.classList.contains('open')) App.models.showOutlook();
    },

    // For a reader who has picked no model: the one the daemon would name (`auto`),
    // a good one that answers quickly, in place of `placeholder`, the first of the
    // list. Never over a choice made while the daemon was thinking.
    startWithTheBest: async function(placeholder) {
      var said = await App.data.loadOutlook();
      var id = said.startWith;
      if (!id || S.currentModel !== placeholder || S._readerPickedModel || !U.dropdownModel(id)) return;
      S._startWith = id;
      S._startWithSettled = Object.keys(said.models).length > 0;
      if (id === placeholder) return;
      App.models.selectDropdown(id, { silent: true, byDefault: true });
      App.models.syncMobile();
      if (App.chat && App.chat.updateChatHeader) App.chat.updateChatHeader();
    },

    // What the daemon's outlook (`said`) says of one model, for both pickers:
    // its words, and whether it goes `first` (the one to start with) or `last`
    // (a question sent now would be refused, and `why`).
    standing: function(id, said, timed) {
      var meets = said.models[id] || {};
      if (meets.refused) {
        var tooLarge = meets.refused.hint_key === 'swarm_short_of_memory';
        return { last: true, why: meets.refused,
          words: [I18n.t(tooLarge ? 'models.too_large_now' : 'models.cannot_run_now')] };
      }
      var words = [];
      if (id === said.startWith) words.push(I18n.t('enc.recommended'));
      if (meets.about_tok_per_sec && !timed) words.push(App.models.pace(meets.about_tok_per_sec));
      return { first: id === said.startWith, words: words };
    },

    // What a question sent now would meet, on each model here and in the swarm:
    // about how fast it would be answered, where that is not yet measured here,
    // or that it would be refused. The one to start with comes first, the
    // refused ones last: every part of a model can be in reach while the
    // computers holding them have no room to run it. They stay pickable, since
    // the swarm changes (#711). Asked when the picker opens.
    showOutlook: async function() {
      var said = await App.data.loadOutlook();
      document.querySelectorAll('#model-dropdown-list .model-dropdown-item:not([data-outlook])').forEach(function(el) {
        var facts = el.querySelector('.model-dropdown-facts');
        if (!facts) return;
        el.setAttribute('data-outlook', '1');
        var at = App.models.standing(el.getAttribute('data-value'), said, el.hasAttribute('data-timed'));
        var rows = el.parentNode;
        facts.textContent = at.words.concat(facts.textContent).filter(Boolean).join(' \u00b7 ');
        if (at.first) rows.insertBefore(el, rows.firstChild);
        if (!at.last) return;
        el.classList.add('cannot-run');
        el.title = U.translatedHint(at.why.hint_key) || at.why.message || '';
        rows.appendChild(el);
      });
    },

    // Open a new chat on this model: pick it in both pickers, start a fresh
    // session, show the Chat tab. Every "chat with this model" control calls
    // this, so they cannot drift apart.
    chatWith: function(modelId) {
      if (!modelId) return;
      App.models.selectDropdown(modelId);
      if (App.chat && App.chat.newSession) App.chat.newSession();
      if (App.ui && App.ui.switchTab) App.ui.switchTab('chat');
    },

    selectDropdown: function(modelId, opts) {
      opts = opts || {};
      var prevModel = S.currentModel;
      S.currentModel = modelId;
      // A pick the reader made, which the model-list refresh keeps even for a
      // model it would never choose by default.
      if (!opts.silent) S._readerPickedModel = modelId;
      document.getElementById('model-select').value = modelId;
      // The narrow-screen picker is the same choice, so it is set here, where
      // every selection passes. Only the model-list refresh set it, so after
      // switching to an older chat it went on naming the last model picked
      // while the chat's own model answered (report #007).
      var mobile = document.getElementById('mobile-model-select');
      if (mobile) mobile.value = modelId;
      // A default is not a choice: remembered, the first model of the first visit
      // stayed for good, whatever the swarm held by then (#711).
      if (!opts.byDefault) { try { localStorage.setItem(App.CURRENT_MODEL_KEY, modelId); } catch (e) {} }

      var item = U.dropdownModel(modelId);
      updateModelDropdownLabel(item ? item.name : modelId);

      var items = document.querySelectorAll('#model-dropdown-list .model-dropdown-item');
      items.forEach(function(el) {
        el.classList.toggle('selected', el.getAttribute('data-value') === modelId);
      });

      var trigger = document.getElementById('model-dropdown-trigger');
      if (trigger) {
        trigger.classList.remove('flash');
        void trigger.offsetWidth;
        trigger.classList.add('flash');
      }

      if (!opts.silent && prevModel && prevModel !== modelId && S.currentSessionId && S.sessions[S.currentSessionId]) {
        var s = S.sessions[S.currentSessionId];
        if (s.messages.length > 0) {
          App.chat.newSession();
          App.notifications.showToast(I18n.t('models.new_session', { model: U.formatModelDisplayName(modelId) }), 'info');
        } else {
          s.model = modelId;
          App.chat.saveSessions();
          App.chat.updateChatHeader();
          App.chat.renderSessionList();
        }
      }
      // The empty state names the model that was picked, so picking one
      // changes it — including before any session exists, which is precisely
      // what the guard above cannot see. Fourth site of the same question
      // (report #027); it no-ops when a conversation is on screen.
      if (App.chat && App.chat.refreshEmptyState) App.chat.refreshEmptyState();
      // The thinking choice and context bar follow the picked model too.
      if (App.chat && App.chat.refreshComposerMeta) App.chat.refreshComposerMeta(S.sessions[S.currentSessionId] || null);
    },

    closeDropdown: function() {
      var dd = document.getElementById('model-dropdown');
      if (dd) dd.classList.remove('open');
    },

    initDropdown: function() {
      var trigger = document.getElementById('model-dropdown-trigger');
      var dd = document.getElementById('model-dropdown');
      var search = document.getElementById('model-dropdown-search');
      if (!trigger || !dd) return;

      trigger.addEventListener('click', function(e) {
        e.stopPropagation();
        dd.classList.toggle('open');
        if (dd.classList.contains('open') && search) {
          search.value = '';
          App.models.filterDropdown('');
          App.models.showOutlook();
          setTimeout(function() { search.focus(); }, 50);
        }
      });

      if (search) {
        search.addEventListener('input', function() {
          App.models.filterDropdown(search.value);
        });
        search.addEventListener('keydown', function(e) {
          if (e.key === 'Escape') { App.models.closeDropdown(); }
          if (e.key === 'Enter') {
            var first = document.querySelector('#model-dropdown-list .model-dropdown-item:not(.hidden)');
            if (first) {
              App.models.selectDropdown(first.getAttribute('data-value'));
              App.models.closeDropdown();
            }
          }
        });
      }

      document.addEventListener('click', function(e) {
        if (!dd.contains(e.target)) App.models.closeDropdown();
      });
    },

    filterDropdown: function(query) {
      // Each word typed, in any order, however the name spells it: "qwen 35"
      // finds Qwen3.5 (#711).
      var q = query.split(/\s+/).map(searchable).filter(Boolean);
      var items = document.querySelectorAll('#model-dropdown-list .model-dropdown-item');
      items.forEach(function(el) {
        var text = el.getAttribute('data-search');
        var match = q.every(function(word) { return text.indexOf(word) !== -1; });
        el.classList.toggle('hidden', !match);
      });
      var groups = document.querySelectorAll('#model-dropdown-list .model-dropdown-group');
      groups.forEach(function(g) {
        var visibleItems = g.querySelectorAll('.model-dropdown-item:not(.hidden)');
        // Folded by a search that found nothing in it, and by nothing else: it
        // opens again when the search is cleared.
        if (q.length && visibleItems.length === 0) {
          if (!g.classList.contains('collapsed')) g.setAttribute('data-folded-by-search', '1');
          g.classList.add('collapsed');
        } else if (q.length || g.hasAttribute('data-folded-by-search')) {
          g.removeAttribute('data-folded-by-search');
          g.classList.remove('collapsed');
        }
      });
    },

    request: async function(modelId) {
      var resp;
      try {
        resp = await App.authFetch(U.modelApiUrl(modelId, 'add'), { method: 'POST' });
      } catch (e) {
        App.ui.showBanner('error', I18n.t('models.request_failed', { error: U.failureText(e) }));
        return;
      }
      // A refusal carries its reason in `error.message` (and a hint): it
      // used to be read for a top-level `message` it never has, so a full
      // disk or a refused id showed only the generic warning.
      if (!resp.ok) {
        var reason = await U.getApiErrorMessage(resp, I18n.t('common.request_failed'));
        App.ui.showBanner('error', I18n.t('models.request_failed', { error: reason }));
        return;
      }
      var data = await resp.json().catch(function() { return {}; });
      if (data.status === 'acquiring') {
        S.activeAcquisitions[modelId] = { started: Date.now() };
        App.dashboard.renderAcquisitionPanel(modelId, null);
      } else {
        // `unavailable`: a node with no download manager. Its `message` is
        // English and names the mechanism; this says what it means.
        App.ui.showBanner('warning', I18n.t('models.download_unavailable'));
      }
    },

    select: function(modelId) {
      App.models.selectDropdown(modelId);
      App.ui.showBanner('success', I18n.t('models.model_selected', { model: modelId }));
      App.models.load();
    },

    cancelDownload: async function(modelId) {
      if (!confirm(I18n.t('actions.confirm_cancel_download', { model: modelId }))) return;
      await U.apiAction(
        '/api/admin/downloads/' + encodeURIComponent(modelId) + '/cancel',
        { method: 'POST' },
        function() {
          App.ui.showBanner('success', I18n.t('models.download_cancelled'));
          var card = document.querySelector('[data-model-id="' + U.cssSafeAttr(modelId) + '"]');
          if (card) {
            var progress = card.querySelector('.dl-progress');
            if (progress) progress.remove();
            card.classList.remove('downloading');
            // Reset any downloading shard rows to missing. Full refresh via
            // loadInitial() below fills in accurate per-shard state.
            card.querySelectorAll('.shard-row[data-state="downloading"]').forEach(function(row) {
              row.setAttribute('data-state', 'missing');
              var pb = row.querySelector('.shard-row-piecebar');
              if (pb) pb.remove();
              // The row says where the part is in words; cancelling a
              // download leaves it nowhere until the refresh below replaces
              // the text with the truth.
              var swatch = row.querySelector('.shard-row-swatch');
              if (swatch) swatch.setAttribute('data-loc', 'absent');
              var where = row.querySelector('.shard-row-where');
              if (where && where.lastChild && where.lastChild.nodeType === 3) {
                where.lastChild.nodeValue = I18n.t('shard.loc.absent');
              }
            });
          }
          delete S.activeAcquisitions[modelId];
          setTimeout(function() { App.dashboard.loadInitial({ force: true }); }, 1000);
        },
        { fallback: I18n.t('models.cancel_failed') }
      );
    },

    remove: async function(modelId) {
      if (!confirm(I18n.t('actions.confirm_remove_model', { model: modelId }))) return;
      await U.apiAction(
        U.modelApiUrl(modelId),
        { method: 'DELETE' },
        function() {
          App.ui.showBanner('success', I18n.t('models.model_removed', { model: modelId }));
          var card = document.querySelector('[data-model-id="' + U.cssSafeAttr(modelId) + '"]');
          if (card) card.remove();
          setTimeout(function() { App.dashboard.loadInitial({ force: true }); }, 1000);
        },
        { fallback: I18n.t('models.remove_failed') }
      );
    },

    // "Stop keeping it for me": the owner's download and "Keep on this
    // computer" no longer hold the model here; use decides from now on
    // (POST /api/admin/models/{id}/let-use-decide). Nothing is deleted.
    letUseDecide: async function(modelId) {
      await U.apiAction(
        U.modelApiUrl(modelId, 'let-use-decide'),
        { method: 'POST' },
        async function(resp) {
          var result = await resp.json().catch(function() { return {}; });
          var key = result.still_yours ? 'models.stop_keeping_still_yours' : 'models.stop_keeping_done';
          App.ui.showBanner('success', I18n.t(key, { model: U.formatModelDisplayName(modelId) }));
          setTimeout(function() { App.dashboard.loadInitial({ force: true }); }, 1000);
        },
        { fallback: I18n.t('models.stop_keeping_failed') }
      );
    },

    unload: async function(modelId) {
      await U.apiAction(
        U.modelApiUrl(modelId, 'unload'),
        { method: 'POST' },
        async function(resp) {
          var result = await resp.json().catch(function() { return {}; });
          var freedMb = result.estimated_freed_mb || 0;
          var name = result.model_name || U.formatModelDisplayName(modelId);
          var msg = freedMb > 0
            ? I18n.t('models.unloaded_freed', { name: name, freed: U.formatMB(freedMb) })
            : I18n.t('models.unloaded', { name: name });
          App.notifications.showToast(msg, 'success');
          App.models.load();
        },
        { display: 'toast', fallback: I18n.t('models.unload_failed') }
      );
    },

    toggleAutoManage: async function(modelId) {
      var card = document.querySelector('[data-model-id="' + U.cssSafeAttr(modelId) + '"]');
      if (!card) return;

      var existing = card.querySelector('.auto-manage-panel');
      if (existing) { existing.remove(); return; }

      // null = not read. A control whose setting was not read is disabled,
      // and Save writes only what CHANGED from what was read, so a failed
      // read can never write the panel's placeholders over the real policy
      // (arch-frontend.md, "A panel that could not READ its settings").
      var policy = null;
      var encStatus = null;
      var keepStatus = null;
      try {
        var results = await Promise.all([
          App.authFetch(U.modelApiUrl(modelId, 'auto-manage')),
          App.authFetch(U.modelApiUrl(modelId, 'encrypted-pipeline')),
          App.authFetch(U.modelApiUrl(modelId, 'keep-on-this-computer')),
        ]);
        if (results[0].ok) policy = await results[0].json();
        if (results[1].ok) encStatus = await results[1].json();
        if (results[2].ok) keepStatus = await results[2].json();
      } catch (e) { /* whatever was not read stays null */ }
      // A repaint may have replaced the card while the reads were out, and a
      // second click may already have opened the panel.
      card = document.querySelector('[data-model-id="' + U.cssSafeAttr(modelId) + '"]');
      if (!card || card.querySelector('.auto-manage-panel')) return;
      var policyOff = policy ? '' : ' disabled';
      var unread = !policy || !encStatus || !keepStatus;
      var shown = policy || { enabled: false, max_shards: 0, prune_enabled: false };
      var enc = encStatus || { encrypted_pipeline: false, ready: false, has_first_shard: true, has_last_shard: true, shard_count: 0 };

      var encReadyClass = enc.ready ? 'text-success' : 'text-warning';
      var encReadyText = !encStatus ? '' : enc.ready ? I18n.t('models.enc_ready') :
        (!enc.has_first_shard ? I18n.t('models.enc_missing_first') + ' ' : '') + (!enc.has_last_shard ? I18n.t('models.enc_missing_last') : '');
      // Without both ends it cannot be switched ON here (the card's "Get the
      // missing parts" is the way) — but one that is on and cannot be met must
      // still be switchable OFF, or every request for the model keeps failing.
      var encDisabled = (!encStatus || (!enc.ready && !enc.encrypted_pipeline)) ? ' disabled' : '';
      var encOverheadNote = !encStatus ? '' : enc.shard_count <= 2
        ? '<span class="text-warning" style="font-size:0.65rem">&#9888; ' + U.escapeHtml(I18n.t('models.enc_overhead_local', { count: enc.shard_count })) + '</span>'
        : '<span class="text-muted" style="font-size:0.65rem">' + U.escapeHtml(I18n.t('models.enc_overhead')) + '</span>';
      var maxShown = shown.max_shards || 0;

      var panel = document.createElement('div');
      panel.className = 'auto-manage-panel';
      panel.innerHTML =
        (unread
          ? '<div class="am-row text-warning" style="font-size:0.7rem">&#9888; ' + U.escapeHtml(I18n.t('models.policy_unreadable')) + '</div>'
          : '') +
        '<div class="am-row">' +
          '<label><input type="checkbox" id="am-enabled-' + U.safeId(modelId) + '"' +
            ' data-initial="' + (shown.enabled ? '1' : '0') + '"' +
            (shown.enabled ? ' checked' : '') + policyOff + '> ' + U.escapeHtml(I18n.t('models.auto_manage_enabled')) + '</label>' +
        '</div>' +
        '<div class="am-row">' +
          '<label><input type="checkbox" id="am-prune-' + U.safeId(modelId) + '"' +
            ' data-initial="' + (shown.prune_enabled !== false ? '1' : '0') + '"' +
            (shown.prune_enabled !== false ? ' checked' : '') + policyOff + '> ' + U.escapeHtml(I18n.t('models.auto_prune_enabled')) + '</label>' +
        '</div>' +
        '<div class="am-row">' +
          '<label>' + U.escapeHtml(I18n.t('models.max_shards')) + '</label>' +
          '<input type="number" id="am-max-' + U.safeId(modelId) + '" value="' + maxShown + '" data-initial="' + maxShown + '" min="0" step="1"' + policyOff + '>' +
          // 0 follows this computer's default cap, which is "no limit"
          // only while that default is 0 (lifecycle.rs, default_max_shards).
          '<span class="text-muted" style="font-size:0.7rem">' + U.escapeHtml(shown.default_max_shards > 0
            ? I18n.t('models.max_parts_default', { count: shown.default_max_shards })
            : I18n.t('models.unlimited')) + '</span>' +
        '</div>' +
        '<hr style="margin:0.3rem 0;border-color:var(--border)">' +
        '<div class="am-row" style="flex-direction:column;gap:0.2rem">' +
          '<label><input type="checkbox" id="am-encrypted-' + U.safeId(modelId) + '"' +
            ' data-initial="' + (enc.encrypted_pipeline ? '1' : '0') + '"' +
            ' data-default="' + (enc.default_for_this_model ? '1' : '0') + '"' +
            (enc.encrypted_pipeline ? ' checked' : '') + encDisabled +
            '> &#128274; ' + U.escapeHtml(I18n.t('models.encrypted_pipeline')) + '</label>' +
          '<span class="' + encReadyClass + '" style="font-size:0.65rem">' + encReadyText + '</span>' +
          encOverheadNote +
        '</div>' +
        '<div class="am-row" style="flex-direction:column;gap:0.2rem">' +
          '<label><input type="checkbox" id="am-keep-' + U.safeId(modelId) + '"' +
            ' data-initial="' + (keepStatus && keepStatus.keep_on_this_computer ? '1' : '0') + '"' +
            (keepStatus && keepStatus.keep_on_this_computer ? ' checked' : '') + (keepStatus ? '' : ' disabled') +
            '> &#127968; ' + U.escapeHtml(I18n.t('models.keep_here')) + '</label>' +
          '<span class="text-muted" style="font-size:0.65rem">' + U.escapeHtml(I18n.t('models.keep_here_hint')) + '</span>' +
          (keepStatus && !keepStatus.whole_model_here
            ? '<span class="text-warning" style="font-size:0.65rem">&#9888; ' + U.escapeHtml(I18n.t('models.keep_here_not_whole')) + '</span>'
            : '') +
        '</div>' +
        '<div class="am-row">' +
          '<button class="btn btn-sm btn-primary" data-am-save="' + U.escapeHtml(modelId) + '"' +
            (!policy && !encStatus && !keepStatus ? ' disabled' : '') + '>' + U.escapeHtml(I18n.t('actions.save')) + '</button>' +
        '</div>';
      card.appendChild(panel);
    },

    saveAutoManage: async function(modelId) {
      var sid = U.safeId(modelId);
      var enabledEl = document.getElementById('am-enabled-' + sid);
      var maxEl = document.getElementById('am-max-' + sid);
      var pruneEl = document.getElementById('am-prune-' + sid);
      var encryptedEl = document.getElementById('am-encrypted-' + sid);
      var keepEl = document.getElementById('am-keep-' + sid);
      if (!enabledEl || !maxEl) return;
      function changedBox(el) {
        return el && !el.disabled && el.checked !== (el.getAttribute('data-initial') === '1');
      }

      try {
        // Only the fields that CHANGED: the server applies only what a PUT
        // names, so a field the user did not touch keeps its stored value
        // (a cap left at the node default stays "the default", not a pin).
        var amChange = {};
        if (changedBox(enabledEl)) amChange.enabled = enabledEl.checked;
        if (changedBox(pruneEl)) amChange.prune_enabled = pruneEl.checked;
        var maxValue = Math.max(0, parseInt(maxEl.value, 10) || 0);
        if (!maxEl.disabled && String(maxValue) !== maxEl.getAttribute('data-initial')) {
          amChange.max_shards = maxValue;
        }
        var amResp = { ok: true };
        if (Object.keys(amChange).length > 0) {
          amResp = await App.authFetch(U.modelApiUrl(modelId, 'auto-manage'), {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(amChange),
          });
        }

        var encErr = null;
        // Written only when the box CHANGED: Save re-sent it every time, so
        // saving the part limit pinned the automatic setting as a choice
        // (field report 2026-10-15). A change back to what this computer
        // decides on its own forgets the choice instead of storing one.
        if (changedBox(encryptedEl)) {
          var encBackToDefault = encryptedEl.checked === (encryptedEl.getAttribute('data-default') === '1');
          var encResp = await App.authFetch(U.modelApiUrl(modelId, 'encrypted-pipeline'), encBackToDefault
            ? { method: 'DELETE' }
            : {
              method: 'PUT',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ enabled: encryptedEl.checked }),
            });
          if (!encResp.ok) {
            encErr = await U.getApiErrorMessage(encResp, I18n.t('models.enc_pipeline_save_failed'));
          }
        }
        if (!encErr && changedBox(keepEl)) {
          var keepResp = await App.authFetch(U.modelApiUrl(modelId, 'keep-on-this-computer'), {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ enabled: keepEl.checked }),
          });
          if (!keepResp.ok) {
            encErr = await U.getApiErrorMessage(keepResp, I18n.t('models.keep_here_save_failed'));
          }
        }

        if (amResp.ok && !encErr) {
          App.ui.showBanner('success', I18n.t('models.policy_saved'));
          var card = document.querySelector('[data-model-id="' + U.cssSafeAttr(modelId) + '"]');
          var panel = card ? card.querySelector('.auto-manage-panel') : null;
          if (panel) panel.remove();
        } else {
          var errMsg = encErr || '';
          if (!amResp.ok) {
            errMsg = await U.getApiErrorMessage(amResp, I18n.t('models.save_failed'));
          }
          App.ui.showBanner('error', errMsg);
        }
      } catch (e) {
        App.ui.showBanner('error', I18n.t('models.save_error', { error: U.failureText(e) }));
      }
    },

    // Fill the technical-details panel for a model. It used to be behind a
    // "Technical Details" link inside the expanded card; the card now shows it
    // outright beside the parts, so this is called when a card is expanded
    // rather than when a link is clicked. Idempotent: a panel that already has
    // content returns immediately, and the fetch is cached per model.
    loadMetadata: async function(modelId) {
      var panel = document.querySelector('[data-meta-panel="' + U.cssSafeAttr(modelId) + '"]');
      if (!panel) return;
      panel.classList.remove('hidden');
      // A panel holding the error from a failed load is loaded again: it
      // used to count as filled, so nothing retried until the page reloaded.
      if (panel.innerHTML && !panel.querySelector('.meta-error')) return;

      panel.innerHTML = '<div class="meta-loading"><span class="spinner" style="width:14px;height:14px;border-width:1.5px"></span> ' + U.escapeHtml(I18n.t('models.loading_metadata')) + '</div>';
      try {
        var data = S.metadataCache[modelId];
        if (!data) {
          var resp = await App.authFetch(U.modelApiUrl(modelId, 'metadata'));
          if (!resp.ok) throw new Error('metadata ' + resp.status);  // never shown: the catch says it in words
          data = await resp.json();
          S.metadataCache[modelId] = data;
        }
        renderMetadataPanel(panel, data);
      } catch (e) {
        panel.innerHTML = '<div class="meta-error">' + U.escapeHtml(I18n.t('models.metadata_failed')) + '</div>';
      }
    },

    shutdown: async function() {
      if (!confirm(I18n.t('models.confirm_shutdown'))) return;
      // The endpoint is loopback-only and answers a remote admin with 403
      // `LocalOnly`, whose message says which machine the command has to be run
      // from. Awaiting the response without reading it threw that advice away
      // and replaced the whole page with "shutting down" — leaving a running
      // node behind a dashboard that had turned itself into a dead end.
      await U.apiAction(
        '/api/admin/shutdown',
        { method: 'POST' },
        function() {
          document.body.innerHTML = '<div style="display:flex;align-items:center;justify-content:center;height:100vh;color:var(--text-muted);font-size:1.2rem">' + U.escapeHtml(I18n.t('models.shutdown_message')) + '</div>';
        },
        { fallback: I18n.t('models.shutdown_error', { error: I18n.t('common.request_failed') }) }
      );
    },

    initMobileSync: function() {
      var mobile = document.getElementById('mobile-model-select');
      var mobileBtn = document.getElementById('btn-mobile-browse');

      if (mobile) {
        mobile.addEventListener('change', function() {
          App.models.selectDropdown(mobile.value);
        });
      }

      if (mobileBtn) {
        mobileBtn.addEventListener('click', function() {
          App.ui.openModelBrowser();
        });
      }
    },

    // The narrow-screen list: the picker's models, order and words, as the plain
    // text a native list shows. The outlook is asked only where it is on screen,
    // and never reorders the list under an open one.
    syncMobile: async function() {
      var mobile = document.getElementById('mobile-model-select');
      if (!mobile) return;
      // In use: it keeps what it shows, and is filled once it is left. Filled
      // under an open list, it lost its marks and its order.
      if (document.activeElement === mobile && mobile.options.length > 1) {
        mobile.onblur = function() { mobile.onblur = null; App.models.syncMobile(); };
        return;
      }
      var fill = function(said) {
        var places = [[], [], []];
        S._modelDropdownData.forEach(function(m) {
          var at = App.models.standing(m.id, said, !!m.pace);
          var name = m.facts ? U.formatModelDisplayName(m.id, { hideQuant: true }) : m.name;
          var opt = document.createElement('option');
          opt.value = m.id;
          opt.textContent = [name].concat(at.words, m.pace && !at.last ? m.pace : []).join(' \u00b7 ');
          places[at.first ? 0 : at.last ? 2 : 1].push(opt);
        });
        mobile.replaceChildren.apply(mobile, [].concat.apply([], places));
        mobile.value = S.currentModel;
      };
      fill({ models: {}, startWith: null });
      if (!window.matchMedia('(max-width: 768px)').matches) return;
      var said = await App.data.loadOutlook();
      if (document.activeElement !== mobile) fill(said);
    }
  };

  function updateModelDropdownLabel(text) {
    var label = document.getElementById('model-dropdown-label');
    if (!label) return;
    var item = S._modelDropdownData.find(function(m) { return m.name === text || m.id === text; });
    label.textContent = text;
    var trigger = document.getElementById('model-dropdown-trigger');
    if (trigger && item) trigger.title = item.id;
    if (trigger) trigger.classList.toggle('no-model', !S.currentModel);
  }

  function renderMetadataPanel(panel, data) {
    var html = '<div class="meta-header">' + U.escapeHtml(I18n.t('models.metadata_header')) + '</div>';
    var g = data.general || {};
    var m = data.model || {};
    var summaryParts = [];
    if (g.architecture) {
      var archTag = '<span class="meta-tag">' + U.escapeHtml(g.architecture) + '</span>';
      if (g.architecture_supported === false) {
        archTag += '<span class="meta-tag" style="background:var(--error-bg,#5c2020);color:var(--error-fg,#ff6b6b)">' + U.escapeHtml(I18n.t('models.meta_unsupported')) + '</span>';
      }
      summaryParts.push(archTag);
    }
    if (g.quantization) summaryParts.push('<span class="meta-tag">' + U.escapeHtml(g.quantization) + '</span>');
    if (m.context_length) summaryParts.push('<span class="meta-tag">ctx ' + m.context_length.toLocaleString(U.uiLocale()) + '</span>');
    if (m.block_count) summaryParts.push('<span class="meta-tag">' + I18n.t('models.meta_layers', { count: m.block_count }) + '</span>');
    if (m.vocab_size) summaryParts.push('<span class="meta-tag">' + I18n.t('models.meta_vocab', { count: m.vocab_size.toLocaleString(U.uiLocale()) }) + '</span>');
    if (summaryParts.length > 0) html += '<div class="meta-summary">' + summaryParts.join('') + '</div>';

    // Basic params: shown by default. Cover what a non-technical user would
    // recognise — context, layer/embedding sizes, head count, vocab, tokenizer.
    var basicFields = [
      [I18n.t('models.meta_context_length'), m.context_length],
      [I18n.t('models.meta_layers_label'), m.block_count],
      [I18n.t('models.meta_embedding_dim'), m.embedding_length],
      [I18n.t('models.meta_attention_heads'), m.head_count],
      [I18n.t('models.meta_vocab_size'), m.vocab_size],
    ];
    var t = data.tokenizer || {};
    if (t.model != null) basicFields.push([I18n.t('models.meta_tokenizer_model'), t.model]);
    // One row builder for both tables, so a label is escaped (and a number
    // written in the reader's language) the same way in each.
    function metaRows(fields) {
      return fields.map(function(f) {
        if (f[1] == null) return '';
        var val = typeof f[1] === 'number' ? f[1].toLocaleString(U.uiLocale()) : U.escapeHtml(String(f[1]));
        return '<tr><td class="meta-key">' + U.escapeHtml(f[0]) + '</td><td class="meta-val">' + val + '</td></tr>';
      }).join('');
    }
    html += '<table class="meta-table"><thead><tr><th colspan="2">' + U.escapeHtml(I18n.t('models.meta_model_params')) + '</th></tr></thead><tbody>';
    html += metaRows(basicFields);
    html += '</tbody></table>';

    // Advanced params: GQA/RoPE/RMS internals + raw tokenizer ids + tensor
    // offsets. Hidden behind a collapsible section so lay users aren't faced
    // with hyperparameters they don't need.
    var advancedFields = [
      [I18n.t('models.meta_kv_heads'), m.head_count_kv],
      [I18n.t('models.meta_rope_dim'), m.rope_dimension_count],
      [I18n.t('models.meta_rope_freq'), m.rope_freq_base],
      [I18n.t('models.meta_rms_epsilon'), m.layer_norm_rms_epsilon],
      [I18n.t('models.meta_pre_tokenizer'), t.pre],
      [I18n.t('models.meta_bos_id'), t.bos_token_id],
      [I18n.t('models.meta_eos_id'), t.eos_token_id],
      [I18n.t('models.meta_padding_id'), t.padding_token_id],
    ];
    var tens = data.tensors || {};
    var hasAdvanced = advancedFields.some(function(f) { return f[1] != null; }) || !!tens.count;
    if (hasAdvanced) {
      html += '<details class="meta-advanced-details"><summary>' + U.escapeHtml(I18n.t('models.meta_advanced')) + '</summary>';
      html += '<table class="meta-table"><tbody>';
      html += metaRows(advancedFields);
      html += '</tbody></table>';
      if (tens.count) html += '<div class="meta-tensor-info">' + I18n.t('models.meta_tensor_info', { count: tens.count, offset: U.formatBytes(tens.data_offset || 0) }) + '</div>';
      html += '</details>';
    }

    var raw = data.raw || [];
    if (raw.length > 0) {
      html += '<details class="meta-raw-details"><summary>' + U.escapeHtml(I18n.t('models.meta_all_keys', { count: raw.length })) + '</summary>';
      html += '<table class="meta-table meta-raw-table"><tbody>';
      raw.forEach(function(r) { html += '<tr><td class="meta-key">' + U.escapeHtml(r.key) + '</td><td class="meta-val">' + U.escapeHtml(r.value) + '</td></tr>'; });
      html += '</tbody></table></details>';
    }
    panel.innerHTML = html;
  }

})();
