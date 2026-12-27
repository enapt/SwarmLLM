'use strict';

// ============================================================================
// SwarmLLM — Chat Component
// Sessions, messages, streaming, image upload, layout toggle
// ============================================================================

(function() {
  var S = App.state;
  var U = App.utils;

  // The page shows what a reply is waiting for, so it asks to be told every 2 s;
  // a client that does not ask is told every 15 s (`api::sse::StatusEvery`).
  var CHAT_HEADERS = { 'Content-Type': 'application/json', 'X-SwarmLLM-Status-Every': '2' };

  // How many of a conversation's latest messages a request carries.
  var MESSAGES_SENT = 50;

  // --- Image Upload ---
  // Say so, and answer true, when the picked model reads no picture: said on
  // attaching one, not by the reply that fails (#709).
  function refusesPictures() {
    if (U.modelReadsPictures(S.currentModel)) return false;
    App.ui.showBanner('warning', I18n.t('chat.pictures_not_read', { model: U.formatModelDisplayName(S.currentModel) }));
    return true;
  }

  // A picture as it is sent: at most this many pixels a side, as PNG or JPEG.
  // The picked file itself used to go out, and the daemon refuses a phone's
  // 50-megapixel photo and every format but those two — WebP, which most
  // pictures saved from a web page are, GIF, BMP, AVIF. The browser reads them
  // all and draws them the right way up. The image readers here look at 896
  // pixels a side or fewer, the cloud models at about 2,000.
  var MOST_PICTURE_SIDE = 2048;

  function pictureToSend(dataUrl, done) {
    var img = new Image();
    img.onload = function() {
      var w = img.naturalWidth, h = img.naturalHeight;
      var scale = Math.min(1, MOST_PICTURE_SIDE / Math.max(w, h));
      if (!w || !h || (scale === 1 && /^data:image\/(png|jpeg);/.test(dataUrl))) { done(dataUrl); return; }
      var canvas = document.createElement('canvas');
      canvas.width = Math.max(1, Math.round(w * scale));
      canvas.height = Math.max(1, Math.round(h * scale));
      var ctx = canvas.getContext('2d');
      // A JPEG has no transparency: what is see-through would come out black.
      ctx.fillStyle = '#fff';
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
      done(canvas.toDataURL('image/jpeg', 0.92));
    };
    // Not a picture this browser reads: the daemon says why.
    img.onerror = function() { done(dataUrl); };
    img.src = dataUrl;
  }

  function addPendingImage(file) {
    if (!file.type.startsWith('image/') || refusesPictures()) return;
    if (S.pendingImages.length >= 4) {
      App.ui.showBanner('warning', I18n.t('chat.max_images'));
      return;
    }
    var reader = new FileReader();
    reader.onload = function(e) {
      pictureToSend(e.target.result, function(dataUrl) {
        if (S.pendingImages.length >= 4) return;
        S.pendingImages.push({ data_url: dataUrl, name: file.name });
        renderImagePreviews();
        readAhead(dataUrl);
      });
    };
    reader.readAsDataURL(file);
  }

  // The model the next question goes to, where this computer or the swarm runs
  // it; never a cloud provider's.
  function swarmModel() {
    var session = S.currentSessionId && S.sessions[S.currentSessionId];
    var model = (session && session.model) || S.currentModel;
    var item = model && U.dropdownModel(model);
    return item && (item.group === 'local' || item.group === 'swarm') ? model : null;
  }

  // Have this computer read the picture while its question is written (#743):
  // a processor takes many seconds, and the question waited for all of them.
  // Only here: it goes to no other computer before the question does.
  // `removed`: it was taken out of the message again, so that read ends (#746).
  function readAhead(dataUrl, removed) {
    var model = swarmModel();
    if (!model) return;
    App.authFetch(U.modelApiUrl(model, 'expect-picture'), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ image_url: dataUrl, removed: !!removed })
    }).catch(function() {});
  }

  function renderImagePreviews() {
    var area = document.getElementById('image-preview-area');
    if (!area) return;
    if (S.pendingImages.length === 0) {
      area.classList.add('hidden');
      area.innerHTML = '';
      return;
    }
    // The area carries the `hidden` class, which is `display: none !important`
    // — setting `style.display = 'flex'` could never beat it, so an attached
    // image produced no thumbnail at all (report #037). Toggling the class is
    // the whole job; the flex layout lives in `#image-preview-area`'s own rule
    // rather than being re-applied inline on every render.
    area.classList.remove('hidden');
    area.innerHTML = '';
    S.pendingImages.forEach(function(img, idx) {
      var wrap = document.createElement('div');
      wrap.style.cssText = 'position:relative;display:inline-block;';
      var thumb = document.createElement('img');
      thumb.src = img.data_url;
      thumb.style.cssText = 'height:60px;max-width:100px;border-radius:6px;object-fit:cover;border:1px solid var(--border);';
      thumb.title = img.name;
      var removeBtn = document.createElement('button');
      removeBtn.textContent = '\u00D7';
      removeBtn.style.cssText = 'position:absolute;top:-4px;right:-4px;background:var(--red);color:#fff;border:none;border-radius:50%;width:18px;height:18px;font-size:12px;cursor:pointer;line-height:18px;padding:0;';
      removeBtn.onclick = function() {
        S.pendingImages.splice(idx, 1);
        renderImagePreviews();
        var twice = S.pendingImages.some(function(other) { return other.data_url === img.data_url; });
        if (!twice) readAhead(img.data_url, true);
      };
      wrap.appendChild(thumb);
      wrap.appendChild(removeBtn);
      area.appendChild(wrap);
    });
  }

  // "New", "1 message" or "N messages" — the header's count of a conversation.
  function sessionCountLabel(s) {
    var n = (s.messages || []).length;
    return n === 0 ? I18n.t('chat.count_new') : (n === 1 ? I18n.t('chat.count_one') : I18n.t('chat.count_many', { count: n }));
  }

  function clearPendingImages() {
    S.pendingImages = [];
    renderImagePreviews();
  }

  function buildMessageContent(text, images) {
    if (!images || images.length === 0) return text;
    var parts = [];
    images.forEach(function(img) {
      parts.push({ type: 'image_url', image_url: { url: img.data_url } });
    });
    parts.push({ type: 'text', text: text || I18n.t('chat.default_image_prompt') });
    return parts;
  }

  // Of the 5 million characters a browser keeps for a page (localStorage).
  var MOST_KEPT_PICTURE_CHARS = 2500000;

  // --- Chat Module ---
  App.chat = {
    // Expose for init
    addPendingImage: addPendingImage,
    clearPendingImages: clearPendingImages,
    buildMessageContent: buildMessageContent,

    // Flash a session sidebar item to indicate new activity
    flashSession: function(sessionId) {
      var el = document.querySelector('.session-item[data-session-id="' + U.cssSafeAttr(sessionId) + '"]');
      if (!el) return;
      // Flash animation
      el.classList.remove('cc-new-response');
      void el.offsetWidth; // force reflow to restart animation
      el.classList.add('cc-new-response');
      // Mark unseen if not the active session
      if (sessionId !== S.currentSessionId) {
        el.classList.add('cc-unseen');
      }
    },

    handleKey: function(e) {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        App.chat.send();
      }
    },

    newSession: function() {
      if (S.currentSessionId && S.sessions[S.currentSessionId] && S.sessions[S.currentSessionId].messages.length === 0) {
        S.sessions[S.currentSessionId].model = S.currentModel || '';
        App.chat.saveSessions();
        App.chat.renderSessionList();
        App.chat.renderMessages();
        App.chat.updateChatHeader();
        App.chat._refreshStreamingUI();
        return;
      }
      var emptied = [];
      Object.keys(S.sessions).forEach(function(sid) {
        if (S.sessions[sid].messages.length === 0 && sid !== S.currentSessionId) {
          emptied.push(sid);
          delete S.sessions[sid];
        }
      });
      var id = 'session_' + Date.now();
      S.sessions[id] = { id: id, title: I18n.t('chat.new_chat'), messages: [], created: Date.now(), model: S.currentModel || '' };
      S.currentSessionId = id;
      App.chat.saveSessions();
      App.chat.renderSessionList();
      App.chat.renderMessages();
      App.chat.updateChatHeader();
      App.chat._refreshStreamingUI();
      if (emptied.length > 0) {
        App.notifications.showToast(I18n.t('chat.cleaned_sessions', { count: emptied.length }), 'info', 3000);
      }
      App.ui.switchTab('chat');
    },

    switchSession: function(id) {
      if (!S.sessions[id]) return;
      S.currentSessionId = id;
      localStorage.setItem(App.ACTIVE_SESSION_KEY, id);
      // Clear unseen indicator for this session
      var seen = document.querySelector('.session-item[data-session-id="' + U.cssSafeAttr(id) + '"]');
      if (seen) seen.classList.remove('cc-unseen');

      var s = S.sessions[id];
      if (s.model) {
        var allIds = S._modelDropdownData.map(function(m) { return m.id; });
        if (allIds.indexOf(s.model) !== -1) {
          App.models.selectDropdown(s.model, { silent: true });
        } else if (s.messages.length > 0) {
          App.notifications.showToast(I18n.t('chat.model_unavailable_readonly', { model: U.formatModelDisplayName(s.model) }), 'warning');
        }
      }

      App.chat.renderSessionList();
      App.chat.renderMessages();
      App.chat.updateChatHeader();
      // Send/Stop belong to the session on screen (report #015).
      App.chat._refreshStreamingUI();
      if (window.innerWidth < 768) App.ui.closeSidebar();
    },

    deleteSession: function(id, e) {
      if (e) { e.stopPropagation(); e.preventDefault(); }
      // Close backend Claude Code session (kills subprocess + cleans temp dir)
      var session = S.sessions[id];
      if (session && session.claude_code && session.claude_code.active) {
        App.authFetch('/api/claude-code/session/' + encodeURIComponent(id), {
          method: 'DELETE',
        }).catch(function() {});
      }
      // A deleted chat's reply has nowhere to land, and on a processor-only
      // node it would keep a core busy for minutes. Aborting the fetch is what
      // tells the daemon to stop (see `stopGeneration`).
      var liveHere = S.streaming[id];
      if (liveHere) {
        if (liveHere.abort) { try { liveHere.abort.abort(); } catch (e) {} }
        delete S.streaming[id];
      }
      delete S.sessions[id];
      if (S.currentSessionId === id) {
        var keys = Object.keys(S.sessions);
        S.currentSessionId = keys.length > 0 ? keys[keys.length - 1] : null;
      }
      App.chat.saveSessions();
      App.chat.renderSessionList();
      App.chat.renderMessages();
      App.chat._refreshStreamingUI();
    },

    renderSessionList: function() {
      var list = document.getElementById('session-list');
      if (!list) return;
      var sorted = Object.values(S.sessions).sort(function(a, b) { return b.created - a.created; });
      if (sorted.length === 0) {
        list.innerHTML = '<div class="text-muted" style="padding:12px;font-size:0.8rem">' + U.escapeHtml(I18n.t('chat.no_chats_yet')) + '</div>';
        return;
      }
      list.innerHTML = '';
      var tmpl = document.getElementById('tmpl-session-item');
      sorted.forEach(function(s) {
        var div = tmpl.content.cloneNode(true).firstElementChild;
        // Found by id (`flashSession`, `switchSession`), never by position in
        // the list — matching an index against a separately sorted copy.
        div.setAttribute('data-session-id', s.id);
        if (s.id === S.currentSessionId) div.classList.add('active');
        div.onclick = function() { App.chat.switchSession(s.id); if (S.activeTab !== 'chat') App.ui.switchTab('chat'); };

        // Title
        var titleEl = div.querySelector('.session-title');
        var title = s.title.length > 28 ? s.title.substring(0, 28) + '...' : s.title;
        titleEl.textContent = title;
        titleEl.setAttribute('data-rename-session', s.id);

        // Time
        var timeEl = div.querySelector('.session-time');
        if (s.created) {
          timeEl.textContent = new Date(s.created).toLocaleTimeString(U.uiLocale(), { hour: 'numeric', minute: '2-digit' });
        }

        // Model badge
        var modelItem = U.dropdownModel(s.model);
        var badgeEl = div.querySelector('.session-model-badge');
        if (s.model) {
          var source = U.getModelSource(s.model);
          var sourceLabel = source === 'local' ? I18n.t('chat.source_local') : source === 'subscription' ? I18n.t('dashboard.chip_subscription') : source === 'cloud' ? I18n.t('chat.source_cloud') : I18n.t('chat.source_network');
          var _sibIconKey = modelIconKeyFor(s.model, modelItem && modelItem.group);
          var sibIconHtml = _sibIconKey ? providerIconHtml(_sibIconKey, 11) : '';
          badgeEl.removeAttribute('hidden');
          badgeEl.className = 'session-model-badge session-source-' + source;
          var tooltipParts = [s.model];
          if (source !== 'local') tooltipParts.push(sourceLabel);
          if (modelItem && modelItem.encrypted) tooltipParts.push(I18n.t('chat.enc_pipeline_tooltip'));
          badgeEl.title = tooltipParts.join(' \u2022 ');
          badgeEl.innerHTML = (sibIconHtml ? sibIconHtml + ' ' : '') + U.escapeHtml(U.formatModelDisplayName(s.model));
        }

        // Encryption badge
        if (modelItem && modelItem.encrypted) {
          div.querySelector('.session-enc-lock').removeAttribute('hidden');
        }

        // Claude Code badge
        if (App.claudeCode) {
          var ccBadge = App.claudeCode.getSessionBadge(s);
          if (ccBadge) {
            var ccEl = document.createElement('span');
            ccEl.className = 'session-cc-badge';
            ccEl.title = ccBadge.dir;
            ccEl.textContent = ccBadge.dir;
            var stateClass = ccBadge.state === 'active' ? 'cc-active' : ccBadge.state === 'suspended' ? 'cc-suspended' : '';
            if (stateClass) ccEl.classList.add(stateClass);
            var titleRow = div.querySelector('.session-title');
            if (titleRow && titleRow.parentNode) titleRow.parentNode.insertBefore(ccEl, titleRow.nextSibling);
          }
        }

        // Delete button
        div.querySelector('.session-delete').setAttribute('data-delete-session', s.id);

        list.appendChild(div);
      });
    },

    renameSession: function(id, titleEl) {
      if (!S.sessions[id]) return;
      var current = S.sessions[id].title;
      var input = document.createElement('input');
      input.type = 'text';
      input.className = 'session-title-input';
      input.value = current;
      input.maxLength = 80;
      titleEl.replaceWith(input);
      input.focus();
      input.select();
      var done = function() {
        var val = input.value.trim();
        if (val && val !== current) {
          S.sessions[id].title = val;
          App.chat.saveSessions();
        }
        App.chat.renderSessionList();
        App.chat.updateChatHeader();
      };
      input.addEventListener('blur', done);
      input.addEventListener('keydown', function(e) {
        if (e.key === 'Enter') { e.preventDefault(); input.blur(); }
        if (e.key === 'Escape') { input.value = current; input.blur(); }
      });
    },

    updateChatHeader: function() {
      var header = document.getElementById('chat-session-header');
      var encBanner = document.getElementById('chat-enc-banner');
      if (!header) return;
      // Update Claude Code project bar
      if (App.claudeCode) App.claudeCode.updateProjectBar();
      if (!S.currentSessionId || !S.sessions[S.currentSessionId]) {
        header.classList.remove('visible');
        header.innerHTML = '';
        if (encBanner) encBanner.style.display = 'none';
        App.chat.refreshComposerMeta(null);
        return;
      }
      var s = S.sessions[S.currentSessionId];
      App.chat.refreshComposerMeta(s);
      var modelName = s.model ? U.formatModelDisplayName(s.model) : I18n.t('chat.no_model');
      var allIds = S._modelDropdownData.map(function(m) { return m.id; });
      var available = !s.model || allIds.indexOf(s.model) !== -1;
      var headerSource = U.getModelSource(s.model || '');
      var badgeClass = 'chat-session-model source-' + headerSource + (available ? '' : ' unavailable');
      var badgeTitle = available ? s.model : I18n.t('chat.model_unavailable');
      var headerModelItem = U.dropdownModel(s.model);
      var isEncrypted = headerModelItem && headerModelItem.encrypted;
      var _hdrIconKey = modelIconKeyFor(s.model, headerModelItem && headerModelItem.group);
      var hdrIconHtml = _hdrIconKey ? providerIconHtml(_hdrIconKey, 12) : '';
      var countLabel = sessionCountLabel(s);
      var countClass = 'chat-session-count' + (s.messages.length === 0 ? ' is-new' : '');
      var safeModelId = U.escapeHtml(s.model || '');
      // Subscription/API badge for the model
      var authBadge = '';
      if (headerModelItem && headerModelItem.group === 'claude_subscription') {
        authBadge = ' <span class="cc-auth-badge cc-auth-sub" title="' + U.escapeHtml(I18n.t('claude_code.subscription_tip')) + '">' + U.escapeHtml(I18n.t('dashboard.chip_subscription')) + '</span>';
      } else if (headerSource === 'cloud') {
        authBadge = ' <span class="cc-auth-badge cc-auth-api">' + U.escapeHtml(I18n.t('mode.api')) + '</span>';
      }

      // Token counter for the session
      var tokenHtml = '';
      if (s.token_usage && (s.token_usage.input > 0 || s.token_usage.output > 0)) {
        tokenHtml = '<span class="chat-token-counter" id="chat-token-counter" title="' + U.escapeHtml(I18n.t('chat.session_tokens', { input: U.formatCompact(s.token_usage.input), output: U.formatCompact(s.token_usage.output) })) + '">' +
          '\u2191' + U.formatCompact(s.token_usage.input) + ' \u2193' + U.formatCompact(s.token_usage.output) +
          '</span>';
      } else {
        tokenHtml = '<span class="chat-token-counter" id="chat-token-counter" style="display:none"></span>';
      }

      header.classList.add('visible');
      header.innerHTML =
        '<span class="chat-session-title" id="chat-header-title" title="' + U.escapeHtml(I18n.t('chat.rename_title')) + '">' + U.escapeHtml(s.title) + '</span>' +
        '<span class="' + countClass + '">' + U.escapeHtml(countLabel) + '</span>' +
        '<span class="' + badgeClass + '" title="' + U.escapeHtml(badgeTitle) + '">' + (hdrIconHtml ? hdrIconHtml + ' ' : '') + U.escapeHtml(modelName) + authBadge + (available ? '' : ' ' + U.escapeHtml(I18n.t('chat.model_unavailable_suffix'))) + '</span>' +
        tokenHtml;

      if (encBanner) {
        var modelData = U.cachedModel(s.model);
        var isDistributed = modelData && modelData.shard_count > 1;
        // Whether this machine will actually ANSWER the request, not whether it
        // holds the files. Reading inventory here told the user "your prompts
        // and outputs never leave this device" for replies the router had sent
        // to a peer (gotcha #484), and because this branch is tested before the
        // encrypted-pipeline one, a fully-held model never reached the honest
        // description of what was happening.
        var isAllLocal = U.modelRunsHere(modelData);
        var canBoomerang = modelData && modelData.has_first_shard && modelData.has_last_shard && isDistributed && !isAllLocal;
        var disableBtn = '<button class="btn btn-xs enc-banner-btn" data-enc-toggle="' + safeModelId + '" data-enc-ready="1">' + U.escapeHtml(I18n.t('enc.disable')) + '</button>';
        // Marked as recommended, and the cost stated on the control itself.
        // Without prompt privacy the machine answering you reads your prompt in
        // the clear, which a neutral-looking toggle does not convey.
        var enableBtn = '<button class="btn btn-xs enc-banner-btn enc-banner-btn-enable" data-enc-toggle="' + safeModelId + '" data-enc-ready="1" title="' + U.escapeHtml(I18n.t('enc.cost_detail')) + '">' +
          U.escapeHtml(I18n.t('enc.enable_privacy')) +
          ' <span class="enc-recommended-badge">' + U.escapeHtml(I18n.t('enc.recommended')) + '</span></button>';
        if (headerSource === 'cloud') {
          var providerName = (headerModelItem && headerModelItem.group) ? (PROVIDER_NAMES[headerModelItem.group] || headerModelItem.group) : I18n.t('chat.unknown_provider');
          var providerIcon = (headerModelItem && headerModelItem.group) ? providerIconHtml(headerModelItem.group, 12) : '';
          encBanner.className = 'chat-enc-banner enc-cloud';
          encBanner.innerHTML = (providerIcon ? providerIcon + ' ' : '') +
            U.escapeHtml(I18n.t('chat.cloud_routing', { provider: providerName }));
          encBanner.style.display = '';
        } else if (isAllLocal) {
          encBanner.className = 'chat-enc-banner enc-local';
          encBanner.innerHTML = '&#128187; ' + U.escapeHtml(I18n.t('enc.running_locally'));
          encBanner.style.display = '';
        } else if (isDistributed && isEncrypted) {
          encBanner.className = 'chat-enc-banner enc-boomerang';
          encBanner.innerHTML = '&#128274; ' + U.escapeHtml(I18n.t('enc.full_e2e')) +
            ' \u00b7 <span class="enc-overhead">' + U.escapeHtml(I18n.t('enc.full_e2e_overhead')) + '</span> ' + disableBtn;
          encBanner.style.display = '';
        } else if (isDistributed) {
          encBanner.className = 'chat-enc-banner enc-warn';
          encBanner.innerHTML = '&#128275; ' + U.escapeHtml(I18n.t('enc.transport_encrypted')) +
            ' \u00b7 <span class="enc-overhead">' + U.escapeHtml(I18n.t('enc.gain_speed')) + '</span>' +
            (canBoomerang ? ' ' + enableBtn : '');
          encBanner.style.display = '';
        } else {
          encBanner.style.display = 'none';
        }
      }

      var sendBtn = document.getElementById('send-btn');
      if (sendBtn) {
        var modelData2 = U.cachedModel(s.model);
        var sendEncActive = !!(modelData2 && modelData2.encrypted_pipeline && modelData2.shard_count > 1);
        sendBtn.innerHTML = sendEncActive
          ? App.utils.escapeHtml(I18n.t('chat.send')) + ' <span class="send-enc-lock" aria-hidden="true">&#128274;</span>'
          : App.utils.escapeHtml(I18n.t('chat.send'));
      }
    },

    // Rebuild the empty chat state in place, when that is what is on screen.
    //
    // **"Is the user looking at the empty chat state?" is a question about the
    // DOM, not about the session.** Three callers asked it the session way —
    // `currentSessionId` set, session exists, `messages.length === 0` — and all
    // three therefore excluded the commonest case there is: the very first
    // render, before any session exists. Opening the app on Chat gave a
    // once-rendered state built from a stats cache that was still empty, and
    // nothing ever replaced it: a node with 6 peers and 11 ready models sat on
    // "no models yet · looking for other computers" indefinitely (report #027).
    // The R141 comment describes exactly that failure as the thing it fixes,
    // and its guard could not see it.
    //
    // A hidden `#chat-empty` means a conversation is on screen —
    // `appendMessageToDOM` hides it rather than removing it — so there is
    // nothing to refresh and it must NOT be rebuilt, or a fresh visible one
    // would appear above a live reply.
    refreshEmptyState: function() {
      var existing = document.getElementById('chat-empty');
      if (!existing || !existing.parentNode) return;
      if (existing.style.display === 'none') return;
      existing.parentNode.replaceChild(U.createEmptyState(), existing);
    },

    renderMessages: function() {
      var container = document.getElementById('chat-messages');
      if (!container) return;
      container.innerHTML = '';

      App.chat.updateChatHeader();

      if (!S.currentSessionId || !S.sessions[S.currentSessionId]) {
        container.appendChild(U.createEmptyState());
        return;
      }

      var msgs = S.sessions[S.currentSessionId].messages;
      if (msgs.length === 0) {
        container.appendChild(U.createEmptyState());
        return;
      }

      msgs.forEach(function(msg) {
        var msgOpts = { encrypted: !!msg.encrypted, model: msg.model || '' };
        var el;
        if (msg.images && msg.images.length > 0) {
          var html = '<div style="margin-bottom:6px;">';
          msg.images.forEach(function(url) {
            html += '<img src="' + U.escapeHtml(url) + '" style="max-height:120px;max-width:200px;border-radius:8px;margin-right:4px;" />';
          });
          html += '</div>' + U.escapeHtml(msg.content);
          el = U.appendMessageToDOM(msg.role, html, true, msgOpts);
        } else if (msg.role === 'assistant' && msg.renderedHtml) {
          // CC message — restore full rendered content (text + inline tool panels + diffs)
          el = U.appendMessageToDOM(msg.role, msg.renderedHtml, true, msgOpts);
        } else if (msg.role === 'assistant' && msg.toolHtml) {
          // Legacy: older CC messages with separate toolHtml
          var legacyHtml = '<div class="response-text" dir="auto">' + U.escapeHtml(msg.content) + '</div>' + msg.toolHtml;
          el = U.appendMessageToDOM(msg.role, legacyHtml, true, msgOpts);
        } else if (msg.role === 'assistant') {
          // Rendered the same way it was while streaming. Rendering only the
          // live stream would mean a reply that reformats itself into raw
          // markup the moment the session is reopened.
          var mdSrc = String(msg.content || '').replace(/^\n+/, '');
          var mdHtml = '<div class="response-text md-body" dir="auto">' + U.renderMarkdown(mdSrc) + '</div>';
          el = U.appendMessageToDOM(msg.role, mdHtml, true, msgOpts);
          var rendered = el && el.querySelector('.response-text');
          if (rendered) rendered._rawText = mdSrc;
        } else {
          // A user's own message stays literal: someone who typed **like this**
          // meant those asterisks.
          el = U.appendMessageToDOM(msg.role, msg.content, false, msgOpts);
        }
        // Restore response time for assistant messages
        if (el && msg.role === 'assistant' && msg.duration) {
          (el.querySelector('.msg-bubble') || el).appendChild(App.chat._timerLine(msg));
        }
      });
      App.chat._reattachLiveReply();
      App.chat.scrollToBottom(true);
    },

    // Load the chat's model while the owner types, so the question does not
    // wait for the load (#424): a model never loaded since its download, or
    // unloaded after five idle minutes, took 5.5-7.1 s before its first word
    // against 0.23-0.30 s loaded. Asked at most once a minute per model, for
    // a model held here or on other computers (#516: a cold computer in a
    // split costs a question 3-12 s); the node decides what a question would
    // run where, and warms only that. Never for a cloud provider's model.
    // Nothing is shown either way, so its answer is not read.
    //
    // And every few seconds of typing, have the model's card awake (#699): a
    // graphics card left idle for a couple of seconds needs 140-190 ms before
    // it reads at full speed again, on every question. The node holds it for
    // three seconds from each of these.
    _loadAheadAt: {},
    _promptExpectedAt: 0,
    loadAheadWhileTyping: function() {
      if (!S.inputEl || !S.inputEl.value.trim()) return;
      var model = swarmModel();
      if (!model) return;
      var now = Date.now();
      if (now - App.chat._promptExpectedAt >= 2500) {
        App.chat._promptExpectedAt = now;
        App.authFetch(U.modelApiUrl(model, 'expect-prompt'), { method: 'POST' })
          .catch(function() {});
      }
      if (now - (App.chat._loadAheadAt[model] || 0) < 60000) return;
      App.chat._loadAheadAt[model] = now;
      App.authFetch(U.modelApiUrl(model, 'load'), { method: 'POST' })
        .catch(function() {});
    },

    send: async function() {
      // Per SESSION, not per page: another chat generating must not block this
      // one, and the guard has to agree with the button the user is looking at.
      if (!App.chat._mayAsk()) return;

      var input = document.getElementById('chat-input');
      var text = input.value.trim();
      var images = S.pendingImages.slice();
      if (!text && images.length === 0) return;
      // Attached before the model was changed.
      if (images.length > 0 && refusesPictures()) return;

      input.value = '';
      U.autoResizeInput();
      // Setting the value from code fires no 'input' event, so the word count
      // under the box went on showing the sent message's (report #007).
      U.updateTokenCounter();
      clearPendingImages();
      return App.chat._ask(text, images);
    },

    // May this chat ask its model now? Not while it is already answering, and
    // not with no model or a model that has gone from the list.
    _mayAsk: function() {
      if (App.chat._isStreaming(S.currentSessionId)) return false;
      if (!S.currentModel) {
        App.ui.showBanner('warning', I18n.t('chat.no_model_warning'));
        return false;
      }
      if (S.currentSessionId && S.sessions[S.currentSessionId] && S.sessions[S.currentSessionId].model) {
        var allIds = S._modelDropdownData.map(function(m) { return m.id; });
        if (allIds.indexOf(S.sessions[S.currentSessionId].model) === -1) {
          App.ui.showBanner('warning', I18n.t('chat.model_unavailable_new', { model: U.formatModelDisplayName(S.sessions[S.currentSessionId].model) }));
          return false;
        }
      }
      return true;
    },

    // Ask the last question again for a new reply (field report 2026-12-11:
    // a reply could be copied but not asked for again). Only the LAST reply,
    // as every chat client offers it: a reply further up has later turns that
    // were written after it. The question and its reply leave the
    // conversation and the question is asked as it was, pictures included;
    // what is in the message box stays there.
    regenerate: function() {
      if (!App.chat._mayAsk()) return;
      var session = S.currentSessionId && S.sessions[S.currentSessionId];
      if (!session) return;
      var msgs = session.messages;
      if (msgs.length === 0) return;
      // A reply that failed was never kept: the question is then the last turn.
      var drop = msgs[msgs.length - 1].role === 'assistant' ? 2 : 1;
      var question = msgs[msgs.length - drop];
      if (!question || question.role !== 'user') return;
      msgs.splice(msgs.length - drop, drop);
      var images = (question.images || []).map(function(url) { return { data_url: url }; });
      // A message of pictures alone was stored under the placeholder.
      var text = (images.length > 0 && question.content === I18n.t('chat.image_placeholder')) ? '' : question.content;
      App.chat.renderMessages();
      return App.chat._ask(text, images);
    },

    // Send `text` (and pictures, each `{data_url}`) as the next turn and write
    // the reply in. `send` reads them off the message box; `regenerate` off
    // the question it asks again.
    _ask: async function(text, images) {
      if (!S.currentSessionId || !S.sessions[S.currentSessionId]) {
        App.chat.newSession();
      }

      var session = S.sessions[S.currentSessionId];
      var displayText = text || (images.length > 0 ? I18n.t('chat.image_placeholder') : '');
      var _sendModel = session.model || S.currentModel || '';
      var _sendModelData = U.cachedModel(_sendModel);
      var msgEncrypted = !!(_sendModelData && _sendModelData.encrypted_pipeline && _sendModelData.shard_count > 1);
      session.messages.push({ role: 'user', content: displayText, images: images.map(function(i) { return i.data_url; }), encrypted: msgEncrypted });

      if (session.messages.length === 1) {
        session.title = displayText.substring(0, 50);
        App.chat.renderSessionList();
      }

      App.chat.saveSessions();
      var userHtml = '';
      if (images.length > 0) {
        userHtml += '<div style="margin-bottom:6px;">';
        images.forEach(function(img) {
          userHtml += '<img src="' + U.escapeHtml(img.data_url) + '" style="max-height:120px;max-width:200px;border-radius:8px;margin-right:4px;" />';
        });
        userHtml += '</div>';
      }
      userHtml += U.escapeHtml(displayText);
      var model = session.model || S.currentModel || 'local';
      // Retry asks the LAST question again: once another is asked, the button
      // under an earlier error would throw this one's reply away.
      document.querySelectorAll('[data-retry-chat]').forEach(function(btn) { btn.remove(); });
      U.appendMessageToDOM('user', userHtml, true, { encrypted: msgEncrypted });

      var assistantEl = U.appendMessageToDOM('assistant', '', false, { encrypted: msgEncrypted, model: model });
      var assistantAvatarEl = assistantEl ? assistantEl.querySelector('.msg-avatar') : null;
      var contentEl = assistantEl.querySelector('.msg-content');
      contentEl.innerHTML = App.chat._waitingHtml(null);
      if (assistantAvatarEl) assistantAvatarEl.classList.add('avatar-thinking');

      // Everything this reply writes into goes through `live`, so switching
      // away and back can hand it the freshly-rendered nodes to carry on in.
      var live = App.chat._beginStreaming(session.id, {
        assistantEl: assistantEl,
        contentEl: contentEl,
        avatarEl: assistantAvatarEl,
        encrypted: msgEncrypted,
        model: model,
      });
      // Sending re-attaches the view to the end: the reader has just acted.
      App.chat.scrollToBottom(true);
      var startTime = performance.now();
      if (!session.model) {
        session.model = model;
        App.chat.updateChatHeader();
        App.chat.renderSessionList();
      }

      // ── Claude Code session path ──
      if (App.claudeCode && App.claudeCode.isClaudeCodeModel(model)) {
        try {
          var cc = App.claudeCode.getSessionCC(session);
          // Create or resume backend session if not active
          if (!cc.active) {
            var dirInput = document.getElementById('cc-dir-input');
            var permSelect = document.getElementById('cc-permission-mode');
            var workDir = cc.working_dir || (dirInput ? dirInput.value.trim() : '');
            var permMode = cc.permission_mode || (permSelect ? permSelect.value : 'acceptEdits');
            cc.permission_mode = permMode;
            // Show init status while CLI boots (hooks can take 5-15s)
            contentEl.innerHTML = '<span class="typing-indicator">' +
              U.escapeHtml(I18n.t('claude_code.initializing')) + '</span>';
            await App.claudeCode.createSession(session.id, model, workDir, permMode);
            App.claudeCode.updateProjectBar();
          }
          // Translate slash commands
          var ccText = displayText;
          var translated = App.claudeCode.translateSlashCommand(displayText);
          if (translated) ccText = translated;
          var result;
          try {
            result = await App.claudeCode.sendMessage(session.id, ccText, contentEl, assistantEl);
          } catch (sendErr) {
            // Session may have been lost (daemon restart) — re-create and retry
            if (sendErr.message && sendErr.message.indexOf('No Claude Code session') !== -1) {
              var dirInput2 = document.getElementById('cc-dir-input');
              var workDir2 = cc.working_dir || (dirInput2 ? dirInput2.value.trim() : '');
              var permMode2 = cc.permission_mode || 'acceptEdits';
              contentEl.innerHTML = '<span class="typing-indicator">' +
                U.escapeHtml(I18n.t('claude_code.initializing')) + '</span>';
              await App.claudeCode.createSession(session.id, model, workDir2, permMode2);
              result = await App.claudeCode.sendMessage(session.id, ccText, contentEl, assistantEl);
            } else {
              throw sendErr;
            }
          }
          if (result.content) {
            var ccMsg = { role: 'assistant', content: result.content, encrypted: false, duration: result.duration, model: model };
            if (result.renderedHtml) ccMsg.renderedHtml = result.renderedHtml;
            session.messages.push(ccMsg);
            App.chat.saveSessions();
            App.chat.flashSession(session.id);
          }
        } catch (e) {
          contentEl.textContent = U.reasonText(e);
          contentEl.classList.add('chat-error');
          if (assistantAvatarEl) { assistantAvatarEl.classList.remove('avatar-thinking', 'avatar-streaming'); assistantAvatarEl.classList.add('avatar-error'); }
        }
        if (assistantAvatarEl) { assistantAvatarEl.classList.remove('avatar-thinking', 'avatar-streaming'); if (!assistantAvatarEl.classList.contains('avatar-error')) assistantAvatarEl.classList.add('avatar-done'); }
        App.chat._endStreaming(session.id);
        return;
      }

      // ── Standard OpenAI chat completions path ──
      var recentMessages = session.messages.slice(-MESSAGES_SENT).map(function(m) {
        if (m.images && m.images.length > 0) {
          return { role: m.role, content: buildMessageContent(m.content, m.images.map(function(url) { return { data_url: url }; })) };
        }
        return { role: m.role, content: m.content };
      });
      // No `max_tokens`: the reply may use what the conversation leaves of the
      // context (the daemon's `resolve_max_new_tokens`), and Stop ends it. A
      // fixed 2048 let a reasoning model spend all of it thinking and answer
      // nothing (field report 2026-12-11).
      var body = {
        model: model,
        messages: recentMessages,
        stream: true,
        stream_options: { include_usage: true },
      };
      var thinking = App.chat.thinkingFor(model);
      if (thinking) body.reasoning_effort = thinking;

      var fullContent = '';
      var reasoningContent = '';
      var streamUsage = null;
      // When the reply's first piece arrived, and how many came: its writing
      // speed is measured from there (`U.writingSpeed`).
      var firstPieceAt = null;
      var pieces = 0;
      var routeInfo = null;
      var stoppedByUser = false;
      // A terminal `{"error": …}` frame the daemon sent mid-stream. Held rather
      // than rendered immediately: the surrounding flow decides what to do once
      // the stream has finished, and it must also suppress the silent retry
      // below — the daemon has already given up on this request.
      var streamError = null;

      // Passing our own signal also opts this request out of `authFetch`'s
      // 30s default deadline (it only installs one when the caller supplies
      // none) — which is correct for a generation request: the daemon serves
      // these outside its own TimeoutLayer precisely because a long prefill on
      // a processor legitimately takes minutes, and a client-invented deadline
      // would throw away a reply the node had finished computing (report #009).
      var controller = (typeof AbortController !== 'undefined') ? new AbortController() : null;
      live.abort = controller;
      var aborted = function() { return !!(controller && controller.signal.aborted); };

      try {
        var resp = await App.authFetch('/v1/chat/completions', {
          method: 'POST',
          headers: CHAT_HEADERS,
          body: JSON.stringify(body),
          signal: controller ? controller.signal : undefined,
        });

        // Capture the route before consuming the body — the headers are gone
        // once the stream is drained and the reader is released.
        routeInfo = U.readRouteHeaders(resp);

        if (!resp.ok) {
          var errText = await resp.text();
          var errObj = null;
          try { errObj = JSON.parse(errText).error || null; } catch (e) {}
          App.chat._renderErrorInto(live, errObj, errText);
          App.chat._endStreaming(session.id);
          return;
        }


        // The daemon interleaves a progress keep-alive with the token stream.
        // It is an SSE comment, so it costs nothing to anything that does not
        // want it — and it is the only thing that knows what is happening
        // during the long silence before the first token.
        var onComment = function(comment) {
          var status = U.parseStatusComment(comment);
          if (status) App.chat._onStatus(live, status);
        };

        var onChunk = function(chunk) {
          // The daemon's own failure frame, the same `{"error": {...}}` shape
          // the non-streaming path already reads. It is valid JSON, so it
          // arrives here like any other event and matched no branch below —
          // which meant a request the daemon had explicitly refused, with the
          // reason in hand, was shown to the user as "the model might still be
          // loading" (report #002). It is terminal: keep it and stop.
          if (chunk.error) {
            streamError = chunk.error;
            return;
          }
          if (chunk.usage) streamUsage = chunk.usage;
          // A streamed reply names its route on its finish chunk — its
          // headers flushed before a route existed, so `readRouteHeaders`
          // finds none and the reply showed no "on this computer" / "via N
          // other computers" at all.
          if (chunk.swarmllm && chunk.swarmllm.route) {
            routeInfo = U.routeFromBody(chunk.swarmllm.route) || routeInfo;
          }
          if (chunk.choices && chunk.choices[0] && chunk.choices[0].delta) {
            var delta = chunk.choices[0].delta;
            if (delta.reasoning_content || delta.content) {
              if (firstPieceAt === null) firstPieceAt = performance.now();
              pieces += 1;
            }
            if (delta.reasoning_content) {
              App.chat._clearPlaceholder(live);
              var thinkingEl = live.contentEl.querySelector('.reasoning-block');
              if (!thinkingEl) {
                thinkingEl = document.createElement('details');
                thinkingEl.className = 'reasoning-block';
                thinkingEl.innerHTML = '<summary>' + U.escapeHtml(I18n.t('chat.reasoning_label')) + '</summary><pre class="reasoning-content"></pre>';
                thinkingEl.open = true;
                live.contentEl.appendChild(thinkingEl);
              }
              reasoningContent += delta.reasoning_content;
              live.reasoning = reasoningContent;
              thinkingEl.querySelector('.reasoning-content').textContent = reasoningContent;
              App.chat.scrollToBottom();
            }
            if (delta.content) {
              App.chat._clearPlaceholder(live);
              var openThinking = live.contentEl.querySelector('.reasoning-block');
              if (openThinking && openThinking.open) {
                openThinking.open = false;
                openThinking.querySelector('summary').textContent = I18n.t('chat.reasoning_summary', { chars: reasoningContent.length });
              }
              fullContent += delta.content;
              live.text = fullContent;
              var textNode = live.contentEl.querySelector('.response-text');
              if (!textNode) {
                textNode = document.createElement('div');
                textNode.className = 'response-text';
                live.contentEl.appendChild(textNode);
              }
              App.chat._renderReply(textNode, fullContent);
              App.chat.scrollToBottom();
            }
          }
        };

        await U.readSseStream(resp.body.getReader(), onChunk, onComment);

        // Nothing came back at all. By far the most common cause is a model
        // that wasn't loaded yet: the first message after switching models
        // arrives while the worker is still starting, and simply sending it
        // again works. Retry once, silently, instead of showing an error and
        // making the user do that by hand.
        //
        // Deliberately ONE retry with no delay — the first attempt has already
        // waited out the load, and looping would turn a genuinely broken model
        // into an invisible request storm.
        // `!aborted()` is load-bearing: a reply cancelled before its first
        // token satisfies every other term here, so without it pressing Stop
        // silently sent the whole request again — the one outcome a Stop
        // button must never have.
        // `!streamError` is load-bearing for the same reason from the other
        // side: the daemon sent a TERMINAL failure, so retrying re-sends a
        // request it has already refused — and the commonest such refusal is
        // "not enough memory right now", where a second copy is the last thing
        // the node needs. That is the request storm this comment warns about,
        // reached by a path the condition did not cover (report #002).
        if (!aborted() && !live.cleared && !fullContent && !reasoningContent && !streamError) {
          try {
            var retryResp = await App.authFetch('/v1/chat/completions', {
              method: 'POST',
              headers: CHAT_HEADERS,
              body: JSON.stringify(body),
              signal: controller ? controller.signal : undefined,
            });
            if (retryResp.ok && retryResp.body) {
              // The retry is the request that actually produced the answer, so
              // its route is the one to report.
              routeInfo = U.readRouteHeaders(retryResp);
              await U.readSseStream(retryResp.body.getReader(), onChunk, onComment);
            }
          } catch (retryErr) {
            // Fall through to the error message below.
          }
        }

        // A failure the daemon NAMED outranks the generic placeholder, and it
        // is shown even if some text had already streamed before the pipeline
        // gave up — a half-written reply that stops dead is exactly the case
        // where the reason matters most.
        if (!aborted() && streamError) {
          App.chat._renderErrorInto(live, streamError, null);
        } else if (!aborted() && !live.cleared && !fullContent && !reasoningContent) {
          // Genuinely nothing came back and nothing said why: the model most
          // likely had not finished loading.
          live.contentEl.textContent = I18n.t('chat.no_response');
          live.contentEl.classList.add('chat-error');
          App.chat._markAvatar(live, 'avatar-error');
        }
      } catch (e) {
        // A cancel arrives here as an AbortError. It is not a failure and must
        // not be dressed as one — the user asked for it, and any text already
        // streamed is kept and saved below.
        var wasAborted = aborted() || (e && e.name === 'AbortError');
        if (wasAborted) {
          stoppedByUser = true;
        } else if (!fullContent) {
          live.contentEl.textContent = I18n.t('chat.connection_failed');
          live.contentEl.classList.add('chat-error');
          App.chat._markAvatar(live, 'avatar-error');
        }
      }
      if (aborted()) stoppedByUser = true;

      // The queued frame would land eventually, but the message is saved and
      // may be re-rendered from history before it does. Settle it here.
      if (fullContent) {
        var finalTextNode = live.contentEl.querySelector('.response-text');
        // `flush` is this settle-now step, expressed through the shared
        // renderer rather than open-coded beside it.
        if (finalTextNode) U.renderReplyInto(finalTextNode, fullContent, { flush: true });
      }

      // Stopped before a single token arrived: the bubble is still showing the
      // typing indicator, so say what happened rather than leaving it spinning
      // for ever.
      if (stoppedByUser && !live.cleared && !fullContent && !reasoningContent) {
        live.contentEl.textContent = I18n.t('chat.stopped_no_output');
        live.contentEl.classList.add('chat-stopped');
      }

      // Clear avatar animation on completion — pop if successful
      App.chat._markAvatar(live, 'avatar-done');
      var elapsed = ((performance.now() - startTime) / 1000).toFixed(2);
      var outTokens = streamUsage
        ? (streamUsage.completion_tokens || streamUsage.output_tokens || 0)
        : 0;
      var speed = firstPieceAt === null ? null
        : U.writingSpeed(outTokens, performance.now() - firstPieceAt, pieces);
      // What the line under the reply says, kept with the message: a page
      // loaded again showed only the seconds.
      var told = { duration: elapsed };
      if (stoppedByUser) told.stopped = true;
      if (speed !== null) told.speed = speed;
      if (routeInfo) told.route = routeInfo;
      (live.assistantEl.querySelector('.msg-bubble') || live.assistantEl).appendChild(App.chat._timerLine(told));

      if (fullContent) {
        session.messages.push(Object.assign(
          { role: 'assistant', content: fullContent.replace(/^\n+/, ''), encrypted: msgEncrypted, model: model }, told));
        // Accumulate token usage for the session
        if (streamUsage) {
          if (!session.token_usage) session.token_usage = { input: 0, output: 0 };
          session.token_usage.input += streamUsage.prompt_tokens || streamUsage.input_tokens || 0;
          session.token_usage.output += streamUsage.completion_tokens || streamUsage.output_tokens || 0;
          App.chat.updateSessionTokens(session);
          // What the NEXT request starts from: this one's whole conversation.
          session.context_used = {
            model: model,
            tokens: (streamUsage.prompt_tokens || streamUsage.input_tokens || 0) +
              (streamUsage.completion_tokens || streamUsage.output_tokens || 0),
          };
        } else {
          // A stopped reply brings no count, and the last one is from before
          // it: the bar estimates from the conversation instead.
          delete session.context_used;
        }
        if (session.id === S.currentSessionId) App.chat.refreshContextBar(session);
        App.chat.saveSessions();
        App.chat.flashSession(session.id);
      }

      App.chat._endStreaming(session.id);
    },

    // The line under a reply, as it ends and when a saved chat is drawn again:
    // `m.duration` in seconds, `m.stopped`, `m.speed` in tokens a second,
    // `m.route` as the reply's headers told it.
    _timerLine: function(m) {
      var el = document.createElement('div');
      el.className = 'msg-timer';
      var parts = [I18n.t('chat.response_time', { seconds: U.formatDecimal(parseFloat(m.duration), 2) })];
      // Mark a cancelled reply, so a short answer that was cut off is not
      // mistaken later for one the model chose to end.
      if (m.stopped) parts.push(I18n.t('chat.stopped'));
      // Throughput alongside wall-clock. Elapsed time alone cannot be compared
      // between a one-word reply and a long one, so it says little about how
      // the swarm is performing; tokens per second can. Uses the usage figures
      // the stream already carries, and is simply omitted when a provider
      // sends none rather than showing a made-up number.
      if (m.speed) parts.push(U.formatDecimal(m.speed, 1) + ' ' + I18n.t('compare.tok_per_sec'));
      // Who answered. "Why was that slow" is the first thing anyone asks, and
      // until now the dashboard could not say whether a reply came from this
      // machine, one peer, or a pipeline across the internet. Read off the
      // x-swarm-* response headers, so this needs no extra request.
      var routeLabel = U.routeSummary(m.route);
      if (routeLabel) {
        parts.push(routeLabel);
        if (m.route.nodes) {
          el.setAttribute('data-tooltip', I18n.t('chat.route_detail', { route: m.route.route, nodes: m.route.nodes }));
        }
      }
      el.textContent = parts.join(' \u00b7 ');
      return el;
    },

    // The row under the message box: the thinking choice and the context
    // bar, for the model the next message goes to — `session`'s, else the
    // picker's (the rule `send` uses), so both show before a first message.
    refreshComposerMeta: function(session) {
      App.chat.refreshThinkingControl((session && session.model) || S.currentModel);
      App.chat.refreshContextBar(session);
    },

    // What the thinking control offers for `modelId`, as its own template takes
    // a thinking setting (`thinking` on the model list, read off the template:
    // `switch` — it reads enable_thinking, so it can be turned off; `effort` —
    // it reads reasoning_effort, gpt-oss's low / medium / high). Each value is
    // what the request's `reasoning_effort` carries ('' sends none: the model's
    // own default); [] for a model that takes neither, or whose template this
    // computer has not read yet (field report 2026-12-11).
    _thinkingChoices: function(modelId) {
      var info = U.cachedModel(modelId);
      var t = info && info.thinking;
      if (!t || !(t.switch || t.effort)) return [];
      var choices = [{ value: '', key: 'chat.thinking_default' }];
      if (t.switch) choices.push({ value: 'none', key: 'chat.thinking_off' });
      if (t.effort) {
        choices.push({ value: 'low', key: 'chat.thinking_low' });
        choices.push({ value: 'medium', key: 'chat.thinking_medium' });
        choices.push({ value: 'high', key: 'chat.thinking_high' });
      } else {
        // Any effort but "none" turns a switch on (`chat_template::vars`).
        choices.push({ value: 'medium', key: 'chat.thinking_on' });
      }
      return choices;
    },

    _storedThinking: function() {
      try {
        var all = JSON.parse(localStorage.getItem(App.CHAT_THINKING_KEY) || '{}');
        return (all && typeof all === 'object') ? all : {};
      } catch (_) {
        return {};
      }
    },

    // The `reasoning_effort` a request for `modelId` carries: the choice kept
    // for that model while the model still offers it, else '' (none sent).
    thinkingFor: function(modelId) {
      var kept = App.chat._storedThinking()[modelId] || '';
      var offered = App.chat._thinkingChoices(modelId).some(function(c) { return c.value === kept; });
      return offered ? kept : '';
    },

    refreshThinkingControl: function(modelId) {
      var wrap = document.getElementById('chat-thinking-wrap');
      var select = document.getElementById('chat-thinking');
      if (!wrap || !select) return;
      var choices = modelId ? App.chat._thinkingChoices(modelId) : [];
      if (choices.length === 0) { wrap.hidden = true; return; }
      select.innerHTML = choices.map(function(c) {
        return '<option value="' + U.escapeHtml(c.value) + '">' + U.escapeHtml(I18n.t(c.key)) + '</option>';
      }).join('');
      select.value = App.chat.thinkingFor(modelId);
      select.setAttribute('data-model', modelId);
      if (!select._bound) {
        select._bound = true;
        select.addEventListener('change', function() {
          var model = select.getAttribute('data-model');
          if (!model) return;
          var all = App.chat._storedThinking();
          if (select.value) { all[model] = select.value; } else { delete all[model]; }
          try { localStorage.setItem(App.CHAT_THINKING_KEY, JSON.stringify(all)); } catch (_) { /* storage full or off: the choice lasts this page */ }
        });
      }
      wrap.hidden = false;
    },

    // How full `session`'s conversation is for its model: the last reply's
    // prompt plus completion tokens (`session.context_used`, kept per model)
    // over the context a route in reach serves (`context_length`, the figure
    // /v1/models gives), plus the message being written at four characters a
    // token as a lighter segment. Amber past 70 %, red past 90 %; says so once
    // the chat no longer sends its oldest messages. Hidden where the model's
    // context is unknown — never a guess (field report 2026-12-11).
    refreshContextBar: function(session) {
      if (session === undefined) session = S.sessions[S.currentSessionId] || null;
      var box = document.getElementById('chat-context');
      if (!box) return;
      var modelId = (session && session.model) || S.currentModel;
      var total = modelId ? U.contextLength(U.cachedModel(modelId) || U.dropdownModel(modelId)) : 0;
      if (!total) { box.hidden = true; return; }
      // Counted by this model's last reply; where it has written none here (the
      // model was changed, the first reply was stopped), estimated as the draft
      // is — a long conversation read as "0" to the model it was handed to.
      var used = (session && session.context_used && session.context_used.model === modelId)
        ? (session.context_used.tokens || 0)
        : Math.ceil(((session && session.messages) || []).slice(-MESSAGES_SENT)
          .reduce(function(sum, m) { return sum + (m.content || '').length; }, 0) / 4);
      var input = document.getElementById('chat-input');
      var draft = (input && input.value) ? Math.ceil(input.value.length / 4) : 0;
      var usedShare = Math.min(1, used / total);
      var draftShare = Math.min(1 - usedShare, draft / total);
      var share = usedShare + draftShare;
      document.getElementById('chat-context-used').style.width = (usedShare * 100).toFixed(1) + '%';
      document.getElementById('chat-context-draft').style.width = (draftShare * 100).toFixed(1) + '%';
      box.classList.toggle('danger', share > 0.9);
      box.classList.toggle('warn', share > 0.7 && share <= 0.9);
      var label = I18n.t('chat.context_used', { used: U.formatWholeNumber(used + draft), total: U.formatWholeNumber(total) });
      if (session && session.messages.length > MESSAGES_SENT) label += ' \u00b7 ' + I18n.t('chat.context_oldest_dropped');
      document.getElementById('chat-context-label').textContent = label;
      box.setAttribute('aria-valuenow', String(Math.round(share * 100)));
      box.setAttribute('aria-valuetext', label);
      box.hidden = false;
    },

    updateSessionTokens: function(session) {
      var el = document.getElementById('chat-token-counter');
      if (!el) return;
      if (!session || !session.token_usage || (session.token_usage.input === 0 && session.token_usage.output === 0)) {
        el.style.display = 'none';
        return;
      }
      el.style.display = '';
      el.textContent = '\u2191' + U.formatCompact(session.token_usage.input) + ' \u2193' + U.formatCompact(session.token_usage.output);
      el.title = I18n.t('chat.session_tokens', { input: U.formatCompact(session.token_usage.input), output: U.formatCompact(session.token_usage.output) });
    },

    // ONE owner of "a reply is in flight", because the flag and the two
    // buttons have to move together and there are four places that end a
    // reply — the Claude Code branch, the HTTP-error branch, the normal
    // completion, and a cancel. Each used to set `S.isStreaming` and re-enable
    // the send button by hand, which is three chances to leave the UI stuck.
    //
    // **Per SESSION, not per page** (report #015). It was one flag and one
    // AbortController for the whole tab, while `send-btn` / `stop-btn` exist
    // once in the document and every session shares them — so opening a second
    // chat while the first was answering showed Stop over an empty compose box
    // in a chat that had sent nothing, and pressing it cancelled the OTHER
    // chat's reply. Sending was blocked there too, by the same flag.
    //
    // The record also carries the nodes the reply is being written into, so
    // `renderMessages` can hand a re-rendered session its live bubble back
    // instead of leaving the answer to land on detached DOM.

    /// Begin a reply in `sessionId`. Returns the record everything writes through.
    _beginStreaming: function(sessionId, parts) {
      var live = {
        sessionId: sessionId,
        abort: null,
        assistantEl: parts.assistantEl,
        contentEl: parts.contentEl,
        avatarEl: parts.avatarEl,
        encrypted: !!parts.encrypted,
        model: parts.model || '',
        // Accumulated so far, so a session re-rendered mid-reply shows what has
        // arrived rather than an empty bubble.
        text: '',
        reasoning: '',
        // Has the "thinking" placeholder been replaced by real output yet?
        cleared: false,
        // Latest live status from the daemon's keep-alives, or null before the
        // first one lands.
        status: null,
      };
      S.streaming[sessionId] = live;
      App.chat._refreshStreamingUI();
      return live;
    },

    /// The reply in `sessionId` is over, however it ended.
    _endStreaming: function(sessionId) {
      delete S.streaming[sessionId];
      App.chat._refreshStreamingUI();
    },

    _isStreaming: function(sessionId) {
      return !!(sessionId && S.streaming[sessionId]);
    },

    /// Send/Stop reflect the session ON SCREEN, and nothing else.
    _refreshStreamingUI: function() {
      var on = App.chat._isStreaming(S.currentSessionId);
      // Kept in step for anything still reading the old flag; it now means
      // "the session being looked at is generating".
      S.isStreaming = on;
      var send = document.getElementById('send-btn');
      var stop = document.getElementById('stop-btn');
      if (send) { send.disabled = on; send.hidden = on; }
      if (stop) stop.hidden = !on;
      // The list is a live region: busy while a reply is written, so a screen
      // reader reads the finished reply once rather than every piece of it as
      // it arrives (ARIA's aria-busy). `answering` hides "write again".
      var list = document.getElementById('chat-messages');
      if (list) {
        list.setAttribute('aria-busy', on ? 'true' : 'false');
        list.classList.toggle('answering', on);
      }
    },

    /// Build the line shown while a reply is still being worked on.
    ///
    /// **One renderer, because there are two placeholder sites** — the initial
    /// send and `_reattachLiveReply` after a session is re-rendered — and a
    /// status that reached one but not the other would simply stop updating
    /// when you switched tabs and came back.
    ///
    /// Everything here is read from what the daemon reported. There is no timer
    /// cycling through plausible-sounding stages: a status line that moves
    /// whether or not anything is happening looks like information and is not,
    /// and it would be indistinguishable from a hang — which is the exact
    /// problem this replaces.
    _waitingHtml: function(live) {
      var st = live && live.status;
      if (!st) {
        // Nothing reported yet: the first report comes 2 s in (`CHAT_HEADERS`),
        // so this is what a short reply shows for its whole life.
        return '<span class="typing-indicator">' + U.escapeHtml(I18n.t('chat.thinking')) + '</span>';
      }

      var label;
      if (st.phase === 'reading_prompt' && typeof st.percent === 'number') {
        label = I18n.t('chat.status.reading_prompt_pct', { percent: st.percent });
      } else if (st.phase === 'reading_picture' && typeof st.percent === 'number') {
        label = I18n.t('chat.status.reading_picture_pct', { percent: st.percent });
      } else {
        // An unknown phase from a newer node must not blank the line.
        var key = 'chat.status.' + st.phase;
        label = I18n.t(key);
        if (!label || label === key) label = I18n.t('chat.thinking');
      }

      var parts = [label];
      if (typeof st.eta_ms === 'number' && st.eta_ms >= 1000) {
        parts.push(I18n.t('chat.status.eta_seconds', { seconds: Math.round(st.eta_ms / 1000) }));
      }
      if (st.attempt > 1) {
        parts.push(I18n.t('chat.status.retrying', { attempt: st.attempt }));
      }

      // `has-status` suppresses the animated trailing dots. They exist to show
      // a page that cannot say anything is still alive — and a line that names
      // a phase, a percentage and a countdown says it far better, while the
      // dots would simply pile up behind an ellipsis the string already ends
      // with ("Contacting the other computers….."). The fallback above keeps
      // them, because there it is the only motion there is.
      var html = '<span class="typing-indicator has-status">' + U.escapeHtml(parts.join(' · ')) + '</span>';
      if (App.chat._nodeDetailOn() && st.nodes && st.nodes.length) {
        html += App.chat._nodeDetailHtml(st);
      }
      return html;
    },

    /// Is the advanced, per-computer view switched on?
    ///
    /// Off by default and deliberately so: the default line answers "is it
    /// working and how long", which is what someone asking a question wants.
    /// Which computer holds which layers is a node operator's question, and
    /// showing it to everyone is how a chat box starts reading like a log.
    _nodeDetailOn: function() {
      try {
        return localStorage.getItem(App.NODE_DETAIL_KEY) === '1';
      } catch (e) {
        return false;
      }
    },

    /// The per-computer breakdown, for the advanced view.
    _nodeDetailHtml: function(st) {
      var rows = st.nodes.map(function(n) {
        var who = n.local
          ? I18n.t('chat.status.on_this_computer')
          : I18n.t('chat.status.on_node', { node: n.node });
        var what = I18n.t('chat.status.node_layers', { start: n.layer_start, end: n.layer_end });
        // A unit symbol, not prose — same reasoning as the byte sizes the
        // dashboard prints unlocalised, and one fewer string to translate 21
        // times for no gain in comprehension.
        var timing = typeof n.elapsed_ms === 'number' ? ' · ' + n.elapsed_ms + ' ms' : '';
        return '<li><span class="node-dot" style="background:' + U.escapeHtml(U.peerColor(n.node)) + '"></span>' +
          U.escapeHtml(who) + ' · ' + U.escapeHtml(what) + timing + '</li>';
      });
      return '<ul class="reply-node-detail">' +
        '<li class="reply-node-route">' + U.escapeHtml(I18n.t('chat.status.route_' + st.route)) + '</li>' +
        rows.join('') + '</ul>';
    },

    /// A status report arrived for the reply streaming in `live`.
    ///
    /// Ignored once real output has started: the tokens on screen are better
    /// evidence than any label, and repainting over them would be a bug.
    _onStatus: function(live, status) {
      if (!live || live.cleared || !status) return;
      live.status = status;
      if (live.contentEl) live.contentEl.innerHTML = App.chat._waitingHtml(live);
    },

    /// Replace the typing indicator with real output, once.
    _clearPlaceholder: function(live) {
      if (live.cleared) return;
      live.contentEl.textContent = '';
      live.cleared = true;
      if (live.avatarEl) {
        live.avatarEl.classList.remove('avatar-thinking');
        live.avatarEl.classList.add('avatar-streaming');
      }
    },

    /// Render a failure into the assistant bubble — the ONE place chat does it.
    ///
    /// `err` is the daemon's `{message, type, hint, hint_key}` object, from
    /// either the ordinary JSON envelope (a request refused before the stream
    /// opens) or a terminal `error` frame inside the stream. Both carry the
    /// same shape, and before report #002 only the first was read: a failure
    /// mid-stream was dropped on the floor and reported to the user as "the
    /// model might still be loading", while the daemon had already given up
    /// and refunded the request.
    ///
    /// `fallbackText` is what to show when the body was not the envelope at
    /// all — raw text from a proxy, say.
    _renderErrorInto: function(live, err, fallbackText) {
        var msg = (err && (err.message || err.detail)) || fallbackText || I18n.t('chat.no_response');
        // The reader's own language where the locale has the hint, else the
        // English the daemon sent — through the one helper, which owns the
        // `error_hint.` prefix this copy once left off.
        var hint = U.errorHint(err);
        var hintHtml = hint ? '<div class="chat-error-hint">' + U.escapeHtml(hint) + '</div>' : '';
        var errHtml = U.escapeHtml(msg) + hintHtml +
          '<div class="chat-error-actions"><button class="btn btn-sm" data-retry-chat="1">' +
          U.escapeHtml(I18n.t('actions.retry')) + '</button></div>';
        // A reply that streamed some text and THEN failed keeps that text —
        // overwriting it would throw away the part the model did produce, and
        // the user has already watched it arrive. Append the reason under it
        // instead; only an empty bubble is replaced outright.
        if (live.contentEl.querySelector('.response-text')) {
          var box = document.createElement('div');
          box.className = 'chat-error-trailer';
          box.innerHTML = errHtml;
          live.contentEl.appendChild(box);
        } else {
          live.contentEl.innerHTML = errHtml;
        }
        live.contentEl.classList.add('chat-error');
        App.chat._markAvatar(live, 'avatar-error');
    },

    /// End the avatar's animation, in the one state the caller asks for.
    _markAvatar: function(live, cls) {
      var el = live.avatarEl;
      if (!el) return;
      el.classList.remove('avatar-thinking', 'avatar-streaming');
      if (cls === 'avatar-done' && el.classList.contains('avatar-error')) return;
      el.classList.add(cls);
    },

    /// Re-create the bubble a reply is streaming into, after its session was
    /// re-rendered, and point the record at the new nodes.
    ///
    /// Without this, switching away and back left the reply writing into
    /// detached DOM: the answer never appeared, and the bubble stayed empty
    /// until something else re-rendered the session.
    _reattachLiveReply: function() {
      var live = S.streaming[S.currentSessionId];
      if (!live) return;
      var el = U.appendMessageToDOM('assistant', '', false, {
        encrypted: live.encrypted,
        model: live.model,
      });
      if (!el) return;
      live.assistantEl = el;
      live.avatarEl = el.querySelector('.msg-avatar');
      live.contentEl = el.querySelector('.msg-content');
      if (!live.cleared) {
        // Carries the latest status across the re-render, so coming back to a
        // tab does not reset a reply's progress line to "Thinking…".
        live.contentEl.innerHTML = App.chat._waitingHtml(live);
        if (live.avatarEl) live.avatarEl.classList.add('avatar-thinking');
        return;
      }
      if (live.avatarEl) live.avatarEl.classList.add('avatar-streaming');
      if (live.reasoning) {
        var thinkingEl = document.createElement('details');
        thinkingEl.className = 'reasoning-block';
        thinkingEl.innerHTML = '<summary>' +
          U.escapeHtml(I18n.t('chat.reasoning_summary', { chars: live.reasoning.length })) +
          '</summary><pre class="reasoning-content"></pre>';
        thinkingEl.querySelector('.reasoning-content').textContent = live.reasoning;
        live.contentEl.appendChild(thinkingEl);
      }
      if (live.text) {
        var textNode = document.createElement('div');
        textNode.className = 'response-text';
        live.contentEl.appendChild(textNode);
        U.renderReplyInto(textNode, live.text, { flush: true });
      }
    },

    // Stop the reply that is streaming now.
    //
    // Aborting the fetch is not merely a client-side tidy-up: dropping the
    // response closes the SSE channel, and `sse_tx.closed()` on the server
    // flips the request's cancel flag, which stops the prefill between layers
    // and releases the KV cache. So this actually gives the node its cores
    // back — which is the whole point on a processor-only machine where a
    // reply can run for minutes.
    //
    // Whatever has already been streamed is kept: the user read it, and it is
    // genuine model output.
    stopGeneration: function() {
      var live = S.streaming[S.currentSessionId];
      if (!live || !live.abort) return;
      try { live.abort.abort(); } catch (e) {}
    },

    // Render a reply as markdown into `el`, at most once per animation frame.
    //
    // The renderer walks the WHOLE reply each time and a token arrives every
    // few milliseconds, so rendering per token is quadratic in the length of
    // the answer — on a long reply that is real work on the main thread, for
    // frames nobody sees. Coalescing makes it linear in frames instead.
    // Thin wrapper over the shared renderer, kept as the name this file's own
    // call sites use. The body moved to `U.renderReplyInto` when the Compare
    // tab needed the same treatment (report #026).
    _renderReply: function(el, text, opts) {
      U.renderReplyInto(el, text, opts);
    },

    // Is the reader at the end of the conversation?
    //
    // A few lines of slack rather than an exact match: someone within a line
    // of the bottom is still following, and browsers report fractional scroll
    // metrics at non-integer zoom levels, where an exact comparison never
    // holds.
    _atBottom: function(container) {
      if (!container) return true;
      return (container.scrollHeight - container.scrollTop - container.clientHeight) <= 48;
    },

    // Track whether the reader is following the reply, from their OWN scrolls.
    //
    // Deliberately not measured inside `scrollToBottom`: by the time that runs
    // the new token is already in the DOM, so the distance to the bottom has
    // just grown by however much arrived and a reader who IS following looks
    // like one who is not. A scroll listener sees the intent instead — our own
    // programmatic scroll lands at the bottom and so re-arms it.
    _bindScrollTracking: function() {
      var container = document.getElementById('chat-messages');
      if (!container || container._stickBound) return;
      container._stickBound = true;
      container.addEventListener('scroll', function() {
        S.chatStickToBottom = App.chat._atBottom(container);
      }, { passive: true });
      // Follow what is WRITTEN, not each place that writes: a reply is drawn on
      // the next frame, after its own `scrollToBottom`, so the page stood a step
      // behind and never reached the last lines, the line under the reply or a
      // failure's text. The second is the row under the message box appearing.
      var follow = function() { App.chat.scrollToBottom(); };
      if (window.MutationObserver) {
        new MutationObserver(follow).observe(container, { childList: true, subtree: true, characterData: true });
      }
      if (window.ResizeObserver) new ResizeObserver(follow).observe(container);
    },

    // `force` is for the moments the reader has just acted — sending a message,
    // switching session — where going to the end is what they asked for.
    // Everything else follows only while they are already at the bottom;
    // scrolling up used to be fought back down at the next token, which on a
    // processor-only node where a reply streams for minutes made the history
    // unreadable for the whole reply (report #012).
    scrollToBottom: function(force) {
      var container = document.getElementById('chat-messages');
      if (!container) return;
      App.chat._bindScrollTracking();
      if (force) S.chatStickToBottom = true;
      else if (!S.chatStickToBottom) return;
      // `instant`, overriding the container's `scroll-behavior: smooth`.
      //
      // Smooth is animated, and an animation fires scroll events from every
      // intermediate position — which the tracker above would read as the
      // reader scrolling away, latching "not following" a few pixels into the
      // first token's scroll and never following again. Jumping puts the
      // container at the bottom before any event fires, so the event confirms
      // following rather than cancelling it. It is also what the reader wants
      // per token: an animation restarted every few milliseconds never
      // arrives.
      if (container.scrollTo) {
        container.scrollTo({ top: container.scrollHeight, behavior: 'instant' });
      } else {
        container.scrollTop = container.scrollHeight;
      }
    },

    saveSessions: function(withoutPictures) {
      try {
        // Pictures are kept as far as they fit, the open conversation's newest
        // first: without them a question asked after a reload was answered by a
        // model that had never seen the picture.
        var room = withoutPictures === true ? 0 : MOST_KEPT_PICTURE_CHARS;
        var keptPictures = new Set();
        [S.currentSessionId].concat(Object.keys(S.sessions).reverse()).forEach(function(id) {
          var s = S.sessions[id];
          ((s && s.messages) || []).slice().reverse().forEach(function(m) {
            if (!m.images || !m.images.length || keptPictures.has(m)) return;
            room -= m.images.join('').length;
            if (room >= 0) keptPictures.add(m);
          });
        });
        var stripped = {};
        Object.keys(S.sessions).forEach(function(id) {
          var s = S.sessions[id];
          stripped[id] = Object.assign({}, s, {
            messages: (s.messages || []).map(function(m) {
              // Always strip renderedHtml before persistence — it contains tool-rendered
              // markup (buttons with event wiring, permission prompts) that becomes dead
              // on restore and carries latent XSS risk if any upstream renderer regresses.
              // Chat view falls back to m.content plaintext when renderedHtml is absent.
              var needsCopy = (m.images && m.images.length > 0 && !keptPictures.has(m)) || m.renderedHtml;
              if (needsCopy) {
                var copy = Object.assign({}, m);
                if (!keptPictures.has(m)) delete copy.images;
                delete copy.renderedHtml;
                return copy;
              }
              return m;
            })
          });
        });
        try {
          localStorage.setItem(App.SESSIONS_KEY, JSON.stringify(stripped));
          if (S.currentSessionId) localStorage.setItem(App.ACTIVE_SESSION_KEY, S.currentSessionId);
        } catch (quotaErr) {
          // The words before the pictures.
          if (keptPictures.size) { App.chat.saveSessions(true); return; }
          // QuotaExceededError is the typical cause. Surface it instead of
          // silently dropping the user's chat history. Best-effort only —
          // older sessions are already chronologically last in the JSON, so
          // a follow-up save after the user prunes will succeed.
          if (typeof App !== 'undefined' && App.notifications && App.notifications.showToast) {
            App.notifications.showToast(
              (typeof I18n !== 'undefined' && I18n.t)
                ? I18n.t('chat.storage_quota_exceeded')
                : 'Local chat storage is full — older sessions cannot be saved.',
              'warning',
              6000
            );
          }
        }
      } catch (_e) {
        // Outer catch: defensive against malformed Object.keys / Object.assign
        // failure on degraded browsers. No user impact worth logging.
      }
      // Every change to a conversation is saved here, so the header's message
      // count is kept current here. It was written only when the header was
      // drawn, so an open chat went on showing the count it was opened with
      // (report #007). Only that one span: redrawing the header would end a
      // rename in progress.
      var countEl = document.querySelector('#chat-session-header .chat-session-count');
      var shown = S.currentSessionId && S.sessions[S.currentSessionId];
      if (countEl && shown) {
        countEl.textContent = sessionCountLabel(shown);
        countEl.classList.toggle('is-new', shown.messages.length === 0);
      }
    },

    loadSessions: function() {
      try {
        var saved = localStorage.getItem(App.SESSIONS_KEY);
        if (saved) S.sessions = JSON.parse(saved);

        var oldHistory = localStorage.getItem(App.CHAT_HISTORY_KEY);
        if (oldHistory && Object.keys(S.sessions).length === 0) {
          var msgs = JSON.parse(oldHistory);
          if (msgs.length > 0) {
            var id = 'session_migrated';
            S.sessions[id] = { id: id, title: msgs[0].content.substring(0, 50), messages: msgs, created: Date.now() - 1000 };
            localStorage.removeItem(App.CHAT_HISTORY_KEY);
          }
        }

        S.currentSessionId = localStorage.getItem(App.ACTIVE_SESSION_KEY);
        if (S.currentSessionId && !S.sessions[S.currentSessionId]) {
          S.currentSessionId = Object.keys(S.sessions).pop() || null;
        }
      } catch (e) {
        S.sessions = {};
      }
    }
  };
})();
