'use strict';

// ============================================================================
// SwarmLLM — Settings + Setup Wizard Component
// ============================================================================

(function() {
  var S = App.state;
  var U = App.utils;

  // Pre-initialize fields that data.js references
  App.settings = {
    _apiKeyFull: '',
    _apiKeyPromise: null,

    // Start the API-key bootstrap if it hasn't started, and return the promise.
    //
    // Callers used to test `if (App.settings._apiKeyPromise)` and skip the wait
    // when it was still null — i.e. they SAMPLED whether someone else had begun
    // the bootstrap rather than ensuring it had. Anything running before the
    // one assignment therefore fetched with no Authorization header and got a
    // 401: six dashboard panels did exactly that on every single page load, on
    // loopback too, and never showed an error because `_restFetch` in
    // swarm-tab.js discards failures. Awaiting this instead makes the wrong
    // call unrepresentable.
    //
    // Memoized because `loadApiKey` consumes the single-use bootstrap nonce and
    // blanks the meta tag — a second concurrent call would find no nonce, take
    // the 401 path, and misreport the origin as untrusted.
    // `_apiKeyStarted` flips BEFORE loadApiKey is invoked, because an async
    // function runs synchronously up to its first await — so anything it calls
    // on the way there re-enters this function while `_apiKeyPromise` is still
    // null, and a memo assigned from the return value is too late to stop it.
    _apiKeyStarted: false,
    ensureApiKey: function() {
      if (App.settings._apiKeyStarted) {
        return App.settings._apiKeyPromise || Promise.resolve();
      }
      if (typeof App.settings.loadApiKey !== 'function') return Promise.resolve();
      App.settings._apiKeyStarted = true;
      App.settings._apiKeyPromise = App.settings.loadApiKey();
      return App.settings._apiKeyPromise;
    },

    _formatSlider: function(fmt, v) {
      v = parseInt(v, 10) || 0;
      switch (fmt) {
        case 'int': return String(v);
        // 0 is AUTOMATIC — the cap follows the contribution level (10 / 50 /
        // none) — and was labelled "Unlimited", which it is only at Maximum (#242).
        case 'mbps': return v === 0 ? I18n.t('settings.slider_bandwidth_auto') : v + ' Mbps';
        case 'gb': return U.formatDecimal(v / 1000, v < 10000 ? 1 : 0) + ' GB';
        case 'sec-off': return v === 0 ? I18n.t('settings.slider_off') : v + ' s';
        default: return String(v);
      }
    },
    // The top of the "Max Disk" slider in MB: the disk's size rounded up to a
    // whole GB (1 TB where it could not be read), never below the setting it
    // shows, never above what the daemon takes.
    _diskSliderMax: function(diskTotalMb, currentMb, ceilingMb) {
      var top = diskTotalMb > 0 ? Math.ceil(diskTotalMb / 1000) * 1000 : 1000000;
      top = Math.max(top, currentMb || 0, 1000);
      return ceilingMb > 0 ? Math.min(top, ceilingMb) : top;
    },
    _wireSliders: function() {
      var self = this;
      document.querySelectorAll('input.slider[data-slider-format]').forEach(function(el) {
        var out = document.getElementById(el.id + '-out');
        if (!out) return;
        var fmt = el.getAttribute('data-slider-format');
        var update = function() { out.textContent = self._formatSlider(fmt, el.value); };
        el.addEventListener('input', update);
        el.addEventListener('change', update);
        // Track via property so loadSettings can trigger re-render after value change
        el._sliderUpdate = update;
        update();
      });
    },
    _wireSegmented: function() {
      document.querySelectorAll('.segmented[data-bound-select]').forEach(function(seg) {
        var sel = document.getElementById(seg.getAttribute('data-bound-select'));
        if (!sel) return;
        var sync = function() {
          var v = sel.value;
          seg.querySelectorAll('.segmented-btn').forEach(function(b) {
            b.classList.toggle('active', b.getAttribute('data-value') === v);
          });
        };
        seg.querySelectorAll('.segmented-btn').forEach(function(btn) {
          btn.addEventListener('click', function() {
            sel.value = btn.getAttribute('data-value');
            sel.dispatchEvent(new Event('change'));
            sync();
          });
        });
        sel.addEventListener('change', sync);
        seg._segSync = sync;
        sync();
      });
    },

    renderHwModeNote: function(el, isGpu) {
      if (!el) return;
      el.hidden = false;
      el.classList.remove('mode-cpu', 'mode-gpu');
      el.classList.add(isGpu ? 'mode-gpu' : 'mode-cpu');
      var icon = isGpu ? '◈' : '≡';
      var title = I18n.t(isGpu ? 'hw.mode_note_gpu_title' : 'hw.mode_note_cpu_title');
      var body = I18n.t(isGpu ? 'hw.mode_note_gpu_body' : 'hw.mode_note_cpu_body');
      el.innerHTML = '<span class="hw-mode-note-icon" aria-hidden="true">' + U.escapeHtml(icon) + '</span>' +
        '<div class="hw-mode-note-body"><strong>' + U.escapeHtml(title) + '</strong>' + U.escapeHtml(body) + '</div>';
    },
    _applyContributionMode: function(modeAuto) {
      // Relabel the contribution segmented control + hint based on mode.
      // Auto: it's an upper cap; auto-manage scales below it. Manual: it's
      // a pinned level; auto-manage never goes above OR below.
      var label = document.getElementById('settings-contribution-label');
      if (label) {
        label.textContent = I18n.t(modeAuto ? 'settings.contribution_label_cap' : 'settings.contribution_label');
      }
      var hint = document.getElementById('settings-contribution-mode-hint');
      if (hint) {
        hint.textContent = I18n.t(modeAuto ? 'settings.contribution_mode_hint_auto' : 'settings.contribution_mode_hint_manual');
      }
    },

    _applyHwMode: function(hw) {
      // Fallback: dashboard caches flag on App.state._gpuInference
      var isGpu;
      if (hw && typeof hw.gpu_inference === 'boolean') isGpu = hw.gpu_inference;
      else isGpu = !!(App.state && App.state._gpuInference);
      var backend = (hw && hw.inference_backend) || 'GPU';

      var badge = document.getElementById('settings-mode-badge');
      if (badge) {
        if (isGpu) {
          badge.textContent = I18n.t('hw.gpu_mode_label', { backend: backend });
          badge.className = 'node-mode-badge node-mode-gpu';
          badge.title = I18n.t('hw.gpu_mode_tip');
        } else {
          badge.textContent = I18n.t('hw.mode_cpu');
          badge.className = 'node-mode-badge node-mode-cpu';
          badge.title = I18n.t('hw.cpu_mode_tip');
        }
      }

      // Each level's sub-label says what it actually uses on THIS kind of
      // machine — see App.utils.labelContributionLevels.
      U.labelContributionLevels('.segmented[data-bound-select="settings-contribution"]', isGpu);

      // Update contribution hint + compute memory label
      var hint = document.querySelector('#settings-contribution ~ .field-hint, .form-group .field-hint[data-i18n="settings.contribution_hint"]');
      if (hint) {
        hint.textContent = I18n.t(isGpu ? 'settings.contribution_hint_gpu' : 'settings.contribution_hint_cpu');
      }
      this.renderHwModeNote(document.getElementById('settings-mode-note'), isGpu);

      var memLabel = document.querySelector('[data-i18n="settings.swarm_compute_memory"]');
      if (memLabel) {
        memLabel.textContent = I18n.t(isGpu ? 'settings.swarm_compute_memory_gpu' : 'settings.swarm_compute_memory_cpu');
      }
    },

    init: function() {
      this._wireSliders();
      this._wireSegmented();
      this._applyHwMode(null);
      var autoSelect = document.getElementById('settings-auto-shards');
      if (autoSelect) {
        autoSelect.addEventListener('change', function() {
          var isOn = this.value === 'on';
          document.getElementById('settings-storage-info').classList.toggle('hidden', !isOn);
          if (isOn) App.settings.loadStorageInfo();
        });
      }
      var modeSelect = document.getElementById('settings-contribution-mode');
      if (modeSelect) {
        modeSelect.addEventListener('change', function() {
          App.settings._applyContributionMode(this.value === 'auto');
        });
      }
      var healthIntervalEl = document.getElementById('settings-health-interval');
      if (healthIntervalEl) {
        try { var saved = localStorage.getItem(App.HEALTH_INTERVAL_KEY); if (saved) healthIntervalEl.value = saved; } catch(e) {}
      }

      // Edits to the fields Save writes outside the node's config (see
      // `_extraDirty`). `isTrusted` keeps a script's synthetic event from
      // counting as the user's edit.
      ['settings-nickname', 'settings-visibility', 'settings-health-interval'].forEach(function(id) {
        var el = document.getElementById(id);
        if (!el) return;
        ['input', 'change'].forEach(function(type) {
          el.addEventListener(type, function(e) { if (e.isTrusted) App.settings._extraDirty = true; });
        });
      });

      var nickInput = document.getElementById('settings-nickname');
      var nickError = document.getElementById('nickname-error');
      if (nickInput && nickError) {
        nickInput.addEventListener('input', function() {
          var val = nickInput.value;
          var valid = !val || /^[a-zA-Z0-9_-]+$/.test(val);
          nickError.classList.toggle('hidden', valid);
          nickInput.style.borderColor = valid ? '' : 'var(--red)';
        });
      }
      document.querySelectorAll('#provider-cards input[type="password"]').forEach(function(input) {
        var wrap = document.createElement('div');
        wrap.className = 'provider-key-wrap';
        wrap.style.cssText = 'position:relative;width:100%;margin-bottom:4px';
        input.parentNode.insertBefore(wrap, input);
        wrap.appendChild(input);
        input.style.marginBottom = '0';
        var toggle = document.createElement('button');
        toggle.type = 'button';
        toggle.className = 'password-toggle';
        toggle.textContent = I18n.t('settings.show_password');
        toggle.setAttribute('aria-label', I18n.t('settings.toggle_password_aria'));
        toggle.addEventListener('click', function() {
          var isPass = input.type === 'password';
          input.type = isPass ? 'text' : 'password';
          toggle.textContent = isPass ? I18n.t('settings.hide_password') : I18n.t('settings.show_password');
        });
        wrap.appendChild(toggle);
      });

      var langSelect = document.getElementById('settings-language');
      if (langSelect && typeof I18n !== 'undefined') {
        langSelect.value = I18n.getLang() || 'en';
        langSelect.addEventListener('change', function() {
          // Most of the page is drawn by script and kept the old language until
          // its data changed, so load it again — where that loses nothing: a
          // reload ends a reply or a comparison being written, and drops edits
          // not saved yet and a message or pictures not sent yet.
          var written = ['chat-input', 'compare-prompt', 'compare-system'].some(function(id) {
            var box = document.getElementById(id);
            return !!(box && box.value.trim());
          });
          I18n.setLang(this.value, function() {
            if (written || S.pendingImages.length || App.compare.running ||
                Object.keys(S.streaming).length || App.settings.hasUnsavedChanges()) {
              App.dashboard.loadInitial({ force: true });
              return;
            }
            location.reload();
          });
        });
      }

      // Appearance. Applied immediately on change like the header toggle it
      // replaced — there is no Save step for a preference you can see land.
      var themeSelect = document.getElementById('settings-theme');
      if (themeSelect) {
        var cur = 'dark';
        try { cur = localStorage.getItem(App.THEME_KEY) || 'dark'; } catch (e) {}
        themeSelect.value = cur;
        themeSelect.addEventListener('change', function() {
          try { localStorage.setItem(App.THEME_KEY, this.value); } catch (e) {}
          App.applyTheme(this.value);
        });
      }

      // Show which computers are answering. A browser preference like the two
      // above, applied immediately, and deliberately NOT part of the config
      // this panel saves: it changes only what the chat draws, so routing it
      // through the daemon would put a display choice in a node's config file
      // and make it fail when the node is unreachable.
      var nodeDetail = document.getElementById('settings-node-detail');
      if (nodeDetail) {
        try { nodeDetail.checked = localStorage.getItem(App.NODE_DETAIL_KEY) === '1'; } catch (e) {}
        nodeDetail.addEventListener('change', function() {
          try {
            localStorage.setItem(App.NODE_DETAIL_KEY, this.checked ? '1' : '0');
          } catch (e) {}
        });
      }

      // Swarm background animation. A browser preference like the two above,
      // applied immediately and deliberately NOT part of the saved config —
      // it changes only what this page draws, and a display choice does not
      // belong in a node's config file.
      //
      // Reported by a user worried about the resource cost, and they were
      // right: it is a continuous `requestAnimationFrame` loop. The checkbox
      // shows the EFFECTIVE state, so a device set to reduce motion starts
      // unticked without anything having been stored.
      var swarmAnim = document.getElementById('settings-swarm-anim');
      if (swarmAnim && typeof NeuralBg !== 'undefined') {
        swarmAnim.checked = NeuralBg.shouldAnimate();
        swarmAnim.addEventListener('change', function() {
          try {
            localStorage.setItem(App.SWARM_ANIM_KEY, this.checked ? '1' : '0');
          } catch (e) { /* private mode — the choice holds for this page only */ }
          NeuralBg.setEnabled(this.checked);
        });
      }

      // Claude subscription toggle
      var csToggle = document.getElementById('claude-subscription-toggle');
      if (csToggle) {
        csToggle.addEventListener('change', async function() {
          // A toggle that stays where the user put it is a claim the node
          // agreed. Put it back if it did not, so the switch never shows a
          // state the daemon is not in.
          var wanted = csToggle.checked;
          var ok = await U.apiAction(
            '/api/admin/providers',
            {
              method: 'PUT',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ claude_subscription_enabled: wanted }),
            },
            function() {
              App.settings.loadProviders();
              App.ui.showBanner('success', I18n.t('settings.claude_subscription_toggled'));
            },
            { fallback: I18n.t('common.request_failed') }
          );
          if (!ok) csToggle.checked = !wanted;
        });
      }

      // Claude subscription detect button
      var csDetect = document.getElementById('claude-subscription-detect');
      if (csDetect) {
        csDetect.addEventListener('click', async function() {
          var info = document.getElementById('claude-subscription-info');
          // The line under the status: the CLI's version and plan, or what to
          // do next. Shown by `style.display`, never the `hidden` class (which
          // wins over any display value — why 3f5428a7 removed the element, and
          // left this handler throwing on every answer).
          var detail = document.getElementById('claude-sub-status-detail');
          if (info) info.textContent = I18n.t('settings.detecting');
          if (detail) detail.style.display = 'none';
          csDetect.disabled = true;
          try {
            // User-triggered refresh: clear in-flight dedup so we get fresh data
            App.data.invalidateDedup('claudeSubStatus');
            var data = await App.data.loadClaudeSubStatus();
            if (!data) { throw new Error('No response'); }
            App.settings._updateClaudeSubSteps(data);
            if (data.cli_installed && data.authenticated) {
              var planLabel = data.subscription_type
                ? U.capitalize(data.subscription_type)
                : '';
              if (info) info.textContent = I18n.t('settings.claude_sub_ready');
              if (info) info.style.color = 'var(--green)';
              if (detail) {
                var parts = [
                  I18n.t('settings.cli_version') + ': ' + (data.cli_version || '?'),
                ];
                if (planLabel) parts.push(I18n.t('settings.plan') + ': ' + planLabel);
                if (data.rate_limit_tier) parts.push(I18n.t('settings.rate_tier') + ': ' + data.rate_limit_tier);
                detail.textContent = '';
                parts.forEach(function(p, i) {
                  if (i > 0) {
                    var sep = document.createElement('span');
                    sep.style.cssText = 'margin:0 6px;opacity:0.4';
                    sep.textContent = '|';
                    detail.appendChild(sep);
                  }
                  detail.appendChild(document.createTextNode(p));
                });
                detail.style.display = '';
                detail.style.color = 'var(--text-secondary)';
              }
            } else if (data.cli_installed && !data.authenticated) {
              if (info) info.textContent = I18n.t('settings.claude_sub_not_logged_in');
              if (info) info.style.color = 'var(--orange)';
              if (detail) {
                detail.textContent = I18n.t('settings.claude_sub_login_hint');
                detail.style.display = '';
                detail.style.color = 'var(--orange)';
              }
            } else {
              if (info) info.textContent = I18n.t('settings.cli_not_found');
              if (info) info.style.color = 'var(--red)';
              if (detail) {
                detail.textContent = I18n.t('settings.claude_sub_install_hint');
                detail.style.display = '';
                detail.style.color = 'var(--text-secondary)';
              }
            }
          } catch (e) {
            if (info) { info.textContent = I18n.t('common.request_failed'); info.style.color = 'var(--red)'; }
          }
          csDetect.disabled = false;
        });
      }
    },

    _updateClaudeSubSteps: function(data) {
      var checkStyle = 'background:var(--green);color:#fff;border-color:var(--green)';
      var pendingStyle = 'background:var(--bg-tertiary);color:var(--text-primary);border-color:var(--border)';
      function setStep(id, num, done) {
        var el = document.getElementById(id);
        if (!el) return;
        el.textContent = done ? '\u2713' : String(num);
        el.style.cssText = done ? checkStyle : pendingStyle;
      }
      var toggle = document.getElementById('claude-subscription-toggle');
      setStep('claude-sub-step1-icon', 1, data.cli_installed);
      setStep('claude-sub-step2-icon', 2, data.authenticated);
      setStep('claude-sub-step3-icon', 3, data.cli_installed && data.authenticated);
      if (toggle) setStep('claude-sub-step4-icon', 4, toggle.checked);
    },

    // What `load` actually put into the form, so `save` can send the fields
    // the user CHANGED rather than re-asserting all of them.
    //
    // `PUT /api/admin/config` applies only the fields a request names (it
    // builds on the live config — see `api/admin.rs::update_config`), so a
    // partial body is the shape the backend was written for. The panel was
    // sending every field unconditionally, read straight out of the DOM, which
    // turned two ordinary situations into silent config loss:
    //
    //   * `load` could not read the config (a 401 from a rotated key, a 503
    //     from a node still starting) and returned early, leaving the form at
    //     its static HTML defaults — 10 requests, unlimited bandwidth, 50 GB
    //     of disk. Pressing Save then wrote those defaults over whatever the
    //     user actually had.
    //   * a setting changed elsewhere while the modal was open was reverted to
    //     the value the modal had loaded.
    //
    // `null` means the form was never populated from a real config, and Save
    // is refused outright rather than sending a guess.
    _loadedConfig: null,

    // Save is only offered when the form is showing settings we actually read.
    // Three states, because "we have not asked yet" and "we asked and could not
    // read them" need the same disabled button and very different wording: the
    // notice is an explanation, and there is nothing to explain while a load is
    // still in flight. The button starts disabled in the markup so the moment
    // between opening the panel and the config arriving is not a window in
    // which Save can be pressed.
    _setSaveable: function(state) {
      var btn = document.getElementById('btn-save-settings');
      if (btn) btn.disabled = state !== 'ok';
      var notice = document.getElementById('settings-unreadable');
      if (notice) notice.classList.toggle('hidden', state !== 'unreadable');
    },

    // The form's own reading of itself — the baseline `save` diffs against, and
    // the exact same expressions `save` uses, so a field cannot be read one way
    // here and another way there.
    _readForm: function() {
      var val = function(id) { var el = document.getElementById(id); return el ? el.value : undefined; };
      var startGroup = document.getElementById('settings-start-with-computer-group');
      return {
        contribution: val('settings-contribution'),
        contribution_auto: val('settings-contribution-mode') === 'auto',
        max_concurrent_requests: parseInt(val('settings-max-requests'), 10),
        max_bandwidth_mbps: parseInt(val('settings-bandwidth'), 10),
        max_disk_mb: parseInt(val('settings-disk'), 10),
        auto_manage_shards: val('settings-auto-shards') === 'on',
        auto_manage_on_metered: val('settings-metered') || undefined,
        dashboard_trust_lan: !!(document.getElementById('settings-trust-lan') || {}).checked,
        relay_forwarding_auto: !!(document.getElementById('settings-relay-auto') || {}).checked,
        relay_forwarding: !!(document.getElementById('settings-relay-always') || {}).checked,
        update_mode: val('settings-update-mode') || undefined,
        // Shown only where there is something to switch, and sent only then.
        start_with_computer: startGroup && !startGroup.classList.contains('hidden')
          ? document.getElementById('settings-start-with-computer').checked : undefined,
        max_seq_len_override: parseInt(val('settings-context-length'), 10),
      };
    },

    // "Longest conversation": automatic (the node's default, named) or a
    // length, each in the dashboard's language. A length set by hand in
    // config.toml that is not one of these is offered as itself.
    _CONTEXT_LENGTHS: [4096, 8192, 16384, 32768, 65536, 131072],
    _fillContextLength: function(current, automatic) {
      var el = document.getElementById('settings-context-length');
      if (!el) return;
      var lengths = App.settings._CONTEXT_LENGTHS.slice();
      if (current > 0 && lengths.indexOf(current) === -1) {
        lengths.push(current);
        lengths.sort(function(a, b) { return a - b; });
      }
      el.innerHTML = '';
      var auto = document.createElement('option');
      auto.value = '0';
      auto.textContent = I18n.t('settings.context_length_auto', { tokens: U.formatWholeNumber(automatic) });
      el.appendChild(auto);
      lengths.forEach(function(n) {
        var opt = document.createElement('option');
        opt.value = String(n);
        opt.textContent = I18n.t('settings.context_length_tokens', { tokens: U.formatWholeNumber(n) });
        el.appendChild(opt);
      });
      el.value = String(current);
    },

    // The fields of `current` that differ from `baseline` — what `save` sends,
    // and what `hasUnsavedChanges` asks about, so the two cannot disagree about
    // what "changed" means. An undefined field, or a NaN from an empty or
    // non-numeric slider, is not a value.
    _changedFields: function(current, baseline) {
      var changed = {};
      Object.keys(current).forEach(function(k) {
        if (current[k] === undefined) return;
        if (typeof current[k] === 'number' && isNaN(current[k])) return;
        if (current[k] !== baseline[k]) changed[k] = current[k];
      });
      return changed;
    },

    // Set by a person editing a field that is not part of the node's config but
    // that Save also writes: nickname, who may see it, the health-check
    // interval. Those load asynchronously from other places with no baseline
    // snapshot, so the edit itself is what is recorded; the listeners below
    // fire for typing, never for the code that fills the fields in.
    _extraDirty: false,

    markClean: function() { App.settings._extraDirty = false; },

    // True when closing Settings now would throw away something the user
    // changed and has not saved: a node setting that differs from what `load`
    // read, a nickname / visibility / health-interval edit, or a provider key
    // typed and not yet saved. Appearance and language apply as you change
    // them and are not "unsaved". A form that was never read from the node
    // (`_loadedConfig` null) has no config edits to lose.
    hasUnsavedChanges: function() {
      var baseline = App.settings._loadedConfig;
      if (baseline && Object.keys(App.settings._changedFields(App.settings._readForm(), baseline)).length > 0) return true;
      if (App.settings._extraDirty) return true;
      return Array.prototype.some.call(App.settings._providerKeyInputs(), function(el) { return !!el.value; });
    },

    // The provider key boxes, found by their ids: "Show" turns a box's type to
    // `text`, so a `type="password"` selector loses a key the user is looking at.
    _providerKeyInputs: function() {
      return document.querySelectorAll('#provider-cards input[id^="provider-key-"]');
    },

    // The user chose to discard: put back what is NOT repopulated by the next
    // `load`, so reopening Settings does not show edits that were thrown away
    // as though they were still pending. Config fields come back from `load`.
    discardEdits: function() {
      App.settings._providerKeyInputs().forEach(function(el) {
        el.value = '';
        el.type = 'password';
        var toggle = el.parentNode && el.parentNode.querySelector('.password-toggle');
        if (toggle) toggle.textContent = I18n.t('settings.show_password');
      });
      var nickEl = document.getElementById('settings-nickname');
      if (nickEl) {
        nickEl.value = '';
        nickEl.style.borderColor = '';
        var nickError = document.getElementById('nickname-error');
        if (nickError) nickError.classList.add('hidden');
      }
      if (App.identity) App.identity.loadNickname();
      var healthEl = document.getElementById('settings-health-interval');
      if (healthEl) {
        var saved = null;
        try { saved = localStorage.getItem(App.HEALTH_INTERVAL_KEY); } catch (e) {}
        healthEl.value = saved || '30';
        if (healthEl._sliderUpdate) healthEl._sliderUpdate();
      }
      App.settings.markClean();
    },

    load: async function() {
      App.settings._setSaveable('loading');
      try {
        var result = await App.data.loadStats();
        var data = result && result.config;
        // A failed read answers with the last config held; the form is still
        // not populated from it, because this read is what Save diffs against.
        if (!data || !App.data.loadReachedDaemon('config')) {
          // Showing the form's defaults as though they were this node's
          // settings is the part that costs the user their configuration, so
          // say what happened and take Save away until we can read them.
          App.settings._loadedConfig = null;
          App.settings._setSaveable('unreadable');
          return;
        }
        document.getElementById('settings-contribution').value = data.contribution || 'minimal';
        // contribution_auto defaults to true — Auto is the recommended mode
        // because an idle node holds redundant shards at swarm scale.
        var modeAuto = data.contribution_auto !== false;
        document.getElementById('settings-contribution-mode').value = modeAuto ? 'auto' : 'manual';
        App.settings._applyContributionMode(modeAuto);
        document.getElementById('settings-max-requests').value = data.max_concurrent_requests || 10;
        document.getElementById('settings-bandwidth').value = data.max_bandwidth_mbps || 0;
        var diskEl = document.getElementById('settings-disk');
        var diskMb = data.max_disk_mb || 50000;
        // The slider reaches the disk the models are on (#591), and never
        // stops below the value held: the browser would clamp it, and Save
        // would write the clamp over the setting.
        diskEl.max = String(App.settings._diskSliderMax(data.models_disk_total_mb, diskMb, data.max_disk_mb_ceiling));
        diskEl.value = diskMb;
        var trustLanEl = document.getElementById('settings-trust-lan');
        if (trustLanEl) trustLanEl.checked = !!data.dashboard_trust_lan;
        // The willingness and whether it is actually in effect are different
        // facts — a NAT'd node answers yes to the first and relays nothing —
        // so the panel shows the second only when it is true.
        var relayEl = document.getElementById('settings-relay-auto');
        if (relayEl) relayEl.checked = data.relay_forwarding_auto !== false;
        var relayAlwaysEl = document.getElementById('settings-relay-always');
        if (relayAlwaysEl) relayAlwaysEl.checked = data.relay_forwarding === true;
        var relayActiveEl = document.getElementById('settings-relay-active');
        if (relayActiveEl) relayActiveEl.hidden = !data.relaying_for_others;
        var startGroup = document.getElementById('settings-start-with-computer-group');
        if (startGroup) {
          startGroup.classList.toggle('hidden', typeof data.start_with_computer !== 'boolean');
          document.getElementById('settings-start-with-computer').checked = data.start_with_computer === true;
        }
        var updModeEl = document.getElementById('settings-update-mode');
        if (updModeEl && data.update_mode) updModeEl.value = data.update_mode;
        var autoManage = data.auto_manage_shards ? 'on' : 'off';
        document.getElementById('settings-auto-shards').value = autoManage;
        var meteredEl = document.getElementById('settings-metered');
        if (meteredEl) meteredEl.value = data.auto_manage_on_metered || 'auto';
        App.settings._fillContextLength(data.max_seq_len_override || 0, data.max_seq_len_default);
        var isOn = autoManage === 'on';
        document.getElementById('settings-storage-info').classList.toggle('hidden', !isOn);
        if (isOn) App.settings.loadStorageInfo();
        if (App.autoManageStatus) App.autoManageStatus.setEnabled(isOn);
        // Refresh slider outputs + segmented buttons now that values are loaded
        document.querySelectorAll('input.slider[data-slider-format]').forEach(function(el) { if (el._sliderUpdate) el._sliderUpdate(); });
        document.querySelectorAll('.segmented[data-bound-select]').forEach(function(seg) { if (seg._segSync) seg._segSync(); });
        App.settings._applyHwMode(result && result.hardware);
        // Read the baseline back out of the form rather than off `data`: what
        // the user is looking at is what an unchanged field means.
        App.settings._loadedConfig = App.settings._readForm();
        App.settings._setSaveable('ok');
      } catch (e) {
        App.settings._loadedConfig = null;
        App.settings._setSaveable('unreadable');
        App.ui.showBanner('error', I18n.t('settings.load_failed') + ': ' + U.failureText(e));
      }
      App.settings.ensureApiKey();
      App.settings.loadProviders();
    },

    loadApiKey: async function() {
      // Deliberately NOT gated on the settings field existing: obtaining the
      // key is what unblocks every admin write on the page, so it must run
      // even if the settings panel is absent from the DOM.
      var keyEl = document.getElementById('settings-api-key');
      var setField = function(v) { if (keyEl) keyEl.value = v; };
      try {
        // Bootstrap path: include the per-page nonce the daemon embedded
        // in the served HTML so the loopback gate in src/api/middleware.rs
        // accepts the request without a Bearer (we don't have one yet —
        // this fetch is how we obtain it). Single-use, 60s TTL. The nonce
        // is stripped from the meta tag after consumption to avoid replay
        // from any code that re-reads it.
        var nonceEl = document.querySelector('meta[name="bootstrap-nonce"]');
        var nonce = nonceEl ? nonceEl.getAttribute('content') : '';
        var headers = {};
        if (nonce && nonce !== '__SWARMLLM_BOOTSTRAP_NONCE__') {
          headers['X-Dashboard-Nonce'] = nonce;
          if (nonceEl) nonceEl.setAttribute('content', '');
        }
        // Plain `fetch`, NOT `App.authFetch`. This request is by definition
        // unauthenticated — it is how the page obtains the credential that
        // authFetch attaches — so routing it through authFetch is both
        // pointless and circular: authFetch calls ensureApiKey, which calls
        // this function, whose memo is not assigned until it returns. That
        // recursed into a request storm the moment authFetch started ensuring
        // rather than sampling.
        var resp = await fetch('/api/admin/api-key', { headers: headers });
        if (resp.ok) {
          var data = await resp.json();
          var key = data.api_key || '';
          App.settings._apiKeyFull = key;
          App.settings._apiKeyDenied = false;
          setField(key ? key.substring(0, 4) + '****' + key.substring(key.length - 4) : I18n.t('settings.no_api_key'));
        } else if (resp.status === 401 && !App.utils.isTrustedOrigin()) {
          // Expected refusal, not a fault: the daemon does not hand keys to
          // this network. A key the user pasted on a previous visit is the
          // supported way through, so try that before declaring failure.
          var saved = App.settings._loadManualKey();
          // A key pasted on an earlier visit stops working when the node's key
          // changes. Asked once here: one the node refuses is forgotten, so the
          // banner offers the way back in, rather than every panel failing on
          // a key the user cannot see (RFC 6750 § 3.1: a client discards a
          // token the server calls invalid). A node that did not answer keeps it.
          if (saved && await App.settings.saveManualKey(saved) === 'rejected') {
            App.settings.forgetManualKey();
            saved = '';
          }
          if (saved) {
            App.settings._apiKeyFull = saved;
            App.settings._apiKeyDenied = false;
            setField(saved.substring(0, 4) + '****' + saved.substring(saved.length - 4));
          } else {
            App.settings._apiKeyDenied = true;
            setField(I18n.t('settings.key_remote'));
          }
        } else {
          App.settings._apiKeyDenied = false;
          setField(I18n.t('settings.key_unavailable'));
        }
      } catch (e) {
        setField(I18n.t('settings.key_error'));
      }
      App.settings._notifyIfUntrusted();
    },

    // Per-origin so one browser used against several nodes never sends node A's
    // key to node B — the keys are unrelated and a mismatch reads as a 401.
    _manualKeyName: function() {
      return App.MANUAL_KEY_KEY + ':' + location.host;
    },

    _loadManualKey: function() {
      try {
        return localStorage.getItem(App.settings._manualKeyName()) || '';
      } catch (e) {
        return '';
      }
    },

    // Verify before storing. A key that doesn't work must fail here, while the
    // user is looking at the box they typed it into — not silently later as a
    // generic failure on some unrelated panel.
    // Answers 'ok', 'rejected', or 'unreachable' — not a boolean.
    //
    // A boolean merged "this key is wrong" with "the node did not answer", and
    // the caller told the user their key was rejected for both. A correct key
    // pasted while the node was restarting, or during any 500/503, was
    // reported as wrong — sending someone hunting for a key that was never the
    // problem, on the one screen they reach before anything else works.
    saveManualKey: async function(key) {
      key = (key || '').trim();
      if (!key) return 'rejected';
      var resp;
      try {
        resp = await fetch('/api/admin/stats', { headers: { 'Authorization': 'Bearer ' + key } });
      } catch (e) {
        return 'unreachable';
      }
      // Only the node saying "not you" is a rejection. Everything else is the
      // node failing to answer the question.
      if (resp.status === 401 || resp.status === 403) return 'rejected';
      if (!resp.ok) return 'unreachable';
      try {
        localStorage.setItem(App.settings._manualKeyName(), key);
      } catch (e) {
        // Private browsing with storage disabled — the key still works for
        // this page load, it just won't survive a reload.
      }
      App.settings._apiKeyFull = key;
      App.settings._apiKeyDenied = false;
      return 'ok';
    },

    forgetManualKey: function() {
      try {
        localStorage.removeItem(App.settings._manualKeyName());
      } catch (e) { /* nothing to remove */ }
    },

    // Persistent, dismissible explanation, with the way out attached.
    //
    // Persistent because the user has to go and DO something (fetch a key off
    // the machine), which is more than a toast's few seconds allow; at the top
    // of the page because the setup wizard is a modal overlay and this has to
    // be legible over it.
    _notifyIfUntrusted: function() {
      if (!App.settings._apiKeyDenied) return;
      if (document.getElementById('remote-dashboard-banner')) return;
      var U = App.utils;
      var banner = document.createElement('div');
      banner.id = 'remote-dashboard-banner';
      // `top-banner`: see `measureTopBanners`. This one wraps to 60vh, so
      // it covers far more of the page than the update banner does.
      banner.className = 'remote-dashboard-banner top-banner';

      var text = document.createElement('span');
      // Name the address the DAEMON saw. Behind a subnet router or a container
      // publish that is not the address in the user's address bar, and it is
      // the one they would have to allow. Fall back to the address bar only if
      // the page wasn't rendered by the daemon (dev server, raw file open).
      // Through a proxy the address the daemon saw is the proxy's own, and
      // "allow this network" would not help — so that case has its own words.
      text.textContent = U.clientTrust() === 'proxied'
        ? I18n.t('errors.untrusted_dashboard_proxied')
        : I18n.t('errors.untrusted_dashboard', {
          addr: U.clientAddr() || location.hostname,
        });
      banner.appendChild(text);

      var form = document.createElement('form');
      form.className = 'remote-dashboard-banner-form';
      var input = document.createElement('input');
      input.type = 'password';
      input.autocomplete = 'off';
      input.spellcheck = false;
      input.placeholder = I18n.t('settings.paste_key_placeholder');
      input.setAttribute('aria-label', I18n.t('settings.paste_key_placeholder'));
      var submit = document.createElement('button');
      submit.type = 'submit';
      submit.className = 'btn btn-sm';
      submit.textContent = I18n.t('actions.unlock');
      form.appendChild(input);
      form.appendChild(submit);
      form.addEventListener('submit', async function(ev) {
        ev.preventDefault();
        submit.disabled = true;
        var verdict = await App.settings.saveManualKey(input.value);
        submit.disabled = false;
        if (verdict === 'ok') {
          banner.remove();
          // Everything on the page loaded without a key, so re-fetch rather
          // than leaving a dashboard full of empty panels behind the banner.
          location.reload();
        } else if (verdict === 'unreachable') {
          // Keep what they typed. It may well be right, and asking someone to
          // paste a long key again for a problem that was not theirs is the
          // worst part of getting this wrong.
          App.notifications.showToast(I18n.t('settings.paste_key_uncheckable'), 'warning');
        } else {
          input.value = '';
          input.placeholder = I18n.t('settings.paste_key_rejected');
          App.notifications.showToast(I18n.t('settings.paste_key_rejected'), 'error');
        }
      });
      banner.appendChild(form);

      var help = document.createElement('span');
      help.className = 'remote-dashboard-banner-help';
      help.textContent = I18n.t('errors.untrusted_dashboard_where');
      banner.appendChild(help);

      var close = document.createElement('button');
      close.className = 'remote-dashboard-banner-close';
      close.setAttribute('aria-label', I18n.t('actions.dismiss'));
      close.textContent = '✕';
      close.addEventListener('click', function() { banner.remove(); });
      banner.appendChild(close);
      document.body.appendChild(banner);
    },

    copyApiKey: async function() {
      var btn = document.getElementById('btn-copy-api-key');
      if (!App.settings._apiKeyFull) return;
      await U.copyToClipboard(App.settings._apiKeyFull, {
        btn: btn,
        successLabel: I18n.t('actions.copied'),
        failLabel: I18n.t('settings.key_copy_failed'),
        resetLabel: I18n.t('actions.copy'),
      });
    },

    loadStorageInfo: async function() {
      try {
        var resp = await App.authFetch('/api/admin/shard-storage');
        // A refusal's body is JSON too: read as data it showed "0 B used, no
        // models" where the node had not answered (the catch below says so).
        if (!resp.ok) throw new Error('shard-storage ' + resp.status);
        var data = await resp.json();
        document.getElementById('settings-storage-used').textContent = U.formatBytes(data.disk_usage_bytes || 0);

        // The auto-manage limit is the EFFECTIVE figure the daemon decides
        // by (`auto_target_mb` from the breakdown endpoint), not the raw
        // config field. Showing "50 GB" from the config while the daemon
        // was working to a quarter of that is how a tester came to hunt a
        // phantom reservation (gotcha #448).
        var maxEl = document.getElementById('settings-storage-max');
        if (maxEl) maxEl.textContent = '--';
        try {
          var bResp = await App.authFetch('/api/admin/storage/breakdown');
          if (bResp.ok) {
            var b = await bResp.json();
            if (maxEl) maxEl.textContent = U.formatMB(b.auto_target_mb || 0);
            App.settings._renderStorageBar(b);
          }
        } catch (e) { /* non-fatal */ }

        var networkVram = data.pool_vram_mb || 0;
        var localVram = data.local_vram_mb || 0;
        var peerCount = data.peer_count || 0;
        var vramEl = document.getElementById('settings-pool-vram');
        if (vramEl) {
          if (networkVram > 0) {
            vramEl.innerHTML = '<strong>' + U.formatMB(networkVram) + '</strong> ' + U.escapeHtml(I18n.t('settings.network_vram')) +
              ' (' + U.escapeHtml(I18n.t('settings.your_gpu')) + U.formatMB(localVram) + ', ' + peerCount + ' ' + U.escapeHtml(I18n.t('settings.swarm_peers')) + ')';
          } else {
            vramEl.innerHTML = '<span class="text-muted">' + U.escapeHtml(I18n.t('settings.no_gpu')) + '</span>';
          }
        }

        var modelsDiv = document.getElementById('settings-storage-models');
        modelsDiv.innerHTML = '';
        var storageTmpl = document.getElementById('tmpl-storage-model-row');
        if (data.models && data.models.length > 0) {
          data.models.forEach(function(m) {
            if (m.local_shards > 0) {
              var div = storageTmpl.content.cloneNode(true).firstElementChild;
              div.querySelector('.storage-model-name').textContent = m.name || m.id;
              var metaText = I18n.t('settings.storage_shards', { local: m.local_shards, total: m.shard_count }) + ' \u00b7 ' + U.formatBytes(m.local_bytes);
              var metaEl = div.querySelector('.storage-model-meta');
              metaEl.textContent = metaText;
              var vramNeeded = m.estimated_vram_mb || 0;
              if (vramNeeded > 0) {
                var vramSpan = document.createElement('span');
                vramSpan.textContent = ' ' + I18n.t('settings.vram_label', { size: U.formatMB(vramNeeded) });
                var fits = networkVram > 0 && vramNeeded <= networkVram;
                var tooLarge = networkVram > 0 && vramNeeded > networkVram;
                if (fits) vramSpan.style.color = 'var(--green)';
                else if (tooLarge) { vramSpan.style.color = 'var(--red)'; vramSpan.title = I18n.t('settings.exceeds_vram', { size: U.formatMB(networkVram) }); }
                else vramSpan.className = 'text-muted';
                metaEl.appendChild(vramSpan);
              }
              modelsDiv.appendChild(div);
            }
          });
          if (modelsDiv.children.length === 0) {
            modelsDiv.innerHTML = '<span class="text-muted">' + U.escapeHtml(I18n.t('settings.no_local_shards')) + '</span>';
          }
        } else {
          modelsDiv.innerHTML = '<span class="text-muted">' + U.escapeHtml(I18n.t('settings.no_models')) + '</span>';
        }
      } catch (e) {
        App.ui.showBanner('error', I18n.t('settings.storage_load_failed'));
      }
    },

    /**
     * R110: render the stacked-bar storage allocator. Replaces the old
     * dual-slider that confused users about whether `Max Auto-Download
     * Storage` was inside or in addition to `Max Disk`.
     */
    _renderStorageBar: function(b) {
      var bar = document.getElementById('storage-stacked-bar');
      if (!bar || !b) return;
      bar.style.display = '';
      var total = Math.max(1, b.total_mb || 0);
      var used = Math.min(b.used_mb || 0, total);
      var freeRaw = b.free_mb || 0;
      // `auto_target_mb` is the CAP on what auto-manage may hold in total,
      // not head-room on top of what is used. The middle slice is the room
      // left under that cap, so a node that is over it shows 0 — the old
      // drawing put the whole cap AFTER "used", and a node that could not
      // download anything displayed a healthy budget slice (gotcha #448).
      var cap = Math.min(b.auto_target_mb || 0, total);
      var budgetSlice = Math.max(0, Math.min(cap - used, freeRaw));
      var freeSlice = Math.max(0, freeRaw - budgetSlice);

      var pct = function(mb) { return ((mb / total) * 100).toFixed(2) + '%'; };
      var usedEl = document.getElementById('storage-bar-used');
      var budgetEl = document.getElementById('storage-bar-budget');
      var freeEl = document.getElementById('storage-bar-free');
      if (usedEl) usedEl.style.width = pct(used);
      if (budgetEl) budgetEl.style.width = pct(budgetSlice);
      if (freeEl) freeEl.style.width = pct(freeSlice);

      var fmtGb = function(mb) {
        if (mb >= 1000) return U.formatDecimal(mb / 1000, 1) + ' GB';
        return mb + ' MB';
      };
      var setText = function(id, mb) {
        var el = document.getElementById(id);
        if (el) el.textContent = fmtGb(mb);
      };
      setText('storage-legend-used-val', used);
      setText('storage-legend-budget-val', budgetSlice);
      setText('storage-legend-free-val', freeSlice);
    },

    loadProviders: async function() {
      try {
        var data = await App.data.loadProviders();
        if (!data && !App.data.loadReachedDaemon('providers')) {
          // Nothing read and nothing held: every badge would stay at the
          // markup's "Not set", a configured provider included. This catch's
          // own banner, which could never run — `loadProviders` does not throw.
          throw new Error('providers request did not reach the daemon');
        }
        data = data || {};
        if (data.providers) {
          var anyConfigured = false;
          data.providers.forEach(function(p) {
            if (p.configured) anyConfigured = true;
            var badge = document.getElementById('provider-status-' + p.name);
            if (badge) {
              if (p.configured && p.source === 'env') {
                badge.textContent = I18n.t('settings.badge_from_env');
                badge.className = 'badge provider-badge-active';
              } else if (p.configured) {
                badge.textContent = I18n.t('settings.badge_active');
                badge.className = 'badge provider-badge-active';
              } else {
                badge.textContent = I18n.t('settings.badge_not_set');
                badge.className = 'badge';
                badge.style.color = '';
              }
            }
            var card = badge && badge.closest('.provider-card');
            if (card) {
              if (p.configured) {
                card.classList.add('provider-active');
              } else {
                card.classList.remove('provider-active');
              }
            }
          });
          if (!anyConfigured) {
            var section = document.getElementById('settings-providers-section');
            if (section) section.open = true;
          }
        }
        if (data.key_source) {
          var sel = document.getElementById('provider-key-source');
          if (sel) sel.value = data.key_source;
        }
        // Claude subscription UI
        if (data.claude_subscription !== undefined) {
          var card = document.getElementById('claude-subscription-card');
          // Carries the `hidden` class, which is `!important` — an inline
          // display could never reveal it, so this card has been invisible
          // since the class was put on it. Same defect as report #037.
          if (card) card.classList.remove('hidden');
          var toggle = document.getElementById('claude-subscription-toggle');
          if (toggle) toggle.checked = !!(data.claude_subscription && data.claude_subscription.enabled);
          var badge = document.getElementById('claude-subscription-status');
          if (badge && data.claude_subscription && data.claude_subscription.enabled) {
            badge.textContent = I18n.t('settings.badge_active');
            badge.className = 'badge provider-badge-active';
            if (card) card.classList.add('provider-active');
          } else if (badge) {
            badge.textContent = I18n.t('settings.claude_subscription_disabled');
            badge.className = 'badge';
            if (card) card.classList.remove('provider-active');
          }
        }
      } catch (e) {
        App.ui.showBanner('error', I18n.t('settings.providers_load_failed'));
      }
    },

    saveProviders: async function() {
      // Every key box on the page, by id — a list typed here (as it was) lost
      // the key of any provider card added to the markup but not to the list.
      var inputs = App.settings._providerKeyInputs();
      var keys = {};
      inputs.forEach(function(input) {
        if (input.value) keys[input.id.slice('provider-key-'.length) + '_key'] = input.value;
      });
      if (Object.keys(keys).length === 0) return;
      // `authFetch` resolves for a 401 or a 500 exactly as it does for a 200 —
      // `fetch` does not reject on an HTTP error status. Awaiting it and then
      // announcing success meant a key the daemon REFUSED was reported as
      // saved, the input was cleared so the user had nothing to retry with,
      // and their cloud provider then simply did not work. `apiAction` is the
      // helper that checks the response and shows the daemon's own reason.
      await U.apiAction(
        '/api/admin/providers',
        {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(keys),
        },
        function() {
          inputs.forEach(function(input) { input.value = ''; });
          App.settings.loadProviders();
          App.models.load();
          App.networkStatus.load();
          App.providerHealth.startHealthPolling();
          App.ui.showBanner('success', I18n.t('settings.providers_saved'));
        },
        { fallback: I18n.t('settings.providers_save_failed') }
      );
    },

    testProvider: async function(name) {
      var input = document.getElementById('provider-key-' + name);
      var badge = document.getElementById('provider-status-' + name);
      if (!input) return;
      var key = input.value;
      if (!key) {
        App.ui.showBanner('error', I18n.t('settings.enter_key_first'));
        return;
      }
      badge.textContent = I18n.t('settings.badge_testing');
      badge.className = 'badge badge-testing';
      var result = await saveAndVerifyProviderKey(name, key);
      if (result.ok) {
        badge.textContent = I18n.t('settings.badge_active');
        badge.className = 'badge provider-badge-active';
        App.ui.showBanner('success', I18n.t('settings.key_verified', { name: name }));
        var testCard = badge.closest('.provider-card');
        if (testCard) testCard.classList.add('provider-active');
        input.value = '';
        App.models.load();
        App.networkStatus.load();
      } else if (result.stage === 'network') {
        badge.textContent = I18n.t('settings.badge_error');
        badge.className = 'badge badge-error';
        App.ui.showBanner('error', I18n.t('settings.key_test_failed', { name: name, error: result.message }));
      } else {
        badge.textContent = I18n.t('settings.badge_failed');
        badge.className = 'badge badge-error';
        App.ui.showBanner('error', I18n.t('settings.key_test_failed', { name: name, error: result.message }));
        input.value = '';
      }
    },

    save: async function() {
      var baseline = App.settings._loadedConfig;
      if (!baseline) {
        // Nothing was ever read into this form, so every value in it is a
        // default the user did not choose. Sending them would overwrite their
        // real settings with those defaults.
        App.settings._setSaveable('unreadable');
        App.ui.showBanner('error', I18n.t('settings.unreadable'));
        return;
      }

      var saveBtn = document.getElementById('btn-save-settings');
      if (saveBtn) { saveBtn.disabled = true; saveBtn.textContent = I18n.t('actions.saving'); }

      var current = App.settings._readForm();
      var autoManageOn = current.auto_manage_shards;

      // Send only what changed. The handler builds on the LIVE config and
      // applies each field it is given, so an omitted field is left alone —
      // which is what stops this panel reverting a setting somebody changed
      // through another endpoint while the modal sat open.
      //
      // R110 removed the standalone max-storage slider — the auto-manage budget
      // is derived from Max Disk + contribution mode, so that field is not sent
      // at all. The dead `settings-auto-manage-storage` read here was throwing a
      // TypeError whenever auto-manage was on, silently killing the entire save.
      var config = App.settings._changedFields(current, baseline);

      // An empty body is a legitimate save: the node's own settings are
      // unchanged, but the nickname, providers and health interval below are
      // still the user's to write.

      try {
        var resp = await App.authFetch('/api/admin/config', {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(config),
        });
        if (resp.ok) {
          // The form is now what the node holds, so the next Save diffs
          // against this rather than against what was loaded on open.
          App.settings._loadedConfig = current;
          if (App.autoManageStatus) App.autoManageStatus.setEnabled(autoManageOn);
          // Save ancillary settings only if main config save succeeded
          var healthIntervalEl = document.getElementById('settings-health-interval');
          if (healthIntervalEl) {
            try { localStorage.setItem(App.HEALTH_INTERVAL_KEY, healthIntervalEl.value); } catch(e) {}
            App.providerHealth.startHealthPolling();
          }
          await App.identity.saveNickname();
          await App.settings.saveProviders();
          App.settings.markClean();
          // Every choice the setup wizard asks for is on this form, so a
          // saved form is a finished setup: "Finish setup" stayed on a node
          // its owner had configured here (field report 2026-12-18).
          if (App.setup && App.setup.markDone) App.setup.markDone();

          App.ui.showBanner('success', I18n.t('settings.saved'));
          App.ui.closeSettings();
          App.dashboard.loadInitial({ force: true });
        } else {
          var errMsg = await U.getApiErrorMessage(resp, I18n.t('settings.save_failed'));
          App.ui.showBanner('error', errMsg);
        }
      } catch (e) {
        App.ui.showBanner('error', I18n.t('settings.save_error', { error: U.failureText(e) }));
      }

      if (saveBtn) { saveBtn.disabled = false; saveBtn.textContent = I18n.t('actions.save_settings'); }
    }
  };

})();
