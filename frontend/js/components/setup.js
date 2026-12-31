'use strict';

// ============================================================================
// SwarmLLM — Setup Wizard Component
// First-run configuration wizard
// ============================================================================

(function() {
  var U = App.utils;

  // Order matters — first 6 are visible above the fold on most screens.
  var PROVIDER_ORDER = [
    'openai', 'anthropic', 'deepseek', 'groq', 'mistral', 'together',
    'nvidia_nim', 'cerebras', 'sambanova', 'fireworks', 'deepinfra',
  ];

  App.setup = {
    currentStep: 1,
    totalSteps: 3,
    hwData: null,
    _savedProvider: null,
    _selectedProvider: null,
    _joinedPeer: false,

    // Can this build actually drive the card it can see?
    //
    // The single answer for the wizard, because the two screens that describe
    // this machine were deriving it separately and only one of them did it.
    // Step 1's card said "Not used by this build"; step 3's review row printed
    // the card's name alone — so the last screen before "Start SwarmLLM", the
    // one that exists to confirm what was chosen, told every CPU-build owner
    // their graphics card was their hardware. That is the population of report
    // #019 and of every Mac, where nothing drives the card and the machine
    // looks healthy doing it.
    //
    // `undefined` is deliberately usable: an older daemon that does not send
    // the field is treated as able, which is what the field's absence meant
    // before it existed.
    gpuIsUsable: function() {
      return !App.setup.hwData || App.setup.hwData.gpu_backend_in_build !== false;
    },

    init: function() {
      // First-run gate: only auto-show if neither completed nor skipped.
      var done = localStorage.getItem(App.SETUP_DONE_KEY) === 'true';
      App.setup._renderFinishChip();
      if (done) { App.setup.askAboutStart(); return; }

      // Before the skip below: "Finish setup" opens this same dialog later, and
      // it had no cloud services to choose and an invite button that did nothing.
      App.setup._wireSegmented();
      App.setup._wireProviderTiles();

      // Auto-open advanced if user pasted into invite-code via URL or has it focused
      var joinBtn = document.getElementById('setup-invite-join');
      if (joinBtn) joinBtn.addEventListener('click', function() { App.setup.joinInvite(); });

      // Step indicator clicks: jump to earlier step (existing behavior in init.js, idempotent here)
      // Summary row click-to-jump
      document.querySelectorAll('.setup-summary-row[data-jump-step]').forEach(function(row) {
        row.addEventListener('click', function() {
          var target = parseInt(row.getAttribute('data-jump-step'), 10);
          if (target && target < App.setup.currentStep) {
            App.setup.currentStep = target;
            App.setup.updateUI();
          }
        });
      });

      // If skipped, don't auto-show — the chip handles re-entry.
      if (localStorage.getItem(App.SETUP_SKIPPED_KEY) === 'true') return;
      document.getElementById('setup-modal').classList.remove('hidden');
      App.setup.detectHardware();
      App.setup.offerToStart();
    },

    // What the contribution control says beyond its active button: which
    // choice is checked (it is a radio group) and the line describing it.
    // The buttons themselves are wired once, for every segmented control, by
    // `App.settings._wireSegmented` (at start-up); wiring them here as well
    // fired each click's `change` twice.
    _wireSegmented: function() {
      var seg = document.querySelector('.segmented[data-bound-select="setup-contribution"]');
      var sel = document.getElementById('setup-contribution');
      if (!seg || !sel) return;
      var descEl = document.getElementById('contribution-desc');
      var describe = function() {
        var v = sel.value;
        seg.querySelectorAll('.segmented-btn').forEach(function(b) {
          b.setAttribute('aria-checked', b.getAttribute('data-value') === v ? 'true' : 'false');
        });
        if (descEl) {
          var keys = { minimal: 'setup.contrib_minimal_desc', moderate: 'setup.contrib_moderate_desc', maximum: 'setup.contrib_maximum_desc' };
          var key = keys[v] || keys.moderate;
          descEl.textContent = I18n.t(key);
          descEl.setAttribute('data-i18n', key);
        }
      };
      sel.addEventListener('change', describe);
      describe();
    },

    // Build the cloud-provider tile grid.
    _wireProviderTiles: function() {
      var grid = document.getElementById('setup-provider-tiles');
      if (!grid) return;
      grid.innerHTML = '';
      PROVIDER_ORDER.forEach(function(key) {
        if (!PROVIDER_NAMES[key]) return;
        var tile = document.createElement('button');
        tile.type = 'button';
        tile.className = 'setup-provider-tile';
        tile.setAttribute('role', 'radio');
        tile.setAttribute('aria-checked', 'false');
        tile.dataset.provider = key;
        var iconUrl = providerIconUrl(key);
        var iconHtml = iconUrl
          ? '<img src="' + iconUrl + '" alt="" aria-hidden="true">'
          : '<span style="width:28px;height:28px;display:inline-block"></span>';
        tile.innerHTML = iconHtml + '<span class="setup-provider-tile-label">' + U.escapeHtml(PROVIDER_NAMES[key]) + '</span>';
        tile.addEventListener('click', function() { App.setup._selectProvider(key); });
        grid.appendChild(tile);
      });
    },

    _selectProvider: function(key) {
      App.setup._selectedProvider = key;
      var grid = document.getElementById('setup-provider-tiles');
      if (grid) {
        grid.querySelectorAll('.setup-provider-tile').forEach(function(t) {
          var on = t.dataset.provider === key;
          t.classList.toggle('selected', on);
          t.setAttribute('aria-checked', on ? 'true' : 'false');
        });
      }
      var input = document.getElementById('setup-provider-input');
      if (input) input.classList.remove('hidden');
      var nameEl = document.getElementById('setup-provider-selected-name');
      if (nameEl) nameEl.textContent = PROVIDER_NAMES[key] || key;
      var signup = document.getElementById('setup-provider-signup');
      if (signup) signup.href = (typeof PROVIDER_SIGNUP_URLS !== 'undefined' && PROVIDER_SIGNUP_URLS[key]) || '#';
      var status = document.getElementById('setup-provider-status');
      if (status) { status.textContent = ''; status.className = 'setup-provider-status'; }
      var keyInput = document.getElementById('setup-provider-key');
      if (keyInput) { keyInput.value = ''; keyInput.focus(); }
    },

    // "Start with this computer", asked where there is something to switch: the
    // node answers null elsewhere, and to a page opened from another computer.
    // What it is now, or null while it is not asked.
    _startsNow: null,

    offerToStart: async function() {
      try {
        var resp = await App.authFetch('/api/admin/config');
        var now = resp.ok ? (await resp.json()).start_with_computer : null;
        if (typeof now !== 'boolean') return;
        App.setup._startsNow = now;
        document.getElementById('setup-start-with-computer').checked = now;
        document.getElementById('setup-start-row').classList.remove('hidden');
      } catch (e) {
        // Not asked here, then: Settings has the same switch.
      }
    },

    // The same question for an owner whose setup is older than it, once, on
    // the Dashboard: their computer has stayed off the swarm after every
    // restart, and nothing told them it need not (#797). Any answer ends it,
    // and so does a finished wizard or a saved Settings form (`markDone`).
    askAboutStart: async function() {
      if (localStorage.getItem(App.START_ASKED_KEY) === 'true') return;
      try {
        var resp = await App.authFetch('/api/admin/config');
        if (!resp.ok || (await resp.json()).start_with_computer !== false) return;
        document.getElementById('start-ask').classList.remove('hidden');
      } catch (e) {
        // Asked at the next visit, then.
      }
    },

    startAnswered: function() {
      localStorage.setItem(App.START_ASKED_KEY, 'true');
      document.getElementById('start-ask').classList.add('hidden');
    },

    startFromCard: async function(box) {
      box.disabled = true;
      var saved = await U.apiAction(
        '/api/admin/config',
        {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ start_with_computer: true }),
        },
        function() {
          App.setup.startAnswered();
          App.notifications.showToast(I18n.t('settings.saved'), 'success');
        },
        { fallback: I18n.t('settings.save_failed') }
      );
      box.disabled = false;
      if (!saved) box.checked = false;
    },

    detectHardware: async function() {
      try {
        var result = await App.data.loadStats();
        // A request that FAILED is not a machine with nothing in it.
        //
        // `loadStats` returned `{stats: null}` for a 401, a 500 or a dropped
        // connection (it answers with the last stats it holds now, which on
        // this first screen is usually none), just as it would for a node with
        // nothing to report, and
        // `data.hardware || {}` then zeroes every field. On the FIRST SCREEN a
        // new user sees, that reported "Processor only", "0 MB RAM", "0 MB
        // disk" and recommended the smallest models — a confident, wrong
        // description of their computer, on the one screen that sets their
        // expectations. The comment below already records this area getting a
        // capability claim wrong once (report #019).
        //
        // The `catch` at the bottom was written for exactly this and could
        // never run, because `loadStats` does not throw. Take its path.
        if (App.data.loadReachedDaemon && !App.data.loadReachedDaemon('stats')) {
          throw new Error('stats request did not reach the daemon');
        }
        var data = (result && result.stats) ? result.stats : {};
        App.setup.hwData = data.hardware || {};
        var gpuName = App.setup.hwData.gpu_name;
        var vramMb = App.setup.hwData.gpu_vram_mb || 0;
        var ramMb = App.setup.hwData.total_ram_mb || 0;
        var diskMb = App.setup.hwData.available_disk_mb || 0;

        var gpuEl = document.getElementById('hw-gpu');
        var vramEl = document.getElementById('hw-vram');
        var ramEl = document.getElementById('hw-ram');
        var diskEl = document.getElementById('hw-disk');
        var rec = document.getElementById('hw-recommendation');

        // A card this build cannot drive is not capability this node has.
        // The badge below is a promise about what will run, and it was made
        // on detected memory alone — so a build with no graphics backend told
        // its owner "your GPU can run 7B models locally" while every request
        // went to the processor. Same mistake as the dashboard's "None"
        // (report #019), on the first screen anyone sees.
        var backendCanUseTheGpu = App.setup.gpuIsUsable();
        var usableVramMb = backendCanUseTheGpu ? vramMb : 0;
        // What each contribution level uses depends on which of the two runs
        // the models — say it for this machine, as Settings does.
        U.labelContributionLevels('.setup-contribution-segmented', usableVramMb > 0);
        if (gpuName && vramMb > 0) {
          gpuEl.textContent = gpuName;
          vramEl.textContent = backendCanUseTheGpu
            ? U.formatMB(vramMb) + ' ' + I18n.t('hw.vram')
            : I18n.t('hw.no_gpu_backend');
        } else if (App.setup.hwData.unified_memory && !backendCanUseTheGpu &&
                   (App.setup.hwData.mac_graphics || {}).state !== 'off') {
          // A Mac with an Apple chip: its graphics read prompts (dashboard.js).
          gpuEl.textContent = I18n.t('hw.mode_cpu');
          vramEl.textContent = I18n.t('hw.mac_graphics');
        } else {
          gpuEl.textContent = I18n.t('hw.mode_cpu_only');
          vramEl.textContent = I18n.t('setup.hw_no_gpu_short');
        }
        ramEl.textContent = U.formatMB(ramMb) + ' ' + I18n.t('hw.ram');
        diskEl.textContent = U.formatMB(diskMb) + ' ' + I18n.t('dashboard.disk_label');

        if (rec) {
          rec.className = 'setup-hw-card-badge';
          if (usableVramMb >= 8000) {
            rec.textContent = I18n.t('setup.hw_gpu_7b');
          } else if (usableVramMb >= 4000) {
            rec.textContent = I18n.t('setup.hw_gpu_small');
          } else if (usableVramMb > 0) {
            rec.textContent = I18n.t('setup.hw_limited_vram');
            rec.classList.add('warn');
          } else {
            rec.textContent = I18n.t('setup.hw_capability_cpu');
            rec.classList.add('cpu');
          }
        }
      } catch (e) {
        // Say it once and leave the rest blank. Filling the other fields with
        // zeros is what made a failed request look like a description of the
        // machine; a dash is visibly "not known".
        document.getElementById('hw-gpu').textContent = I18n.t('setup.hw_detection_failed');
        ['hw-vram', 'hw-ram', 'hw-disk'].forEach(function(id) {
          var el = document.getElementById(id);
          if (el) el.textContent = '\u2014';
        });
        // And no capability badge: it is a promise about what will run, and
        // there is nothing to base one on.
        var recEl = document.getElementById('hw-recommendation');
        if (recEl) {
          recEl.textContent = '';
          recEl.className = 'setup-hw-card-badge';
        }
        App.setup.hwData = {};
      }
      document.getElementById('hw-loading').classList.add('hidden');
      document.getElementById('hw-results').classList.remove('hidden');
    },

    joinInvite: async function() {
      var code = (document.getElementById('setup-invite-code').value || '').trim();
      var status = document.getElementById('setup-invite-status');
      await U.submitCodeForm('/api/admin/join-network', code, status, {
        emptyMsg: I18n.t('setup.paste_code_first'),
        failMsg: I18n.t('setup.failed_connect'),
        errorMsg: I18n.t('setup.connection_error', { error: I18n.t('common.request_failed') }),
        onSuccess: function() {
          App.setup._joinedPeer = true;
          document.getElementById('setup-invite-code').value = '';
        }
      });
    },

    // Save + test API key — adapted from settings.testProvider so the wizard
    // gives the user real validation feedback instead of just a "saved" status.
    saveAndTestProvider: async function() {
      var provider = App.setup._selectedProvider;
      var keyInput = document.getElementById('setup-provider-key');
      var status = document.getElementById('setup-provider-status');
      var saveBtn = document.getElementById('setup-provider-save');
      if (!provider) { status.textContent = I18n.t('init.select_provider'); status.className = 'setup-provider-status error'; return; }
      var key = (keyInput.value || '').trim();
      if (!key) { status.textContent = I18n.t('setup.paste_key_first'); status.className = 'setup-provider-status error'; return; }

      status.textContent = I18n.t('setup.testing_key');
      status.className = 'setup-provider-status testing';
      if (saveBtn) saveBtn.disabled = true;

      var result = await saveAndVerifyProviderKey(provider, key);
      if (result.ok) {
        status.innerHTML = '<span>\u2713 ' + U.escapeHtml(I18n.t('setup.key_verified', { name: PROVIDER_NAMES[provider] || provider })) + '</span>';
        status.className = 'setup-provider-status success';
        App.setup._savedProvider = provider;
        var tile = document.querySelector('.setup-provider-tile[data-provider="' + provider + '"]');
        if (tile) tile.classList.add('configured');
        if (keyInput) keyInput.value = '';
      } else if (result.stage === 'save') {
        status.textContent = I18n.t('setup.failed_save');
        status.className = 'setup-provider-status error';
      } else if (result.stage === 'network') {
        status.textContent = I18n.t('setup.connection_error', { error: result.message || I18n.t('common.request_failed') });
        status.className = 'setup-provider-status error';
      } else {
        status.textContent = I18n.t('setup.key_test_failed', { error: result.message });
        status.className = 'setup-provider-status error';
      }
      if (saveBtn) saveBtn.disabled = false;
    },

    // Read a key from the clipboard (single click — no Ctrl+V hunt).
    pasteFromClipboard: async function() {
      var status = document.getElementById('setup-provider-status');
      try {
        if (!navigator.clipboard || !navigator.clipboard.readText) {
          status.textContent = I18n.t('setup.paste_unsupported');
          status.className = 'setup-provider-status error';
          return;
        }
        var text = await navigator.clipboard.readText();
        var input = document.getElementById('setup-provider-key');
        if (input && text) input.value = text.trim();
      } catch (e) {
        status.textContent = I18n.t('setup.paste_denied');
        status.className = 'setup-provider-status error';
      }
    },

    nextStep: function() {
      if (App.setup.currentStep === App.setup.totalSteps) {
        App.setup.submit();
        return;
      }
      App.setup.currentStep++;
      App.setup.updateUI();
      if (App.setup.currentStep === App.setup.totalSteps) App.setup.populateSummary();
    },

    prevStep: function() {
      if (App.setup.currentStep > 1) {
        App.setup.currentStep--;
        App.setup.updateUI();
      }
    },

    updateUI: function() {
      for (var i = 1; i <= App.setup.totalSteps; i++) {
        var body = document.getElementById('step-' + i);
        var indicator = document.querySelector('[data-step="' + i + '"]');
        if (i === App.setup.currentStep) {
          body.classList.remove('hidden');
          indicator.classList.add('active');
          indicator.classList.remove('done');
          indicator.setAttribute('aria-selected', 'true');
        } else if (i < App.setup.currentStep) {
          body.classList.add('hidden');
          indicator.classList.remove('active');
          indicator.classList.add('done');
          indicator.setAttribute('aria-selected', 'false');
        } else {
          body.classList.add('hidden');
          indicator.classList.remove('active', 'done');
          indicator.setAttribute('aria-selected', 'false');
        }
      }
      var connectors = document.querySelectorAll('.wizard-connector');
      connectors.forEach(function(c, idx) { c.classList.toggle('done', idx + 1 < App.setup.currentStep); });
      document.getElementById('btn-prev').classList.toggle('hidden', App.setup.currentStep === 1);
      document.getElementById('btn-next').textContent = App.setup.currentStep === App.setup.totalSteps ? I18n.t('setup.start') : I18n.t('setup.continue');
    },

    // The parts written by script, again: the language has changed.
    redraw: function() {
      App.setup.updateUI();
      App.setup.detectHardware();
      if (App.setup.currentStep === App.setup.totalSteps) App.setup.populateSummary();
    },

    populateSummary: function() {
      var nick = (document.getElementById('setup-nickname').value || '').trim();
      document.getElementById('summary-nickname').textContent = nick || I18n.t('setup.summary_anonymous');
      var contribSel = document.getElementById('setup-contribution');
      var contribKey = (contribSel && contribSel.value) || 'moderate';
      var contribLabels = { minimal: I18n.t('setup.contrib_minimal'), moderate: I18n.t('setup.contrib_moderate'), maximum: I18n.t('setup.contrib_maximum') };
      document.getElementById('summary-contribution').textContent = contribLabels[contribKey] || contribKey;

      // R115: concrete preview — "At Moderate × N GB disk, you'll host
      // ~5 model parts (~30 GB)". Replaces the abstract "≤ 50% CPU"
      // framing with numbers a non-technical user can act on.
      // Prefers the actual available disk (capped at 200 GB so a 2 TB
      // drive doesn't claim all the space) over a hardcoded default.
      // The same shares the daemon uses when `max_storage_mb` is unset
      // (`auto_manage::contribution_disk_share_pct`) — the preview must
      // promise what the budget then delivers (gotcha #448).
      var contribFactor = { minimal: 0.25, moderate: 0.5, maximum: 0.75 }[contribKey] || 0.5;
      var availDiskMb = App.setup.hwData && App.setup.hwData.available_disk_mb;
      var diskBudgetGb = availDiskMb && availDiskMb > 0
        ? Math.min(200, Math.max(10, Math.round(availDiskMb / 1024)))
        : 50;
      var autoBudgetGb = Math.round(diskBudgetGb * contribFactor);
      // Average shard ≈ 4 GB (Q4 7B-class); cap at 12 to keep the
      // number realistic.
      var avgShardGb = 4;
      var estShards = Math.min(12, Math.max(1, Math.round(autoBudgetGb / avgShardGb)));
      var previewEl = document.getElementById('summary-storage-preview');
      if (previewEl) {
        previewEl.textContent = I18n.t('setup.summary_storage_preview', {
          shards: estShards,
          gb: autoBudgetGb,
        });
      }
      // Name the card AND say whether it will be used — see `gpuIsUsable`.
      // A review row is read as a statement of what was chosen, so the name on
      // its own is not a shorter version of step 1's card, it is a different
      // and wrong claim.
      var gpuName = App.setup.hwData && App.setup.hwData.gpu_name ? App.setup.hwData.gpu_name : I18n.t('hw.mode_cpu_only');
      if (App.setup.hwData && App.setup.hwData.gpu_name && !App.setup.gpuIsUsable()) {
        gpuName += ' — ' + I18n.t('hw.no_gpu_backend');
      }
      document.getElementById('summary-gpu').textContent = gpuName;
      var autoManage = document.getElementById('setup-auto-manage').checked;
      document.getElementById('summary-auto-manage').textContent = autoManage ? I18n.t('setup.summary_enabled') : I18n.t('setup.summary_disabled');

      document.getElementById('summary-start-row').classList.toggle('hidden', App.setup._startsNow === null);
      document.getElementById('summary-start').textContent = document.getElementById('setup-start-with-computer').checked
        ? I18n.t('setup.summary_enabled') : I18n.t('setup.summary_disabled');

      var inviteRow = document.getElementById('summary-invite-row');
      if (App.setup._joinedPeer) { inviteRow.classList.remove('hidden'); document.getElementById('summary-invite').textContent = I18n.t('connection.connected'); }
      else { inviteRow.classList.add('hidden'); }
      var provRow = document.getElementById('summary-provider-row');
      if (App.setup._savedProvider) {
        provRow.classList.remove('hidden');
        document.getElementById('summary-provider').textContent = PROVIDER_NAMES[App.setup._savedProvider] || App.setup._savedProvider;
      } else {
        provRow.classList.add('hidden');
      }

      var steps = [];
      if (autoManage) steps.push(I18n.t('setup.next_auto_manage'));
      if (App.setup._joinedPeer) steps.push(I18n.t('setup.next_joined_peer'));
      if (App.setup._savedProvider) steps.push(I18n.t('setup.next_provider'));
      if (!App.setup._savedProvider && !autoManage) steps.push(I18n.t('setup.next_manual'));
      steps.push(I18n.t('setup.next_lan'));
      var listEl = document.getElementById('summary-next-list');
      listEl.innerHTML = '';
      steps.forEach(function(s) {
        var li = document.createElement('li');
        li.textContent = s;
        listEl.appendChild(li);
      });
    },

    submit: async function() {
      var contribSel = document.getElementById('setup-contribution');
      var level = (contribSel && contribSel.value) || 'moderate';
      var modeSel = document.getElementById('setup-contribution-mode');
      var contributionAuto = !modeSel || modeSel.value !== 'manual';
      var autoManage = document.getElementById('setup-auto-manage').checked;
      try {
        var resp = await App.authFetch('/api/admin/config', {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            contribution: level,
            contribution_auto: contributionAuto,
            auto_manage_shards: autoManage,
          }),
        });
        if (!resp.ok) {
          // A 401 here is almost never a wrong key — the dashboard is handed
          // its key automatically. It means we never got one, which from an
          // untrusted origin is the daemon declining the handout. Say that and
          // offer the way through: "could not save configuration" sends the
          // user looking at their settings for a fault that isn't there.
          if (resp.status === 401 && !App.utils.isTrustedOrigin()) {
            App.settings._apiKeyDenied = true;
            App.settings._notifyIfUntrusted();
            App.ui.showBanner('error', I18n.t('setup.failed_save_untrusted'));
          } else {
            App.ui.showBanner('error', I18n.t('setup.failed_save'));
          }
          return;
        }
      } catch (e) {
        App.ui.showBanner('error', I18n.t('setup.failed_save_error', { error: U.failureText(e) }));
        return;
      }
      var nick = (document.getElementById('setup-nickname').value || '').trim();
      if (nick) {
        // Swallowing this left a first-run user believing they had named their
        // node when the daemon had refused the name — and the first-run screen
        // is the one place they have no other way to find out.
        await U.apiAction(
          '/api/identity/nickname',
          {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ nickname: nick, visibility: 'nickname' }),
          },
          null,
          { fallback: I18n.t('identity.nickname_failed') }
        );
      }
      // A request of its own: a system that will not take the entry (Windows, a
      // path too long) says why, and the rest of the setup is saved all the same.
      var starts = document.getElementById('setup-start-with-computer').checked;
      if (App.setup._startsNow !== null && starts !== App.setup._startsNow) {
        await U.apiAction(
          '/api/admin/config',
          {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ start_with_computer: starts }),
          },
          function() { App.setup._startsNow = starts; },
          { fallback: I18n.t('setup.failed_save'), display: 'toast' }
        );
      }
      // Opt-in test model. Fire-and-forget after setup is marked done, and
      // fair-share rather than the whole model — a first-run user should not
      // be committed to a full download by a checkbox.
      var refOptIn = document.getElementById('setup-reference-model');
      if (refOptIn && refOptIn.checked && App.referenceModels) {
        App.referenceModels.acquire('standard', true);
      }
      App.setup.markDone();
      document.getElementById('setup-modal').classList.add('hidden');
      App.setup._leaveSetupAddress();
      App.setup._renderFinishChip();
      App.ui.showBanner('success', I18n.t('setup.complete'));
      if (App.welcome) App.welcome.maybeShow();
    },

    // Skip without marking setup complete — surfaces the "Finish setup" chip in the dashboard.
    finish: function() {
      localStorage.setItem(App.SETUP_SKIPPED_KEY, 'true');
      document.getElementById('setup-modal').classList.add('hidden');
      App.setup._leaveSetupAddress();
      App.setup._renderFinishChip();
      App.ui.showBanner('info', I18n.t('setup.skipped'));
      if (App.welcome) App.welcome.maybeShow();
    },

    // The first start opens the browser at /setup. Once the wizard closes the
    // page is the dashboard, so the address says so: it stayed /setup, which
    // a bookmark or a reload carried on (field report 2026-10-15).
    _leaveSetupAddress: function() {
      if (window.location.pathname === '/setup') {
        history.replaceState({ tab: 'dashboard' }, '', '/admin');
      }
    },

    // Setup is finished: by the wizard, or by a saved Settings form, which
    // carries every choice the wizard asks for. The chip goes with it.
    markDone: function() {
      localStorage.setItem(App.SETUP_DONE_KEY, 'true');
      localStorage.removeItem(App.SETUP_SKIPPED_KEY);
      localStorage.removeItem(App.SETUP_CHIP_DISMISSED_KEY);
      App.setup.startAnswered();
      App.setup._renderFinishChip();
    },

    // Show / hide the dashboard "Finish setup" chip. It offers the wizard's
    // choices to someone who skipped them — in THIS browser, which is all
    // the flags below know. A node whose owner chose its contribution by hand
    // (`contribution_auto` off: the wizard's main question, answered in
    // Settings, another browser or config.toml) has made them, and the chip
    // stayed on such a node as if a step were missing (field report
    // 2026-12-18).
    _renderFinishChip: function() {
      var chip = document.getElementById('setup-finish-chip');
      if (!chip) return;
      var done = localStorage.getItem(App.SETUP_DONE_KEY) === 'true';
      var skipped = localStorage.getItem(App.SETUP_SKIPPED_KEY) === 'true';
      var dismissed = localStorage.getItem(App.SETUP_CHIP_DISMISSED_KEY) === 'true';
      var show = !done && skipped && !dismissed;
      chip.classList.toggle('hidden', !show);
      if (show && App.data && App.data.loadConfig) {
        App.data.loadConfig().then(function(cfg) {
          if (cfg && cfg.contribution_auto === false) chip.classList.add('hidden');
        }).catch(function() {});
      }
    },

    // Re-open the wizard from the chip.
    reopen: function() {
      localStorage.removeItem(App.SETUP_DONE_KEY);
      localStorage.removeItem(App.SETUP_SKIPPED_KEY);
      App.setup.currentStep = 1;
      App.setup.updateUI();
      document.getElementById('setup-modal').classList.remove('hidden');
      App.setup.detectHardware();
      App.setup.offerToStart();
      App.setup._renderFinishChip();
    },

    dismissChip: function() {
      localStorage.setItem(App.SETUP_CHIP_DISMISSED_KEY, 'true');
      App.setup._renderFinishChip();
    },
  };
})();
