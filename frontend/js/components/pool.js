// ── Device Pool component ──
// Manages the "My Devices" tab: create/join pool, invite codes, member list,
// device nicknames, online status, per-device stats, leave.

(function () {
  'use strict';

  var S = App.state;
  var U = App.utils;

  function _hasError(data) {
    if (data && data.error) {
      var msg = U.extractErrorMessage(data, I18n.t('pool.failed_generic', { error: '' }));
      App.notifications.showToast(I18n.t('pool.failed_generic', { error: msg }), 'error');
      return true;
    }
    return false;
  }

  // Only a whole `swarmpool://...` code joins: it names the pool, which the
  // node pins; the bare 8-character code inside one names none and is refused
  // (`pool::invite::WHOLE_CODE_NEEDED`). Returns `null` for anything else.
  // The body is base64url, so its case is kept. The two pool-join entry
  // points (setup-wizard click handler and `joinPool`) share this.
  function _normaliseCode(raw) {
    if (!raw || !/^swarmpool:\/\//i.test(raw)) return null;
    return { code: raw };
  }

  async function _poolAction(url, opts, successMsg) {
    try {
      var resp = await App.authFetch(url, opts);
      var data = await resp.json();
      if (_hasError(data)) return;
      if (successMsg) App.notifications.showToast(successMsg, 'success');
      App.pool.load();
    } catch (e) {
      App.notifications.showToast(I18n.t('pool.failed_generic', { error: U.failureText(e) }), 'error');
    }
  }

  function _jsonOpts(method, body) {
    return { method: method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) };
  }

  // The two pool-to-pool switches (#176) are settings of THIS computer: read
  // from its config, written back one field at a time (`PUT /api/admin/config`
  // changes only the fields it is sent). Turning either on widens what leaves
  // this pool, so it asks first, as Private Mode's own switch does; turning it
  // off only narrows that again and asks nothing.
  var POOL_SWITCHES = {
    // Use another pool for a model none of this pool's devices holds. Acts only
    // while Private Mode is on (`pool::scope::other_pools_used`), so it lives in
    // the coverage panel that shows only then.
    crossPool: {
      checkbox: 'pool-cross-pool-checkbox',
      unreadable: 'pool-cross-pool-unreadable',
      field: 'allow_cross_pool_inference',
      confirm: 'pool.cross_pool_confirm',
      enabled: 'pool.cross_pool_enabled',
      disabled: 'pool.cross_pool_disabled',
      failed: 'pool.cross_pool_failed'
    },
    // The owner tells other pools which models this pool's devices hold
    // (`HealthMonitor::broadcast_pool_model_availability`). Owner only.
    listModels: {
      checkbox: 'pool-list-models-checkbox',
      unreadable: 'pool-list-models-unreadable',
      field: 'share_model_catalog',
      confirm: 'pool.list_models_confirm',
      enabled: 'pool.list_models_enabled',
      disabled: 'pool.list_models_disabled',
      failed: 'pool.list_models_failed'
    }
  };

  App.pool = {
    _poolState: null,
    _isOwner: false,
    _myNodeId: null,
    _lastCode: null,
    // Each POOL_SWITCHES value as last read: true / false, or null while it
    // could not be read — then its switch stays disabled.
    _switchValues: {},

    init: function () {
      var self = this;
      // Wire up static buttons
      var ids = {
        // Both forms carry the `hidden` CLASS, and `.hidden` is
        // `display: none !important` — so an inline `style.display` can never
        // reveal them, whatever it is set to. These two buttons are the only
        // way into the pool feature for a node that is not in one yet, and
        // they did nothing at all (report #037). Toggle the class, which is
        // what the other 44 show/hide sites in this frontend already do.
        'pool-create-btn': function () {
          document.getElementById('pool-create-form').classList.remove('hidden');
          document.getElementById('pool-join-form').classList.add('hidden');
        },
        'pool-join-btn': function () {
          document.getElementById('pool-join-form').classList.remove('hidden');
          document.getElementById('pool-create-form').classList.add('hidden');
          var input = document.getElementById('pool-join-code');
          if (input) input.focus();
        },
        'pool-create-submit': function () { self.createPool(); },
        'pool-join-submit': function () { self.joinPool(); },
        'pool-invite-code-btn': function () { self.generateInviteCode(); },
        'pool-invite-code-btn-settings': function () { self.generateInviteCode(); },
        'pool-leave-btn': function () { self.leavePool(); },
        'pool-copy-code-btn': function () { self.copyInviteCode(); },
        'pool-save-name-btn': function () { self.saveDeviceName(); },
        'btn-device-settings-save': function () { self.saveDeviceSettings(); },
        'btn-device-settings-cancel': function () { self.closeDeviceSettings(); },
        'btn-device-settings-close': function () { self.closeDeviceSettings(); }
      };
      Object.keys(ids).forEach(function (id) {
        var el = document.getElementById(id);
        if (el) el.addEventListener('click', ids[id]);
      });

      // The device settings panel closes on Escape and on its backdrop, as the
      // welcome tour does.
      var deviceModal = document.getElementById('device-settings-modal');
      if (deviceModal) {
        deviceModal.addEventListener('click', function (e) {
          if (e.target === deviceModal) self.closeDeviceSettings();
        });
        deviceModal.addEventListener('keydown', function (e) {
          if (e.key === 'Escape') self.closeDeviceSettings();
        });
      }

      // Enter key shortcuts
      var enterBind = { 'pool-join-code': 'joinPool', 'pool-create-name': 'createPool', 'pool-device-name-input': 'saveDeviceName' };
      Object.keys(enterBind).forEach(function (id) {
        var el = document.getElementById(id);
        if (el) el.addEventListener('keydown', function (e) {
          if (e.key === 'Enter') self[enterBind[id]]();
        });
      });

      // Setup wizard pool join button — a whole swarmpool:// code only.
      var setupPoolJoin = document.getElementById('setup-pool-join');
      if (setupPoolJoin) setupPoolJoin.addEventListener('click', function () {
        var input = document.getElementById('setup-pool-code');
        var raw = input ? input.value.trim() : '';
        var status = document.getElementById('setup-pool-status');
        var parsed = _normaliseCode(raw);
        if (!parsed) {
          if (status) { status.textContent = I18n.t('pool.code_invalid'); status.style.color = 'var(--red)'; }
          return;
        }
        U.submitCodeForm('/api/pool/join', parsed.code, status, {
          pendingMsg: I18n.t('pool.linking'),
          successMsg: I18n.t('pool.link_sent'),
          failMsg: I18n.t('pool.join_failed'),
          errorMsg: I18n.t('pool.failed_generic', { error: I18n.t('common.request_failed') }),
          onSuccess: function() { if (input) input.value = ''; }
        });
      });

      // Check pool state on init to show slave banner
      this.checkSlaveBanner();
      // Wire private mode toggles
      this.initPrivateMode();
    },

    load: async function () {
      try {
        var resp = await App.authFetch('/api/pool/state');
        if (!resp.ok) return;
        var data = await resp.json();
        this._poolState = data;
        // Who we are, and whether the pool is ours, come with the pool state.
        // Taken from a separate stats load, a failed one left the id `null`
        // and showed the owner their own pool as a member (#69).
        this._myNodeId = data.node_id || null;

        if (data.in_pool) {
          this._isOwner = !!data.is_owner;
          this._privateMode = !!data.private_mode;
          this.renderActivePool(data);
          this.updatePrivateModeUI();
          if (this._privateMode) this.loadCoverage();
          var listPanel = document.getElementById('pool-list-models-panel');
          if (listPanel) listPanel.classList.toggle('hidden', !this._isOwner);
          var wanted = [];
          if (this._privateMode) wanted.push('crossPool');
          if (this._isOwner) wanted.push('listModels');
          if (wanted.length) this.loadPoolSwitches(wanted);
        } else {
          this._privateMode = false;
          this.updatePrivateModeUI();
          this.renderNoPool();
        }
        // Update slave banner on dashboard
        this.updateSlaveBanner(data);
      } catch (e) {
      }
    },

    renderNoPool: function () {
      var noPool = document.getElementById('pool-no-pool');
      var active = document.getElementById('pool-active');
      // `pool-no-pool` / `pool-active` carry an inline `display`, not the
      // class, so `style.display` is right for those two. The forms carry the
      // class — collapse them back the same way the buttons open them.
      if (noPool) noPool.style.display = '';
      if (active) active.style.display = 'none';
      document.getElementById('pool-create-form').classList.add('hidden');
      document.getElementById('pool-join-form').classList.add('hidden');
    },

    renderActivePool: function (data) {
      var noPool = document.getElementById('pool-no-pool');
      var active = document.getElementById('pool-active');
      if (noPool) noPool.style.display = 'none';
      if (active) active.style.display = '';

      // Pool name
      var nameEl = document.getElementById('pool-name');
      if (nameEl) nameEl.textContent = data.name || I18n.t('pool.title');

      // Role label
      var roleEl = document.getElementById('pool-role-label');
      if (roleEl) {
        if (this._isOwner) {
          roleEl.textContent = I18n.t('pool.role_owner');
          roleEl.style.color = 'var(--green)';
        } else {
          roleEl.textContent = I18n.t('pool.role_member');
          roleEl.style.color = 'var(--cyan)';
        }
      }

      // Show owner-only controls. The invite-code button has two homes:
      //   - Header (prominent): shown while the global swarm is still
      //     young (this node sees <50 connected peers). The whole point
      //     of the invite code is to bootstrap-before-decentralization,
      //     so during the growth phase it should be in everyone's face.
      //   - Settings section (demoted): shown once this node is well
      //     embedded in the swarm — at 50+ peers, Kademlia DHT discovery
      //     is reliable enough that new joiners can usually find this
      //     node without explicit rendezvous, so the prominent button
      //     stops serving a network-bootstrap mission. The owner can
      //     still mint codes anytime for personal-device pool joins;
      //     it's just demoted, not hidden.
      // Threshold of 50 matches the network-level maturity signal — NOT
      // the pool member count (pools cap at 10, threshold would never
      // trigger). Source: stats cache, populated by App.data.loadStats.
      var members = data.members || [];
      var MATURE_SWARM_THRESHOLD = 50;
      var statsCache = (App.data && App.data.cache && App.data.cache.stats) || null;
      // R140 maturity fade: stats serializes connected count as `peers`
      // (admin.rs and websocket.rs both — `peer_count` was a different
      // endpoint and gave undefined here, leaving the prominent button
      // up forever regardless of swarm size).
      var connectedPeers = statsCache ? (statsCache.peers || 0) : 0;
      var swarmIsMature = connectedPeers >= MATURE_SWARM_THRESHOLD;
      var headerInvite = document.getElementById('pool-invite-code-btn');
      var settingsInvite = document.getElementById('pool-settings-invite-section');
      if (headerInvite) headerInvite.style.display = (this._isOwner && !swarmIsMature) ? '' : 'none';
      if (settingsInvite) settingsInvite.style.display = (this._isOwner && swarmIsMature) ? '' : 'none';
      // Stats
      var el = function (id) { return document.getElementById(id); };
      if (el('pool-member-count')) el('pool-member-count').textContent = members.length;

      // Aggregate VRAM
      var totalVram = 0;
      var onlineCount = 0;
      members.forEach(function (m) {
        if (m.stats && m.stats.vram_mb) totalVram += m.stats.vram_mb;
        if (m.online) onlineCount++;
      });
      if (el('pool-total-vram')) el('pool-total-vram').textContent = totalVram > 0 ? U.formatMB(totalVram) : '—';
      if (el('pool-online-count')) el('pool-online-count').textContent = onlineCount + '/' + members.length;



      // Device name input (my current name)
      var nameInput = document.getElementById('pool-device-name-input');
      if (nameInput) {
        var myMember = members.find(function (m) { return m.node_id === App.pool._myNodeId; });
        if (myMember && myMember.device_name) {
          nameInput.value = myMember.device_name;
        }
      }

      this.renderMembers(members);
    },

    renderMembers: function (members) {
      var list = document.getElementById('pool-members-list');
      if (!list) return;
      list.innerHTML = '';

      if (members.length === 0) {
        list.innerHTML = '<div class="empty-state text-muted">' +
          U.escapeHtml(I18n.t('pool.no_members')) + '</div>';
        return;
      }

      var tmpl = document.getElementById('tmpl-pool-member-row');
      if (!tmpl) return;

      var self = this;
      var poolId = this._poolState ? this._poolState.pool_id : null;

      members.forEach(function (m) {
        var row = tmpl.content.cloneNode(true).firstElementChild;

        var idEl = row.querySelector('.pool-member-id');
        var joinedEl = row.querySelector('.pool-member-joined');
        var removeBtn = row.querySelector('.pool-member-remove-btn');
        var statusEl = row.querySelector('.pool-member-status');
        var statsEl = row.querySelector('.pool-member-stats-detail');
        var iconEl = row.querySelector('.pool-member-icon');
        var roleBadge = row.querySelector('.pool-member-role-badge');

        var isSelf = m.node_id === self._myNodeId;
        var isOwnerDevice = m.node_id === poolId;

        // Device name or truncated ID
        var displayName = m.device_name || (m.node_id ? m.node_id.substring(0, 12) + '...' : '?');
        if (isSelf) displayName += I18n.t('pool.you_suffix');
        if (idEl) idEl.textContent = displayName;

        // Role badge: Master vs Linked
        if (roleBadge) {
          if (isOwnerDevice) {
            roleBadge.textContent = I18n.t('pool.role_master');
            roleBadge.style.background = 'var(--green)';
            roleBadge.style.color = 'var(--on-solid)';
          } else {
            roleBadge.textContent = I18n.t('pool.role_linked');
            roleBadge.style.background = 'var(--border)';
            roleBadge.style.color = 'var(--text-primary)';
          }
        }

        // Online status dot
        if (statusEl) {
          statusEl.style.color = m.online ? 'var(--green)' : 'var(--text-muted)';
          statusEl.textContent = m.online ? '\u25CF' : '\u25CB'; // filled/empty circle
          statusEl.title = m.online
            ? I18n.t('pool.online')
            : I18n.t('pool.offline') +
              (m.last_seen ? ' — ' + I18n.t('pool.last_seen') + ' ' + new Date(m.last_seen).toLocaleString(U.uiLocale()) : '');
        }

        // Joined date
        if (joinedEl) joinedEl.textContent = m.joined_at
          ? I18n.t('pool.joined_prefix') + ' ' + m.joined_at.substring(0, 10)
          : '?';

        // Per-device stats (if available). A device that is not connected
        // says so first, with when it last was — never "Waiting for stats...",
        // which read as on its way for a device last seen months ago, and
        // never its last numbers alone, as if they were current. Prior art:
        // Syncthing's device list ("Disconnected" + "Last seen") and
        // Tailscale's machine list.
        if (statsEl) {
          var parts = [];
          if (!m.online) {
            parts.push(I18n.t('pool.offline') +
              (m.last_seen ? ' — ' + I18n.t('pool.last_seen') + ' ' + new Date(m.last_seen).toLocaleDateString(U.uiLocale()) : ''));
          }
          if (m.stats) {
            if (m.stats.vram_mb > 0) parts.push(I18n.t('pool.stats_vram', { size: U.formatMB(m.stats.vram_mb) }));
            if (m.stats.ram_mb > 0) parts.push(I18n.t('pool.stats_ram', { size: U.formatMB(m.stats.ram_mb) }));
            if (m.stats.shards_hosted > 0) parts.push(I18n.t('pool.stats_shards', { n: m.stats.shards_hosted }));
            if (m.stats.requests_served > 0) parts.push(I18n.t('pool.stats_requests', { n: m.stats.requests_served }));
            if (m.stats.forwards_served > 0) parts.push(I18n.t('pool.stats_forwards', { n: m.stats.forwards_served }));
            if (m.online && m.stats.uptime_secs > 0) parts.push(U.formatUptime(m.stats.uptime_secs));
          } else if (m.online) {
            parts.push(I18n.t('pool.stats_pending'));
          }
          statsEl.textContent = parts.join(' \u00B7 ');
          statsEl.style.display = parts.length > 0 ? '' : 'none';
          var quiet = !m.online || !m.stats;
          statsEl.style.opacity = quiet ? '0.5' : '';
          statsEl.style.fontStyle = quiet ? 'italic' : '';

          // Show models hosted in a sub-line
          if (m.stats && m.stats.models_hosted && m.stats.models_hosted.length > 0) {
            var modelsLine = document.createElement('div');
            modelsLine.className = 'text-muted';
            modelsLine.style.cssText = 'font-size:0.78em;margin-top:2px;opacity:0.8;';
            modelsLine.textContent = I18n.t('pool.stats_models', { models: m.stats.models_hosted.join(', ') });
            statsEl.parentElement.insertBefore(modelsLine, statsEl.nextSibling);
          }
        }

        // Icon
        if (iconEl) {
          if (isOwnerDevice) iconEl.textContent = '\uD83D\uDC51'; // crown
          else if (isSelf) iconEl.textContent = '\u2B50'; // star
          else iconEl.textContent = '\uD83D\uDCBB'; // laptop
        }

        // That computer's own settings, changed from here (#565) — owner
        // only, for every device but this one. It replaced a contribution
        // slider whose value no device ever read.
        var settingsBtn = row.querySelector('.pool-member-settings-btn');
        if (settingsBtn && self._isOwner && !isOwnerDevice) {
          settingsBtn.style.display = '';
          settingsBtn.textContent = I18n.t('settings.title');
          var settingsLabel = I18n.t('pool.device_settings_aria', { device: displayName });
          settingsBtn.title = settingsLabel;
          settingsBtn.setAttribute('aria-label', settingsLabel);
          settingsBtn.addEventListener('click', function () {
            App.pool.openDeviceSettings(m.node_id, displayName);
          });
        }

        // Remove button (owner only, not self)
        if (removeBtn && self._isOwner && !isSelf) {
          removeBtn.style.display = '';
          removeBtn.setAttribute('data-pool-remove', m.node_id);
          removeBtn.addEventListener('click', function () {
            self.removeMember(this.getAttribute('data-pool-remove'));
          });
        }

        list.appendChild(row);
      });
    },

    createPool: async function () {
      var input = document.getElementById('pool-create-name');
      var name = input ? input.value.trim() : '';
      if (!name) {
        App.notifications.showToast(I18n.t('pool.name_required'), 'error');
        return;
      }
      await _poolAction('/api/pool/create', _jsonOpts('POST', { name: name }), I18n.t('pool.created_success'));
    },

    joinPool: async function () {
      var input = document.getElementById('pool-join-code');
      var raw = input ? input.value.trim() : '';
      var parsed = _normaliseCode(raw);
      if (!parsed) {
        App.notifications.showToast(I18n.t('pool.code_invalid'), 'error');
        return;
      }
      try {
        var resp = await App.authFetch('/api/pool/join', _jsonOpts('POST', { code: parsed.code }));
        var data = await resp.json();
        if (_hasError(data)) return;
        App.notifications.showToast(I18n.t('pool.join_sent'), 'success');
        if (input) input.value = '';
        setTimeout(function () { App.pool.load(); }, 5000);
        setTimeout(function () { App.pool.load(); }, 15000);
      } catch (e) {
        App.notifications.showToast(I18n.t('pool.failed_generic', { error: U.failureText(e) }), 'error');
      }
    },

    generateInviteCode: async function () {
      try {
        var resp = await App.authFetch('/api/pool/generate-code', { method: 'POST' });
        var data = await resp.json();
        if (_hasError(data)) return;
        var code = data.code;
        var display = document.getElementById('pool-invite-code-display');
        var codeVal = document.getElementById('pool-invite-code-value');
        if (display) display.classList.remove('hidden');
        if (codeVal) codeVal.textContent = code;
        this._lastCode = code;
      } catch (e) {
        App.notifications.showToast(I18n.t('pool.failed_generic', { error: U.failureText(e) }), 'error');
      }
    },

    copyInviteCode: function () {
      var code = this._lastCode;
      if (!code) return;
      U.copyToClipboard(code, {
        onSuccess: function () {
          App.notifications.showToast(I18n.t('pool.code_copied'), 'success');
        },
      });
    },

    saveDeviceName: async function () {
      var input = document.getElementById('pool-device-name-input');
      var name = input ? input.value.trim() : '';
      await _poolAction('/api/pool/device-name', _jsonOpts('POST', { name: name }), I18n.t('pool.name_saved'));
    },

    leavePool: async function () {
      if (!confirm(I18n.t('pool.confirm_leave'))) return;
      await _poolAction('/api/pool/leave', { method: 'POST' }, I18n.t('pool.left'));
    },

    removeMember: async function (nodeId) {
      if (!confirm(I18n.t('pool.confirm_remove'))) return;
      await _poolAction('/api/pool/remove', _jsonOpts('POST', { node_id: nodeId }), I18n.t('pool.member_removed'));
    },

    // A linked computer's own settings, read from it and changed on it (#565).
    // The form is shown only once that computer has answered, and Save sends
    // only what differs from what it answered — never a default it was not
    // asked about (the Settings panel's rule, `_changedFields`).
    _device: null,

    openDeviceSettings: function (nodeId, name) {
      var modal = document.getElementById('device-settings-modal');
      if (!modal) return;
      var dev = { nodeId: nodeId, name: name, baseline: null };
      this._device = dev;
      document.getElementById('device-settings-title').textContent = I18n.t('pool.device_settings_title', { device: name });
      document.getElementById('device-settings-intro').textContent = I18n.t('pool.device_settings_intro', { device: name });
      this._deviceShow('asking');
      modal.classList.remove('hidden');
      var closeBtn = document.getElementById('btn-device-settings-close');
      if (closeBtn) closeBtn.focus();
      this._deviceRead(dev);
    },

    closeDeviceSettings: function () {
      this._device = null;
      var modal = document.getElementById('device-settings-modal');
      if (modal) modal.classList.add('hidden');
    },

    _deviceUrl: function (dev) {
      return '/api/pool/devices/' + encodeURIComponent(dev.nodeId) + '/settings';
    },

    _deviceRead: async function (dev) {
      var data;
      try {
        var resp = await App.authFetch(this._deviceUrl(dev));
        data = await resp.json();
      } catch (e) {
        data = { error: { message: U.failureText(e) } };
      }
      // Closed, or another device opened, while this one was being asked.
      if (this._device !== dev) return;
      if (data && data.state === 'ok' && data.settings) {
        this._deviceFill(data.settings);
        dev.baseline = this._deviceForm();
        this._deviceShow('ok');
      } else if (data && data.state) {
        this._deviceShow(data.state, data.message);
      } else {
        this._deviceShow('refused', U.extractErrorMessage(data, ''));
      }
    },

    // `state` is the device's, as `GET /api/pool/devices/{id}/settings` names it.
    _deviceShow: function (state, detail) {
      var name = this._device ? this._device.name : '';
      var keys = {
        asking: 'pool.device_settings_asking',
        offline: 'pool.device_settings_offline',
        older_version: 'pool.device_settings_older',
        no_answer: 'pool.device_settings_no_answer',
        refused: 'pool.device_settings_refused',
      };
      // A refusal that gave no reason reads as one that did not answer,
      // never as a sentence ending in a colon.
      if (state === 'refused' && !detail) state = 'no_answer';
      var text = state === 'ok' ? '' : I18n.t(keys[state] || keys.refused, { device: name, error: detail || '' });
      this._deviceNote(text, state !== 'ok' && state !== 'asking');
      document.getElementById('device-settings-form').classList.toggle('hidden', state !== 'ok');
      document.getElementById('btn-device-settings-save').disabled = state !== 'ok';
    },

    _deviceNote: function (text, isProblem) {
      var el = document.getElementById('device-settings-state');
      el.textContent = text;
      el.classList.toggle('hidden', !text);
      el.classList.toggle('is-problem', !!isProblem);
    },

    _deviceFill: function (s) {
      var set = function (id, v) {
        var el = document.getElementById(id);
        if (!el || v === undefined || v === null) return;
        el.value = String(v);
        if (el._sliderUpdate) el._sliderUpdate();
      };
      set('device-settings-contribution-mode', s.contribution_auto === false ? 'manual' : 'auto');
      set('device-settings-contribution', s.contribution);
      set('device-settings-auto-shards', s.auto_manage_shards ? 'on' : 'off');
      // A device may hold more than the slider's markup top (#591): raise the
      // top first, or the browser clamps the value and Save writes the clamp.
      var diskEl = document.getElementById('device-settings-disk');
      if (diskEl && s.max_disk_mb > Number(diskEl.max)) diskEl.max = String(s.max_disk_mb);
      set('device-settings-disk', s.max_disk_mb);
      set('device-settings-bandwidth', s.max_bandwidth_mbps);
      set('device-settings-max-requests', s.max_concurrent_requests);
      set('device-settings-metered', s.auto_manage_on_metered);
      set('device-settings-update-mode', s.update_mode);
    },

    // The form's reading of itself, under the keys `PUT /api/admin/config` takes.
    _deviceForm: function () {
      var val = function (id) { var el = document.getElementById(id); return el ? el.value : undefined; };
      return {
        contribution: val('device-settings-contribution'),
        contribution_auto: val('device-settings-contribution-mode') === 'auto',
        auto_manage_shards: val('device-settings-auto-shards') === 'on',
        max_disk_mb: parseInt(val('device-settings-disk'), 10),
        max_bandwidth_mbps: parseInt(val('device-settings-bandwidth'), 10),
        max_concurrent_requests: parseInt(val('device-settings-max-requests'), 10),
        auto_manage_on_metered: val('device-settings-metered') || undefined,
        update_mode: val('device-settings-update-mode') || undefined,
      };
    },

    saveDeviceSettings: async function () {
      var dev = this._device;
      if (!dev || !dev.baseline) return;
      var change = App.settings._changedFields(this._deviceForm(), dev.baseline);
      if (!Object.keys(change).length) { this.closeDeviceSettings(); return; }
      var saveBtn = document.getElementById('btn-device-settings-save');
      saveBtn.disabled = true;
      saveBtn.textContent = I18n.t('actions.saving');
      var data;
      try {
        var resp = await App.authFetch(this._deviceUrl(dev), _jsonOpts('PUT', change));
        data = await resp.json();
      } catch (e) {
        data = { error: { message: U.failureText(e) } };
      }
      saveBtn.textContent = I18n.t('actions.save_settings');
      if (this._device !== dev) return;
      if (data && data.state === 'ok' && data.settings) {
        App.notifications.showToast(I18n.t('pool.device_settings_saved', { device: dev.name }), 'success');
        this.closeDeviceSettings();
        return;
      }
      saveBtn.disabled = false;
      this._deviceNote(I18n.t('pool.device_settings_not_saved', {
        device: dev.name,
        error: U.extractErrorMessage(data, I18n.t('settings.save_failed')),
      }), true);
    },

    /// Check pool state on startup and show/hide the slave banner.
    /// Reuses load() to avoid duplicate /api/pool/state fetch.
    checkSlaveBanner: async function () {
      try {
        // Delay slightly to let the API key load
        await new Promise(function (r) { setTimeout(r, 2000); });
        await this.load();
        if (this._poolState) {
          this.updateSlaveBanner(this._poolState);
        }
      } catch (e) {
        // Silent — banner is secondary
      }
    },

    /// Show/hide the persistent slave banner at the top of every page.
    /// The full dashboard remains usable; this computer lends its hardware to
    /// the main device (credits are dormant — nothing is charged anywhere).
    updateSlaveBanner: function (data) {
      var banner = document.getElementById('slave-top-banner');
      if (!banner) return;

      var isSlave = data && data.in_pool && data.is_owner === false;
      if (isSlave) {
        banner.classList.add('visible');
        // Update banner text with owner info
        var textEl = document.getElementById('slave-banner-text');
        if (textEl) {
          var members = data.members || [];
          var ownerMember = members.find(function (m) { return m.node_id === data.pool_id; });
          var ownerName = (ownerMember && ownerMember.device_name) || data.name || I18n.t('pool.main_device_fallback');
          textEl.textContent = I18n.t('pool.slave_banner_detail', { owner: ownerName });
        }
      } else {
        banner.classList.remove('visible');
      }
    },

    // ---- Private Mode ----

    _privateMode: false,

    initPrivateMode: function () {
      var self = this;
      // Pool section toggle
      var checkbox = document.getElementById('pool-private-mode-checkbox');
      if (checkbox) {
        checkbox.addEventListener('change', function () {
          var cb = this;
          self.confirmPrivateMode(cb.checked, function () {
            // Revert checkbox if user cancels
            cb.checked = self._privateMode;
          });
        });
      }
      // Header chip. It reports the state and takes you to the switch that
      // sets it; it does not toggle. A one-click disable of a privacy
      // restriction sitting in permanent chrome is the accidental-click case,
      // and the labelled switch here already carries the coverage confirm.
      var headerChip = document.getElementById('btn-private-mode-chip');
      if (headerChip) {
        headerChip.addEventListener('click', function () {
          App.ui.switchTab('devices');
        });
      }
      Object.keys(POOL_SWITCHES).forEach(function (name) {
        var cb = document.getElementById(POOL_SWITCHES[name].checkbox);
        if (!cb) return;
        cb.addEventListener('change', function () {
          if (cb.checked && !confirm(I18n.t(POOL_SWITCHES[name].confirm))) {
            cb.checked = self._switchValues[name] === true;
            return;
          }
          self.setPoolSwitch(name, cb.checked);
        });
      });
    },

    // A switch that could not read its setting stays disabled: it must never
    // write a value it did not read (arch-frontend.md).
    loadPoolSwitches: async function (names) {
      var self = this;
      var config = await App.data.loadConfig();
      names.forEach(function (name) {
        var field = POOL_SWITCHES[name].field;
        self._switchValues[name] = config && typeof config[field] === 'boolean' ? config[field] : null;
        self.renderPoolSwitch(name);
      });
      // The listing acts only from a number of devices this computer's own
      // config sets (`share_model_catalog_min_members`), so the hint says it.
      var hint = document.getElementById('pool-list-models-hint');
      if (hint && names.indexOf('listModels') >= 0) {
        var least = config && config.share_model_catalog_min_members;
        hint.textContent = typeof least === 'number'
          ? I18n.t('pool.list_models_hint', { count: Math.max(1, least) })
          : '';
      }
    },

    renderPoolSwitch: function (name) {
      var spec = POOL_SWITCHES[name];
      var value = this._switchValues[name];
      var known = typeof value === 'boolean';
      var cb = document.getElementById(spec.checkbox);
      if (cb) {
        cb.checked = value === true;
        cb.disabled = !known;
      }
      var unreadable = document.getElementById(spec.unreadable);
      if (unreadable) unreadable.classList.toggle('hidden', known);
    },

    setPoolSwitch: async function (name, enabled) {
      var self = this;
      var spec = POOL_SWITCHES[name];
      var cb = document.getElementById(spec.checkbox);
      if (cb) cb.disabled = true;
      var body = {};
      body[spec.field] = enabled;
      await U.apiAction('/api/admin/config', _jsonOpts('PUT', body), function () {
        self._switchValues[name] = enabled;
        App.notifications.showToast(I18n.t(enabled ? spec.enabled : spec.disabled), 'info');
      }, { fallback: I18n.t(spec.failed), display: 'toast' });
      // Written or refused, the switch shows what the node holds now.
      this.renderPoolSwitch(name);
    },

    confirmPrivateMode: async function (enabled, onCancel) {
      // Fetch coverage preview before confirming
      var coverageText = '';
      try {
        var resp = await App.authFetch('/api/pool/coverage');
        if (resp.ok) {
          var cov = await resp.json();
          coverageText = '\n\n' + I18n.t('pool.coverage_summary', {
            full: cov.fully_covered || 0,
            partial: cov.partially_covered || 0,
            none: cov.not_covered || 0
          });
          if (cov.est_total_download_mb > 0 && enabled) {
            coverageText += '\n' + I18n.t('pool.coverage_download_warning', {
              size: U.formatMB(cov.est_total_download_mb)
            });
          }
        }
      } catch (e) { /* ignore */ }

      var msg = enabled
        ? I18n.t('pool.confirm_enable_private') + coverageText
        : I18n.t('pool.confirm_disable_private');

      if (!confirm(msg)) {
        if (onCancel) onCancel();
        return;
      }
      this.setPrivateMode(enabled);
    },

    setPrivateMode: async function (enabled) {
      try {
        var resp = await App.authFetch('/api/pool/private-mode', _jsonOpts('PUT', { enabled: enabled }));
        if (!resp.ok) {
          // Through the shared reader, so the refusal's translated hint
          // (`hint_key`) is shown, not only its English message.
          App.notifications.showToast(
            await U.getApiErrorMessage(resp, I18n.t('pool.private_mode_error')),
            'error'
          );
          return;
        }
        var data = await resp.json();
        this._privateMode = data.enabled;
        this.updatePrivateModeUI();
        if (data.coverage) this.renderCoverage(data.coverage);
        if (data.enabled) this.loadPoolSwitches(['crossPool']);
        App.notifications.showToast(
          data.enabled ? I18n.t('pool.private_mode_enabled') : I18n.t('pool.private_mode_disabled'),
          data.enabled ? 'info' : 'success'
        );
      } catch (e) {
        App.notifications.showToast(I18n.t('pool.private_mode_error'), 'error');
      }
    },

    updatePrivateModeUI: function () {
      var enabled = this._privateMode;
      // Pool section toggle
      var checkbox = document.getElementById('pool-private-mode-checkbox');
      if (checkbox) checkbox.checked = enabled;
      var label = document.getElementById('pool-private-mode-label');
      if (label) {
        label.textContent = enabled ? I18n.t('pool.private_mode_on') : I18n.t('pool.private_mode_off');
        label.style.color = enabled ? 'var(--green)' : '';
      }
      // Header chip — present only while the state it reports is on. A
      // padlock that is always there says nothing about whether anything is
      // locked, which is the same reason an unmeasured trust score shows an
      // em dash rather than its default.
      var chip = document.getElementById('btn-private-mode-chip');
      if (chip) {
        if (enabled) chip.classList.remove('hidden');
        else chip.classList.add('hidden');
      }
      // Coverage panel
      var coveragePanel = document.getElementById('pool-coverage-panel');
      if (coveragePanel) coveragePanel.style.display = enabled ? '' : 'none';
    },

    loadCoverage: async function () {
      if (!this._privateMode) return;
      try {
        var resp = await App.authFetch('/api/pool/coverage');
        if (!resp.ok) return;
        var data = await resp.json();
        this.renderCoverage(data);
      } catch (e) { /* ignore */ }
    },

    renderCoverage: function (data) {
      var list = document.getElementById('pool-coverage-list');
      var summary = document.getElementById('pool-coverage-summary');
      if (!list) return;

      // Summary
      if (summary) {
        summary.textContent = I18n.t('pool.coverage_summary', {
          full: data.fully_covered || 0,
          partial: data.partially_covered || 0,
          none: data.not_covered || 0
        });
      }

      list.innerHTML = '';

      // Disk usage bar
      if (data.disk_budget_mb && data.disk_budget_mb > 0) {
        var usedPct = Math.min(100, Math.round((data.disk_used_mb || 0) / data.disk_budget_mb * 100));
        var diskColor = usedPct > 90 ? 'var(--red)' : usedPct > 70 ? 'var(--orange)' : 'var(--green)';
        var diskRow = document.createElement('div');
        diskRow.style.cssText = 'padding:8px 0;border-bottom:1px solid var(--border);margin-bottom:4px';
        diskRow.innerHTML =
          '<div style="display:flex;justify-content:space-between;font-size:0.78rem;margin-bottom:4px">' +
            '<span>' + I18n.t('pool.disk_usage') + '</span>' +
            '<span class="text-muted">' + U.formatMB(data.disk_used_mb || 0) + ' / ' + U.formatMB(data.disk_budget_mb) + '</span>' +
          '</div>' +
          '<div class="coverage-bar"><div class="coverage-bar-fill" style="width:' + usedPct + '%;background:' + diskColor + '"></div></div>';
        list.appendChild(diskRow);
      }

      var models = data.models || [];
      if (models.length === 0) {
        list.innerHTML += '<div class="text-muted" style="padding:8px">' +
          U.escapeHtml(I18n.t('pool.no_models_coverage')) + '</div>';
        return;
      }

      // Sort: fully covered first, then by coverage desc
      models.sort(function (a, b) {
        return b.coverage_pct - a.coverage_pct;
      });

      models.forEach(function (m) {
        var row = document.createElement('div');
        row.style.cssText = 'display:flex;align-items:center;gap:10px;padding:6px 0;border-bottom:1px solid var(--border)';

        var barColor = m.coverage_pct === 100 ? 'var(--green)'
          : m.coverage_pct > 0 ? 'var(--orange)' : 'var(--red)';

        var statusIcon = m.coverage_pct === 100 ? '\u2705'
          : m.coverage_pct > 0 ? '\u26A0\uFE0F' : '\u274C';

        row.innerHTML =
          '<span style="font-size:0.9rem;width:20px;text-align:center">' + statusIcon + '</span>' +
          '<div style="flex:1;min-width:0">' +
            '<div style="font-size:0.82rem;font-weight:500;white-space:nowrap;overflow:hidden;text-overflow:ellipsis">' +
              U.escapeHtml(m.name || m.id) + '</div>' +
            '<div style="display:flex;align-items:center;gap:8px;margin-top:2px">' +
              '<div class="coverage-bar" style="flex:1">' +
                '<div class="coverage-bar-fill" style="width:' + m.coverage_pct + '%;background:' + barColor + '"></div>' +
              '</div>' +
              '<span class="text-muted" style="font-size:0.7rem;white-space:nowrap">' +
                m.pool_shards + '/' + m.total_shards +
              '</span>' +
            '</div>' +
          '</div>' +
          (m.est_download_mb > 0
            ? '<span class="text-muted" style="font-size:0.7rem;white-space:nowrap">' +
                U.formatMB(m.est_download_mb) + ' ' + I18n.t('pool.coverage_needed') +
              '</span>'
            : '');

        list.appendChild(row);
      });
    }
  };
})();
