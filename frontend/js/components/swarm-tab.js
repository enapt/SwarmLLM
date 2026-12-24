'use strict';

// =============================================================================
// SwarmLLM — "The Swarm" tab (R111)
// Wishlist + Running-now + Search-HF + Capacity-plan + Performance sub-views. The wishlist
// is the user-visible face of auto-manage: instead of the daemon downloading
// models in mysterious silence, the user sees a ranked queue with status
// badges, plain-language "why" tags, and CTAs that explain what their
// contribution unlocks. Designed for non-technical users — every label is
// human-readable; no internal jargon (shards, replicas, layer ranges) leaks.
// =============================================================================

(function () {
  if (!window.App) return;

  var U = App.utils;

  var STATUS_LABELS = {
    hosting: 'wishlist.status.hosting',
    serveable: 'wishlist.status.serveable',
    aspirational: 'wishlist.status.aspirational',
    candidate: 'wishlist.status.candidate',
    unreachable: 'wishlist.status.unreachable',
    blocked: 'wishlist.status.blocked',
  };

  // CSS class per status — drives the heat colour. Maps to the
  // .wishlist-pill-* rules added in style.css.
  var STATUS_CLASSES = {
    hosting: 'wishlist-pill-hosting',
    serveable: 'wishlist-pill-serveable',
    aspirational: 'wishlist-pill-aspirational',
    candidate: 'wishlist-pill-candidate',
    unreachable: 'wishlist-pill-unreachable',
    blocked: 'wishlist-pill-blocked',
  };

  // Tag-format helper — backend may emit `wishlist.why.parts_missing|missing=4`
  // (a key plus a `|var=val&var2=val2` payload). Decode into i18n params.
  function _parseTag(tag) {
    var pipe = tag.indexOf('|');
    if (pipe < 0) return { key: tag, params: {} };
    var key = tag.substring(0, pipe);
    var params = {};
    tag.substring(pipe + 1).split('&').forEach(function (pair) {
      var eq = pair.indexOf('=');
      if (eq < 0) return;
      params[pair.substring(0, eq)] = pair.substring(eq + 1);
    });
    return { key: key, params: params };
  }

  // Pick the best displayable name: prefer backend display_name unless it
  // looks unprocessed (raw_lowercase_with_underscores), in which case fall
  // back to the JS prettifier. Catches manifests where org name was doubled
  // into the display field (e.g. "tinyllama_tinyllama-1.1b-chat-v1.0").
  function _bestModelName(display, modelId) {
    var looksRaw = display && (display === display.toLowerCase() && /_/.test(display));
    if (display && !looksRaw) return display;
    var source = display || modelId || '';
    return U.formatModelDisplayName ? U.formatModelDisplayName(source) : source;
  }

  /**
   * A why-tag carried by EVERY row explains nothing about any of them.
   *
   * The wishlist is seeded from HuggingFace trending filtered by a trusted
   * publisher allowlist, so in practice `popular_on_hf` and `trusted_publisher`
   * are true of the whole list — 33 rows each repeating the identical three
   * chips, which is what made every card 138px tall to convey a model name.
   * Tags shared by all rows are hoisted into one line above the list; each row
   * keeps only what distinguishes it. With a mixed list nothing is shared and
   * every tag stays where it was.
   */
  function _sharedTags(entries) {
    if (!entries || entries.length < 2) return [];
    var first = (entries[0].why_tags || []).slice();
    if (first.length === 0) return [];
    return first.filter(function (tag) {
      return entries.every(function (e) {
        return Array.isArray(e.why_tags) && e.why_tags.indexOf(tag) !== -1;
      });
    });
  }

  function _tagLabel(raw) {
    var parsed = _parseTag(raw);
    var label = I18n.t(parsed.key, parsed.params);
    // Fallback to the key's last segment if i18n is missing — better than blank.
    return label === parsed.key ? parsed.key.split('.').pop().replace(/_/g, ' ') : label;
  }

  // Build a single wishlist card. `shared` lists why-tags already stated once
  // above the list, so the row does not repeat them.
  function _renderEntry(entry, shared) {
    var tmpl = document.createElement('div');
    tmpl.className = 'wishlist-card';
    var statusClass = STATUS_CLASSES[entry.status] || 'wishlist-pill-blocked';
    tmpl.classList.add('wishlist-card-' + entry.status);

    // Header row: name + status pill + score heat
    var header = document.createElement('div');
    header.className = 'wishlist-card-header';
    var name = document.createElement('div');
    name.className = 'wishlist-card-name';
    name.textContent = _bestModelName(entry.display_name, entry.model_id);
    header.appendChild(name);

    var statusPill = document.createElement('span');
    statusPill.className = 'wishlist-pill ' + statusClass;
    statusPill.textContent = I18n.t(STATUS_LABELS[entry.status] || STATUS_LABELS.blocked);
    if (entry.hosted_by_us) {
      statusPill.title = I18n.t('capacity.you_host_this');
    }
    header.appendChild(statusPill);

    var heat = document.createElement('span');
    heat.className = 'wishlist-heat';
    heat.title = I18n.t('wishlist.score_tip', { score: entry.score });
    var heatBar = document.createElement('span');
    heatBar.className = 'wishlist-heat-bar';
    heatBar.style.width = Math.max(2, Math.min(100, entry.score)) + '%';
    heat.appendChild(heatBar);
    header.appendChild(heat);
    tmpl.appendChild(header);

    // Meta row: size + memory required + replication summary
    var meta = document.createElement('div');
    meta.className = 'wishlist-card-meta';
    // A candidate has no file here yet: its size is the estimate the daemon
    // makes from the repo's name and the quantisation it offers, and says
    // so — it read 337 MB beside the search's 609.5 MB for one model (field
    // report 2026-10-15).
    var sizeText = _sizeTextOrNull(entry.size_mb, entry.status === 'candidate');
    if (sizeText) meta.appendChild(_metaSpan(sizeText));
    if (entry.vram_required_mb > 0) {
      meta.appendChild(_metaSpan(I18n.t('wishlist.meta_memory', { size: U.formatSize(entry.vram_required_mb) })));
    }
    var replicaText;
    if (entry.swarm_replicas === 0) {
      replicaText = I18n.t('wishlist.meta_no_hosts');
    } else if (entry.target_replicas > 0 && entry.swarm_replicas < entry.target_replicas) {
      replicaText = I18n.t('wishlist.meta_replicas_partial', {
        have: entry.swarm_replicas,
        want: entry.target_replicas,
      });
    } else {
      replicaText = I18n.t(entry.swarm_replicas === 1 ? 'wishlist.meta_replicas_ok_one' : 'wishlist.meta_replicas_ok_other', { have: entry.swarm_replicas });
    }
    meta.appendChild(_metaSpan(replicaText));

    if (entry.total_shards > 0 && entry.shards_covered < entry.total_shards) {
      var pct = Math.floor((entry.shards_covered / entry.total_shards) * 100);
      meta.appendChild(_metaSpan(I18n.t('wishlist.meta_coverage', {
        covered: entry.shards_covered,
        total: entry.total_shards,
        pct: pct,
      })));
    }
    tmpl.appendChild(meta);

    // Why-tags row — each tag is an i18n key (or key|var=val payload). Tags
    // hoisted into the shared line above the list are dropped here.
    var ownTags = (Array.isArray(entry.why_tags) ? entry.why_tags : []).filter(function (t) {
      return !shared || shared.indexOf(t) === -1;
    });
    if (ownTags.length > 0) {
      var tags = document.createElement('div');
      tags.className = 'wishlist-tags';
      ownTags.forEach(function (raw) {
        var span = document.createElement('span');
        span.className = 'wishlist-tag';
        span.textContent = _tagLabel(raw);
        tags.appendChild(span);
      });
      tmpl.appendChild(tags);
    }

    // CTA row — the single most important action this card affords.
    var cta = document.createElement('div');
    cta.className = 'wishlist-cta';
    if (entry.status === 'hosting') {
      cta.appendChild(_actionLabel(I18n.t('wishlist.cta_hosting')));
    } else if (entry.status === 'serveable') {
      var btn = document.createElement('button');
      btn.className = 'btn btn-sm';
      btn.textContent = I18n.t('wishlist.cta_help_host');
      btn.dataset.modelId = entry.model_id;
      btn.addEventListener('click', function () { _onHelpHost(entry); });
      cta.appendChild(btn);
    } else if (entry.status === 'aspirational') {
      var btn2 = document.createElement('button');
      btn2.className = 'btn btn-sm btn-primary';
      btn2.textContent = I18n.t('wishlist.cta_aspirational');
      btn2.dataset.modelId = entry.model_id;
      btn2.addEventListener('click', function () { _onHelpHost(entry); });
      cta.appendChild(btn2);
    } else if (entry.status === 'candidate') {
      // R141: Candidate = HF trending model the swarm hasn't picked
      // up yet. Routes to the HF browse pre-filtered to the repo so
      // the user picks the quant variant (no auto-pick — user-driven
      // adoption preserves the existing trust boundary).
      var btn3 = document.createElement('button');
      btn3.className = 'btn btn-sm btn-primary';
      btn3.textContent = I18n.t('wishlist.cta_candidate');
      btn3.dataset.hfRepo = entry.hf_repo_id || '';
      btn3.addEventListener('click', function () {
        if (entry.hf_repo_id && App.swarmTab && App.swarmTab.openSearch) {
          App.swarmTab.openSearch(entry.hf_repo_id);
        }
      });
      cta.appendChild(btn3);
    } else if (entry.status === 'unreachable') {
      cta.appendChild(_actionLabel(I18n.t('wishlist.cta_unreachable')));
    } else {
      cta.appendChild(_actionLabel(I18n.t('wishlist.cta_blocked')));
    }
    tmpl.appendChild(cta);

    return tmpl;
  }

  // `size_mb: 0` means UNKNOWN, not tiny. Most wishlist rows are HuggingFace
  // candidates whose size is not known until the file is probed, and
  // `formatSize(0)` renders "< 1 MB" — so the Swarm tab advertised an 8B model
  // as under a megabyte, which is exactly backwards for the one number a user
  // checks before deciding to download something. The sibling meta field
  // (`vram_required_mb`) was already guarded with `> 0`; the size was not.
  // Returns null when there is nothing honest to show, so callers omit the row
  // rather than inventing a figure.
  function _sizeTextOrNull(mb, estimated) {
    if (!mb || mb <= 0) return null;
    return I18n.t(estimated ? 'wishlist.meta_size_about' : 'wishlist.meta_size', { size: U.formatSize(mb) });
  }

  function _metaSpan(text) {
    var s = document.createElement('span');
    s.className = 'wishlist-meta-item';
    s.textContent = text;
    return s;
  }

  function _actionLabel(text) {
    var s = document.createElement('span');
    s.className = 'wishlist-cta-label text-muted';
    s.textContent = text;
    return s;
  }

  // CTA: jump to the Search subtab pre-seeded with the model name so the
  // user can confirm + download. Replaces the old modal opener.
  function _onHelpHost(entry) {
    var seed = entry.display_name || _prettyRepoName(entry.model_id || '');
    App.swarmTab.openSearch(seed);
  }

  function _renderWishlist(snapshot) {
    var listEl = document.getElementById('wishlist-list');
    var metaEl = document.getElementById('wishlist-meta');
    if (!listEl) return;
    listEl.innerHTML = '';
    var entries = (snapshot && snapshot.entries) || [];
    if (entries.length === 0) {
      var empty = document.createElement('div');
      empty.className = 'text-muted';
      empty.textContent = I18n.t('wishlist.empty');
      listEl.appendChild(empty);
    } else {
      var shared = _sharedTags(entries);
      if (shared.length > 0) {
        var note = document.createElement('div');
        note.className = 'wishlist-shared-tags';
        note.appendChild(document.createTextNode(I18n.t('wishlist.shared_prefix') + ' '));
        shared.forEach(function (raw) {
          var span = document.createElement('span');
          span.className = 'wishlist-tag';
          span.textContent = _tagLabel(raw);
          note.appendChild(span);
        });
        listEl.appendChild(note);
      }
      entries.forEach(function (e) { listEl.appendChild(_renderEntry(e, shared)); });
    }
    if (metaEl && snapshot && snapshot.computed_at) {
      var ageSec = Math.max(0, Math.floor(Date.now() / 1000 - snapshot.computed_at));
      metaEl.textContent = I18n.t('wishlist.updated', { secs: ageSec });
    }
  }

  function _renderRunning(capacity) {
    var grid = document.getElementById('swarm-running-grid');
    if (!grid) return;
    grid.innerHTML = '';
    var serveable = (capacity && capacity.serveable_models) || [];
    if (serveable.length === 0) {
      var empty = document.createElement('div');
      // `grid-empty`: this grid deals 220px columns, so without it the
      // sentence is laid out inside one of them.
      empty.className = 'text-muted grid-empty';
      empty.textContent = I18n.t('swarm.running_empty');
      grid.appendChild(empty);
      return;
    }
    serveable.forEach(function (m) {
      var card = document.createElement('div');
      card.className = 'capacity-card' + (m.hosted_by_us ? ' capacity-card-mine' : '');
      var name = document.createElement('div');
      name.className = 'capacity-card-name';
      var nameText = document.createElement('span');
      nameText.textContent = _bestModelName(m.display_name, m.model_id);
      name.appendChild(nameText);
      if (m.hosted_by_us) {
        var badge = document.createElement('span');
        badge.className = 'capacity-card-badge';
        badge.textContent = I18n.t('capacity.you_host_this_short');
        badge.title = I18n.t('capacity.you_host_this');
        name.appendChild(badge);
      }
      card.appendChild(name);
      var meta = document.createElement('div');
      meta.className = 'capacity-card-meta text-muted text-2xs';
      var replicaText = I18n.t(m.holders === 1 ? 'wishlist.meta_replicas_ok_one' : 'wishlist.meta_replicas_ok_other', { have: m.holders });
      var sizeMeta = _sizeTextOrNull(m.size_mb);
      meta.textContent = sizeMeta ? sizeMeta + ' · ' + replicaText : replicaText;
      card.appendChild(meta);
      // What runs on this computer, said as the search says it — the same
      // pill from the same budget (`fits_here`; null is unknown, which the
      // search counts as fitting) — with the one thing to do about it. This
      // tab is the one a new user lands on, and it said nothing of what runs
      // here (field report 2026-10-15).
      card.appendChild(m.hosted_by_us ? _hostedChat(m) : _runningFit(m));
      grid.appendChild(card);
    });
  }

  // A model this computer hosts is the easiest one to chat with, and its card
  // was the only kind with no Chat (field report 2026-12-18). The list it is
  // drawn from already leaves out a model that cannot chat.
  function _hostedChat(m) {
    var foot = document.createElement('div');
    foot.className = 'capacity-card-fit';
    var btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'browse-result-action browse-result-action-primary';
    btn.textContent = I18n.t('browse.action_chat');
    btn.addEventListener('click', function () { App.models.chatWith(m.model_id); });
    foot.appendChild(btn);
    return foot;
  }

  function _runningFit(m) {
    var fitsHere = m.fits_here !== false;
    var foot = document.createElement('div');
    foot.className = 'capacity-card-fit';
    var pill = document.createElement('span');
    pill.className = 'browse-fit-pill browse-fit-pill-' + (fitsHere ? 'run' : 'swarm');
    pill.textContent = I18n.t(fitsHere ? 'browse.fit_run_local' : 'browse.fit_swarm_only');
    foot.appendChild(pill);
    var src = fitsHere ? _hfSourceOf(m.model_id) : null;
    var btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'browse-result-action browse-result-action-primary';
    if (src) {
      // Every part: a model marked "Runs locally" is downloaded to chat with
      // here, as the search's Download does for one that fits.
      btn.textContent = I18n.t('browse.action_download');
      btn.addEventListener('click', function () {
        btn.disabled = true;
        _toastDownload(App.hf.downloadShards({ repo_id: src.repo_id, filename: src.filename, all_shards: true }),
          U.formatModelDisplayName(m.model_id), function () { btn.disabled = false; });
      });
    } else {
      // The swarm runs it either way: chatting with it is the thing to offer.
      btn.textContent = I18n.t('browse.action_chat');
      btn.addEventListener('click', function () { App.models.chatWith(m.model_id); });
    }
    foot.appendChild(btn);
    return foot;
  }

  // Where a model's file comes from, as the model list reports it — what a
  // download names. Null when the list has not said.
  function _hfSourceOf(modelId) {
    var models = (App.data && App.data.cache && App.data.cache.models) || [];
    for (var i = 0; i < models.length; i++) {
      var src = models[i] && models[i].id === modelId && models[i].hf_source;
      if (src && src.repo_id && src.filename) return src;
    }
    return null;
  }

  // R134: render quant recommendations. Only renders entries the user can
  // act on — "best_fit" (already optimal) rows are filtered out. Empty list
  // → tile is hidden so a swarm that's already optimal sees nothing.
  function _renderQuantTips(snapshot) {
    var tile = document.getElementById('quant-tips');
    var list = document.getElementById('quant-tips-list');
    if (!tile || !list) return;
    var families = (snapshot && snapshot.families) || [];
    var actionable = families.filter(function (f) {
      var tag = f.rationale_tag || '';
      return tag.indexOf('would_upgrade') === 0 || tag.indexOf('too_big') === 0;
    });
    list.innerHTML = '';
    if (actionable.length === 0) {
      tile.style.display = 'none';
      return;
    }
    tile.style.display = '';
    actionable.forEach(function (fam) {
      var row = document.createElement('div');
      row.className = 'quant-tip-row';

      var name = document.createElement('div');
      name.className = 'quant-tip-name';
      name.textContent = _bestModelName(fam.display_name, fam.base_name);
      row.appendChild(name);

      var rec = fam.known_variants[fam.recommended_index || 0];
      if (rec) {
        var current = document.createElement('div');
        current.className = 'quant-tip-current text-muted text-xs';
        current.textContent = I18n.t('quant.tip_current', {
          label: rec.quantization,
          score: rec.quality_score,
        });
        row.appendChild(current);
      }

      var parsed = _parseTag(fam.rationale_tag || '');
      var rationale = document.createElement('div');
      rationale.className = 'quant-tip-rationale';
      rationale.textContent = I18n.t(parsed.key, parsed.params);
      row.appendChild(rationale);

      list.appendChild(row);
    });
  }

  // R134.5: render the inter-pool catalog tile — for each other pool we know
  // about, the models it says its devices hold. Hidden when the catalog is
  // empty so users not in a federated setup never see it. One shape from both
  // the WebSocket and REST (`api::admin::foreign_pool_catalog_json`).
  function _renderForeignPoolCatalog(snapshot) {
    var tile = document.getElementById('foreign-pool-catalog');
    var list = document.getElementById('foreign-pool-catalog-list');
    if (!tile || !list) return;
    var pools = (snapshot && snapshot.pools) || [];
    list.innerHTML = '';
    if (pools.length === 0) {
      tile.style.display = 'none';
      return;
    }
    tile.style.display = '';
    // Whether these pools can serve this computer's requests, as the node
    // decides it (`pool::scope::other_pools_used`) — never a fixed promise.
    var sub = document.getElementById('foreign-pool-catalog-sub');
    if (sub) {
      sub.textContent = !snapshot.private_mode
        ? I18n.t('foreign_pool.tile_sub_open')
        : snapshot.other_pools_used
          ? I18n.t('foreign_pool.tile_sub_used')
          : I18n.t('foreign_pool.tile_sub_private');
    }
    pools.forEach(function (pool) {
      var row = document.createElement('div');
      row.className = 'foreign-pool-row';

      var name = document.createElement('div');
      name.className = 'foreign-pool-name';
      // Pool id is a hex-prefixed NodeId — show the first 12 chars only.
      var shortPool = (pool.pool_id || '').slice(0, 12);
      name.textContent = I18n.t('foreign_pool.pool_label', { id: shortPool });
      row.appendChild(name);

      var models = document.createElement('div');
      models.className = 'foreign-pool-models text-xs';
      // textContent, so the names go in as they are — escaped, an `&` read `&amp;`.
      var lines = (pool.models || []).map(function (m) {
        return _bestModelName('', m);
      });
      models.textContent = lines.join(' · ');
      row.appendChild(models);

      list.appendChild(row);
    });
  }

  function _switchSubtab(name) {
    document.querySelectorAll('.swarm-subtab').forEach(function (b) {
      b.classList.toggle('active', b.dataset.swarmSubtab === name);
    });
    ['wishlist', 'running', 'search', 'capacity', 'performance'].forEach(function (n) {
      var pane = document.getElementById('swarm-subview-' + n);
      if (pane) pane.style.display = n === name ? '' : 'none';
    });
    if (name === 'search') _browseEnsureTrending();
    // Fetch on open, not on the stats tick — see the panel comment in index.html.
    if (name === 'performance') _loadPerformance();
  }

  // -------------------------------------------------------------------------
  // Inline browser (Search HuggingFace subtab)
  //
  // Replaces the old "click button → modal" UX. Layout:
  //   1. Use-case onramp cards   →  picks a task-tag filter
  //   2. Search box + "Only fits my swarm" toggle
  //   3. Trending strip          →  populated from /api/admin/hf/trending
  //   4. Results list            →  compact rows, click to expand
  // -------------------------------------------------------------------------

  var _browseState = {
    query: '',
    tasks: [],          // multi-select, but use-case cards single-select for now
    fitOnly: true,
    trendingLoaded: false,
    expanded: null,     // repo_id of the expanded row, if any
  };

  function _prettyRepoName(repoId) {
    if (!repoId) return '';
    var parts = repoId.split('/');
    var tail = parts.length > 1 ? parts[1] : parts[0];
    return U.formatModelDisplayName ? U.formatModelDisplayName(tail) : tail;
  }

  function _repoAuthor(repoId) {
    if (!repoId) return '';
    var parts = repoId.split('/');
    return parts.length > 1 ? parts[0] : '';
  }

  // Pick a single fit pill from the backend's fits_* booleans. Order matters:
  // "Already hosting" (locally registered) wins, then local fit, then "host
  // shards via swarm", then swarm-only, then too-large.
  // `_localHfRepos` is rebuilt on each stats_update; used to detect when a
  // result row points at a model the user already hosts (so we render a
  // distinct "★ You host this" pill instead of generic Download CTA).
  var _localHfRepos = new Set();
  function _fitPill(repo) {
    // An embedding model fits any computer and answers no chat: the daemon
    // refuses to download one, so the row offers nothing to press.
    if (repo.swarm_cta_status === 'not_chat') {
      return { key: 'not-chat', text: I18n.t('browse.fit_not_chat') };
    }
    if (_localHfRepos.has((repo.repo_id || '').toLowerCase())) {
      return { key: 'already', text: I18n.t('browse.fit_already') };
    }
    // Every file is one no computer could take (a format this version cannot
    // read, a model split across files, a file in a folder): nothing to press,
    // and the size list says why for each. The fit filter keeps the row, so a
    // search for this model learns why rather than finding nothing.
    if (repo.swarm_cta_status === 'cannot_host') {
      return { key: 'cannot-host', text: I18n.t('browse.fit_cannot_host') };
    }
    // A kind of model this version has no loader for: every file of it is
    // refused once downloaded, so it offers nothing either.
    if (repo.swarm_cta_status === 'family_unsupported') {
      return { key: 'cannot-host', text: I18n.t('browse.fit_family_unsupported') };
    }
    // "Runs locally" only when the WHOLE file fits — it used to follow the
    // first-and-last-parts estimate, which leaves the middle to other computers.
    if (repo.fits_full) {
      return { key: 'run', text: I18n.t('browse.fit_run_local') };
    }
    if (repo.fits_shard || repo.fits_boomerang) {
      return { key: 'host', text: I18n.t('browse.fit_host_shards') };
    }
    // Only when the swarm holds EVERY part of some variant. Holders of some
    // parts (`network_replicas`) are copies, not something anyone can run.
    if (repo.swarm_model_id) {
      return { key: 'swarm', text: I18n.t('browse.fit_swarm_only') };
    }
    return { key: 'too-large', text: I18n.t('browse.fit_too_large') };
  }

  // Snapshot which HF repos the local node already hosts. Fed by
  // `App.swarmTab.onStats` so the browser's "★ You host this" pill stays
  // accurate without a per-render REST round-trip.
  function _refreshLocalHfRepos() {
    if (!App.data || !App.data.cache || !App.data.cache.models) return;
    var fresh = new Set();
    var models = App.data.cache.models || [];
    models.forEach(function (m) {
      // `local` — this computer holds at least one part. The list also carries
      // every model the SWARM holds, with its source, so without this a model
      // a peer downloaded read "★ You host this" beside a disabled button on a
      // node holding nothing — hiding exactly the models it could chat with.
      var src = m && m.local && m.hf_source;
      if (src && src.repo_id) fresh.add(String(src.repo_id).toLowerCase());
    });
    _localHfRepos = fresh;
  }

  function _browseEnsureTrending() {
    if (_browseState.trendingLoaded) return;
    // Claimed up front so two rapid opens do not both fetch, and given back on
    // EITHER kind of failure so a later open tries again.
    //
    // Only the thrown-error path used to give it back. A non-OK response —
    // which is what a node still starting up, or one whose hourly trending
    // poll has not run yet, answers with — became `null`, skipped the render
    // and left the flag set, so the strip stayed empty until the page was
    // reloaded. The same two-failure-modes-one-handled shape as the capacity
    // panel above (gotcha #589) and as `try_send` reporting Full and Closed
    // alike (#588).
    _browseState.trendingLoaded = true;
    if (!App.authFetch) return;
    _restFetch('/api/admin/hf/trending', _renderBrowseTrending, function () {
      _browseState.trendingLoaded = false;
    });
  }

  function _renderBrowseTrending(snap) {
    var strip = document.getElementById('browse-trending-strip');
    var meta = document.getElementById('browse-trending-meta');
    if (!strip) return;
    var entries = (snap && snap.entries) || [];
    strip.innerHTML = '';
    if (entries.length === 0) {
      var empty = document.createElement('div');
      empty.className = 'text-muted text-sm';
      empty.textContent = I18n.t('browse.trending_empty');
      strip.appendChild(empty);
      return;
    }
    entries.slice(0, 12).forEach(function (entry) {
      var card = document.createElement('button');
      card.className = 'browse-trending-card';
      card.type = 'button';
      var name = document.createElement('div');
      name.className = 'browse-trending-name';
      name.textContent = _prettyRepoName(entry.repo_id);
      name.title = entry.repo_id;
      card.appendChild(name);
      var meta2 = document.createElement('div');
      meta2.className = 'browse-trending-meta';
      meta2.textContent = U.formatCount(entry.downloads || 0) + ' ' + I18n.t('browse.downloads_short');
      card.appendChild(meta2);
      if ((entry.task_tags || []).length > 0) {
        var tags = document.createElement('div');
        tags.className = 'browse-trending-tags';
        entry.task_tags.slice(0, 2).forEach(function (t) {
          var pill = document.createElement('span');
          pill.className = 'browse-trending-tag';
          var label = I18n.t('wishlist.task.' + t);
          pill.textContent = label === 'wishlist.task.' + t ? t : label;
          tags.appendChild(pill);
        });
        card.appendChild(tags);
      }
      card.addEventListener('click', function () {
        var input = document.getElementById('browse-search-input');
        if (input) input.value = entry.repo_id;
        _browseSearch();
      });
      strip.appendChild(card);
    });
    if (meta && snap.fetched_at) meta.textContent = U.timeAgo(snap.fetched_at * 1000);
  }

  // A purpose and a name are two ways to ask. A tile pressed with a name still in
  // the box, or a name searched with a tile still lit, filtered the one by the
  // other, which mostly left nothing.
  function _browseClearPurpose() {
    _browseState.tasks = [];
    document.querySelectorAll('.usecase-card').forEach(function (c) { c.classList.remove('active'); });
  }

  // Only the LATEST search may paint. A HuggingFace search can take seconds,
  // and with nothing tying a reply to its question, a slow "lla" landing after
  // "llama" replaced the newer results (the stale-response race React's docs
  // describe for fetching in effects; RxJS's `switchMap` drops the old one).
  var _browseSeq = 0;

  function _browseSearch() {
    var input = document.getElementById('browse-search-input');
    var query = (input && input.value || '').trim();
    _browseState.query = query;
    if (query) _browseClearPurpose();
    var section = document.getElementById('browse-results-section');
    var loading = document.getElementById('browse-loading');
    var list = document.getElementById('browse-results-list');
    var seq = ++_browseSeq;

    if (!query && _browseState.tasks.length === 0) {
      if (loading) loading.style.display = 'none';
      if (section) section.style.display = 'none';
      return;
    }
    if (loading) loading.style.display = '';
    if (section) section.style.display = 'none';

    var url = '/api/admin/hf/search?q=' + encodeURIComponent(query || '');
    if (_browseState.tasks.length > 0) {
      url += '&tasks=' + encodeURIComponent(_browseState.tasks.join(','));
    }
    App.authFetch(url).then(function (r) {
      // A refused request is not an empty result. `fetch` does not reject on
      // an HTTP error status, so a 502 (HuggingFace down or rate-limiting us)
      // or a 400 used to render as "no models match your search" — telling the
      // user to try different words for a problem no wording fixes. Throwing
      // hands it to the `.catch` below, which already says the right thing.
      // `_browseEnsureTrending` directly above got this same fix; it was not
      // carried the few lines down to here.
      if (!r.ok) throw new Error('search request failed: ' + r.status);
      return r.json();
    }).then(function (data) {
      if (seq !== _browseSeq) return;
      if (loading) loading.style.display = 'none';
      _renderBrowseResults(data);
    }).catch(function () {
      if (seq !== _browseSeq) return;
      if (loading) loading.style.display = 'none';
      var list2 = document.getElementById('browse-results-list');
      if (list2) list2.innerHTML = '<div class="browse-empty">' + U.escapeHtml(I18n.t('browse.error')) + '</div>';
      if (section) section.style.display = '';
    });
  }

  function _renderBrowseResults(data) {
    var section = document.getElementById('browse-results-section');
    var list = document.getElementById('browse-results-list');
    var title = document.getElementById('browse-results-title');
    var meta = document.getElementById('browse-results-meta');
    if (!list) return;
    list.innerHTML = '';

    var filtered = data || [];
    var totalRaw = filtered.length;
    if (_browseState.fitOnly) {
      // The same question the pill asks: a model the swarm holds only SOME
      // parts of passed this filter and then rendered as too large, with no
      // button — shown by the toggle that promises to hide exactly that.
      filtered = filtered.filter(function (r) {
        return r.fits_shard || r.fits_boomerang || !!r.swarm_model_id;
      });
    }

    if (section) section.style.display = '';
    if (title) title.textContent = _browseState.query
      ? I18n.t('browse.results_for', { q: _browseState.query })
      : I18n.t('browse.results_title');
    if (meta) {
      if (_browseState.fitOnly && filtered.length < totalRaw) {
        meta.textContent = I18n.t('browse.results_count_filtered', { hidden: totalRaw - filtered.length, total: totalRaw });
      } else {
        meta.textContent = I18n.t('browse.results_count', { count: filtered.length });
      }
    }

    if (filtered.length === 0) {
      var empty = document.createElement('div');
      empty.className = 'browse-empty';
      empty.textContent = _browseState.fitOnly && totalRaw > 0
        ? I18n.t('browse.results_none_fit')
        : I18n.t('browse.results_none');
      list.appendChild(empty);
      return;
    }

    filtered.forEach(function (repo) { list.appendChild(_renderBrowseRow(repo)); });
  }

  function _renderBrowseRow(repo) {
    var row = document.createElement('div');
    row.className = 'browse-result-row';
    if (_browseState.expanded === repo.repo_id) row.classList.add('expanded');

    var main = document.createElement('div');
    main.className = 'browse-result-main';
    var name = document.createElement('div');
    name.className = 'browse-result-name';
    name.textContent = _prettyRepoName(repo.repo_id);
    name.title = repo.repo_id;
    main.appendChild(name);
    var author = document.createElement('div');
    author.className = 'browse-result-author';
    author.textContent = _repoAuthor(repo.repo_id);
    main.appendChild(author);
    row.appendChild(main);

    var fit = _fitPill(repo);

    // Every row shows the model's own size. Where Download fetches one part
    // ("Host parts"), the part it keeps here follows it: the part's size alone
    // read as the model's — a 27B listed at 981 MB.
    var sizeEl = document.createElement('div');
    sizeEl.className = 'browse-result-size';
    var recommended = _browseVariant(repo, null);
    var modelBytes = (recommended && recommended.size_bytes) || 0;
    var partBytes = fit.key === 'host' ? (repo.est_shard_size || 0) : 0;
    if (modelBytes && partBytes) {
      sizeEl.textContent = I18n.t('browse.size_part_here', { size: U.formatBytes(modelBytes), part: U.formatBytes(partBytes) });
    } else {
      var sizeBytes = modelBytes || partBytes;
      sizeEl.textContent = sizeBytes ? U.formatBytes(sizeBytes) : '—';
    }
    row.appendChild(sizeEl);
    var pill = document.createElement('span');
    pill.className = 'browse-fit-pill browse-fit-pill-' + fit.key;
    pill.textContent = fit.text;
    row.appendChild(pill);

    // A model too large for the whole swarm gets NO action. It used to offer
    // "+ Wishlist", whose click showed "Added … to the wishlist" and did
    // nothing at all — there is no way to add to the wishlist, which is
    // computed from what the swarm asks for. The row's own pill already says
    // why nothing can be done here. The same for a model that is not a chat
    // model, or one with no file a computer could take.
    if (fit.key !== 'too-large' && fit.key !== 'not-chat' && fit.key !== 'cannot-host') {
      var actionBtn = document.createElement('button');
      actionBtn.type = 'button';
      actionBtn.className = 'browse-result-action';
      if (fit.key === 'already') {
        actionBtn.textContent = I18n.t('browse.action_hosting');
        actionBtn.classList.add('browse-result-action-disabled');
        actionBtn.disabled = true;
      } else if (fit.key === 'swarm') {
        // This computer cannot hold even one part, so Download fetched parts
        // it could never run; the swarm can run the whole model, so the thing
        // to offer is using it.
        actionBtn.textContent = I18n.t('browse.action_chat');
        actionBtn.classList.add('browse-result-action-primary');
      } else {
        actionBtn.textContent = I18n.t('browse.action_download');
        actionBtn.classList.add('browse-result-action-primary');
      }
      actionBtn.addEventListener('click', function (e) {
        e.stopPropagation();
        if (actionBtn.disabled) return;
        if (fit.key === 'swarm') {
          App.models.chatWith(repo.swarm_model_id);
          return;
        }
        // The variant the user chose in the size dropdown, if they opened it —
        // this read only the recommended one, so the dropdown did nothing.
        var chosen = row.querySelector('.browse-quant-row select');
        _browseDownload(repo, _browseVariant(repo, chosen ? chosen.value : null));
      });
      row.appendChild(actionBtn);
    }

    // Expandable detail
    var detail = document.createElement('div');
    detail.className = 'browse-result-detail';

    var stats = document.createElement('div');
    stats.className = 'browse-result-stats';
    if (repo.downloads) {
      var s = document.createElement('span');
      s.textContent = repo.downloads.toLocaleString(U.uiLocale()) + ' ' + I18n.t('browse.downloads_short');
      stats.appendChild(s);
    }
    if (repo.likes) {
      var s2 = document.createElement('span');
      s2.textContent = '♥ ' + repo.likes.toLocaleString(U.uiLocale());
      stats.appendChild(s2);
    }
    if (repo.network_replicas) {
      var s3 = document.createElement('span');
      s3.textContent = I18n.t('browse.network_replicas', { n: repo.network_replicas });
      stats.appendChild(s3);
    }
    (repo.task_tags || []).forEach(function (t) {
      var pillT = document.createElement('span');
      pillT.className = 'browse-trending-tag';
      var label = I18n.t('wishlist.task.' + t);
      pillT.textContent = label === 'wishlist.task.' + t ? t : label;
      stats.appendChild(pillT);
    });
    detail.appendChild(stats);

    var variants = repo.variants || [];
    if (variants.length > 1) {
      var quantRow = document.createElement('div');
      quantRow.className = 'browse-quant-row';
      var lbl = document.createElement('span');
      lbl.className = 'text-muted';
      lbl.textContent = I18n.t('browse.quant_label');
      quantRow.appendChild(lbl);
      var sel = document.createElement('select');
      sel.dataset.repoId = repo.repo_id;
      variants.forEach(function (v) {
        var opt = document.createElement('option');
        opt.value = v.filename;
        var label = v.quant + (v.size_bytes ? ' — ' + U.formatBytes(v.size_bytes) : '');
        // By file name: two files can carry one quantization (one in a folder).
        if (v.filename === repo.recommended_filename) {
          label += ' ' + I18n.t('models.hf_recommended');
          opt.selected = true;
        }
        if (v.cannot_host) {
          label += ' ' + I18n.t('browse.cannot_host.' + v.cannot_host);
          opt.disabled = true;
        }
        opt.textContent = label;
        sel.appendChild(opt);
      });
      quantRow.appendChild(sel);
      detail.appendChild(quantRow);
    }
    row.appendChild(detail);

    row.addEventListener('click', function () {
      _browseState.expanded = _browseState.expanded === repo.repo_id ? null : repo.repo_id;
      row.classList.toggle('expanded');
    });

    return row;
  }

  // The variant a download is for: the one with this filename, else the
  // recommended one, else the first a computer could take — never a file the
  // daemon marked `cannot_host` (it used to fall back to the first file).
  function _browseVariant(repo, filename) {
    var variants = (repo.variants || []).filter(function (v) { return !v.cannot_host; });
    return variants.find(function (v) { return filename && v.filename === filename; }) ||
      variants.find(function (v) { return v.filename === repo.recommended_filename; }) ||
      variants[0] || null;
  }

  function _browseDownload(repo, variant) {
    if (!App.hf || !App.hf.downloadShards) return;
    var filename = variant ? variant.filename : null;
    if (!filename) {
      App.notifications && App.notifications.showToast &&
        App.notifications.showToast(I18n.t('browse.error_no_variant'), 'error');
      return;
    }
    // Every part when this file fits here — someone who clicks Download on a
    // model marked "Runs locally" wants to chat with it, and a share cannot
    // answer anything alone. Otherwise one share, which is what "Host parts"
    // offers. This request named neither until 2026-09-23, so the server
    // refused every click (400 "shards array is required").
    //
    // An unknown budget counts as fitting, the same rule the search applies.
    var budget = repo.memory_budget_bytes;
    var whole = !budget || !variant.size_bytes || variant.size_bytes < budget;
    _toastDownload(App.hf.downloadShards({
      repo_id: repo.repo_id,
      filename: filename,
      all_shards: whole,
      peer_fair_share: !whole,
    }), _prettyRepoName(repo.repo_id));
  }

  // Say how a download request went: "started" naming the model, the node's
  // own refusal, or a plain failure. `onFail` runs on either failure (a button
  // re-enables itself there). Each caller writes its request out in full, as
  // `every_shard_download_request_names_its_work` requires.
  function _toastDownload(request, name, onFail) {
    function toast(text, level) {
      if (App.notifications && App.notifications.showToast) App.notifications.showToast(text, level);
    }
    request.then(function (result) {
      if (result.ok) {
        toast(I18n.t('browse.download_started', { name: name }), 'success');
      } else {
        toast(result.errorMsg || I18n.t('browse.download_failed'), 'error');
        if (onFail) onFail();
      }
    }).catch(function () {
      toast(I18n.t('browse.download_failed'), 'error');
      if (onFail) onFail();
    });
  }

  function _browseBind() {
    var input = document.getElementById('browse-search-input');
    if (input) {
      var debounce;
      input.addEventListener('input', function () {
        clearTimeout(debounce);
        debounce = setTimeout(_browseSearch, 400);
      });
      input.addEventListener('keydown', function (e) {
        if (e.key === 'Enter') { e.preventDefault(); _browseSearch(); }
      });
    }
    var fitToggle = document.getElementById('browse-fit-only');
    if (fitToggle) {
      fitToggle.addEventListener('change', function () {
        _browseState.fitOnly = fitToggle.checked;
        _browseSearch();
      });
    }
    document.querySelectorAll('.usecase-card').forEach(function (card) {
      card.addEventListener('click', function () {
        var uc = card.dataset.usecase;
        var alreadyActive = card.classList.contains('active');
        _browseClearPurpose();
        if (!alreadyActive) {
          card.classList.add('active');
          _browseState.tasks = [uc];
          var box = document.getElementById('browse-search-input');
          if (box) box.value = '';
        }
        _browseSearch();
      });
    });
  }

  // -------------------------------------------------------------------------
  // Performance subtab — recent request routes + per-peer serving performance.
  //
  // Reads GET /api/admin/performance, which is the JSON sibling of the plain-text
  // /api/admin/diagnostics. Everything here comes from one RequestTrace per
  // request (see src/inference/trace.rs), the same record that feeds the response
  // headers, the DIAG completion line and the Prometheus histograms.
  // -------------------------------------------------------------------------

  function _fmtMs(v) {
    if (v === null || v === undefined) return '—';
    return v >= 1000 ? U.formatDecimal(v / 1000, 1) + 's' : Math.round(v) + 'ms';
  }

  function _routeBadge(route) {
    // Colour tracks "how far did this go": local is free and instant, relayed
    // is the slowest path we have.
    var cls = { local: 'ok', split: 'ok', distributed: 'info', relayed: 'warning', cloud: 'info' }[route] || 'info';
    // The chat status line's words for the same five routes; a route this
    // build has no words for shows as the API names it.
    var key = 'chat.status.route_' + route;
    var label = I18n.t(key);
    return '<span class="badge badge-' + cls + '">' + U.escapeHtml(label !== key ? label : String(route)) + '</span>';
  }

  function _renderPerformance(data) {
    var el = document.getElementById('perf-content');
    if (!el) return;
    el.innerHTML = _performanceHtml(data);
    // Its list of finished work comes from the Dashboard panel's own source.
    App.serving.refresh();
  }

  // Which model each computer last helped with, and when, from the answers this
  // computer still remembers: { short id: { model, at } }.
  function _lastHelp(recent) {
    var last = {};
    recent.forEach(function (t) {
      (t.segments || []).forEach(function (s) {
        var id = (s.node_id || '').slice(0, 8);
        if (s.is_local || !id || (last[id] && last[id].at >= t.finished_at_ms)) return;
        last[id] = { model: t.model, at: t.finished_at_ms };
      });
    });
    return last;
  }

  function _performanceHtml(data) {
    var html = '';

    // What this node has contributed. Distinct from everything below, which is
    // about requests this node made.
    var served = data.served || {};
    // The same work since this computer FIRST started (#226). `served` restarts
    // with the daemon — about daily, with auto-update — so on its own it told
    // an owner whose node had served for weeks that it had never served at all.
    var life = data.served_lifetime || {};
    var lifeLine = '';
    if (life.segments && life.since) {
      lifeLine = I18n.t('perf.served_lifetime', {
        date: new Date(life.since).toLocaleDateString(U.uiLocale()),
        tokens: (life.tokens || 0).toLocaleString(U.uiLocale()),
        requests: (life.requests || 0).toLocaleString(U.uiLocale()),
      });
    }
    html += '<h3 class="text-sm mb-1">' + I18n.t('perf.served_title') + '</h3>';
    if (!served.segments) {
      html += '<div class="text-muted text-sm ' + (lifeLine ? 'mb-1' : 'mb-3') + '">'
        + I18n.t(lifeLine ? 'perf.served_none_this_run' : 'perf.served_none') + '</div>';
    } else {
      // Lead with what a person actually wants to know — how much work, how
      // fast — and keep the engine-room figures below it, labelled. The old
      // single line was "135 segments · 4868 layers · 1089.6s compute · 223.8
      // ms per layer", which prompted an operator to ask us what tokens per
      // second his machine was managing: the number was not on his screen, and
      // ms-per-layer cannot be used to work it out (a whole prompt and a single
      // token each count as one segment).
      //
      // The figures are TOKENS, not words, and the unit is the one the Recent
      // table three sections below already prints. This block used to say
      // "words" and "words per second" — plain language bought at the price of
      // being wrong (a token is about three-quarters of a word), and it left
      // one panel quoting two different units for the same quantity. A user
      // asked for tok/s; the gloss under the strip is where the plain-language
      // explanation belongs, so the number itself can stay comparable with
      // every other tokens-per-second figure they will see.
      var cards = [
        ['green', '&#9650;', (served.tokens || 0).toLocaleString(U.uiLocale()), I18n.t('perf.served_tokens_label')],
      ];
      if (served.tokens_per_sec) {
        cards.push(['purple', '&#9889;', U.formatDecimal(served.tokens_per_sec, 1), I18n.t('compare.tok_per_sec')]);
      }
      cards.push(['orange', '&#9203;', U.formatDecimal((served.compute_secs || 0) / 60, 1), I18n.t('perf.served_minutes_label')]);
      // These restart with the daemon, about daily; the line below them does not.
      if (served.since) {
        html += '<div class="text-muted text-sm mb-1">' + U.escapeHtml(I18n.t('perf.served_since', {
          date: new Date(served.since).toLocaleString(U.uiLocale(), { dateStyle: 'medium', timeStyle: 'short' }),
        })) + '</div>';
      }
      html += '<div class="stat-strip mb-2">' + cards.map(function (c) {
        return '<div class="stat-card">'
          + '<div class="stat-icon ' + c[0] + '">' + c[1] + '</div>'
          + '<div class="stat-body">'
          + '<div><span class="stat-value">' + U.escapeHtml(c[2]) + '</span></div>'
          + '<div class="stat-label">' + U.escapeHtml(c[3]) + '</div>'
          + '</div></div>';
      }).join('') + '</div>';
      html += '<div class="text-muted text-sm mb-1">' + I18n.t('perf.served_gloss') + ' '
        + I18n.t('perf.served_speed_note') + '</div>';
      html += '<div class="text-muted text-sm mb-3">' + I18n.t('perf.served_detail', {
        segments: served.segments,
        layers: served.layers,
        per_layer: served.ms_per_layer ? U.formatDecimal(served.ms_per_layer, 1) : '—',
      }) + '</div>';
    }
    if (lifeLine) {
      html += '<div class="text-muted text-sm mb-3">' + U.escapeHtml(lifeLine) + '</div>';
    }
    // The jobs behind those totals (serving.js fills it, and keeps it current).
    html += '<h3 class="text-sm mb-1">' + I18n.t('serving.recent_title') + '</h3>'
      + '<div class="serving-list serving-recent mb-3" id="serving-recent"></div>';

    // Peers, slowest first — the reason to open this panel is to find the drag.
    html += '<h3 class="text-sm mb-1">' + I18n.t('perf.peers_title') + '</h3>';
    var peers = data.peers || [];
    var lastHelp = _lastHelp(data.recent || []);
    if (!peers.length) {
      html += '<div class="text-muted text-sm mb-3">' + I18n.t('perf.peers_none') + '</div>';
    } else {
      html += '<div class="table-wrap mb-3"><table class="table table-sm"><thead><tr>'
        + '<th>' + I18n.t('perf.th_peer') + '</th>'
        + '<th>' + I18n.t('perf.th_last_model') + '</th>'
        + '<th>' + I18n.t('perf.th_last_used') + '</th>'
        + '<th>' + I18n.t('perf.th_rtt') + '</th>'
        + '<th>' + I18n.t('perf.th_per_layer') + '</th>'
        + '<th>' + I18n.t('perf.th_latency') + '</th>'
        + '<th>' + I18n.t('perf.th_samples') + '</th>'
        + '<th>' + I18n.t('perf.th_region') + '</th>'
        + '</tr></thead><tbody>';
      peers.forEach(function (p) {
        // 8 characters, as the activity feed and peer list already show. This
        // table was the only surface printing 16 and it read as a machine dump.
        var id = (p.node_id || '').slice(0, 8);
        var help = lastHelp[id];
        html += '<tr><td><code>' + U.escapeHtml(id) + '</code></td>'
          + '<td>' + (help ? U.escapeHtml(U.formatModelDisplayName(help.model)) : '—') + '</td>'
          + '<td>' + (help ? U.escapeHtml(U.timeAgo(help.at)) : '—') + '</td>'
          + '<td>' + (p.rtt_ms != null ? _fmtMs(p.rtt_ms) : '—') + '</td>'
          + '<td>' + (p.ms_per_layer != null ? U.formatDecimal(p.ms_per_layer, 1) : '—') + '</td>'
          + '<td>' + (p.ewma_ms != null ? _fmtMs(p.ewma_ms) : '—') + '</td>'
          + '<td>' + (p.samples || 0) + '</td>'
          + '<td>' + U.escapeHtml(p.region || '—') + '</td></tr>';
      });
      html += '</tbody></table></div>';
    }

    // Recent requests, newest first.
    html += '<h3 class="text-sm mb-1">' + I18n.t('perf.recent_title') + '</h3>';
    var recent = data.recent || [];
    if (!recent.length) {
      return html + '<div class="text-muted text-sm">' + I18n.t('perf.recent_none') + '</div>';
    }
    html += '<table class="table table-sm"><tbody>';
    recent.forEach(function (t) {
      var rate = t.tok_per_sec ? U.formatDecimal(t.tok_per_sec, 1) + ' ' + I18n.t('compare.tok_per_sec') : '';
      html += '<tr><td>' + _routeBadge(t.route) + '</td>'
        + '<td><span class="text-sm">' + U.escapeHtml(U.formatModelDisplayName(t.model || '')) + '</span></td>'
        + '<td class="text-sm text-muted">' + U.escapeHtml(U.timeAgo(t.finished_at_ms)) + '</td>'
        + '<td class="text-sm">' + _fmtMs(t.total_ms) + '</td>'
        + '<td class="text-sm text-muted">' + (t.ttft_ms != null ? I18n.t('perf.ttft_label', { value: _fmtMs(t.ttft_ms) }) : '') + '</td>'
        + '<td class="text-sm text-muted">' + rate + '</td>'
        // `Outcome::Error` serialises as {"error": "<SwarmError variant>"}, and
        // the variant name is the useful half — it says which subsystem failed.
        + '<td class="text-sm">' + (t.outcome === 'ok' ? ''
          : '<span class="badge badge-warning">'
            + U.escapeHtml(t.outcome && t.outcome.error ? t.outcome.error : String(t.outcome))
            + '</span>') + '</td>'
        + '</tr>';
      // Per-segment breakdown only where the work actually left this machine.
      if ((t.segments || []).some(function (s) { return !s.is_local; })) {
        t.segments.forEach(function (s) {
          html += '<tr class="text-muted text-sm"><td></td><td colspan="6">'
            + '#' + (s.index + 1) + ' · '
            + (s.is_local ? I18n.t('perf.seg_local') : '<code>' + U.escapeHtml((s.node_id || '').slice(0, 8)) + '</code>')
            + ' · L' + s.layer_start + '–' + s.layer_end
            + (s.elapsed_ms != null ? ' · ' + _fmtMs(s.elapsed_ms) : '')
            + (s.region ? ' · ' + U.escapeHtml(s.region) : '')
            + '</td></tr>';
        });
      }
    });
    return html + '</tbody></table>';
  }

  // A refusal (a 401, a node starting up) is "could not load", never an error
  // body rendered as a node that has served nothing.
  function _loadPerformance() {
    _restFetch('/api/admin/performance', _renderPerformance, function () {
      var el = document.getElementById('perf-content');
      if (el) el.innerHTML = '<div class="text-muted">' + U.escapeHtml(I18n.t('perf.load_failed')) + '</div>';
    });
  }

  App.swarmTab = {
    /** Called from notifications.js whenever a stats_update WS frame arrives. */
    onStats: function (data) {
      if (data && data.wishlist) _renderWishlist(data.wishlist);
      if (data && data.swarm_capacity) _renderRunning(data.swarm_capacity);
      if (data && data.quant_recommendations) _renderQuantTips(data.quant_recommendations);
      if (data && data.foreign_pool_catalog) _renderForeignPoolCatalog(data.foreign_pool_catalog);
      // Keep the inline browser's "★ You host this" pill accurate. Cheap —
      // a few Set operations per WS frame.
      _refreshLocalHfRepos();
    },

    /** Called from init.js after the tab buttons render. */
    bind: function () {
      // Subtab switching
      document.querySelectorAll('.swarm-subtab').forEach(function (b) {
        b.addEventListener('click', function () {
          _switchSubtab(b.dataset.swarmSubtab);
        });
      });
      // Inline browser bindings (Search HuggingFace subtab)
      _browseBind();
      _refreshFromRest();
    },

    /** Called when the user switches to the Models tab. */
    onShow: function () {
      _refreshFromRest();
    },

    /** Switch directly to the Performance subtab (the Dashboard's "Recent
     *  work" button). */
    openPerformance: function () {
      App.ui.switchTab('swarm');
      _switchSubtab('performance');
    },

    /** Switch directly to the Search subtab, focus the search box, and
     *  optionally seed it with a query. Used by the "+ Find model" header
     *  button and by `wishlist → Help host` CTAs. */
    openSearch: function (query) {
      App.ui.switchTab('swarm');
      _switchSubtab('search');
      var input = document.getElementById('browse-search-input');
      if (input) {
        if (query) { input.value = query; _browseState.query = query; _browseSearch(); }
        setTimeout(function () { input.focus(); }, 50);
      }
    },
  };

  // `onFail` is optional and exists for the one view whose container is not
  // empty before the fetch lands. Silently doing nothing is right when the
  // panel would just stay blank; it is wrong when the panel is holding a
  // placeholder, because the placeholder then becomes the permanent answer.
  function _restFetch(url, renderFn, onFail) {
    App.authFetch(url).then(function (r) {
      return r.ok ? r.json() : null;
    }).then(function (data) {
      if (data) renderFn(data);
      else if (onFail) onFail();
    }).catch(function () { if (onFail) onFail(); });
  }

  function _refreshFromRest() {
    if (!App.authFetch) return;
    _restFetch('/api/admin/wishlist', _renderWishlist);
    _restFetch('/api/admin/swarm/capacity', _renderRunning);
    // The one view that starts with words in it, so the one that needs to be
    // told when the fetch did not arrive — see `_capacityPlanUnavailable`.
    _restFetch('/api/admin/swarm/capacity-plan', _renderCapacityPlan, _capacityPlanUnavailable);
    _restFetch('/api/admin/quant-recommendations', _renderQuantTips);
    _restFetch('/api/admin/foreign-pool-catalog', _renderForeignPoolCatalog);
  }

  // R113: render the Capacity Plan / What-If view. Three baked scenarios
  // (small / medium / large) + a headline_target. Educational copy:
  // "if N more contributors joined with X GB each, you'd unlock Y" —
  // makes the contribution → capability link tangible for non-technical
  // users.
  // **The placeholder this replaces said the feature was "being prepared in a
  // follow-up update".** It shipped in R113 and the string stayed, sitting in
  // the container as the initial content — so any request that failed, or a
  // page opened before the node answered, told the user a built feature did
  // not exist yet. `_restFetch` swallowed both the non-OK response and the
  // thrown error, so nothing ever replaced it.
  function _capacityPlanUnavailable() {
    var container = document.getElementById('capacity-plan-content');
    if (!container) return;
    container.innerHTML = '<div class="text-muted text-sm">'
      + U.escapeHtml(I18n.t('swarm.capacity_failed')) + '</div>';
  }

  function _renderCapacityPlan(plan) {
    var container = document.getElementById('capacity-plan-content');
    if (!container) return;
    container.innerHTML = '';

    if (plan.headline_target) {
      var t = plan.headline_target;
      var hero = document.createElement('div');
      hero.className = 'capacity-plan-hero';
      hero.innerHTML =
        '<div class="capacity-plan-hero-icon">&#127919;</div>' +
        '<div class="capacity-plan-hero-body">' +
        '<div class="capacity-plan-hero-title">' +
        I18n.t('capacity_plan.hero_title', { name: U.escapeHtml(t.display_name) }) +
        '</div>' +
        '<div class="capacity-plan-hero-msg">' +
        I18n.t('capacity_plan.hero_msg', {
          contributors: t.contributors_needed,
          shortfall: U.formatSize(t.vram_shortfall_mb),
        }) +
        '</div>' +
        '</div>';
      container.appendChild(hero);
    }

    var grid = document.createElement('div');
    grid.className = 'capacity-plan-grid';
    (plan.scenarios || []).forEach(function (sc) {
      var card = document.createElement('div');
      card.className = 'capacity-plan-card' + (sc.unlocks_anything ? ' capacity-plan-card-active' : '');

      var title = document.createElement('div');
      title.className = 'capacity-plan-card-title';
      title.textContent = I18n.t('capacity_plan.scenario_' + sc.label);
      card.appendChild(title);

      var sub = document.createElement('div');
      sub.className = 'capacity-plan-card-sub text-muted text-2xs';
      sub.textContent = I18n.t('capacity_plan.scenario_sub', {
        nodes: sc.added_nodes,
        gb: sc.vram_gb_per_node,
      });
      card.appendChild(sub);

      var projected = document.createElement('div');
      projected.className = 'capacity-plan-projected';
      projected.innerHTML =
        '<span class="text-muted">' + I18n.t('capacity_plan.projected_total') +
        '</span> <strong>' + U.formatSize(sc.projected_total_vram_mb) + '</strong>';
      card.appendChild(projected);

      if (sc.unlocks_anything && sc.newly_unlocked.length > 0) {
        var unlockTitle = document.createElement('div');
        unlockTitle.className = 'capacity-plan-unlocks-title text-2xs mt-1';
        unlockTitle.textContent = I18n.t('capacity_plan.unlocks');
        card.appendChild(unlockTitle);
        var ul = document.createElement('ul');
        ul.className = 'capacity-plan-unlocks-list';
        sc.newly_unlocked.forEach(function (m) {
          var li = document.createElement('li');
          li.textContent = m.size_mb > 0
            ? m.display_name + ' (' + U.formatSize(m.size_mb) + ')'
            : m.display_name;
          ul.appendChild(li);
        });
        card.appendChild(ul);
      } else {
        var none = document.createElement('div');
        none.className = 'capacity-plan-no-unlock text-muted text-2xs mt-1';
        none.textContent = I18n.t('capacity_plan.no_new_unlock');
        card.appendChild(none);
      }
      grid.appendChild(card);
    });
    container.appendChild(grid);
  }
})();
