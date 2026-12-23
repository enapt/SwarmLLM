'use strict';

// ============================================================================
// SwarmLLM — Data Store & Auth
// Single fetch point, in-flight deduplication, shared cache, authFetch
// ============================================================================

(function() {
  // --- Authenticated fetch with timeout ---
  var DEFAULT_TIMEOUT_MS = 30000;

  async function authFetch(url, opts) {
    // Ensure the key bootstrap has run — do NOT merely check whether something
    // else already started it. See App.settings.ensureApiKey.
    if (!App.settings._apiKeyFull && App.settings.ensureApiKey) {
      try { await App.settings.ensureApiKey(); } catch (e) { /* fall through unauthenticated */ }
    }
    opts = opts || {};
    opts.headers = opts.headers || {};
    if (App.settings._apiKeyFull && !opts.headers['Authorization']) {
      opts.headers['Authorization'] = 'Bearer ' + App.settings._apiKeyFull;
    }
    var timeoutMs = opts._timeout !== undefined ? opts._timeout : DEFAULT_TIMEOUT_MS;
    delete opts._timeout;
    if (timeoutMs > 0 && typeof AbortController !== 'undefined' && !opts.signal) {
      var controller = new AbortController();
      opts.signal = controller.signal;
      var timer = setTimeout(function() { controller.abort(); }, timeoutMs);
      try {
        var resp = await fetch(url, opts);
        clearTimeout(timer);
        return resp;
      } catch (e) {
        clearTimeout(timer);
        if (e.name === 'AbortError') {
          var timedOut = new Error(typeof I18n !== 'undefined' ? I18n.t('errors.request_timeout') : 'Request timed out');
          timedOut.name = 'TimeoutError';  // `U.failureText` reads the name
          throw timedOut;
        }
        throw e;
      }
    }
    return fetch(url, opts);
  }

  // --- Data Store ---
  var _inFlight = {};
  var cache = {
    models: [],
    cloudModels: [],
    stats: null,
    config: null,
    peers: [],
    providers: null,
  };

  function dedupe(key, fn) {
    if (_inFlight[key]) return _inFlight[key];
    _inFlight[key] = Promise.resolve().then(fn).finally(function() {
      delete _inFlight[key];
    });
    return _inFlight[key];
  }

  function invalidateDedup(key) {
    delete _inFlight[key];
  }

  // Did the most recent load of each kind actually reach the daemon?
  //
  // Every helper below returned its empty default ([] / null) for BOTH "the
  // daemon says there is nothing" and "we could not ask the daemon" — and
  // `fetch` does not throw on an HTTP error status, so a 401 from a rotated
  // API key, a 500, or a 503 fell straight through the `if (r.ok)` with no
  // signal at all. Callers then rendered the ordinary empty state: a
  // fully-configured node was shown the first-run onboarding screen, and
  // `models.js` called `updateChatAvailability(false)`, which DISABLES chat.
  //
  // This is the single data-fetch choke point every component is told to use
  // (`.claude/rules/arch-frontend.md` § "Frontend Data Fetching"), so recording
  // it here is what lets any of them tell the difference.
  // `null` = not attempted yet, `true` = the daemon answered, `false` = it did
  // not, for whatever reason.
  var _reached = {};

  function loadReachedDaemon(key) {
    return _reached[key] !== false;
  }

  // One fetch, one recorded outcome. Returns the parsed body, or null.
  async function fetchRecorded(key, url) {
    try {
      var r = await authFetch(url);
      if (r.ok) {
        _reached[key] = true;
        return await r.json();
      }
      // The request completed and the daemon refused it. This is the case a
      // bare `if (r.ok)` swallowed silently.
      _reached[key] = false;
      return null;
    } catch (e) {
      _reached[key] = false;
      return null;
    }
  }

  // A failed fetch must not DESTROY the last good value.
  //
  // `cache.*` is read directly by a dozen components — the header status strip,
  // the swarm tab, the network map, the encryption toggle, the model-name
  // helpers — as their source of truth between loads. Assigning the result of a
  // failed fetch turned one transient 401 or 500 into "0 peers, no models" for
  // all of them at once, and the WebSocket tick is merged INTO `cache.stats`, so
  // a nulled cache also dropped every field that tick does not carry.
  //
  // `remember` is the cache's ONE writer, and it writes only a value the daemon
  // delivered (guard `a_failed_fetch_never_overwrites_the_frontend_cache`).
  function remember(key, value) {
    if (loadReachedDaemon(key)) cache[key] = value;
  }

  // And a failed load answers with the last good value, never an empty one.
  //
  // The `load*` helpers used to return what the fetch produced and leave every
  // caller to tell "nothing here" from "could not ask"; the ones that did not
  // (#69: the compare list, the provider badges, the header strip, a model list
  // half of which had failed) each told the reader there was nothing. They
  // return the cache instead — TanStack Query's refetch-error result: the data
  // stays the last value that resolved, and the failure is reported beside it,
  // here by `loadReachedDaemon`, which a caller asks when it has nothing to show.
  function loadModels() {
    return dedupe('models', async function() {
      var models = await fetchRecorded('models', '/api/admin/models');
      var d = await fetchRecorded('cloudModels', '/api/admin/provider-models');
      remember('models', models || []);
      remember('cloudModels', (d && d.models) || []);
      return { models: cache.models, cloudModels: cache.cloudModels };
    });
  }

  function loadStats() {
    return dedupe('stats', async function() {
      var stats = await fetchRecorded('stats', '/api/admin/stats');
      var config = await loadConfig();
      remember('stats', stats);
      return { stats: cache.stats, config: config };
    });
  }

  function loadPeers() {
    return dedupe('peers', async function() {
      remember('peers', await fetchRecorded('peers', '/api/admin/peers') || []);
      return cache.peers;
    });
  }

  function loadConfig() {
    return dedupe('config', async function() {
      remember('config', await fetchRecorded('config', '/api/admin/config'));
      return cache.config;
    });
  }

  function loadProviders() {
    return dedupe('providers', async function() {
      remember('providers', await fetchRecorded('providers', '/api/admin/providers'));
      return cache.providers;
    });
  }

  // The WebSocket is the daemon answering too. A value it pushes is recorded
  // like a load that reached the daemon, so `loadReachedDaemon` never goes on
  // reporting a failed load the push has since contradicted: the peer list said
  // "couldn't reach SwarmLLM" over a list the WebSocket had just delivered
  // (#69). `merge` folds a partial tick into what is held.
  function acceptPushed(key, value, merge) {
    _reached[key] = true;
    remember(key, merge ? Object.assign({}, cache[key], value) : value);
    return cache[key];
  }

  // Dedup pipeline-plan fetches across the dashboard pipeline overlay and
  // network-map's region path renderer — both expand on initial load and
  // would otherwise issue duplicate /pipeline-plan requests for the same
  // model. No long-lived cache (the plan changes when peers join/leave).
  function loadPipelinePlan(modelId) {
    if (!modelId) return Promise.resolve(null);
    return dedupe('pipelinePlan:' + modelId, async function() {
      try {
        var r = await authFetch(App.utils.modelApiUrl(modelId, 'pipeline-plan'));
        if (r.ok) return await r.json();
      } catch (e) {}
      return null;
    });
  }

  // What a request sent now would meet, by model id: `refused` (the error) or
  // `about_tok_per_sec`; `startWith` is the model for a reader who picked none.
  // Kept a minute: the daemon plans every model to answer.
  var _outlook = { at: 0, models: {}, startWith: null };
  function loadOutlook() {
    // Nothing planned yet (a new computer's first seconds): asked again soon.
    var keptFor = Object.keys(_outlook.models).length ? 60000 : 5000;
    if (Date.now() - _outlook.at < keptFor) return Promise.resolve(_outlook);
    return dedupe('outlook', async function() {
      try {
        var r = await authFetch('/api/admin/models/outlook');
        if (r.ok) {
          var said = await r.json();
          _outlook = { at: Date.now(), models: said.models || {}, startWith: said.start_with || null };
        }
      } catch (e) {}
      return _outlook;
    });
  }

  // In-flight dedup only (no long-lived cache): three components can request
  // this concurrently on page load — the header strip, the dashboard panel,
  // and settings — but we want a single `claude --version` subprocess call.
  function loadClaudeSubStatus() {
    return dedupe('claudeSubStatus', async function() {
      try {
        var r = await authFetch('/api/admin/claude-subscription/status');
        if (r && r.ok) return await r.json();
      } catch (e) {}
      return null;
    });
  }

  App.authFetch = authFetch;
  App.data = {
    loadModels: loadModels,
    loadStats: loadStats,
    loadConfig: loadConfig,
    loadPeers: loadPeers,
    loadProviders: loadProviders,
    loadPipelinePlan: loadPipelinePlan,
    loadOutlook: loadOutlook,
    loadClaudeSubStatus: loadClaudeSubStatus,
    invalidateDedup: invalidateDedup,
    loadReachedDaemon: loadReachedDaemon,
    acceptPushed: acceptPushed,
    cache: cache,
  };
})();
