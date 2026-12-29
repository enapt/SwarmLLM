'use strict';

// ============================================================================
// SwarmLLM — Application State & Configuration
// Global namespace + shared mutable state + constants + theme
// ============================================================================

window.App = {
  // --- Shared mutable state ---
  state: {
    ws: null,
    wsWasConnected: false,
    wsBannerTimer: null,
    pollTimers: [],
    statHistory: { peers: [], requests: [], served: [], forwards: [], active: [] },
    _expandedModels: {},
    activeAcquisitions: {},
    _swarmModelSort: 'problems', // initialized below after App is defined, using App.MODEL_SORT_KEY
    _shardView: 'list', // initialized below after App is defined, using App.SHARD_VIEW_KEY
    isStreaming: false,
    // Replies in flight, keyed by session id — see `chat._beginStreaming`.
    // The Send/Stop buttons and the AbortController used to be page-level
    // while the chats sharing them are not (report #015).
    streaming: {},
    // Whether the chat view should follow new tokens. Flipped by the reader's
    // own scrolling — see App.chat._bindScrollTracking.
    chatStickToBottom: true,
    currentModel: '',
    currentSessionId: null,
    sessions: {},
    activeTab: (function() {
      var p = window.location.pathname;
      if (p === '/chat' || p.startsWith('/chat/')) return 'chat';
      // The leaderboard is a panel of the Network view now, not a destination.
      // Its old URL still resolves — it is in people's history and bookmarks,
      // and landing on the dashboard instead would look like the page was
      // removed.
      if (p === '/admin/leaderboard') return 'network-map';
      if (p === '/admin/network') return 'network-map';
      if (p === '/admin/compare') return 'compare';
      if (p === '/admin/responses') return 'responses';
      if (p === '/admin/devices') return 'devices';
      if (p === '/admin/swarm') return 'swarm';
      return 'dashboard';
    })(),
    providerHealth: {},
    healthTimer: null,
    modelStatus: {},
    _modelStatusPending: {},
    pendingImages: [],
    _modelDropdownData: [],
    // The model a reader who picked none was given (`models.startWithTheBest`).
    _startWith: null,
    // False while that was a guess: a new computer cannot plan yet.
    _startWithSettled: false,
    metadataCache: {},
    inputEl: null,
  },

  // --- Storage keys (single source of truth for all storage key strings) ---
  // localStorage keys
  SESSIONS_KEY: 'swarmllm_sessions',
  ACTIVE_SESSION_KEY: 'swarmllm_active_session',
  SETUP_DONE_KEY: 'swarmllm_setup_done',
  // API key the user pasted in by hand, for dashboards the daemon won't hand a
  // key to automatically (see App.utils.clientTrust). Per-origin so a browser
  // used against several nodes doesn't send one node's key to another.
  MANUAL_KEY_KEY: 'swarmllm_manual_api_key',
  SETUP_SKIPPED_KEY: 'swarmllm_setup_skipped',
  SETUP_CHIP_DISMISSED_KEY: 'swarmllm_setup_chip_dismissed',
  // The owner has been asked whether SwarmLLM starts with this computer.
  START_ASKED_KEY: 'swarmllm_start_asked',
  WELCOME_SEEN_KEY: 'swarmllm_welcome_seen',
  // Show the per-computer breakdown while a reply is being worked on. Off by
  // default: the plain status line answers "is it working and how long", and
  // which node holds which layers is a node operator's question.
  NODE_DETAIL_KEY: 'swarmllm_node_detail',
  HEALTH_INTERVAL_KEY: 'swarmllm_health_interval',
  THEME_KEY: 'swarmllm_theme',
  // Swarm background animation. Absent means "follow the device", i.e. off when
  // `prefers-reduced-motion: reduce` is set — a canvas frame loop is invisible
  // to the CSS media query that already honours it everywhere else.
  SWARM_ANIM_KEY: 'swarmllm_swarm_animation',
  MODEL_SORT_KEY: 'swarmllm_model_sort',
  CURRENT_MODEL_KEY: 'swarmllm_current_model',
  // The chat's thinking choice per model id (`App.chat.thinkingFor`).
  CHAT_THINKING_KEY: 'swarmllm_chat_thinking',
  COMPARE_HISTORY_KEY: 'swarmllm_compare_history',
  CHAT_HISTORY_KEY: 'swarmllm_chat_history',
  SHARD_VIEW_KEY: 'swarmllm_shard_view',
  ACTIVITY_FILTER_KEY: 'swarmllm_activity_filter',
  // sessionStorage keys
  MODEL_STATUS_KEY: 'swarmllm_model_status',
  ACTIVITY_KEY: 'swarmllm_activity',
  NETWORK_LOG_KEY: 'swarmllm_network_log',

  // --- Constants ---
  MMPROJ_SHARD_INDEX: 4294967295, // u32::MAX — sentinel for vision encoder shards

  // --- Component namespaces (populated by component files) ---
  // ui, chat, dashboard, hf, settings, setup, identity, networkMap,
  // compare, data, notifications, models, downloads, providerHealth,
  // pruneSchedule, networkCode, networkStatus, pool, swarmTab
};

// Initialize _swarmModelSort using the constant now that App is defined.
// A stored value that is no longer offered falls back to the default rather
// than through every branch of the sorter to an UNSORTED list — the modes
// were trimmed from six to three on 2026-09-13, so browsers carry retired
// ones ('za', 'status', 'shards') indefinitely.
App.SWARM_SORT_MODES = ['problems', 'az', 'size'];
try {
  var storedSort = localStorage.getItem(App.MODEL_SORT_KEY);
  App.state._swarmModelSort =
    App.SWARM_SORT_MODES.indexOf(storedSort) !== -1 ? storedSort : 'problems';
  App.state._shardView = localStorage.getItem(App.SHARD_VIEW_KEY) || 'list';
} catch (e) {}

// Initialize modelStatus from sessionStorage cache
try {
  var _cached = sessionStorage.getItem(App.MODEL_STATUS_KEY);
  if (_cached) App.state.modelStatus = JSON.parse(_cached);
} catch (e) {}

// --- Theme ---
App.applyTheme = function(theme) {
  var resolved = theme;
  if (theme === 'system') {
    resolved = window.matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark';
  }
  document.documentElement.setAttribute('data-theme', resolved);
  // Keep the Settings control in step. Appearance used to be a crescent-moon
  // button in the header that cycled through three states, so the glyph was
  // the only reading of which one you were on; it is a named select now.
  var sel = document.getElementById('settings-theme');
  if (sel && sel.value !== theme) sel.value = theme;
};

// Listen for system theme changes when in 'system' mode
try {
  window.matchMedia('(prefers-color-scheme: light)').addEventListener('change', function() {
    if ((localStorage.getItem(App.THEME_KEY) || 'dark') === 'system') App.applyTheme('system');
  });
} catch(e) {}
