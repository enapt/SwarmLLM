use std::sync::Arc;

use axum::extract::rejection::JsonRejection;
use axum::extract::{DefaultBodyLimit, FromRequest, Request};
use axum::response::{IntoResponse, Redirect};
use axum::routing::{delete, get, post, put};
use axum::Json;
use axum::Router;
use serde::de::DeserializeOwned;
use tokio::sync::mpsc;

use crate::api::{
    admin, anthropic, identity, mcp, metrics, middleware, openai, pool, providers, websocket,
};
use crate::config::Config;
use crate::daemon::SharedState;
use crate::inference::executor::SharedExecutor;
use crate::inference::router::RouterCommand;
use crate::model::acquisition::AcquisitionCommand;
use crate::storage::db::Database;
use crate::types::NetworkCommand;
use swarmllm_frontend as assets;

/// HTTP request processing timeout for everything EXCEPT running a model.
///
/// Generation has no bounded duration — see `generation_routes` in
/// [`build_router`], which is deliberately excluded from this.
const REQUEST_TIMEOUT_SECS: u64 = 300;
/// Maximum request body. VLM image payloads run to 20MB+.
const MAX_REQUEST_BODY_BYTES: usize = 32 * 1024 * 1024;
/// Rate-limiter cleanup interval.
const RATE_LIMIT_CLEANUP_INTERVAL_SECS: u64 = 300;
/// Rate-limiter bucket TTL — entries older than this are evicted.
const RATE_LIMIT_BUCKET_TTL_SECS: u64 = 600;

/// TTL for bootstrap nonces. Long enough that a slow page load can still
/// consume the nonce, short enough that an attacker who scrapes /admin in
/// the background can't accumulate a large pool of valid nonces. The
/// dashboard's bootstrap fetch happens within ~1s of HTML parse on every
/// platform we've measured.
pub(crate) const BOOTSTRAP_NONCE_TTL_SECS: u64 = 60;

/// Shared application state passed to all Axum handlers.
#[derive(Clone)]
pub struct AppState {
    pub config: Config,
    pub db: Database,
    pub executor: SharedExecutor,
    /// Channel to submit inference requests to the InferenceRouter.
    pub router_tx: Option<mpsc::Sender<RouterCommand>>,
    /// Channel to submit model acquisition requests.
    pub acquisition_tx: Option<mpsc::Sender<AcquisitionCommand>>,
    /// Channel to broadcast messages to the P2P network.
    pub network_tx: Option<mpsc::Sender<NetworkCommand>>,
    /// Full daemon shared state for admin endpoints.
    pub shared_state: Arc<SharedState>,
    /// IP-based rate limiter.
    pub rate_limiter: middleware::RateLimiter,
    /// Per-page bootstrap nonces, one-time-use. Issued when serving the
    /// dashboard HTML, consumed by the loopback `GET /api/admin/api-key`
    /// gate so a curl-style local attacker can no longer bypass auth by
    /// setting `Sec-Fetch-Site: same-origin` themselves. Entries are
    /// expired lazily on issue and on consume.
    pub bootstrap_nonces: Arc<dashmap::DashMap<String, std::time::Instant>>,
}

impl AppState {
    /// Resolve the on-disk directory for a model (proxy to
    /// [`SharedState::model_dir`]). Keeps handler code free of the
    /// `state.config.node.data_dir` reach-through.
    pub fn model_dir(&self, model_id: &str) -> std::path::PathBuf {
        self.shared_state.model_dir(model_id)
    }

    /// Generate a fresh 32-byte bootstrap nonce, register it with TTL, and
    /// return the base64url-encoded string for embedding in dashboard HTML.
    /// Lazy-cleans expired entries on every issue so the map can't grow
    /// unbounded if the dashboard is opened repeatedly.
    pub(crate) fn issue_bootstrap_nonce(&self) -> String {
        issue_bootstrap_nonce_into(
            &self.bootstrap_nonces,
            std::time::Duration::from_secs(BOOTSTRAP_NONCE_TTL_SECS),
        )
    }

    /// Validate and consume a bootstrap nonce. Returns `true` iff the
    /// nonce was registered AND not expired AT THE TIME OF CHECK. Removes
    /// the entry on any outcome (one-time-use) so a leaked nonce can't be
    /// replayed even within its TTL.
    pub(crate) fn consume_bootstrap_nonce(&self, nonce: &str) -> bool {
        consume_bootstrap_nonce_from(&self.bootstrap_nonces, nonce)
    }
}

/// Standalone form of [`AppState::issue_bootstrap_nonce`] that takes the
/// DashMap and TTL directly. Split out so tests can exercise the
/// expiry / GC semantics without constructing a full `AppState`.
fn issue_bootstrap_nonce_into(
    nonces: &dashmap::DashMap<String, std::time::Instant>,
    ttl: std::time::Duration,
) -> String {
    use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};
    use rand::RngCore;
    let mut bytes = [0u8; 32];
    rand::rngs::OsRng.fill_bytes(&mut bytes);
    let nonce = URL_SAFE_NO_PAD.encode(bytes);
    let now = std::time::Instant::now();
    // Lazy GC — bounded work because issuance frequency is low (one per
    // dashboard page load) and the map size is implicitly capped by TTL.
    nonces.retain(|_, exp| *exp > now);
    nonces.insert(nonce.clone(), now + ttl);
    nonce
}

/// Standalone form of [`AppState::consume_bootstrap_nonce`].
fn consume_bootstrap_nonce_from(
    nonces: &dashmap::DashMap<String, std::time::Instant>,
    nonce: &str,
) -> bool {
    match nonces.remove(nonce) {
        Some((_, expires_at)) => expires_at > std::time::Instant::now(),
        None => false,
    }
}

/// Custom JSON extractor that returns OpenAI-format error responses on parse failure.
///
/// Axum's built-in `Json<T>` returns raw text on deserialization errors.
/// This wrapper converts those into proper `{"error": {...}}` JSON responses.
pub struct JsonBody<T>(pub T);

impl<S, T> FromRequest<S> for JsonBody<T>
where
    T: DeserializeOwned,
    S: Send + Sync,
    axum::Json<T>: FromRequest<S, Rejection = JsonRejection>,
{
    type Rejection = axum::response::Response;

    async fn from_request(req: Request, state: &S) -> Result<Self, Self::Rejection> {
        match axum::Json::<T>::from_request(req, state).await {
            Ok(axum::Json(value)) => Ok(JsonBody(value)),
            Err(rejection) => {
                let message = rejection.body_text();
                let body = serde_json::json!({
                    "error": {
                        "message": message,
                        "type": "invalid_request_error",
                        "param": null,
                        "code": "invalid_request_error"
                    }
                });
                Err((axum::http::StatusCode::BAD_REQUEST, axum::Json(body)).into_response())
            }
        }
    }
}

/// Token in `frontend/index.html` that the dashboard handler replaces with
/// a freshly-issued bootstrap nonce. The dashboard JS reads the nonce from
/// the `<meta name="bootstrap-nonce">` tag and sends it as `X-Dashboard-Nonce`
/// on its `/api/admin/api-key` bootstrap fetch. Single-use, 60-second TTL.
const BOOTSTRAP_NONCE_PLACEHOLDER: &str = "__SWARMLLM_BOOTSTRAP_NONCE__";

/// Tokens carrying what the daemon observed about this request's origin: the
/// source address it actually saw, and how `api::dashboard_trust` classified
/// it. Without these the page cannot tell "the key handout refused me" from
/// any other 401, and the user cannot see the one address they would need to
/// allow — behind a NAT or a Tailscale subnet router it is not an address the
/// browser knows about.
const CLIENT_ADDR_PLACEHOLDER: &str = "__SWARMLLM_CLIENT_ADDR__";
const CLIENT_TRUST_PLACEHOLDER: &str = "__SWARMLLM_CLIENT_TRUST__";

/// Render the dashboard HTML for one page load.
///
/// The single place the per-page placeholders are substituted. Both dashboard
/// routes go through it so a new SPA entry point cannot ship a page that is
/// missing the nonce (no key) or the trust markers (an unexplainable 401) —
/// the substitutions belong together and were previously duplicated per
/// handler.
async fn render_dashboard(
    state: &AppState,
    html: String,
    origin: crate::api::origin::RequestOrigin,
) -> String {
    let nonce = state.issue_bootstrap_nonce();
    let trust = crate::api::dashboard_trust::classify(&state.shared_state, origin).await;
    html.replace(BOOTSTRAP_NONCE_PLACEHOLDER, &nonce)
        .replace(CLIENT_ADDR_PLACEHOLDER, &origin.ip.to_string())
        .replace(CLIENT_TRUST_PLACEHOLDER, trust.as_str())
}

/// Wrapper handler for the dashboard HTML. Issues a fresh per-page
/// bootstrap nonce and substitutes it for the placeholder before
/// returning. Replaces the bare `assets::serve_dashboard` so the
/// admin-key bootstrap is gated by a value the legitimate dashboard JS
/// must read out of the served HTML, raising the bar against curl-style
/// attackers that previously bypassed via `Sec-Fetch-Site`.
async fn serve_dashboard_with_nonce(
    origin: crate::api::origin::RequestOrigin,
    axum::extract::State(state): axum::extract::State<AppState>,
) -> axum::response::Html<String> {
    let html = assets::dashboard_html_owned().await;
    axum::response::Html(render_dashboard(&state, html, origin).await)
}

/// SPA catch-all variant of [`serve_dashboard_with_nonce`]. Any path that
/// the SPA owns (e.g. `/admin/models`, `/chat/abc`) returns the same
/// dashboard HTML with a fresh nonce so client-side routing resolves to
/// the same shell.
async fn serve_dashboard_catchall_with_nonce(
    origin: crate::api::origin::RequestOrigin,
    axum::extract::State(state): axum::extract::State<AppState>,
    axum::extract::Path(_path): axum::extract::Path<String>,
) -> axum::response::Html<String> {
    let html = assets::dashboard_html_owned().await;
    axum::response::Html(render_dashboard(&state, html, origin).await)
}

/// Build the Axum router with all routes.
pub fn build_router(state: AppState) -> Router {
    // Routes that can run a model, and therefore have no bounded duration.
    //
    // These are deliberately kept out of `REQUEST_TIMEOUT_SECS`. How long a
    // generation legitimately takes is set by the prompt and the answer, not by
    // the clock: reading a long prompt (prefill) is ~99% of the wait and scales
    // with its length, so on a modest CPU node a few thousand prompt tokens can
    // exceed five minutes before the first token is even produced. A blanket
    // timeout cut those requests off mid-prefill while the node was working
    // perfectly — the same mistake as the flat first-token budget, one layer up,
    // and it silently capped that fix at 300s no matter what the node could do.
    //
    // What actually bounds these requests is better suited to the job: the
    // first-token budget scales with the prompt, the client going away is
    // detected and cancels the work, and TCP keepalive notices a client that
    // vanished without saying so. Every other layer — auth, rate limiting, CORS,
    // security headers — still applies, because the merge happens before them.
    let generation_routes = Router::new()
        .route("/v1/chat/completions", post(openai::chat_completions))
        .route("/v1/responses", post(openai::responses::create_response))
        .route("/v1/messages", post(anthropic::messages))
        .route(
            "/mcp",
            post(mcp::handle_mcp)
                .get(mcp::handle_mcp_get)
                .delete(mcp::handle_mcp_delete),
        )
        .layer(DefaultBodyLimit::max(MAX_REQUEST_BODY_BYTES));

    Router::new()
        // OpenAI-compatible API
        .route("/v1/embeddings", post(openai::embeddings))
        .route("/v1/models", get(openai::list_models))
        // OpenAI Responses API (gpt-5 / o-series default)
        .route(
            "/v1/responses/{id}",
            get(openai::responses::background::get_response_maybe_stream)
                .delete(openai::responses::delete_response),
        )
        .route(
            "/v1/responses/{id}/cancel",
            post(openai::responses::cancel_response),
        )
        .route(
            "/v1/responses/{id}/input_items",
            get(openai::responses::list_input_items),
        )
        // Anthropic Messages API
        // Provider listing
        .route("/v1/providers", get(providers::list_providers))
        // SwarmLLM extensions
        .route("/v1/status", get(openai::status))
        // Admin API
        .route("/api/admin/stats", get(admin::stats))
        .route("/api/admin/swarm/capacity", get(admin::swarm_capacity))
        .route(
            "/api/admin/swarm/capacity-plan",
            get(admin::swarm_capacity_plan),
        )
        .route("/api/admin/wishlist", get(admin::wishlist))
        .route("/api/admin/diagnostics", get(admin::diagnostics))
        .route("/api/admin/performance", get(admin::performance))
        .route("/api/admin/serving", get(admin::serving))
        .route("/api/admin/reference-models", get(admin::reference_models))
        .route(
            "/api/admin/quant-recommendations",
            get(admin::quant_recommendations),
        )
        .route(
            "/api/admin/foreign-pool-catalog",
            get(admin::foreign_pool_catalog),
        )
        .route("/api/admin/hf/trending", get(admin::hf_trending))
        .route(
            "/api/admin/storage/breakdown",
            get(admin::storage_breakdown),
        )
        .route("/api/admin/responses", get(admin::list_responses))
        .route(
            "/api/admin/config",
            get(admin::get_config).put(admin::update_config),
        )
        .route("/api/admin/config/reload", post(admin::reload_config))
        .route("/api/admin/models", get(admin::list_models))
        .route(
            "/api/admin/models/{id}/add",
            post(admin::add_model_interest),
        )
        .route(
            "/api/admin/models/{id}/status",
            get(admin::model_acquisition_status),
        )
        .route("/api/admin/peers", get(admin::list_peers))
        .route("/api/admin/credits", get(admin::credit_info))
        // Shard storage info
        .route("/api/admin/shard-storage", get(admin::shard_storage))
        // HuggingFace model browsing
        .route("/api/admin/hf/search", get(admin::hf_search))
        .route("/api/admin/hf/probe", get(admin::hf_probe))
        .route("/api/admin/hf/download", post(admin::hf_download))
        .route(
            "/api/admin/hf/download-shards",
            post(admin::hf_download_shards),
        )
        // Rescan local shard files (hot-reload without restart)
        .route("/api/admin/rescan-shards", post(admin::rescan_shards))
        // Network map (heatmap data)
        .route("/api/admin/network-map", get(admin::network_map))
        // Download management
        .route("/api/admin/downloads", get(admin::download_queue))
        .route(
            "/api/admin/downloads/{model_id}/cancel",
            post(admin::cancel_download),
        )
        // GGUF metadata browser
        .route(
            "/api/admin/models/{id}/metadata",
            get(admin::model_metadata),
        )
        .route("/api/admin/models/outlook", get(admin::models_outlook))
        .route(
            "/api/admin/models/{id}/pipeline-plan",
            get(admin::pipeline_plan),
        )
        // Single-shard management
        .route(
            "/api/admin/models/{id}/shards/{index}",
            delete(admin::delete_shard),
        )
        .route(
            "/api/admin/models/{id}/shards/{index}/download",
            post(admin::download_shard),
        )
        // Per-model auto-manage policy
        .route(
            "/api/admin/models/{id}/auto-manage",
            get(admin::get_model_auto_manage).put(admin::set_model_auto_manage),
        )
        // Per-model encrypted pipeline toggle; DELETE forgets the choice
        .route(
            "/api/admin/models/{id}/encrypted-pipeline",
            get(admin::get_model_encrypted_pipeline)
                .put(admin::set_model_encrypted_pipeline)
                .delete(admin::clear_model_encrypted_pipeline),
        )
        // Per-model "keep on this computer": requests run only here (#251)
        .route(
            "/api/admin/models/{id}/keep-on-this-computer",
            get(admin::get_model_keep_on_this_computer).put(admin::set_model_keep_on_this_computer),
        )
        // "Stop keeping it for me": use decides whether the model stays (#452)
        .route(
            "/api/admin/models/{id}/let-use-decide",
            post(admin::let_model_use_decide),
        )
        // One action to make prompt privacy possible: fetch the first and last
        // pieces of a model. Privacy then engages on its own.
        .route(
            "/api/admin/models/{id}/enable-privacy",
            post(admin::enable_model_privacy),
        )
        // Resource schedule
        .route(
            "/api/admin/schedule",
            get(admin::get_schedule).put(admin::update_schedule),
        )
        // Prune history
        .route("/api/admin/prune-history", get(admin::prune_history))
        // Shard lock
        .route(
            "/api/admin/models/{id}/shards/{index}/lock",
            put(admin::lock_shard),
        )
        // Shard unload/load (memory management, keep files)
        .route(
            "/api/admin/models/{id}/shards/{index}/unload",
            post(admin::unload_shard),
        )
        .route(
            "/api/admin/models/{id}/shards/{index}/load",
            post(admin::load_shard),
        )
        // HF source lookup
        .route("/api/admin/hf/source/{model_id}", get(admin::hf_source))
        // Model management
        .route("/api/admin/models/{id}", delete(admin::delete_model))
        .route("/api/admin/models/{id}/unload", post(admin::unload_model))
        // Load before the owner's question arrives (#424)
        .route("/api/admin/models/{id}/load", post(admin::load_model))
        .route(
            "/api/admin/models/{id}/expect-prompt",
            post(admin::expect_prompt),
        )
        // Read a picture while its question is written (#743)
        .route(
            "/api/admin/models/{id}/expect-picture",
            post(admin::expect_picture),
        )
        // LoRA adapters
        .route(
            "/api/admin/adapters",
            get(admin::list_adapters).post(admin::register_adapter),
        )
        .route("/api/admin/adapters/{id}", delete(admin::delete_adapter))
        // Cloud provider configuration
        .route(
            "/api/admin/providers",
            get(admin::get_providers).put(admin::update_providers),
        )
        .route(
            "/api/admin/provider-models",
            get(admin::list_provider_models),
        )
        .route("/api/admin/provider-health", get(admin::provider_health))
        .route(
            "/api/admin/provider-model-status",
            post(admin::provider_model_status),
        )
        // Claude subscription status (feature-gated)
        .route(
            "/api/admin/claude-subscription/status",
            get({
                #[cfg(feature = "claude-subscription")]
                {
                    crate::api::claude_sub::get_status
                }
                #[cfg(not(feature = "claude-subscription"))]
                {
                    || async {
                        axum::Json(
                            serde_json::json!({"error": "claude-subscription feature not enabled"}),
                        )
                    }
                }
            }),
        )
        // Claude Code sessions (feature-gated — all routes added only when feature is enabled)
        .merge({
            #[cfg(feature = "claude-subscription")]
            {
                Router::new()
                    .route(
                        "/api/claude-code/sessions",
                        get(crate::api::claude_session::list_sessions_handler),
                    )
                    .route(
                        "/api/claude-code/session",
                        post(crate::api::claude_session::create_session_handler),
                    )
                    .route(
                        "/api/claude-code/session/{id}",
                        get(crate::api::claude_session::get_session_handler)
                            .delete(crate::api::claude_session::close_session_handler),
                    )
                    .route(
                        "/api/claude-code/session/{id}/message",
                        post(crate::api::claude_session::send_message_handler),
                    )
                    .route(
                        "/api/claude-code/session/{id}/permission",
                        post(crate::api::claude_session::permission_handler),
                    )
                    .with_state(state.clone())
            }
            #[cfg(not(feature = "claude-subscription"))]
            {
                Router::new()
            }
        })
        // Version & Updates
        .route("/api/admin/version", get(admin::version_info))
        .route("/api/admin/update/check", post(admin::check_update))
        .route("/api/admin/update/apply", post(admin::apply_update))
        // Shutdown
        .route("/api/admin/shutdown", post(admin::shutdown_node))
        // API key (requires auth)
        .route("/api/admin/api-key", get(admin::get_api_key))
        .route("/api/admin/api-key/rotate", post(admin::rotate_api_key))
        .route(
            "/api/admin/credits/transactions",
            get(admin::credit_transactions),
        )
        // Network discovery (invite codes)
        .route("/api/admin/network-code", get(admin::network_code))
        .route("/api/admin/join-network", post(admin::join_network))
        // Identity & Nickname
        .route(
            "/api/identity/nickname",
            get(identity::get_nickname)
                .put(identity::set_nickname)
                .delete(identity::delete_nickname),
        )
        .route("/api/identity/leaderboard", get(identity::leaderboard))
        .route("/api/identity/peers", get(identity::peers_with_names))
        // Device Pool
        .route("/api/pool/state", get(pool::pool_state))
        .route("/api/pool/create", post(pool::pool_create))
        .route("/api/pool/invite", post(pool::pool_invite))
        .route("/api/pool/accept", post(pool::pool_accept))
        .route("/api/pool/remove", post(pool::pool_remove))
        .route("/api/pool/leave", post(pool::pool_leave))
        .route("/api/pool/invitations", get(pool::pool_invitations))
        .route("/api/pool/leaderboard", get(pool::pool_leaderboard))
        .route("/api/pool/generate-code", post(pool::pool_generate_code))
        .route("/api/pool/join", post(pool::pool_join))
        .route("/api/pool/device-name", post(pool::pool_set_device_name))
        .route("/api/pool/credit-split", put(pool::pool_set_credit_split))
        .route(
            "/api/pool/devices/{node_id}/settings",
            get(pool::device_settings_get).put(pool::device_settings_put),
        )
        // Private mode
        .route(
            "/api/pool/private-mode",
            get(pool::get_private_mode).put(pool::set_private_mode),
        )
        .route("/api/pool/coverage", get(pool::pool_coverage))
        // Shard pinning
        .route("/api/pool/pins", get(pool::pool_pins))
        .route(
            "/api/pool/pin",
            post(pool::pool_add_pin).delete(pool::pool_remove_pin),
        )
        // Pool credit rates
        .route(
            "/api/admin/pools/{id}/rates",
            get(pool::pool_rates_get).put(pool::pool_rates_set),
        )
        // WebSocket (Bearer-authed via short-lived ticket in ?t=<hex>)
        .route("/api/admin/ws", get(websocket::handler))
        .route("/api/admin/ws-ticket", post(websocket::issue_ticket))
        // Static files (embedded frontend)
        // SPA catch-all: serve index.html for all frontend sub-routes
        // so direct URL access (bookmarks, refresh) works
        .route("/admin", get(serve_dashboard_with_nonce))
        .route("/admin/{*path}", get(serve_dashboard_catchall_with_nonce))
        .route("/chat", get(serve_dashboard_with_nonce))
        .route("/chat/{*path}", get(serve_dashboard_catchall_with_nonce))
        .route("/setup", get(serve_dashboard_with_nonce))
        .route("/static/{*path}", get(assets::serve_static))
        // Root redirect — to CHAT, which is what someone opening this address
        // came for. It used to land on `/admin`, the operator console: eleven
        // panels, a peer table of latencies and trust scores, and a live feed
        // of shard announcements, none of which a person who wants to ask a
        // question needs to see or can act on. The console is one click away
        // and every one of its own URLs still works.
        .route("/", get(|| async { Redirect::to("/chat") }))
        // Health check
        .route("/health", get(health))
        .route("/health/ready", get(metrics::health_ready))
        // MCP (Model Context Protocol) server — Streamable HTTP transport
        // Prometheus metrics
        .route("/metrics", get(metrics::metrics))
        // Middleware (layers run bottom-to-top: timeout, CORS, security headers, rate limit, auth, body limit, handler)
        .layer(DefaultBodyLimit::max(MAX_REQUEST_BODY_BYTES))
        // Request timeout: kill stalled connections after 5 minutes. Applies to
        // everything that is NOT running a model — those routes are merged in
        // below, outside this layer, for the reasons given at `generation_routes`.
        .layer(tower_http::timeout::TimeoutLayer::with_status_code(
            axum::http::StatusCode::REQUEST_TIMEOUT,
            std::time::Duration::from_secs(REQUEST_TIMEOUT_SECS),
        ))
        // Over the same routes as the timeout, outside it so a timed-out
        // answer is named too, and never over generation, slow by nature.
        .layer(axum::middleware::from_fn(middleware::log_slow_answers))
        // Merged here, after the timeout and before auth, so generation keeps
        // every other protection while escaping the clock.
        .merge(generation_routes)
        .layer(axum::middleware::from_fn_with_state(
            state.clone(),
            middleware::auth_middleware,
        ))
        .layer(axum::middleware::from_fn_with_state(
            state.clone(),
            middleware::rate_limit_middleware,
        ))
        // OUTSIDE auth and rate limiting, deliberately. Layered on the route
        // itself it sat INSIDE both, so a Claude client sending a bad key —
        // the most likely failure a new user hits — still got the OpenAI
        // envelope back. It inspects the path and returns everything else
        // untouched before reading a byte.
        .layer(axum::middleware::from_fn(
            anthropic::anthropic_error_envelope,
        ))
        // MUST be registered BEFORE the CORS layer. A `.layer()` does not wrap a
        // fallback added after it, so registering this last put it OUTSIDE CORS
        // — where it intercepted the browser's `OPTIONS` preflight and answered
        // 405 with no `access-control-*` headers, which fails the preflight and
        // takes the dashboard's API calls with it. Caught against the released
        // binary, which answers the same preflight 200 with full CORS headers.
        // Deliberately still OUTSIDE auth, so a wrong method is answered rather
        // than turned into a 401 that hides the real mistake.
        .method_not_allowed_fallback(wrong_method)
        .layer(middleware::cors_layer(state.config.node.listen_port))
        .layer(axum::middleware::from_fn(middleware::security_headers))
        .fallback(unknown_route)
        .with_state(state)
}

/// Answer an unrouted path with the same error envelope every other failure
/// uses, instead of a bare 404 with an empty body.
///
/// An OpenAI-compatible client that hits a path this server does not implement
/// got a 404 and nothing to read — no type, no message, nothing to show a user.
/// `/v1/completions` is the one that matters in practice: OpenAI deprecated it
/// but a great deal of older tooling still calls it, and "404, empty" gives no
/// clue that `/v1/chat/completions` is right there.
/// Is this an unrouted path a PERSON navigated to, rather than a client call?
///
/// A browser navigating sends `Accept: text/html,…`; every API client this
/// server serves sends `application/json` or `*/*` (curl's default), so the
/// discriminator is an explicit preference for HTML on a GET.
///
/// API prefixes are deliberately excluded even then. A developer poking at
/// `/v1/completions` in a browser wants the message naming the endpoint that
/// replaced it — sending them to the chat page would hide exactly the answer
/// this handler exists to give.
fn is_a_person_who_typed_a_url(
    method: &axum::http::Method,
    accept: Option<&str>,
    path: &str,
) -> bool {
    method == axum::http::Method::GET
        && accept.is_some_and(|a| a.contains("text/html"))
        && !path.starts_with("/v1/")
        && !path.starts_with("/api/")
        && !path.starts_with("/mcp")
}

async fn unknown_route(
    method: axum::http::Method,
    headers: axum::http::HeaderMap,
    uri: axum::http::Uri,
) -> axum::response::Response {
    let path = uri.path();

    // Someone typed a plausible URL — `/models` and `/dashboard` are the two
    // to expect, because the nav calls those destinations Models and Dashboard
    // while the app serves all of them under `/admin`. Handing a person a JSON
    // error object is the API's answer given to someone who cannot use it; send
    // them to the app instead, which is where they were trying to go.
    let accept = headers
        .get(axum::http::header::ACCEPT)
        .and_then(|v| v.to_str().ok());
    if is_a_person_who_typed_a_url(&method, accept, path) {
        return Redirect::to("/").into_response();
    }

    let message = match path {
        // Name the replacement rather than making them search for it.
        "/v1/completions" => "The legacy completions endpoint is not implemented. Use /v1/chat/completions, which this server does support."
            .to_string(),
        _ => format!("No endpoint at {path}"),
    };
    (
        axum::http::StatusCode::NOT_FOUND,
        Json(serde_json::json!({
            "error": {
                "message": message,
                "type": "not_found_error",
                "param": null,
                "code": "not_found_error",
            }
        })),
    )
        .into_response()
}

/// Answer a right-path/wrong-method request with the same envelope, instead of
/// a bare 405 with an empty body.
///
/// The sibling of `unknown_route`, and the same defect: `POST /api/admin/config`
/// (a PUT endpoint) returned 405 and **nothing at all**. The dashboard reads
/// failures with `await resp.json()` inside a try/catch, so an empty body throws,
/// the catch swallows it, and the user is shown the generic "action failed" with
/// the real reason discarded — the exact behaviour the error-envelope rule in
/// `.claude/rules/architecture.md` exists to prevent.
///
/// The status stays 405: the path exists and the method is what is wrong, which
/// is worth telling the caller precisely.
async fn wrong_method(method: axum::http::Method, uri: axum::http::Uri) -> impl IntoResponse {
    (
        axum::http::StatusCode::METHOD_NOT_ALLOWED,
        Json(serde_json::json!({
            "error": {
                "message": format!(
                    "{} is not supported on {} — the endpoint exists but expects a different \
                     HTTP method.",
                    method.as_str(),
                    uri.path()
                ),
                "type": "invalid_request_error",
                "param": null,
                "code": "method_not_allowed",
            }
        })),
    )
}

/// `/health` answers anyone without a key, so it says only that the daemon is
/// up — and, to a request from this machine, where the daemon keeps its data
/// (#255). A client command started without `-d` asks for it
/// (`cli::client_access`): a packaged service keeps its data in
/// `/var/lib/swarmllm`, which is not the default a user's command looks in, so
/// `swarmllm status` beside a running service reported it "not running" and
/// said to start it. The path is withheld from anyone else, like every
/// privilege of this machine (`RequestOrigin::is_this_machine`). The data
/// directory is fixed at start, so the boot snapshot is its answer; a relative
/// `-d` is made absolute against the daemon's own working directory, which the
/// command's is not.
///
/// **A command sends a key only to the node that proves it holds it.** Any
/// local program can listen on the port while the node is down and name a
/// directory — `/var/lib/swarmllm` — whose key `sudo swarmllm status` can read
/// and would then hand it (the pre-release review, 2026-10-20). So the command
/// sends a fresh `nonce` and is answered `key_proof` = [`health_key_proof`] of
/// it and this node's port under this node's key, which a program without the
/// key cannot compute; the command compares it with the key it read, once,
/// before sending that key anywhere. A challenge-response over a keyed hash, as
/// HTTP Digest and the SSH agent's signatures prove possession without sending
/// the secret. While the node runs it holds the port, and a program on this
/// machine can already be handed its key as the dashboard is
/// (`api::dashboard_trust`): the proof guards the time the node is down.
async fn health(
    origin: crate::api::origin::RequestOrigin,
    axum::extract::State(state): axum::extract::State<AppState>,
    axum::extract::RawQuery(query): axum::extract::RawQuery,
) -> Json<serde_json::Value> {
    let mut body = serde_json::json!({"status": "ok"});
    if !origin.is_this_machine() {
        return Json(body);
    }
    if let Some(dir) = std::path::absolute(&state.shared_state.config.node.data_dir)
        .ok()
        .as_deref()
        .and_then(std::path::Path::to_str)
    {
        body["data_dir"] = dir.into();
    }
    if let Some(nonce) = query.as_deref().and_then(health_nonce) {
        let port = state.shared_state.config.node.listen_port;
        body["key_proof"] = health_key_proof(&state.shared_state.api_key, port, nonce)
            .to_hex()
            .as_str()
            .into();
    }
    Json(body)
}

/// The `nonce` a `/health` query carries, if it is one: 32 to 128 hex
/// characters. Read by hand, not through `Query`, so an odd query string from
/// a monitor can never turn the liveness probe into a 400.
fn health_nonce(query: &str) -> Option<&str> {
    query
        .split('&')
        .find_map(|pair| pair.strip_prefix("nonce="))
        .filter(|n| (32..=128).contains(&n.len()) && n.bytes().all(|b| b.is_ascii_hexdigit()))
}

/// What `/health` answers a `nonce` with: a keyed BLAKE3 hash of the nonce
/// under a key derived from the API key (sent as hex). The one definition,
/// for the node that answers and the command that checks
/// (`cli::client_access`). The derived key is used for nothing else, so
/// asking the node for proofs teaches nothing about the key it checks.
///
/// The port the node serves on is in the message, and the command checks it
/// against the port it dialled: a program on one port that passes the
/// challenge on to the node on another cannot hand back its answer.
pub fn health_key_proof(api_key: &str, port: u16, nonce: &str) -> blake3::Hash {
    let key = blake3::derive_key("SwarmLLM 2026-10-20 /health key proof", api_key.as_bytes());
    blake3::keyed_hash(&key, format!("{port} {nonce}").as_bytes())
}

/// Idle time before the OS starts probing whether an HTTP client is still there.
///
/// The platform default is two hours, which makes keepalive useless for this:
/// the cost being avoided is a CPU node computing a long answer for a client
/// that no longer exists. Detection lands at roughly
/// `IDLE + INTERVAL * RETRIES` (~90s with these values), which is short enough
/// to stop wasting a worker and long enough never to interrupt a healthy client
/// mid-prefill — SSE keep-alive comments go out far more often than this.
const HTTP_KEEPALIVE_IDLE_SECS: u64 = 60;
/// Gap between probes once the connection has gone quiet.
const HTTP_KEEPALIVE_INTERVAL_SECS: u64 = 10;
/// Unanswered probes before the connection is declared dead.
#[cfg(not(target_os = "windows"))]
const HTTP_KEEPALIVE_RETRIES: u32 = 3;

/// Start the Axum HTTP server using SharedState from the daemon.
/// Where the dashboard/API listens. Anchor nodes bind it to loopback only — the
/// P2P ports are the only thing that should be reachable off-box. Normal nodes
/// bind all interfaces so the dashboard is reachable on the LAN. Also read by
/// `cli::run`, which waits for this port after an update handoff (#769).
pub fn api_bind_addr(anchor: bool, port: u16) -> std::net::SocketAddr {
    let bind_ip = if anchor { [127, 0, 0, 1] } else { [0, 0, 0, 0] };
    std::net::SocketAddr::from((bind_ip, port))
}

/// The IPv6 loopback on the dashboard's port, which this node holds as well
/// (FUTURE_WORK #556).
pub fn api_loopback_v6_addr(port: u16) -> std::net::SocketAddr {
    std::net::SocketAddr::from((std::net::Ipv6Addr::LOCALHOST, port))
}

/// Every listener the API server serves: [`api_bind_addr`]'s, and the IPv6
/// loopback on the same port where the machine has one (#556).
///
/// The browser is sent to `http://localhost:<port>`, and a browser may try
/// `::1` first. Left free, ANY local program could listen there and be the
/// page at the dashboard's own address after a double-click (security review,
/// 2026-12-06) — it gets no key, but a credible place to ask for one. Not by
/// opening `127.0.0.1` instead: the dashboard keeps its session, theme and
/// setup state per ORIGIN in the browser, so a new address would reset every
/// user's. Prior art: Jupyter's server binds every address `localhost`
/// resolves to (tornado `bind_sockets`). Loopback only, whatever the main
/// address: never the IPv6 network.
///
/// A start an update made retries a held `::1` for 10 s — the version it
/// replaced may hold it a moment longer, and the handoff waits only for the
/// ports a machine without IPv6 could also free (`cli::run::ports_this_node_binds`).
/// Anything else held there is warned of, not fatal; a machine with no IPv6
/// loopback serves on the main address alone, as before.
pub(crate) async fn bind_api_listeners(
    anchor: bool,
    port: u16,
) -> anyhow::Result<(tokio::net::TcpListener, Option<tokio::net::TcpListener>)> {
    let main = tokio::net::TcpListener::bind(api_bind_addr(anchor, port))
        .await
        .map_err(|e| {
            anyhow::anyhow!(
                "Failed to bind API server to port {port}: {e}\n  Is another SwarmLLM instance already running? Try: swarmllm status\n  Or start on a different port: swarmllm run --port <N>"
            )
        })?;
    // The port bound (a test asks for any, 0).
    let port = main.local_addr()?.port();
    let v6 = api_loopback_v6_addr(port);
    let tries = if crate::update_restart::restarted_by_update() {
        40
    } else {
        1
    };
    for attempt in 1..=tries {
        match tokio::net::TcpListener::bind(v6).await {
            Ok(listener) => return Ok((main, Some(listener))),
            Err(e) if e.kind() == std::io::ErrorKind::AddrInUse && attempt < tries => {
                tokio::time::sleep(std::time::Duration::from_millis(250)).await;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AddrInUse => {
                tracing::warn!(
                    address = %v6,
                    "Another program listens on this computer's IPv6 address for port {port}: a \
                     browser sent to http://localhost:{port} may reach it instead of this node's \
                     dashboard. Stop that program, or open http://127.0.0.1:{port}."
                );
                return Ok((main, None));
            }
            Err(e) => {
                tracing::debug!(address = %v6, error = %e, "No IPv6 loopback to listen on");
                return Ok((main, None));
            }
        }
    }
    Ok((main, None))
}

pub async fn run_server_with_state(
    shared_state: Arc<SharedState>,
    router_tx: mpsc::Sender<RouterCommand>,
    acquisition_tx: mpsc::Sender<AcquisitionCommand>,
    network_tx: mpsc::Sender<NetworkCommand>,
) -> anyhow::Result<()> {
    let port = shared_state.config.node.listen_port;
    let mut shutdown_rx = shared_state.shutdown_rx();
    let state = AppState {
        rate_limiter: middleware::RateLimiter::from_config(&shared_state.config.api),
        config: shared_state.config.clone(),
        db: shared_state.db.clone(),
        executor: shared_state.executor.clone(),
        router_tx: Some(router_tx),
        acquisition_tx: Some(acquisition_tx),
        network_tx: Some(network_tx),
        shared_state,
        bootstrap_nonces: Arc::new(dashmap::DashMap::new()),
    };

    // Periodically clean up stale rate-limiter entries to prevent memory exhaustion
    // from unique IPs accumulating over time (DashMap never shrinks otherwise).
    let cleanup_limiter = state.rate_limiter.clone();
    let mut cleanup_shutdown = state.shared_state.shutdown_rx();
    tokio::spawn(async move {
        let mut interval = tokio::time::interval(std::time::Duration::from_secs(
            RATE_LIMIT_CLEANUP_INTERVAL_SECS,
        ));
        loop {
            tokio::select! {
                _ = interval.tick() => {
                    cleanup_limiter.cleanup(std::time::Duration::from_secs(RATE_LIMIT_BUCKET_TTL_SECS));
                }
                _ = cleanup_shutdown.changed() => break,
            }
        }
    });

    let anchor = state.config.node.anchor_mode;
    let app = build_router(state);
    let addr = api_bind_addr(anchor, port);

    tracing::debug!(%addr, "DIAG: server startup");

    let (listener, loopback_v6) = bind_api_listeners(anchor, port).await?;
    // Ask the OS to tell us when a client has silently gone away.
    //
    // Disconnect detection previously relied entirely on the transport
    // reporting a closed connection — `sse_tx.closed()` fires when hyper drops
    // the response body. That covers a client that closes cleanly, but NOT one
    // that vanishes without a FIN or RST: a killed process whose socket is held
    // by something else, a machine losing power, a network partition, or a
    // firewall silently dropping the flow. In those cases the request kept
    // computing for nobody. An external report measured a decode running about
    // six minutes past the point its client had died.
    //
    // Time-bounding the request is not an option — a long prompt on a CPU node
    // legitimately takes minutes, which is the whole point of the prefill
    // budget. Liveness has to be answered by the transport instead, so probes
    // are enabled explicitly: the platform default idle time is two hours,
    // which is far too long to be useful here.
    let keepalive = socket2::TcpKeepalive::new()
        .with_time(std::time::Duration::from_secs(HTTP_KEEPALIVE_IDLE_SECS))
        .with_interval(std::time::Duration::from_secs(HTTP_KEEPALIVE_INTERVAL_SECS));
    #[cfg(not(target_os = "windows"))]
    let keepalive = keepalive.with_retries(HTTP_KEEPALIVE_RETRIES);
    let probes = move |keepalive: socket2::TcpKeepalive| {
        move |stream: &mut tokio::net::TcpStream| {
            if let Err(e) = socket2::SockRef::from(&*stream).set_tcp_keepalive(&keepalive) {
                // Not fatal: without probes we simply fall back to the previous
                // behaviour of noticing only clean disconnects.
                tracing::debug!(error = %e, "could not enable TCP keepalive on connection");
            }
        }
    };
    // The IPv6 loopback (#556), served beside the main address with the same
    // routes and probes; its failure is logged and never stops the main one.
    if let Some(v6) = loopback_v6 {
        use axum::serve::ListenerExt;
        let v6 = v6.tap_io(probes(keepalive.clone()));
        let app = app.clone();
        let mut shutdown_rx = shutdown_rx.clone();
        tokio::spawn(async move {
            let served = axum::serve(
                v6,
                app.into_make_service_with_connect_info::<std::net::SocketAddr>(),
            )
            .with_graceful_shutdown(async move {
                let _ = shutdown_rx.wait_for(|v| *v).await;
            })
            .await;
            if let Err(e) = served {
                tracing::warn!(error = %e, "The API server stopped on the IPv6 loopback");
            }
        });
    }
    let listener = {
        use axum::serve::ListenerExt;
        listener.tap_io(probes(keepalive))
    };
    axum::serve(
        listener,
        app.into_make_service_with_connect_info::<std::net::SocketAddr>(),
    )
    .with_graceful_shutdown(async move {
        // Wait until the shutdown watch channel signals true
        let _ = shutdown_rx.wait_for(|v| *v).await;
        tracing::info!("API server shutting down gracefully");
    })
    .await?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The dashboard's port is held on the IPv6 loopback too, so no other
    /// program can listen where a browser sent to `localhost` may look first
    /// (FUTURE_WORK #556). A machine with no IPv6 loopback has nothing to hold.
    #[tokio::test]
    async fn the_dashboard_port_is_held_on_the_ipv6_loopback_too() {
        if std::net::TcpListener::bind("[::1]:0").is_err() {
            return;
        }
        // An any-port bind on 127.0.0.1 may land on a port some other program
        // holds on `::1`; a fresh port in five tries rules that chance out.
        let mut bound = None;
        for _ in 0..5 {
            let (main, v6) = bind_api_listeners(true, 0).await.expect("binds");
            if let Some(v6) = v6 {
                bound = Some((main, v6));
                break;
            }
        }
        let (main, v6) = bound.expect("the IPv6 loopback, on the same port");
        let port = main.local_addr().unwrap().port();
        assert_eq!(v6.local_addr().unwrap(), api_loopback_v6_addr(port));
        assert!(
            std::net::TcpListener::bind(api_loopback_v6_addr(port)).is_err(),
            "nothing else may listen there now"
        );
    }

    #[test]
    fn nonce_round_trip_succeeds_within_ttl() {
        let map = dashmap::DashMap::new();
        let nonce = issue_bootstrap_nonce_into(&map, std::time::Duration::from_secs(60));
        // 32 random bytes encoded URL-SAFE-NO-PAD = 43 chars (32 * 4 / 3 rounded up,
        // minus the 1 char of padding skipped).
        assert_eq!(nonce.len(), 43);
        assert!(consume_bootstrap_nonce_from(&map, &nonce));
        // One-time use: the same nonce must not validate again.
        assert!(!consume_bootstrap_nonce_from(&map, &nonce));
    }

    #[test]
    fn nonce_with_zero_ttl_rejects_immediately() {
        // TTL=0 → expires_at == now → strict `>` comparison rejects.
        // Defends against the legitimate-but-expired race the GC sweep
        // might otherwise let through.
        let map = dashmap::DashMap::new();
        let nonce = issue_bootstrap_nonce_into(&map, std::time::Duration::from_secs(0));
        assert!(!consume_bootstrap_nonce_from(&map, &nonce));
    }

    #[test]
    fn nonce_unknown_value_rejected() {
        let map = dashmap::DashMap::new();
        // An attacker who guesses or fabricates a nonce that was never
        // issued must not bypass the gate.
        assert!(!consume_bootstrap_nonce_from(&map, "fake-nonce-value"));
    }

    #[test]
    fn nonce_issuance_gc_drops_expired_entries() {
        let map = dashmap::DashMap::new();
        // Stuff an already-expired entry directly into the map.
        let stale = "stale-nonce-from-an-old-session".to_string();
        map.insert(stale.clone(), std::time::Instant::now());
        // Sleep briefly so the entry is strictly in the past, not "now".
        std::thread::sleep(std::time::Duration::from_millis(2));
        // Issuing a new nonce sweeps expired entries.
        let _fresh = issue_bootstrap_nonce_into(&map, std::time::Duration::from_secs(60));
        assert!(!map.contains_key(&stale));
    }

    /// A person who typed `/models` gets the app; every client keeps the
    /// envelope it can actually read.
    ///
    /// The two are told apart by an explicit `text/html` preference on a GET,
    /// because curl's default `*/*` and every SDK's `application/json` must
    /// keep the JSON. Found on a fresh node: the nav calls a destination
    /// "Models" while the app serves it under `/admin`, so `/models` is the
    /// obvious guess and it answered with a raw error object.
    #[test]
    fn a_typed_url_reaches_the_app_and_a_client_still_gets_the_envelope() {
        use axum::http::Method;
        let html = Some("text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8");

        // A person, on the paths they would actually guess.
        for path in [
            "/models",
            "/dashboard",
            "/network",
            "/settings",
            "/nonsense",
        ] {
            assert!(
                is_a_person_who_typed_a_url(&Method::GET, html, path),
                "{path} typed into a browser should reach the app"
            );
        }

        // Every client shape, on the same path.
        for accept in [None, Some("*/*"), Some("application/json")] {
            assert!(
                !is_a_person_who_typed_a_url(&Method::GET, accept, "/models"),
                "a client sending {accept:?} must keep the JSON envelope"
            );
        }

        // An API prefix keeps the envelope even from a browser — the message
        // naming the replacement endpoint is the whole point of that arm.
        for path in [
            "/v1/completions",
            "/v1/anything",
            "/api/admin/nope",
            "/mcp/x",
        ] {
            assert!(
                !is_a_person_who_typed_a_url(&Method::GET, html, path),
                "{path} must still answer with the envelope"
            );
        }

        // Only GET. A form post or an API call with an HTML Accept is not
        // someone navigating.
        for m in [Method::POST, Method::PUT, Method::DELETE] {
            assert!(!is_a_person_who_typed_a_url(&m, html, "/models"));
        }
    }
}
