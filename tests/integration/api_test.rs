//! Integration tests for the HTTP API server.
//!
//! These tests start a real Axum server and make HTTP requests against it.
//! Run with: cargo test --test integration -- --test-threads=1

#[path = "test_server_common.rs"]
mod test_server_common;
use test_server_common::{auth_client, spawn_test_server, spawn_test_server_with_data_dir};

#[tokio::test]
async fn health_endpoint_returns_ok() {
    let (base, _key) = spawn_test_server().await;
    let resp = reqwest::get(format!("{base}/health")).await.unwrap();
    assert_eq!(resp.status(), 200);
    let body: serde_json::Value = resp.json().await.unwrap();
    assert_eq!(body["status"], "ok");
}

/// `/health` tells a command on this machine where the daemon keeps its data,
/// and proves it holds the key kept there by answering a challenge — and tells
/// nobody else either (#255; `cli::client_access` asks and checks it).
#[tokio::test]
async fn health_names_the_data_dir_only_to_this_machine() {
    let (base, key, data_dir) = spawn_test_server_with_data_dir().await;
    let expected = std::path::absolute(data_dir).unwrap();
    let nonce = "00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff";
    let ask = |extra: Option<(&'static str, &'static str)>, query: String| {
        let mut req = reqwest::Client::new().get(format!("{base}/health{query}"));
        if let Some((name, value)) = extra {
            req = req.header(name, value);
        }
        async move {
            req.send()
                .await
                .unwrap()
                .json::<serde_json::Value>()
                .await
                .unwrap()
        }
    };

    let here = ask(None, format!("?nonce={nonce}")).await;
    assert_eq!(here["data_dir"], expected.to_str().unwrap());
    assert_eq!(
        here["key_proof"],
        // The port the node serves on, which the test server's config names
        // (it listens on a free one; a real node listens on this one).
        swarmllm::api::server::health_key_proof(
            &key,
            swarmllm::config::Config::default().node.listen_port,
            nonce
        )
        .to_hex()
        .as_str(),
        "the proof is of this challenge, under this node's key"
    );
    let unasked = ask(None, String::new()).await;
    assert!(
        unasked.get("key_proof").is_none(),
        "no challenge, no proof: {unasked}"
    );
    let odd = ask(None, "?nonce=zz&probe=1".to_string()).await;
    assert_eq!(
        odd["status"], "ok",
        "an odd query never breaks the liveness probe"
    );
    assert!(odd.get("key_proof").is_none(), "{odd}");

    let proxied = ask(
        Some(("X-Forwarded-For", "198.51.100.4")),
        format!("?nonce={nonce}"),
    )
    .await;
    assert_eq!(proxied["status"], "ok");
    assert!(
        proxied.get("data_dir").is_none() && proxied.get("key_proof").is_none(),
        "a request through a proxy is not from this machine: {proxied}"
    );
}

/// What a computer starts at sign-in is its owner's to say, there (#797): a request
/// that came from elsewhere is neither told nor obeyed. Asked to turn it OFF, which is
/// harmless on the machine running this test should the refusal ever break.
#[tokio::test]
async fn starting_with_the_computer_is_not_switched_from_another_one() {
    let (base, key) = spawn_test_server().await;
    let client = auth_client(&key);
    let elsewhere = ("X-Forwarded-For", "198.51.100.4");
    let url = format!("{base}/api/admin/config");
    let told = client
        .get(&url)
        .header(elsewhere.0, elsewhere.1)
        .send()
        .await
        .unwrap()
        .json::<serde_json::Value>()
        .await
        .unwrap();
    assert!(told["start_with_computer"].is_null(), "{told}");
    let refused = client
        .put(&url)
        .header(elsewhere.0, elsewhere.1)
        .json(&serde_json::json!({ "start_with_computer": false }))
        .send()
        .await
        .unwrap();
    assert_eq!(refused.status(), 403);
}

#[tokio::test]
async fn status_endpoint_returns_json() {
    let (base, key) = spawn_test_server().await;
    let client = auth_client(&key);
    let resp = client
        .get(format!("{base}/v1/status"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);

    let body: serde_json::Value = resp.json().await.unwrap();
    assert_eq!(body["status"], "ok");
    assert_eq!(body["model_loaded"], false);
}

#[tokio::test]
async fn models_endpoint_returns_empty_list() {
    let (base, key) = spawn_test_server().await;
    let client = auth_client(&key);
    let resp = client
        .get(format!("{base}/v1/models"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);

    let body: serde_json::Value = resp.json().await.unwrap();
    assert_eq!(body["object"], "list");
    assert!(body["data"].as_array().unwrap().is_empty());
}

#[tokio::test]
async fn chat_completions_without_model_returns_503() {
    let (base, key) = spawn_test_server().await;
    let client = auth_client(&key);
    let resp = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&serde_json::json!({
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .send()
        .await
        .unwrap();

    assert_eq!(resp.status(), 503);
    let body: serde_json::Value = resp.json().await.unwrap();
    assert!(body["error"]["message"]
        .as_str()
        .unwrap()
        .contains("No model loaded"));
}

#[tokio::test]
async fn admin_stats_returns_hardware_info() {
    let (base, key) = spawn_test_server().await;
    let client = auth_client(&key);
    let resp = client
        .get(format!("{base}/api/admin/stats"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);

    let body: serde_json::Value = resp.json().await.unwrap();
    assert!(body["node_id"].is_string());
    assert!(body["hardware"]["cpu_cores"].as_u64().unwrap() > 0);
    assert!(body["hardware"]["total_ram_mb"].as_u64().unwrap() > 0);
}

#[tokio::test]
async fn admin_credits_returns_tier() {
    let (base, key) = spawn_test_server().await;
    let client = auth_client(&key);
    let resp = client
        .get(format!("{base}/api/admin/credits"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);

    let body: serde_json::Value = resp.json().await.unwrap();
    assert!(body["tier"].is_string());
    assert!(body["balance"].is_number());
}

#[tokio::test]
async fn admin_peers_returns_empty_array() {
    let (base, key) = spawn_test_server().await;
    let client = auth_client(&key);
    let resp = client
        .get(format!("{base}/api/admin/peers"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);

    let body: Vec<serde_json::Value> = resp.json().await.unwrap();
    assert!(body.is_empty());
}

/// Someone who opens this node's address gets the CHAT page.
///
/// It landed on `/admin` until 2026-09-12 — the operator console, which opens
/// with eleven panels, a peer table of latencies and trust scores, and a live
/// feed of shard announcements. A person who wants to ask a question can act
/// on none of it, and a non-technical tester called the result overwhelming.
/// The console keeps its own URL and its place in the header.
#[tokio::test]
async fn root_redirects_to_chat_not_the_operator_console() {
    let (base, _key) = spawn_test_server().await;
    let client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .unwrap();

    let resp = client.get(format!("{base}/")).send().await.unwrap();
    assert_eq!(resp.status(), 303);
    let location = resp
        .headers()
        .get("location")
        .expect("a redirect must say where to")
        .to_str()
        .unwrap()
        .to_string();
    assert_eq!(
        location, "/chat",
        "the front door opens on chat, not on the console"
    );

    // And the console is still reachable at its own address, so nothing that
    // linked to it breaks.
    let admin = reqwest::get(format!("{base}/admin")).await.unwrap();
    assert_eq!(admin.status(), 200);
}

#[tokio::test]
async fn admin_dashboard_serves_html() {
    let (base, _key) = spawn_test_server().await;
    let resp = reqwest::get(format!("{base}/admin")).await.unwrap();
    assert_eq!(resp.status(), 200);
    let text = resp.text().await.unwrap();
    assert!(text.contains("<!DOCTYPE html>") || text.contains("<html"));
}

#[tokio::test]
async fn identity_nickname_get_returns_anonymous() {
    let (base, key) = spawn_test_server().await;
    let client = auth_client(&key);
    let resp = client
        .get(format!("{base}/api/identity/nickname"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);

    let body: serde_json::Value = resp.json().await.unwrap();
    assert_eq!(body["visibility"], "anonymous");
}

#[tokio::test]
async fn identity_leaderboard_returns_ok() {
    let (base, key) = spawn_test_server().await;
    let client = auth_client(&key);
    let resp = client
        .get(format!("{base}/api/identity/leaderboard"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);

    let body: serde_json::Value = resp.json().await.unwrap();
    // Should return an object with a leaderboard array
    assert!(
        body["leaderboard"].is_array(),
        "Leaderboard should contain an array, got: {body}"
    );
}

#[tokio::test]
async fn pool_state_returns_null_when_not_in_pool() {
    let (base, key) = spawn_test_server().await;
    let client = auth_client(&key);
    let resp = client
        .get(format!("{base}/api/pool/state"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);

    let body: serde_json::Value = resp.json().await.unwrap();
    assert!(body["pool"].is_null());
}

#[tokio::test]
async fn unauthenticated_openai_endpoint_returns_401() {
    let (base, _key) = spawn_test_server().await;
    // No Bearer token — should get 401 on OpenAI-compatible endpoints
    let resp = reqwest::Client::new()
        .get(format!("{base}/v1/models"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 401);

    let body: serde_json::Value = resp.json().await.unwrap();
    assert_eq!(body["error"]["code"], "authentication_error");
}

#[tokio::test]
async fn wrong_api_key_returns_401() {
    let (base, _key) = spawn_test_server().await;
    let client = auth_client("wrong-key-12345");
    // Wrong Bearer token — should get 401 on auth-required endpoints
    let resp = client
        .get(format!("{base}/v1/models"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 401);
}

#[tokio::test]
async fn api_key_endpoint_returns_key() {
    let (base, key) = spawn_test_server().await;
    let client = auth_client(&key);
    let resp = client
        .get(format!("{base}/api/admin/api-key"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);

    let body: serde_json::Value = resp.json().await.unwrap();
    assert_eq!(body["api_key"].as_str().unwrap(), key);
}

/// V3: Concurrent load test — fire 8 simultaneous requests, verify all complete.
/// Without a model loaded, all should return 503, but the key assertion is that
/// the server handles all requests concurrently without deadlock or dropped connections.
#[tokio::test]
async fn concurrent_requests_all_complete() {
    let (base, key) = spawn_test_server().await;
    let client = auth_client(&key);
    let num_requests = 8;

    let mut handles = Vec::new();
    for i in 0..num_requests {
        let client = client.clone();
        let url = format!("{base}/v1/chat/completions");
        handles.push(tokio::spawn(async move {
            let resp = client
                .post(&url)
                .json(&serde_json::json!({
                    "model": "test",
                    "messages": [{"role": "user", "content": format!("request {i}")}]
                }))
                .send()
                .await
                .unwrap();
            (i, resp.status().as_u16())
        }));
    }

    let mut results = Vec::new();
    for handle in handles {
        results.push(handle.await.unwrap());
    }

    // All 8 requests should complete (503 = no model loaded, not a server error)
    assert_eq!(results.len(), num_requests);
    for (i, status) in &results {
        assert_eq!(
            *status, 503,
            "Request {i} returned {status}, expected 503 (no model)"
        );
    }
}

/// V3: Concurrent requests with mixed endpoints — tests server doesn't deadlock
/// under concurrent load across different endpoint types.
#[tokio::test]
async fn concurrent_mixed_endpoints() {
    let (base, key) = spawn_test_server().await;
    let client = auth_client(&key);

    let mut handles = Vec::new();

    // 4 chat requests
    for _ in 0..4 {
        let c = client.clone();
        let url = format!("{base}/v1/chat/completions");
        handles.push(tokio::spawn(async move {
            c.post(&url)
                .json(&serde_json::json!({
                    "model": "test",
                    "messages": [{"role": "user", "content": "hi"}]
                }))
                .send()
                .await
                .unwrap()
                .status()
                .as_u16()
        }));
    }

    // 4 model list requests
    for _ in 0..4 {
        let c = client.clone();
        let url = format!("{base}/v1/models");
        handles.push(tokio::spawn(async move {
            c.get(&url).send().await.unwrap().status().as_u16()
        }));
    }

    // 4 status requests
    for _ in 0..4 {
        let c = client.clone();
        let url = format!("{base}/v1/status");
        handles.push(tokio::spawn(async move {
            c.get(&url).send().await.unwrap().status().as_u16()
        }));
    }

    let mut results = Vec::new();
    for handle in handles {
        results.push(handle.await.unwrap());
    }

    assert_eq!(results.len(), 12);
    // Chat: 503 (no model), Models: 200, Status: 200
    for (i, status) in results.iter().enumerate() {
        if i < 4 {
            assert_eq!(*status, 503, "Chat request {i}: expected 503");
        } else {
            assert_eq!(*status, 200, "Request {i}: expected 200");
        }
    }
}

/// V7: tool_calls request accepted by the API (returns 503 without model, but parses OK).
#[tokio::test]
async fn tool_calls_request_accepted() {
    let (base, key) = spawn_test_server().await;
    let client = auth_client(&key);
    let resp = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&serde_json::json!({
            "model": "test",
            "messages": [
                {"role": "user", "content": "What's the weather in NYC?"}
            ],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get current weather for a location",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "location": {"type": "string"}
                        },
                        "required": ["location"]
                    }
                }
            }],
            "tool_choice": "auto"
        }))
        .send()
        .await
        .unwrap();
    // Should be 503 (no model) not 400/422 (parse error)
    assert_eq!(resp.status(), 503);
}

/// V7: logprobs request accepted by the API.
#[tokio::test]
async fn logprobs_request_accepted() {
    let (base, key) = spawn_test_server().await;
    let client = auth_client(&key);
    let resp = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&serde_json::json!({
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}],
            "logprobs": true,
            "top_logprobs": 5
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 503);
}

/// C10: response_format json_object accepted.
#[tokio::test]
async fn response_format_json_object_accepted() {
    let (base, key) = spawn_test_server().await;
    let client = auth_client(&key);
    let resp = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&serde_json::json!({
            "model": "test",
            "messages": [{"role": "user", "content": "Return a JSON object with name and age"}],
            "response_format": {"type": "json_object"}
        }))
        .send()
        .await
        .unwrap();
    // 503 = no model (not 400/422 = parsed OK)
    assert_eq!(resp.status(), 503);
}

/// C10: response_format json_schema accepted.
#[tokio::test]
async fn response_format_json_schema_accepted() {
    let (base, key) = spawn_test_server().await;
    let client = auth_client(&key);
    let resp = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&serde_json::json!({
            "model": "test",
            "messages": [{"role": "user", "content": "Give me a person"}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "person",
                    "schema": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "age": {"type": "integer"}
                        },
                        "required": ["name", "age"]
                    }
                }
            }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 503);
}

/// V7: tool role messages parse correctly.
// ============================================================================
// /v1/responses (OpenAI Responses API) integration tests
//
// The test scaffold has no router/inference, so well-formed requests for
// inference paths return 503 (no model). These tests verify the
// auth/validation/translation surface of the Responses endpoint —
// malformed bodies → 400/422, unauthenticated → 401, well-formed →
// 503 (proves the request body parsed and reached the inference layer).
// ============================================================================

#[tokio::test]
async fn responses_endpoint_requires_authentication() {
    let (base, _key) = spawn_test_server().await;
    let resp = reqwest::Client::new()
        .post(format!("{base}/v1/responses"))
        .json(&serde_json::json!({"model": "test", "input": "hi"}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 401, "responses POST without bearer must 401");
}

#[tokio::test]
async fn responses_endpoint_text_input_parses() {
    let (base, key) = spawn_test_server().await;
    let client = auth_client(&key);
    // Plain text input form (string-shaped `input`).
    let resp = client
        .post(format!("{base}/v1/responses"))
        .json(&serde_json::json!({
            "model": "test",
            "input": "hello world"
        }))
        .send()
        .await
        .unwrap();
    // 503 = no model (request body parsed and routed); NOT 400/422.
    assert_eq!(
        resp.status(),
        503,
        "well-formed text input must reach inference path (no model → 503)"
    );
}

#[tokio::test]
async fn responses_endpoint_array_input_with_function_call_parses() {
    let (base, key) = spawn_test_server().await;
    let client = auth_client(&key);
    // Multi-turn input array: user message + prior function_call +
    // function_call_output. Exercises the translate.rs roundtrip
    // for tool-calling conversations.
    let resp = client
        .post(format!("{base}/v1/responses"))
        .json(&serde_json::json!({
            "model": "test",
            "input": [
                {"type": "message", "role": "user", "content": "What's the weather?"},
                {"type": "function_call", "call_id": "c1", "name": "get_weather", "arguments": "{\"loc\":\"NYC\"}"},
                {"type": "function_call_output", "call_id": "c1", "output": "72F sunny"},
            ]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        resp.status(),
        503,
        "multi-turn tool input must parse + route"
    );
}

#[tokio::test]
async fn responses_endpoint_with_tools_definition_parses() {
    let (base, key) = spawn_test_server().await;
    let client = auth_client(&key);
    let resp = client
        .post(format!("{base}/v1/responses"))
        .json(&serde_json::json!({
            "model": "test",
            "input": "use the tool",
            "tools": [{
                "type": "function",
                "name": "lookup",
                "description": "find a thing",
                "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}
            }],
            "tool_choice": "auto"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 503, "tools definition must parse");
}

#[tokio::test]
async fn responses_endpoint_get_unknown_id_404() {
    let (base, key) = spawn_test_server().await;
    let client = auth_client(&key);
    let resp = client
        .get(format!("{base}/v1/responses/resp_does_not_exist_12345"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 404);
}

#[tokio::test]
async fn responses_endpoint_cancel_unknown_id_404() {
    let (base, key) = spawn_test_server().await;
    let client = auth_client(&key);
    let resp = client
        .post(format!(
            "{base}/v1/responses/resp_does_not_exist_12345/cancel"
        ))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 404);
}

#[tokio::test]
async fn responses_endpoint_rejects_missing_input() {
    let (base, key) = spawn_test_server().await;
    let client = auth_client(&key);
    // No `input` and no `model` is invalid per spec.
    let resp = client
        .post(format!("{base}/v1/responses"))
        .json(&serde_json::json!({"model": "test"}))
        .send()
        .await
        .unwrap();
    // Missing-field rejection: 400 (validation) or 422 (json parse).
    let status = resp.status().as_u16();
    assert!(
        status == 400 || status == 422,
        "missing `input` must 400/422, got {status}"
    );
}

#[tokio::test]
async fn responses_endpoint_reasoning_effort_passes_through() {
    let (base, key) = spawn_test_server().await;
    let client = auth_client(&key);
    // reasoning.effort is a known field; must parse and route.
    let resp = client
        .post(format!("{base}/v1/responses"))
        .json(&serde_json::json!({
            "model": "test",
            "input": "think hard",
            "reasoning": {"effort": "high"}
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 503);
}

#[tokio::test]
async fn tool_role_multi_turn_request() {
    let (base, key) = spawn_test_server().await;
    let client = auth_client(&key);
    let resp = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&serde_json::json!({
            "model": "test",
            "messages": [
                {"role": "user", "content": "What's the weather?"},
                {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": "{\"location\":\"NYC\"}"}
                    }]
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_1",
                    "content": "{\"temp\": 72, \"condition\": \"sunny\"}"
                }
            ]
        }))
        .send()
        .await
        .unwrap();
    // 503 = no model, not 400/422 = parsing worked
    assert_eq!(resp.status(), 503);
}

/// The routes that can run a model are merged into the router separately, so
/// they can escape the blanket request timeout — generation has no bounded
/// duration. That merge happens before the auth layer, and this pins it: if
/// someone moves it after, these endpoints would answer without a key.
#[tokio::test]
async fn generation_routes_still_require_a_key() {
    let (base, _key) = spawn_test_server().await;
    let client = reqwest::Client::new();

    for path in ["/v1/chat/completions", "/v1/responses", "/v1/messages"] {
        let resp = client
            .post(format!("{base}{path}"))
            .json(&serde_json::json!({"model": "x", "messages": []}))
            .send()
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            401,
            "{path} answered without a key — the timeout-exempt routes lost the auth layer"
        );

        let body: serde_json::Value = resp.json().await.unwrap();
        if path == "/v1/messages" {
            // A wrong key is the likeliest failure a new Claude Code user meets,
            // and Anthropic reports it in its ordinary error shape. The envelope
            // layer therefore has to sit OUTSIDE auth; on the route it sat
            // inside, and this answered in the OpenAI shape.
            assert_eq!(
                body["type"], "error",
                "an unauthenticated /v1/messages must still answer in Anthropic's \
                 envelope — the error layer has fallen back inside the auth layer"
            );
            assert_eq!(body["error"]["type"], "authentication_error");
        } else {
            assert_eq!(
                body["error"]["type"], "authentication_error",
                "{path} must keep the OpenAI envelope"
            );
            assert!(
                body.get("type").is_none(),
                "{path} is not the Anthropic surface and must not be reshaped"
            );
        }
    }
}
