//! `swarmllm get-model` — opt in to a pinned reference / test model.
//!
//! The reference models (`docs/REFERENCE_MODELS.md`) exist so results from
//! different machines are comparable, and so a fresh node has a known-good
//! thing to run. This is the terminal path — the same opt-in the dashboard's
//! "Testing & Diagnostics" panel offers, but usable on a headless box (a test
//! VPS, a server) with no browser.
//!
//! Nothing downloads on its own: listing needs no daemon, and a fetch only
//! happens because someone ran this command.
//!
//! It also takes any HuggingFace repository, `swarmllm get-model owner/repo[:QUANT]`
//! — the form HuggingFace's "Use this model" hands a local app (llama.cpp's
//! `-hf owner/repo[:quant]`, Ollama's `hf.co/owner/repo[:quant]`): the daemon
//! picks the file and fetches its parts.

use swarmllm::model::reference::REFERENCE_MODELS;

/// Entry point for `swarmllm get-model [TIER] [--all]`.
///
/// With no `tier`, prints the available tiers (works without a running daemon).
/// With a `tier`, asks the local daemon to download that reference model —
/// this node's fair share of the shards by default, or every shard with `--all`.
pub async fn get_model(
    port: u16,
    access: &super::DaemonAccess,
    tier: Option<String>,
    all: bool,
) -> anyhow::Result<()> {
    // No tier → discovery. Static list, so it works before the daemon is up.
    let Some(tier) = tier else {
        print!("{}", format_tier_table());
        println!();
        println!("Fetch one:  swarmllm get-model <tier> [--all]");
        println!("  (default)  download only this node's fair share of the shards");
        println!("  --all      download every shard (needs room for the whole model)");
        return Ok(());
    };

    // A HuggingFace repository, as its "Use this model" gives it.
    if let Some((repo_id, quant)) = repository_asked_for(&tier) {
        return get_from_repository(port, access, &repo_id, quant.as_deref(), all).await;
    }

    let Some(model) = REFERENCE_MODELS.iter().find(|m| m.tier == tier) else {
        eprintln!("Unknown tier: {tier}\n");
        eprint!("{}", format_tier_table());
        eprintln!("\nOr name a HuggingFace repository:  swarmllm get-model owner/repo[:QUANT]");
        std::process::exit(1);
    };

    let data_dir = access.data_dir.as_path();
    let api_key = access.api_key.clone().unwrap_or_default();
    super::bail_if_no_api_key(&api_key, data_dir)?;

    // Fair-share and explicit-shards are mutually exclusive on the endpoint.
    let payload = if all {
        let indices: Vec<u32> = (0..model.shards).collect();
        serde_json::json!({
            "repo_id": model.repo_id,
            "filename": model.filename,
            "shards": indices,
        })
    } else {
        serde_json::json!({
            "repo_id": model.repo_id,
            "filename": model.filename,
            "shards": [],
            "peer_fair_share": true,
        })
    };
    let what = if all {
        format!("all {} shards (~{} MB)", model.shards, model.size_mb)
    } else {
        format!("this node's fair share of {} shards", model.shards)
    };

    println!("Tier:  {}", model.tier);
    println!("Model: {}", model.model_id);
    println!("Fetch: {what}");
    println!();

    let base = super::daemon_base(port);
    let client = super::daemon_client();
    let resp = match client
        .post(format!("{base}/api/admin/hf/download-shards"))
        .header("Authorization", format!("Bearer {api_key}"))
        .json(&payload)
        .send()
        .await
    {
        Ok(r) => r,
        Err(_) => super::exit_daemon_unreachable(port),
    };

    let status = resp.status();
    super::exit_if_api_key_rejected(status, data_dir, port);
    let body: serde_json::Value = resp.json().await.unwrap_or(serde_json::json!({}));
    if !status.is_success() {
        anyhow::bail!(
            "Download request failed ({status}): {}",
            failure_message(&body)
        );
    }

    println!("Started — downloads run in the background.");
    println!("  Watch it:  swarmllm status   (or the dashboard at http://localhost:{port})");
    if !all {
        // A fair share is only usable if other nodes hold the rest. They are
        // expected to pick the remainder up via auto-manage, but nothing
        // guarantees they have, so say so rather than letting the first
        // inference fail with "No reachable node holds …".
        println!();
        println!("  Note: a fair share is only part of this model. Answering needs the");
        println!("  other shards to be held by connected peers — usually automatic, but");
        println!("  not instant, and not guaranteed.");
        println!("  If requests fail with \"No reachable node holds ...\", fetch the");
        println!("  rest yourself:  swarmllm get-model {} --all", model.tier);
    }
    Ok(())
}

/// What a failed request's body says: the API's `{"error": {"message"}}`.
fn failure_message(body: &serde_json::Value) -> String {
    let error = body.get("error");
    error
        .and_then(|e| e.get("message"))
        .or(error)
        .and_then(|m| m.as_str())
        .map(str::to_string)
        .unwrap_or_else(|| body.to_string())
}

/// A HuggingFace repository named on the command line, and the quantisation
/// after its `:` — `owner/repo[:QUANT]`, as llama.cpp's `-hf` and Ollama's
/// `hf.co/owner/repo[:QUANT]` take it; the site's own address may lead it.
/// `None` for a tier name (no `/`).
fn repository_asked_for(arg: &str) -> Option<(String, Option<String>)> {
    let mut rest = arg.trim();
    for prefix in ["https://", "http://"] {
        rest = rest.strip_prefix(prefix).unwrap_or(rest);
    }
    for host in ["huggingface.co/", "hf.co/"] {
        rest = rest.strip_prefix(host).unwrap_or(rest);
    }
    let (repo, quant) = match rest.rsplit_once(':') {
        Some((repo, quant)) => (repo, Some(quant.trim()).filter(|q| !q.is_empty())),
        None => (rest, None),
    };
    let repo = repo.trim_end_matches('/');
    repo.contains('/')
        .then(|| (repo.to_string(), quant.map(str::to_string)))
}

/// `swarmllm get-model owner/repo[:QUANT]`: the daemon chooses the
/// repository's file (by `QUANT`, else the search's own pick) and fetches this
/// node's share of its parts, or every part with `--all` — parts, never the
/// whole file.
async fn get_from_repository(
    port: u16,
    access: &super::DaemonAccess,
    repo_id: &str,
    quant: Option<&str>,
    all: bool,
) -> anyhow::Result<()> {
    let data_dir = access.data_dir.as_path();
    let api_key = access.api_key.clone().unwrap_or_default();
    super::bail_if_no_api_key(&api_key, data_dir)?;
    let mut payload = serde_json::json!({ "repo_id": repo_id, "shards": [] });
    if let Some(quant) = quant {
        payload["quant"] = quant.into();
    }
    payload[if all { "all_shards" } else { "peer_fair_share" }] = true.into();

    println!("Repository: {repo_id}");
    println!(
        "Quantisation: {}",
        quant.unwrap_or("Q4_K_M, or the closest it offers")
    );
    println!(
        "Fetch: {}",
        if all {
            "every part"
        } else {
            "this node's share of the parts"
        }
    );
    println!();

    let base = super::daemon_base(port);
    let resp = match super::daemon_client()
        .post(format!("{base}/api/admin/hf/download-shards"))
        .header("Authorization", format!("Bearer {api_key}"))
        .json(&payload)
        .send()
        .await
    {
        Ok(r) => r,
        Err(_) => super::exit_daemon_unreachable(port),
    };
    let status = resp.status();
    super::exit_if_api_key_rejected(status, data_dir, port);
    let body: serde_json::Value = resp.json().await.unwrap_or(serde_json::json!({}));
    if !status.is_success() {
        anyhow::bail!(
            "Download request failed ({status}): {}",
            failure_message(&body)
        );
    }
    let model_id = body["model_id"].as_str().unwrap_or("?");
    println!("File:  {}", body["filename"].as_str().unwrap_or("?"));
    println!("Model: {model_id}");
    println!("Started — downloads run in the background.");
    println!("  Watch it:  swarmllm status   (or the dashboard at http://localhost:{port})");
    println!("  Chat:      swarmllm chat --model {model_id}");
    if !all {
        println!();
        println!("  Note: a share is only part of this model; connected computers hold");
        println!("  or fetch the rest. To fetch every part here:");
        println!(
            "    swarmllm get-model {repo_id}{} --all",
            quant.map(|q| format!(":{q}")).unwrap_or_default()
        );
    }
    Ok(())
}

/// Render the reference tiers as an aligned table. Pure — no daemon needed —
/// so `get-model` (list) always works.
fn format_tier_table() -> String {
    let mut out = format!(
        "{:<10} {:>9} {:>7}  {}\n",
        "TIER", "DOWNLOAD", "SHARDS", "MODEL"
    );
    for m in REFERENCE_MODELS {
        out.push_str(&format!(
            "{:<10} {:>9} {:>7}  {}\n",
            m.tier,
            format!("{} MB", m.size_mb),
            m.shards,
            m.model_id,
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_lists_every_tier() {
        let t = format_tier_table();
        assert!(t.contains("TIER") && t.contains("SHARDS"));
        for m in REFERENCE_MODELS {
            assert!(t.contains(m.tier), "table missing tier {}", m.tier);
            assert!(t.contains(m.model_id), "table missing model {}", m.model_id);
        }
        // The three shipped tiers are the discovery surface for new testers.
        assert!(t.contains("smoke") && t.contains("standard") && t.contains("stress"));
    }

    /// The forms HuggingFace's "Use this model" and other apps write a
    /// repository in all name the same one; a tier is not a repository.
    #[test]
    fn a_repository_is_read_in_the_forms_other_apps_write_it() {
        let repo =
            |q: Option<&str>| Some(("Qwen/Qwen3-4B-GGUF".to_string(), q.map(str::to_string)));
        assert_eq!(repository_asked_for("Qwen/Qwen3-4B-GGUF"), repo(None));
        assert_eq!(
            repository_asked_for("Qwen/Qwen3-4B-GGUF:Q8_0"),
            repo(Some("Q8_0"))
        );
        assert_eq!(
            repository_asked_for("hf.co/Qwen/Qwen3-4B-GGUF:q4_k_m"),
            repo(Some("q4_k_m"))
        );
        assert_eq!(
            repository_asked_for("https://huggingface.co/Qwen/Qwen3-4B-GGUF/"),
            repo(None)
        );
        assert_eq!(repository_asked_for("Qwen/Qwen3-4B-GGUF:"), repo(None));
        assert_eq!(repository_asked_for("standard"), None);
    }

    #[test]
    fn a_failure_is_read_from_the_apis_error_object() {
        let body =
            serde_json::json!({"error": {"message": "no such file", "type": "not_found_error"}});
        assert_eq!(failure_message(&body), "no such file");
        assert_eq!(
            failure_message(&serde_json::json!({"error": "plain"})),
            "plain"
        );
    }
}
