//! `swarmllm status` — query a running daemon's /v1/status endpoint.

pub async fn query_status(
    port: u16,
    access: &super::DaemonAccess,
    as_json: bool,
) -> anyhow::Result<()> {
    let data_dir = access.data_dir.as_path();
    let api_key = access.api_key.clone().unwrap_or_default();

    if api_key.is_empty() {
        eprintln!(
            "Warning: no API key found at {}/api_key",
            data_dir.display()
        );
        eprintln!("         (is the daemon running with this data directory?)");
    }

    let url = format!("{}/v1/status", super::daemon_base(port));
    // Progress chatter belongs on stderr, so `swarmllm status --json` can be
    // piped into `jq` without the first line breaking the parse.
    eprintln!("Querying daemon at {url}...");

    let client = super::daemon_client();
    let mut req = client.get(&url);
    if !api_key.is_empty() {
        req = req.header("Authorization", format!("Bearer {api_key}"));
    }

    match req.send().await {
        Ok(resp) => {
            let body = resp.text().await?;
            if crate::cli::body_is_auth_error(&body) {
                crate::cli::exit_api_key_rejected(data_dir, port);
            }
            match serde_json::from_str::<serde_json::Value>(&body) {
                Ok(json) if as_json => println!("{}", serde_json::to_string_pretty(&json)?),
                Ok(json) => print_summary(&json),
                // Not JSON at all — show whatever came back rather than hiding it.
                Err(_) => println!("{body}"),
            }
        }
        Err(_) => super::exit_daemon_unreachable(port),
    }

    Ok(())
}

/// Render the status payload the way `swarmllm peers` renders peers.
///
/// **Why this exists.** `status` is the first command most people run to check
/// their node is alive, and it printed a raw JSON object — while its sibling
/// `peers`, two lines away in the same CLI, printed a formatted table. For a
/// tool aimed at people who are not engineers, answering "is my node working?"
/// with a JSON blob is a worse answer than the same facts in a sentence.
///
/// `--json` keeps the exact previous output for anyone scripting against it,
/// and the "Querying…" line moved to stderr so that form pipes cleanly.
fn print_summary(json: &serde_json::Value) {
    let s = |k: &str| json.get(k).and_then(|v| v.as_str()).unwrap_or("unknown");
    let n = |k: &str| json.get(k).and_then(|v| v.as_u64());
    let list = |k: &str| -> Vec<String> {
        json.get(k)
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default()
    };

    println!("Node:      {} (v{})", s("status"), s("version"));
    println!("Node id:   {}", s("node_id"));
    // Named "Peer id" so `swarmllm status | grep -i "peer id"` — which
    // docs/NETWORKING.md tells anchor operators to run — finds it.
    match json.get("peer_id").and_then(|v| v.as_str()) {
        Some(p) => println!("Peer id:   {p}"),
        None => println!("Peer id:   not bound yet (still starting up)"),
    }

    // What the machine is computing right now. A worker still busy for a
    // client that has gone used to be visible only in `ps`, and the only way
    // to stop it was `kill -9` (gotcha #445).
    let workers: Vec<serde_json::Value> = json
        .get("workers")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();

    match json.get("model_loaded").and_then(|v| v.as_bool()) {
        Some(true) => println!("Model:     {} — loaded and ready", s("model_name")),
        // `model_loaded` describes the legacy whole-file loader only; a node
        // serving from shards keeps its models in the workers listed below,
        // and "none loaded" beside a running worker read as a contradiction.
        Some(false) if !workers.is_empty() => println!(
            "Model:     {} loaded from shards (listed under Workers)",
            workers.len()
        ),
        // Not an error: a node with no model still relays and serves peers.
        Some(false) => println!("Model:     none loaded (this node still helps the swarm)"),
        None => println!("Model:     unknown"),
    }
    if workers.is_empty() {
        println!("Workers:   none running (a model starts its worker on first use)");
    } else {
        println!("Workers:   {} running", workers.len());
        for w in &workers {
            println!("             {}", describe_worker(w));
        }
        if workers
            .iter()
            .any(|w| w.get("in_flight").and_then(|v| v.as_u64()).unwrap_or(0) > 0)
        {
            println!(
                "           (a worker still computing for a client that has gone can be retired \
                 with `swarmllm unload <model>` — the daemon stops it and frees its memory)"
            );
        }
    }

    match n("peers") {
        Some(0) => println!(
            "Peers:     none connected — this node is on its own for now, which is \
             normal for the first minute or two after starting"
        ),
        Some(1) => println!("Peers:     1 connected"),
        Some(p) => println!("Peers:     {p} connected"),
        None => println!("Peers:     unknown"),
    }

    if let Some(line) = describe_traffic(json.get("network_traffic")) {
        println!("Traffic:   {line}");
    }

    if let Some(line) = describe_relaying(json.get("network_traffic")) {
        println!("Relaying:  {line}");
    }

    if let Some(line) = describe_swarm_use(json.get("swarm_use")) {
        println!("Swarm use: {line}");
    }

    let downloading = list("models_downloading");
    if !downloading.is_empty() {
        println!("Fetching:  {}", downloading.join(", "));
    }

    let available = list("network_models");
    if available.is_empty() {
        println!("Available: no models seen on the network yet");
    } else {
        println!("Available: {} model(s) on the network", available.len());
        for m in &available {
            println!("             {m}");
        }
    }

    println!("\n(run with --json for the raw response)");
}

/// What this node is sending and receiving, in one line, or `None` when there
/// is nothing to say.
///
/// A person asking "is it me?" about their connection wants the CURRENT rate
/// first and the total second — the total alone cannot distinguish a node that
/// is busy now from one that was busy an hour ago. Absent rather than zero
/// while the figure is still being established, for the same reason the API
/// omits it: a confident 0 that means "not measured" is the answer this exists
/// to stop anyone getting.
///
/// A function rather than inline formatting so the wording can be pinned by a
/// test, like `describe_worker` below it.
fn describe_traffic(traffic: Option<&serde_json::Value>) -> Option<String> {
    let t = traffic?.as_object()?;
    let num = |k: &str| t.get(k).and_then(|v| v.as_f64());
    let total = |k: &str| t.get(k).and_then(|v| v.as_u64()).unwrap_or(0);
    let totals = format!(
        "{} sent, {} received since this node started",
        human_bytes(total("out_bytes")),
        human_bytes(total("in_bytes")),
    );
    match (num("out_bytes_per_sec"), num("in_bytes_per_sec")) {
        (Some(out), Some(inb)) => Some(format!(
            "{} up, {} down right now — {totals}",
            human_rate(out),
            human_rate(inb),
        )),
        // Two readings are needed for a rate and only one has been taken.
        _ => Some(format!("{totals} (rate not measured yet)")),
    }
}

/// Whether this node is carrying other people's traffic, and how much.
///
/// Printed only when it IS — a node that relays nothing has nothing to say, and
/// a line reading "no" on every machine is a line people stop reading.
///
/// It exists because the answer was previously invisible. `relay_forwarding_auto`
/// defaults on, so a node that becomes publicly reachable starts donating its
/// upload to strangers with no more notice than one INFO line at the moment it
/// happened; an operator discovered it months later while investigating their
/// bandwidth (field report 2026-09-20). Whatever the right default is, finding
/// out by accident is not acceptable on a home connection.
///
/// A function rather than inline formatting so the wording can be pinned by a
/// test, like `describe_traffic` above it.
fn describe_relaying(traffic: Option<&serde_json::Value>) -> Option<String> {
    let t = traffic?.as_object()?;
    if t.get("relaying_for_others").and_then(|v| v.as_bool()) != Some(true) {
        return None;
    }
    let forwarded = t
        .get("relay_bytes_forwarded")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    Some(format!(
        "yes — this node carries traffic for peers that cannot reach each other \
         directly ({} forwarded so far). Set network.relay_forwarding_auto = false \
         to stop.",
        human_bytes(forwarded),
    ))
}

/// Why other computers will not run this node's requests, or `None` when they
/// will (`daemon::state::swarm_use`). Printed only when they will not: a node
/// that shares nothing still SEES the swarm, and without this line its owner
/// meets the reason only as a refused chat.
fn describe_swarm_use(swarm_use: Option<&serde_json::Value>) -> Option<String> {
    let u = swarm_use?.as_object()?;
    let text = |k: &str| u.get(k).and_then(|v| v.as_str()).unwrap_or("?");
    let count = |k: &str| u.get(k).and_then(|v| v.as_u64()).unwrap_or(0);
    // Behind by the computers' word, this node's own check unable to vouch
    // (`SharedState::release_peers_run_unconfirmed`) — the dashboard's
    // "Out of date" panel says the same.
    if let Some(newest) = u.get("unconfirmed_newest").and_then(|v| v.as_str()) {
        return Some(format!(
            "off — computers on newer releases disconnect one two or more releases behind; \
             the ones this computer reached run {newest} and it runs {}. Its own update check \
             is off or cannot reach GitHub: set updates.mode = \"install\", or install {newest} \
             by hand from SwarmLLM's releases on GitHub; models held whole here still run.",
            text("running"),
        ));
    }
    match u.get("verdict").and_then(|v| v.as_str())? {
        // With auto-manage on (the default) a new install fetches its parts
        // itself in about a minute (2026-12-21): told to turn on what is on,
        // its owner would look for a fault that is not there.
        "too_few_parts" => Some(format!(
            "off — other computers run requests only for one that shares at least {} model \
             parts, and this one shares {}. {}; models held whole here still run.",
            count("parts_needed"),
            count("parts_held"),
            if u.get("auto_manage").and_then(|v| v.as_bool()) == Some(true) {
                "Auto-manage is on, so it fetches them by itself while it has room on disk — \
                 about a minute on a fast connection"
            } else {
                "Turn on auto-manage (auto_manage.enabled = true) and give it room on disk"
            },
        )),
        "too_far_behind" => Some(format!(
            "off — computers on newer releases disconnect one two or more releases behind, \
             and this one runs {} while {} is out. Update it (`swarmllm update`) to rejoin \
             the swarm; models held whole here still run.",
            text("running"),
            text("newest"),
        )),
        _ => None,
    }
}

/// Bytes, in the unit a person would use.
fn human_bytes(bytes: u64) -> String {
    const KB: f64 = 1024.0;
    let b = bytes as f64;
    if b < KB {
        format!("{bytes} B")
    } else if b < KB * KB {
        format!("{:.0} KB", b / KB)
    } else if b < KB * KB * KB {
        format!("{:.1} MB", b / (KB * KB))
    } else {
        format!("{:.2} GB", b / (KB * KB * KB))
    }
}

/// A rate in the unit people actually compare their connection against, which
/// is megaBITS per second — the number an internet plan is sold in. Reporting
/// bytes here is how a figure gets read as eight times smaller than it is.
fn human_rate(bytes_per_sec: f64) -> String {
    let mbps = bytes_per_sec * 8.0 / 1_000_000.0;
    if mbps < 0.1 {
        format!("{:.0} kbps", bytes_per_sec * 8.0 / 1000.0)
    } else {
        format!("{mbps:.2} Mbps")
    }
}

/// One worker, one line: what it runs, where, how busy, how long.
///
/// A function rather than inline formatting so the wording — the part a
/// person reads — can be pinned by a test.
fn describe_worker(w: &serde_json::Value) -> String {
    let s = |k: &str| w.get(k).and_then(|v| v.as_str()).unwrap_or("?");
    let n = |k: &str| w.get(k).and_then(|v| v.as_u64()).unwrap_or(0);
    let pid = w
        .get("pid")
        .and_then(|v| v.as_u64())
        .map(|p| format!("pid {p}"))
        .unwrap_or_else(|| "pid unknown".to_string());
    let split = (
        w.get("gpu_layers_on_card").and_then(|v| v.as_u64()),
        w.get("layers_total").and_then(|v| v.as_u64()),
    );
    let device = match (
        s("device"),
        w.get("cpu_reason").and_then(|v| v.as_str()),
        split,
    ) {
        (_, Some(reason), _) => format!("processor ({})", cpu_reason_in_words(reason)),
        // A hybrid split: the part on the card is the part worth naming,
        // because the rest is what makes it slower than "graphics card" reads.
        // With every layer there (its word table or experts in memory) no
        // layer is the processor's.
        (d, None, (Some(on), Some(total))) if on < total => {
            format!("{d} ({on} of {total} layers; the rest on the processor)")
        }
        (d, None, _) => d.to_string(),
    };
    let busy = match n("in_flight") {
        0 => "idle".to_string(),
        1 => "1 request in flight".to_string(),
        k => format!("{k} requests in flight"),
    };
    let dead = if w.get("dead").and_then(|v| v.as_bool()).unwrap_or(false) {
        "  (exiting)"
    } else {
        ""
    };
    format!(
        "{}  {pid}  {device}  {busy}  idle {}  up {}{dead}",
        s("model"),
        human_secs(n("idle_secs")),
        human_secs(n("age_secs")),
    )
}

/// The daemon's stable machine tags (`CpuReason::as_str`) in plain words. An
/// unknown tag is shown as it is rather than hidden.
fn cpu_reason_in_words(tag: &str) -> String {
    match tag {
        "not_enough_vram" => "not enough graphics memory for it".to_string(),
        "configured_cpu_only" => "configured to use the processor".to_string(),
        "gpu_too_old_for_this_build" => "graphics card too old for this build".to_string(),
        "gpu_stopped_responding" => {
            "the graphics card stopped responding — restart SwarmLLM".to_string()
        }
        "driver_not_answering" => {
            "the graphics driver is not answering (it may be resetting the card) — back on the card once it does"
                .to_string()
        }
        "cuda_libraries_missing" => {
            "NVIDIA's CUDA libraries are not installed — install them and restart SwarmLLM (the log names them)"
                .to_string()
        }
        other => other.to_string(),
    }
}

fn human_secs(secs: u64) -> String {
    match secs {
        s if s < 60 => format!("{s}s"),
        s if s < 3600 => format!("{}m", s / 60),
        s => format!("{}h {}m", s / 3600, (s % 3600) / 60),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The line someone reads when they are trying to work out whether
    /// SwarmLLM is what is saturating their connection. The rate comes first,
    /// in the unit their internet plan is sold in.
    #[test]
    fn traffic_is_reported_as_a_rate_a_person_can_compare() {
        let line = describe_traffic(Some(&serde_json::json!({
            "in_bytes": 130_000_000u64,
            "out_bytes": 112_000_000u64,
            "in_bytes_per_sec": 152_000.0,
            "out_bytes_per_sec": 163_000.0,
        })))
        .expect("a counted node reports its traffic");
        // Megabits, not megabytes: reporting bytes is how a figure gets read
        // as eight times smaller than it is.
        assert!(
            line.starts_with("1.30 Mbps up, 1.22 Mbps down right now"),
            "{line}"
        );
        assert!(line.contains("106.8 MB sent, 124.0 MB received"), "{line}");
    }

    /// One reading is not a rate. Saying so beats publishing a zero that reads
    /// as "this node is sending nothing".
    #[test]
    fn a_single_reading_says_the_rate_is_not_known_yet() {
        let line = describe_traffic(Some(&serde_json::json!({
            "in_bytes": 2048u64,
            "out_bytes": 1024u64,
            "in_bytes_per_sec": serde_json::Value::Null,
            "out_bytes_per_sec": serde_json::Value::Null,
        })))
        .expect("totals alone are still worth reporting");
        assert!(line.contains("rate not measured yet"), "{line}");
        assert!(line.starts_with("1 KB sent, 2 KB received"), "{line}");
    }

    /// Nothing counting means nothing printed — never a zero.
    #[test]
    fn a_node_with_no_counters_prints_no_traffic_line() {
        assert_eq!(describe_traffic(None), None);
        assert_eq!(describe_traffic(Some(&serde_json::Value::Null)), None);
    }

    /// A node donating its upload to strangers says so, and says how to stop.
    /// The default is ON for any publicly reachable node, and the only previous
    /// evidence was one INFO line at the moment it flipped.
    #[test]
    fn a_relaying_node_says_so_and_names_the_setting_that_stops_it() {
        let line = describe_relaying(Some(&serde_json::json!({
            "in_bytes": 1u64,
            "out_bytes": 1u64,
            "relaying_for_others": true,
            "relay_bytes_forwarded": 3_221_225_472u64,
        })))
        .expect("a relaying node reports it");
        assert!(line.contains("3.00 GB forwarded"), "{line}");
        assert!(
            line.contains("relay_forwarding_auto"),
            "an operator who does not want this must be told what to turn off: {line}"
        );
    }

    /// A node that is not relaying prints nothing, so the line means something
    /// when it does appear.
    #[test]
    fn a_node_that_relays_nothing_prints_no_relay_line() {
        assert_eq!(
            describe_relaying(Some(&serde_json::json!({
                "in_bytes": 1u64,
                "out_bytes": 1u64,
                "relaying_for_others": false,
                "relay_bytes_forwarded": 0u64,
            }))),
            None
        );
        // An older daemon's payload carries neither field.
        assert_eq!(
            describe_relaying(Some(&serde_json::json!({ "in_bytes": 1u64 }))),
            None
        );
        assert_eq!(describe_relaying(None), None);
    }

    /// The line a person reads for a worker stuck on a request nobody is
    /// waiting for: the model, the process, where it runs and why, how busy.
    #[test]
    fn a_busy_processor_worker_is_described_in_plain_words() {
        let w = serde_json::json!({
            "model": "qwen2.5-14b-instruct-q4-k-m",
            "pid": 2466031,
            "device": "processor",
            "cpu_reason": "not_enough_vram",
            "in_flight": 1,
            "idle_secs": 0,
            "age_secs": 1200,
            "dead": false,
        });
        let line = describe_worker(&w);
        assert!(line.starts_with("qwen2.5-14b-instruct-q4-k-m  pid 2466031  processor (not enough graphics memory for it)  1 request in flight"), "{line}");
        assert!(line.ends_with("idle 0s  up 20m"), "{line}");
    }

    /// An idle card worker, and a worker whose process is already going.
    #[test]
    fn an_idle_card_worker_and_a_dying_one_read_as_such() {
        let idle = serde_json::json!({
            "model": "llama-3.2-3b", "pid": 7, "device": "graphics card",
            "cpu_reason": null, "in_flight": 0, "idle_secs": 190, "age_secs": 7300, "dead": false,
        });
        assert_eq!(
            describe_worker(&idle),
            "llama-3.2-3b  pid 7  graphics card  idle  idle 3m  up 2h 1m"
        );
        let dying = serde_json::json!({
            "model": "m", "pid": null, "device": "processor", "cpu_reason": "configured_cpu_only",
            "in_flight": 2, "idle_secs": 5, "age_secs": 5, "dead": true,
        });
        let line = describe_worker(&dying);
        assert!(
            line.contains("pid unknown")
                && line.contains("2 requests in flight")
                && line.ends_with("(exiting)"),
            "{line}"
        );
    }

    /// Every tag the daemon can emit has words; the mapping is pinned against
    /// the enum itself so a renamed tag cannot silently fall through.
    #[test]
    fn every_processor_reason_has_words() {
        use swarmllm::inference::process_pool::CpuReason;
        for r in CpuReason::ALL {
            let tag = r.as_str();
            assert_ne!(cpu_reason_in_words(tag), tag, "no words for {tag}");
        }
    }

    /// A hybrid worker says how much of the model is on the card — the split
    /// used to exist only in one log line at spawn (gotcha #431's follow-up).
    #[test]
    fn a_hybrid_worker_names_its_split() {
        let w = serde_json::json!({
            "model": "qwen2.5-coder-7b", "pid": 4242, "device": "graphics card",
            "cpu_reason": null, "in_flight": 0, "idle_secs": 5, "age_secs": 60, "dead": false,
            "gpu_estimate_mb": 5232, "gpu_layers_on_card": 13, "layers_total": 28
        });
        let line = describe_worker(&w);
        assert!(
            line.contains("13 of 28 layers"),
            "the split must be readable from the line: {line}"
        );
        assert!(line.contains("rest on the processor"), "{line}");
        // A worker wholly on the card says nothing about layers.
        let whole = serde_json::json!({
            "model": "m", "pid": 1, "device": "graphics card", "cpu_reason": null,
            "in_flight": 0, "idle_secs": 5, "age_secs": 60, "dead": false, "gpu_estimate_mb": 1,
            "gpu_layers_on_card": null, "layers_total": null
        });
        assert!(!describe_worker(&whole).contains("layers"));
        // Nor one whose word table alone is in memory.
        let mut table = w.clone();
        table["gpu_layers_on_card"] = serde_json::json!(28);
        assert!(!describe_worker(&table).contains("layers"));
    }

    /// A node the swarm will not serve says why and what lifts it; one it will
    /// serve prints nothing.
    #[test]
    fn a_node_that_may_not_use_the_swarm_says_why_and_how_to_lift_it() {
        let few = serde_json::json!({
            "verdict": "too_few_parts", "parts_held": 0, "parts_needed": 2,
            "running": "0.3.271-alpha", "newest": "0.3.271-alpha", "auto_manage": false
        });
        let line = describe_swarm_use(Some(&few)).unwrap();
        assert!(line.contains("at least 2"), "{line}");
        assert!(line.contains("auto_manage.enabled = true"), "{line}");
        // On (the default): it is told the parts are on their way, never to
        // turn on what is on.
        let mut fetching = few.clone();
        fetching["auto_manage"] = serde_json::json!(true);
        let line = describe_swarm_use(Some(&fetching)).unwrap();
        assert!(line.contains("fetches them by itself"), "{line}");
        assert!(!line.contains("Turn on"), "{line}");
        let behind = serde_json::json!({
            "verdict": "too_far_behind", "parts_held": 40, "parts_needed": 2,
            "running": "0.3.268-alpha", "newest": "0.3.270-alpha", "auto_manage": true
        });
        let line = describe_swarm_use(Some(&behind)).unwrap();
        assert!(
            line.contains("0.3.268-alpha") && line.contains("0.3.270-alpha"),
            "{line}"
        );
        assert!(line.contains("swarmllm update"), "{line}");
        // Behind by the peers' word, its own check off: says so whatever the
        // verdict, and names the setting rather than an update notice.
        let unconfirmed = serde_json::json!({
            "verdict": "allowed", "parts_held": 40, "parts_needed": 2,
            "running": "0.3.333-alpha", "newest": "0.3.333-alpha",
            "unconfirmed_newest": "0.3.335-alpha", "auto_manage": true
        });
        let line = describe_swarm_use(Some(&unconfirmed)).unwrap();
        assert!(
            line.contains("0.3.333-alpha") && line.contains("0.3.335-alpha"),
            "{line}"
        );
        assert!(line.contains("updates.mode"), "{line}");
        let fine = serde_json::json!({"verdict": "allowed", "unconfirmed_newest": null});
        assert_eq!(describe_swarm_use(Some(&fine)), None);
        assert_eq!(describe_swarm_use(None), None);
    }
}
