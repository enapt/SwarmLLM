//! `swarmllm chat` — interactive terminal REPL against a running daemon.

use super::discover_model;

pub async fn run_chat(
    port: u16,
    access: &super::DaemonAccess,
    model_override: Option<String>,
    max_tokens: u32,
    temperature: Option<f32>,
) -> anyhow::Result<()> {
    use std::io::{BufRead, Write};

    let data_dir = access.data_dir.as_path();
    let api_key = access.api_key.clone().unwrap_or_default();
    super::bail_if_no_api_key(&api_key, data_dir)?;

    let base = super::daemon_base(port);
    let client = super::daemon_client();

    let model = discover_model(&client, &base, &api_key, model_override, data_dir, port).await?;

    println!("SwarmLLM Chat — model: {model}");
    println!("Type your message and press Enter. Type 'quit' or Ctrl-D to exit.\n");

    let mut messages: Vec<serde_json::Value> = Vec::new();
    let stdin = std::io::stdin();

    loop {
        print!("You: ");
        std::io::stdout().flush()?;

        let mut line = String::new();
        if stdin.lock().read_line(&mut line)? == 0 {
            // EOF (Ctrl-D)
            println!();
            break;
        }
        let input = line.trim();
        if input.is_empty() {
            continue;
        }
        if input == "quit" || input == "exit" {
            break;
        }

        messages.push(serde_json::json!({"role": "user", "content": input}));

        let mut body = serde_json::json!({
            "model": &model,
            "messages": &messages,
            "max_tokens": max_tokens,
        });
        if let Some(t) = temperature {
            body["temperature"] = t.into();
        }
        let http = client
            .post(format!("{base}/v1/chat/completions"))
            .header("Authorization", format!("Bearer {api_key}"))
            .json(&body)
            .send()
            .await?;
        // A rejected key would otherwise surface as the daemon's raw
        // `authentication_error` in the loop below, which says nothing about
        // the data directory that actually causes it.
        super::exit_if_api_key_rejected(http.status(), data_dir, port);
        let resp: serde_json::Value = http.json().await?;

        if let Some(err) = resp.get("error") {
            // Extract just the message field rather than dumping the full
            // JSON envelope. Falls back to the raw object if the shape is
            // unfamiliar (non-OpenAI provider error).
            let msg = err
                .get("message")
                .and_then(|v| v.as_str())
                .map(String::from)
                .unwrap_or_else(|| err.to_string());
            eprintln!("Error: {msg}");
            if let Some(hint) = err.get("hint").and_then(|v| v.as_str()) {
                eprintln!("Hint: {hint}");
            }
            messages.pop();
            continue;
        }

        let content = resp["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or("(no response)");
        println!("\nAssistant: {content}\n");

        messages.push(serde_json::json!({"role": "assistant", "content": content}));
    }

    Ok(())
}
