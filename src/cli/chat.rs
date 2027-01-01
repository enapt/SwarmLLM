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

        let choice = &resp["choices"][0];
        let content = choice["message"]["content"].as_str().unwrap_or_default();
        if content.trim().is_empty() {
            println!("\n{}\n", what_came_instead(choice, max_tokens));
            // Asked again, it is the same question: no empty turn beside it.
            messages.pop();
            continue;
        }
        println!("\nAssistant: {content}\n");

        messages.push(serde_json::json!({"role": "assistant", "content": content}));
    }

    Ok(())
}

/// What to show where a reply has no answer in it: what the model thought, and why
/// there is no more. Shown as a blank until 2027-01, which read as a broken model
/// (field report 2026-12-31: every reply of a thinking model empty at 4,000 tokens).
fn what_came_instead(choice: &serde_json::Value, max_tokens: u32) -> String {
    let thought = choice["message"]["reasoning_content"]
        .as_str()
        .unwrap_or_default()
        .trim();
    let cut_short = choice["finish_reason"] == "length";
    match (thought.is_empty(), cut_short) {
        (true, _) => "(The model gave no answer. Try asking again.)".into(),
        (false, true) => format!(
            "Assistant (thinking): {thought}\n\n(No answer yet: the model was still thinking when \
             it reached the limit of {max_tokens} tokens for one reply. Give it more with \
             --max-tokens {}.)",
            max_tokens.saturating_mul(2)
        ),
        (false, false) => format!(
            "Assistant (thinking): {thought}\n\n(The model ended there, without an answer. Try \
             asking again.)"
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::what_came_instead;
    use serde_json::json;

    #[test]
    fn a_reply_that_is_all_thinking_is_not_shown_as_a_blank() {
        let thinking = json!({"message": {"content": "", "reasoning_content": "Two towns, so"},
            "finish_reason": "length"});
        let shown = what_came_instead(&thinking, 4000);
        assert!(shown.contains("Two towns, so"), "{shown}");
        assert!(shown.contains("limit of 4000 tokens"), "{shown}");
        assert!(shown.contains("--max-tokens 8000"), "{shown}");

        let ended = json!({"message": {"content": null, "reasoning_content": "Two towns"},
            "finish_reason": "stop"});
        let shown = what_came_instead(&ended, 4000);
        assert!(shown.contains("Two towns"), "{shown}");
        assert!(!shown.contains("limit"), "{shown}");

        let nothing = json!({"message": {"content": ""}, "finish_reason": "stop"});
        assert!(what_came_instead(&nothing, 4000).contains("no answer"));
    }
}
