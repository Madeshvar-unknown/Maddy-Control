//! Minimal HTTP client for a `llama-server` running on the phone itself.
//!
//! Only plain HTTP to the loopback address is used, so the crate is built with
//! ureq's TLS features disabled (no OpenSSL, no rustls, fast NDK builds).

use serde_json::{json, Value};
use std::time::Duration;

const BASE: &str = "http://127.0.0.1:8080";
const OFFLINE: &str = "Maddy's local model is offline - start llama-server on 127.0.0.1:8080 and try again.";

/// Sends one chat completion request and returns the assistant text.
pub fn ask_llama(prompt: &str, system_prompt: &str) -> Result<String, String> {
    let body = json!({
        "messages": [
            { "role": "system", "content": system_prompt },
            { "role": "user", "content": prompt }
        ],
        "temperature": 0.4,
        "max_tokens": 256,
        "stream": false
    })
    .to_string();

    let agent = ureq::AgentBuilder::new()
        .timeout(Duration::from_secs(15))
        .build();

    let response = match agent
        .post(&format!("{BASE}/v1/chat/completions"))
        .set("Content-Type", "application/json")
        .send_string(&body)
    {
        Ok(response) => response,
        Err(ureq::Error::Status(code, _)) => {
            return Err(format!("llama-server answered with HTTP {code}."))
        }
        Err(_) => return Err(OFFLINE.to_string()),
    };

    let body = response
        .into_string()
        .map_err(|_| "Could not read the llama-server response.".to_string())?;
    parse_completion(&body)
}

/// `GET /health`: true when the server answers 200 (it returns 503 while loading).
pub fn check_llama_health() -> bool {
    let agent = ureq::AgentBuilder::new()
        .timeout(Duration::from_secs(2))
        .build();
    agent.get(&format!("{BASE}/health")).call().is_ok()
}

fn parse_completion(body: &str) -> Result<String, String> {
    let value: Value =
        serde_json::from_str(body).map_err(|_| "llama-server returned invalid JSON.".to_string())?;
    let content = value["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or("")
        .trim();
    if content.is_empty() {
        return Err("llama-server returned an empty reply.".to_string());
    }
    Ok(content.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_the_assistant_message() {
        let body = r#"{"choices":[{"message":{"role":"assistant","content":" Hello! "}}]}"#;
        assert_eq!(parse_completion(body).unwrap(), "Hello!");
    }

    #[test]
    fn rejects_broken_payloads() {
        assert!(parse_completion("not json").is_err());
        assert!(parse_completion(r#"{"choices":[]}"#).is_err());
    }
}
