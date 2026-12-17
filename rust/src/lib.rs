//! `maddy_core`: the native half of MaddyControl.
//!
//! Kotlin calls the two JNI entry points below through `MaddyBridge`. Input is
//! parsed deterministically first; only unmatched text is forwarded to the local
//! `llama-server` on 127.0.0.1:8080.

pub mod llm;
pub mod parser;

use jni::objects::{JObject, JString};
use jni::sys::{jboolean, jstring, JNI_FALSE, JNI_TRUE};
use jni::JNIEnv;

const SYSTEM_PROMPT: &str = "You are Maddy, a concise voice assistant living on the user's \
Android phone. Answer in one or two short sentences. Never claim to have performed an action \
on the phone; you can only talk.";

/// `MaddyBridge.processInput(input: String): String`
#[no_mangle]
pub extern "system" fn Java_com_maddy_control_MaddyBridge_processInput(
    mut env: JNIEnv<'_>,
    _bridge: JObject<'_>,
    input: JString<'_>,
) -> jstring {
    let text: String = match env.get_string(&input) {
        Ok(value) => value.into(),
        Err(_) => String::new(),
    };
    let json = process(&text);
    env.new_string(json)
        .map(|string| string.into_raw())
        .unwrap_or(std::ptr::null_mut())
}

/// `MaddyBridge.checkServer(): Boolean`
#[no_mangle]
pub extern "system" fn Java_com_maddy_control_MaddyBridge_checkServer(
    _env: JNIEnv<'_>,
    _bridge: JObject<'_>,
) -> jboolean {
    if llm::check_llama_health() {
        JNI_TRUE
    } else {
        JNI_FALSE
    }
}

/// The single entry point used by both JNI and the Rust tests.
pub fn process(input: &str) -> String {
    let input = input.trim();
    if input.is_empty() {
        return parser::Action::chat("Say something and I'll help.".to_string()).to_json();
    }

    if let Some(action) = parser::parse(input) {
        return action.to_json();
    }

    let reply = match llm::ask_llama(input, SYSTEM_PROMPT) {
        Ok(reply) => reply,
        Err(error) => error,
    };
    parser::Action::chat(reply).to_json()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_commands_never_touch_the_network() {
        // No llama-server is running under `cargo test`, so a network call
        // would surface the offline message instead of the parsed action.
        let json = process("turn off bluetooth not wifi");
        assert!(json.contains(r#""action":"toggle_bluetooth""#), "{json}");
        assert!(!json.contains("offline"), "{json}");
    }
}
