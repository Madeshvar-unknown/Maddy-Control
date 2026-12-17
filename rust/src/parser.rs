//! Deterministic voice/text command parser.
//!
//! `parse` returns `Some(Action)` only when the input is unambiguously a device
//! command; anything else is left for the local model (`llm::ask_llama`).

use serde::Serialize;

/// The JSON object handed back to Kotlin. Every key is always present so the
/// Kotlin side can `optString` without null checks.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Action {
    pub action: String,
    pub target: String,
    pub value: String,
    pub reply: String,
}

impl Action {
    pub fn new(action: &str, target: &str, value: &str, reply: String) -> Self {
        Self {
            action: action.to_string(),
            target: target.to_string(),
            value: value.to_string(),
            reply,
        }
    }

    /// The LLM-backed fallback action.
    pub fn chat(reply: String) -> Self {
        Self::new("chat", "", "", reply)
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string(self).unwrap_or_else(|_| {
            r#"{"action":"chat","target":"","value":"","reply":"Internal error."}"#.to_string()
        })
    }
}

/// Parses `input` into a device action, or `None` when the local model should answer.
pub fn parse(input: &str) -> Option<Action> {
    let tokens = normalize(input);
    if tokens.is_empty() {
        return None;
    }

    nav(&tokens)
        .or_else(|| dump(&tokens))
        .or_else(|| open_app(&tokens))
        .or_else(|| toggle(&tokens))
        .or_else(|| click_text(input))
}

// ---------------------------------------------------------------------------
// Normalisation: lowercase, punctuation to spaces, STT typo pairs merged.
// ---------------------------------------------------------------------------

fn normalize(input: &str) -> Vec<String> {
    let words: Vec<String> = input
        .to_lowercase()
        .chars()
        .map(|c| if c.is_alphanumeric() { c } else { ' ' })
        .collect::<String>()
        .split_whitespace()
        .map(str::to_string)
        .collect();

    let mut out = Vec::with_capacity(words.len());
    let mut index = 0;
    while index < words.len() {
        let merged = if index + 2 <= words.len() {
            phrase(&words[index..index + 2]).map(|canonical| (canonical, 2))
        } else {
            None
        };
        match merged {
            Some((canonical, size)) => {
                out.push(canonical.to_string());
                index += size;
            }
            None => {
                out.push(single(&words[index]));
                index += 1;
            }
        }
    }
    out
}

/// Collapses the multi-word forms speech-to-text produces into one canonical token.
fn phrase(words: &[String]) -> Option<&'static str> {
    let a = words[0].as_str();
    let b = words.get(1).map(String::as_str).unwrap_or("");
    match (a, b) {
        ("wi", "fi") | ("wi", "fyi") => Some("wifi"),
        ("blue", "tooth") => Some("bluetooth"),
        ("flash", "light") => Some("torch"),
        ("mobile", "data") | ("cell", "data") | ("cellular", "data") => Some("data"),
        ("do", "not") | ("don", "t") | ("does", "not") => Some("dont"),
        ("go", "back") | ("press", "back") | ("navigate", "back") => Some("back"),
        ("go", "home") | ("press", "home") | ("navigate", "home") => Some("home"),
        ("dump", "screen") => Some("dump"),
        ("flash", "torch") => Some("torch"),
        ("wi", "fis") => Some("wifi"),
        _ => None,
    }
}

/// Single-token aliases (`wifi`, `flashlight`, `4g`, ...).
fn single(word: &str) -> String {
    match word {
        "flashlight" => "torch",
        "internet" | "wireless" | "wlan" => "wifi",
        "bt" => "bluetooth",
        "cellular" | "lte" | "4g" | "5g" => "data",
        _ => word,
    }
    .to_string()
}

// ---------------------------------------------------------------------------
// Radio toggles with contrastive negation.
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq)]
enum Device {
    Wifi,
    Bluetooth,
    Data,
    Torch,
}

impl Device {
    fn from_token(token: &str) -> Option<Self> {
        match token {
            "wifi" | "wireless" | "internet" | "wlan" => Some(Self::Wifi),
            "bluetooth" => Some(Self::Bluetooth),
            "data" | "mobile" | "cellular" | "lte" | "4g" | "5g" => Some(Self::Data),
            "torch" | "flash" | "lamp" => Some(Self::Torch),
            _ => None,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Wifi => "Wi-Fi",
            Self::Bluetooth => "Bluetooth",
            Self::Data => "Mobile data",
            Self::Torch => "the flashlight",
        }
    }

    fn action(self) -> &'static str {
        match self {
            Self::Wifi => "toggle_wifi",
            Self::Bluetooth => "toggle_bluetooth",
            Self::Data => "toggle_data",
            Self::Torch => "toggle_torch",
        }
    }
}

/// Words that disqualify a nearby device mention ("not Wi-Fi", "don't touch Bluetooth").
const NEGATORS: &[&str] = &[
    "not", "dont", "doesnt", "no", "never", "except", "without", "skip", "besides",
];

/// A device name alone is not enough: "my wifi is broken" must reach the model.
const TOGGLE_VERBS: &[&str] = &[
    "turn", "toggle", "enable", "disable", "switch", "activate", "deactivate", "on", "off",
    "start", "stop", "power", "kill", "put", "leave",
];

const OFF_WORDS: &[&str] = &[
    "off", "disable", "disabled", "deactivate", "stop", "kill", "block",
];
const ON_WORDS: &[&str] = &["on", "enable", "enabled", "activate", "start", "connect"];

/// A mention is negated when a negative word sits in the three tokens before it
/// ("turn off Bluetooth not Wi-Fi" -> Wi-Fi is the negated one).
fn is_negated(tokens: &[String], index: usize) -> bool {
    let start = index.saturating_sub(3);
    tokens[start..index]
        .iter()
        .any(|token| NEGATORS.contains(&token.as_str()))
}

/// On/off/toggle, read from the words closest to the chosen device mention.
fn polarity(tokens: &[String], index: usize) -> &'static str {
    let start = index.saturating_sub(3);
    let end = (index + 3).min(tokens.len());
    let mut best: Option<(usize, &'static str)> = None;

    for (offset, token) in tokens[start..end].iter().enumerate() {
        let value = if OFF_WORDS.contains(&token.as_str()) {
            "off"
        } else if ON_WORDS.contains(&token.as_str()) {
            "on"
        } else {
            continue;
        };
        let distance = (start + offset).abs_diff(index);
        // `<=` lets a trailing word win: "wifi off" is off.
        if best.map_or(true, |(closest, _)| distance <= closest) {
            best = Some((distance, value));
        }
    }
    best.map(|(_, value)| value).unwrap_or("toggle")
}

fn toggle(tokens: &[String]) -> Option<Action> {
    let mentions: Vec<(usize, Device)> = tokens
        .iter()
        .enumerate()
        .filter_map(|(index, token)| Device::from_token(token).map(|device| (index, device)))
        .collect();
    if mentions.is_empty() {
        return None;
    }
    let has_verb = tokens
        .iter()
        .any(|token| TOGGLE_VERBS.contains(&token.as_str()));
    if !has_verb {
        return None;
    }

    // First mention that the speaker did not rule out.
    let (index, device) = *mentions.iter().find(|(index, _)| !is_negated(tokens, *index))?;
    let value = polarity(tokens, index);
    let reply = match value {
        "on" => format!("Turning on {}.", device.label()),
        "off" => format!("Turning off {}.", device.label()),
        _ => format!("Toggling {}.", device.label()),
    };
    Some(Action::new(device.action(), device.label(), value, reply))
}

// ---------------------------------------------------------------------------
// Navigation, screen dump, app launch.
// ---------------------------------------------------------------------------

fn nav(tokens: &[String]) -> Option<Action> {
    let first = tokens.first().map(String::as_str);
    if tokens.len() <= 2 {
        match first {
            Some("back") => return Some(Action::new("press_back", "", "", "Going back.".to_string())),
            Some("home") => return Some(Action::new("press_home", "", "", "Going home.".to_string())),
            _ => {}
        }
    }
    None
}

fn dump(tokens: &[String]) -> Option<Action> {
    let has = |word: &str| tokens.iter().any(|token| token == word);
    let describes_screen = has("screen") || has("display");
    if has("dump") || (describes_screen && has("read")) || (describes_screen && has("show")) {
        return Some(Action::new(
            "dump_screen",
            "",
            "",
            "Reading the screen.".to_string(),
        ));
    }
    None
}

// ---------------------------------------------------------------------------
// "open youtube" -> package name.
// ---------------------------------------------------------------------------

/// (spoken alias, package, display name). Covers the apps the K13 ships with.
const APP_ALIASES: &[(&str, &str, &str)] = &[
    ("youtube", "com.google.android.youtube", "YouTube"),
    ("yt", "com.google.android.youtube", "YouTube"),
    ("whatsapp", "com.whatsapp", "WhatsApp"),
    ("chrome", "com.android.chrome", "Chrome"),
    ("browser", "com.android.chrome", "Chrome"),
    ("settings", "com.android.settings", "Settings"),
    ("setting", "com.android.settings", "Settings"),
    ("camera", "com.oppo.camera", "Camera"),
    ("instagram", "com.instagram.android", "Instagram"),
    ("telegram", "org.telegram.messenger", "Telegram"),
    ("facebook", "com.facebook.katana", "Facebook"),
    ("maps", "com.google.android.apps.maps", "Maps"),
    ("gmail", "com.google.android.gm", "Gmail"),
    ("spotify", "com.spotify.music", "Spotify"),
    ("discord", "com.discord", "Discord"),
    ("netflix", "com.netflix.mediaclient", "Netflix"),
    ("phone", "com.android.dialer", "Phone"),
    ("dialer", "com.android.dialer", "Phone"),
    ("messages", "com.google.android.apps.messaging", "Messages"),
];

fn open_app(tokens: &[String]) -> Option<Action> {
    let verb = tokens
        .iter()
        .position(|token| matches!(token.as_str(), "open" | "launch" | "start" | "run"))?;
    for token in &tokens[verb + 1..] {
        if let Some((_, package, display)) = APP_ALIASES
            .iter()
            .find(|(alias, _, _)| alias == token)
        {
            return Some(Action::new(
                "open_app",
                package,
                "",
                format!("Opening {display}."),
            ));
        }
    }
    None
}

// ---------------------------------------------------------------------------
// "tap Send" / "click Allow" -> click by visible label.
// ---------------------------------------------------------------------------

const CLICK_VERBS: &[&str] = &["tap", "click", "press", "hit", "touch"];

fn click_text(input: &str) -> Option<Action> {
    let mut words = input.split_whitespace();
    let verb = words
        .next()?
        .trim_matches(|c: char| !c.is_alphanumeric())
        .to_lowercase();
    if !CLICK_VERBS.contains(&verb.as_str()) {
        return None;
    }

    let rest = words.collect::<Vec<_>>().join(" ");
    let target = clean_target(&rest);
    if target.is_empty() {
        return None;
    }

    // "press back" / "click home" usually arrive with extra words attached.
    if target.eq_ignore_ascii_case("back") {
        return Some(Action::new("press_back", "", "", "Going back.".to_string()));
    }
    if target.eq_ignore_ascii_case("home") {
        return Some(Action::new("press_home", "", "", "Going home.".to_string()));
    }

    Some(Action::new(
        "click_text",
        &target,
        "",
        format!("Tapping \"{target}\"."),
    ))
}

/// Strips quotes, articles ("the Send button" -> "Send") and trailing UI nouns.
fn clean_target(rest: &str) -> String {
    let mut text = rest.trim().trim_matches(|c: char| {
        c == '"' || c == '\'' || c == ',' || c == '.' || c == '!' || c == '?'
    });

    for article in ["the ", "a ", "an "] {
        if text.to_lowercase().starts_with(article) {
            text = &text[article.len()..];
            break;
        }
    }

    let lower = text.to_lowercase();
    for suffix in [" button", " icon", " option", " tab", " link"] {
        if lower.ends_with(suffix) {
            text = &text[..text.len() - suffix.len()];
            break;
        }
    }
    text.trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn action(input: &str) -> Action {
        parse(input).unwrap_or_else(|| panic!("expected an action for {input:?}"))
    }

    #[test]
    fn contrastive_negation_picks_the_positive_mention() {
        let off = action("turn off Bluetooth not Wi-Fi");
        assert_eq!(off.action, "toggle_bluetooth");
        assert_eq!(off.value, "off");

        let on = action("turn on Wi-Fi, don't touch Bluetooth");
        assert_eq!(on.action, "toggle_wifi");
        assert_eq!(on.value, "on");
    }

    #[test]
    fn typo_tolerant_aliases() {
        assert_eq!(action("wi fi off").action, "toggle_wifi");
        assert_eq!(action("turn blue tooth on").action, "toggle_bluetooth");
        assert_eq!(action("flash light on").action, "toggle_torch");
        assert_eq!(action("switch off mobile data").action, "toggle_data");
    }

    #[test]
    fn direct_intents() {
        assert_eq!(action("open YouTube").target, "com.google.android.youtube");
        assert_eq!(action("launch whatsapp").target, "com.whatsapp");
        assert_eq!(action("open the camera").target, "com.oppo.camera");
        assert_eq!(action("press back").action, "press_back");
        assert_eq!(action("go home").action, "press_home");
        assert_eq!(action("dump the screen").action, "dump_screen");
        assert_eq!(action("tap Send").target, "Send");
        assert_eq!(action("click the Allow button").target, "Allow");
    }

    #[test]
    fn conversational_input_is_left_to_the_model() {
        assert!(parse("my wifi is broken").is_none());
        assert!(parse("hey maddy how are you").is_none());
        assert!(parse("").is_none());
    }

    #[test]
    fn json_has_every_key() {
        let json = action("toggle wifi").to_json();
        for key in ["action", "target", "value", "reply"] {
            assert!(json.contains(&format!("\"{key}\"")), "missing {key} in {json}");
        }
    }
}

