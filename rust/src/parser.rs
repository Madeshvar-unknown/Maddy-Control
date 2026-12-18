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
        .or_else(|| whatsapp(&tokens, input))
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
        ("whats", "app") | ("what", "sapp") | ("whats", "up") => Some("whatsapp"),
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
// "send whatsapp to Riya saying I'm late" -> whatsapp_send.
// ---------------------------------------------------------------------------

/// Words that end the contact name and start the message.
const MESSAGE_MARKERS: &[&str] = &["saying", "say", "that", "message", "msg", "text", "with"];

/// Words skipped between the WhatsApp verb and the contact name.
const MESSAGE_LEAD_INS: &[&str] = &[
    "to", "a", "an", "the", "my", "our", "message", "msg", "text", "whatsapp", "please",
];

fn whatsapp(tokens: &[String], input: &str) -> Option<Action> {
    let at = tokens.iter().position(|token| token == "whatsapp")?;
    let first = tokens.first().map(String::as_str).unwrap_or("");

    // Form 2: "message <contact> on whatsapp [<message>]".
    if matches!(first, "message" | "msg" | "text" | "send") && at > 1 {
        if let Some(end) = tokens[..at]
            .iter()
            .position(|token| token == "on" || token == "in")
        {
            let contact: Vec<&str> = tokens[1..end]
                .iter()
                .filter(|token| !MESSAGE_LEAD_INS.contains(&token.as_str()))
                .map(String::as_str)
                .collect();
            let message: Vec<&str> = tokens[at + 1..].iter().map(String::as_str).collect();
            return build_whatsapp(&contact, &message.join(" "));
        }
    }

    // Form 1: "send whatsapp to <contact> [saying <message>]".
    if matches!(first, "send" | "tell" | "text" | "msg" | "message") && at > 0 {
        let start = tokens[at + 1..]
            .iter()
            .position(|token| !MESSAGE_LEAD_INS.contains(&token.as_str()))
            .map(|offset| at + 1 + offset)?;
        let boundary = tokens[start..]
            .iter()
            .position(|token| MESSAGE_MARKERS.contains(&token.as_str()))
            .map(|offset| start + offset);
        let contact: Vec<&str> = match boundary {
            Some(end) => tokens[start..end].iter().map(String::as_str).collect(),
            None => tokens[start..].iter().map(String::as_str).collect(),
        };
        let message = boundary
            .map(|end| raw_tail(input, &tokens[end]))
            .unwrap_or_default();
        return build_whatsapp(&contact, &message);
    }

    // Form 3: "whatsapp <contact> [<message>]".
    if at == 0 {
        let contact = tokens.get(1)?;
        let message: Vec<&str> = tokens[2..]
            .iter()
            .filter(|token| !FILLER_WORDS.contains(&token.as_str()))
            .map(String::as_str)
            .collect();
        return build_whatsapp(&[contact.as_str()], &message.join(" "));
    }

    None
}

fn build_whatsapp(contact: &[&str], message: &str) -> Option<Action> {
    let name = contact.join(" ").trim().to_string();
    if name.is_empty() {
        return None;
    }
    let display = title_case(&name);
    let body = message.trim();
    if body.is_empty() {
        return Some(Action::new(
            "whatsapp_open_chat",
            &display,
            "",
            format!("Opening WhatsApp chat with {display}. What should I send?"),
        ));
    }
    Some(Action::new(
        "whatsapp_send",
        &display,
        body,
        format!("Sending WhatsApp message to {display}."),
    ))
}

/// Everything after the last occurrence of [marker] in the raw input, so the
/// message keeps its own capitalisation and apostrophes.
fn raw_tail(input: &str, marker: &str) -> String {
    let lower = input.to_lowercase();
    let mut search_from = 0;
    let mut cut = None;
    while let Some(found) = lower[search_from..].find(marker) {
        let start = search_from + found;
        let end = start + marker.len();
        let before_ok = start == 0
            || !lower[..start]
                .chars()
                .next_back()
                .map(|c| c.is_alphanumeric())
                .unwrap_or(false);
        let after_ok = !lower[end..]
            .chars()
            .next()
            .map(|c| c.is_alphanumeric())
            .unwrap_or(false);
        if before_ok && after_ok {
            cut = Some(end);
        }
        search_from = end;
    }
    match cut {
        Some(end) => input[end..]
            .trim()
            .trim_matches(|c: char| c == ',' || c == ':' || c == '-' || c == '"' || c == '\'')
            .trim()
            .to_string(),
        None => String::new(),
    }
}

/// "riya sharma" -> "Riya Sharma" for the spoken reply.
fn title_case(text: &str) -> String {
    text.split_whitespace()
        .map(capitalize)
        .collect::<Vec<_>>()
        .join(" ")
}

// ---------------------------------------------------------------------------
// "open <any app>" -> package name, or the spoken name for Kotlin to resolve.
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

/// Leading words that are never part of an app name.
const FILLER_WORDS: &[&str] = &["the", "a", "an", "my", "our", "this", "that", "please"];

/// Longest spoken app name forwarded to Kotlin ("open google play store").
const MAX_APP_NAME_WORDS: usize = 4;

/// Words that mean the sentence is not an app launch ("open it for me").
const APP_NAME_STOP_WORDS: &[&str] = &[
    "it", "them", "me", "us", "up", "again", "now", "then", "and", "for", "to", "with", "please",
    "door", "window", "menu", "anymore", "later",
];

/// Trailing words that are not part of the app name ("open the banking app").
const APP_NAME_TRAILERS: &[&str] = &["app", "application", "please", "now"];

/// Polite sentence openers ignored before a launch trigger.
const POLITE_PREFIXES: &[&[&str]] = &[
    &["can", "you"],
    &["could", "you"],
    &["would", "you"],
    &["hey", "maddy"],
    &["maddy"],
    &["please"],
];

/// Launch phrases. Single-word triggers keep alias package mapping; multi-word
/// conversational triggers forward the spoken app name to Kotlin.
const LAUNCH_TRIGGERS: &[&[&str]] = &[
    &["open"],
    &["launch"],
    &["start"],
    &["run"],
    &["go", "to"],
    &["switch", "to"],
    &["take", "me", "to"],
    &["show", "me"],
];

fn strip_polite_prefix(mut tokens: &[String]) -> &[String] {
    'outer: loop {
        for prefix in POLITE_PREFIXES {
            if tokens.len() >= prefix.len()
                && prefix
                    .iter()
                    .zip(tokens.iter())
                    .all(|(word, token)| *word == token.as_str())
            {
                tokens = &tokens[prefix.len()..];
                continue 'outer;
            }
        }
        return tokens;
    }
}

/// Returns `(start_index, length)` of the earliest launch trigger in [tokens].
fn find_launch_trigger(tokens: &[String]) -> Option<(usize, usize)> {
    for index in 0..tokens.len() {
        for trigger in LAUNCH_TRIGGERS {
            let end = index + trigger.len();
            if end <= tokens.len()
                && trigger
                    .iter()
                    .zip(&tokens[index..end])
                    .all(|(word, token)| *word == token.as_str())
            {
                return Some((index, trigger.len()));
            }
        }
    }
    None
}

fn open_app(tokens: &[String]) -> Option<Action> {
    let tokens = strip_polite_prefix(tokens);
    let (trigger_start, trigger_len) = find_launch_trigger(tokens)?;
    let rest = skip_filler(&tokens[trigger_start + trigger_len..]);
    if rest.is_empty() {
        return None;
    }

    // Existing single-word triggers keep their package alias mapping.
    if trigger_len == 1 {
        for token in rest {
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
    }

    // Unknown or conversationally named app: hand the spoken name to Kotlin,
    // which resolves it against the installed launcher activities.
    let mut name: Vec<&str> = rest
        .iter()
        .take(MAX_APP_NAME_WORDS)
        .map(String::as_str)
        .collect();
    while !name.is_empty() && APP_NAME_TRAILERS.contains(&name[name.len() - 1]) {
        name.pop();
    }
    if name.is_empty() || name.iter().any(|word| APP_NAME_STOP_WORDS.contains(word)) {
        return None;
    }

    let spoken = name.join(" ");
    let display = capitalize(&spoken);
    Some(Action::new(
        "open_app",
        &spoken,
        "",
        format!("Opening {display}."),
    ))
}

/// Drops leading articles and possessives ("open the camera", "open my bank").
fn skip_filler(tokens: &[String]) -> &[String] {
    let mut start = 0;
    while start < tokens.len() && FILLER_WORDS.contains(&tokens[start].as_str()) {
        start += 1;
    }
    &tokens[start..]
}

/// Upper-cases the first character, leaving the rest of the phrase untouched.
fn capitalize(text: &str) -> String {
    let mut chars = text.chars();
    match chars.next() {
        Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
        None => String::new(),
    }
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
        assert!(parse("open it for me").is_none());
        assert!(parse("").is_none());
    }

    #[test]
    fn unknown_apps_are_forwarded_by_spoken_name() {
        let app = action("open my banking app");
        assert_eq!(app.action, "open_app");
        assert_eq!(app.target, "banking");
        assert_eq!(app.reply, "Opening Banking.");

        let store = action("launch google play store");
        assert_eq!(store.target, "google play store");
        assert_eq!(store.action, "open_app");
    }

    #[test]
    fn whatsapp_send_forms() {
        let spoken = action("send whatsapp to Riya Sharma saying I am late");
        assert_eq!(spoken.action, "whatsapp_send");
        assert_eq!(spoken.target, "Riya Sharma");
        assert_eq!(spoken.value, "I am late");
        assert_eq!(spoken.reply, "Sending WhatsApp message to Riya Sharma.");

        let middle = action("message john on whatsapp running late");
        assert_eq!(middle.action, "whatsapp_send");
        assert_eq!(middle.target, "John");
        assert_eq!(middle.value, "running late");

        let short = action("whatsapp john hello there");
        assert_eq!(short.action, "whatsapp_send");
        assert_eq!(short.target, "John");
        assert_eq!(short.value, "hello there");
    }

    #[test]
    fn incomplete_whatsapp_opens_chat_and_asks_for_message() {
        for input in [
            "send whatsapp to mom",
            "whatsapp mom",
            "message mom on whatsapp",
        ] {
            let action = action(input);
            assert_eq!(action.action, "whatsapp_open_chat", "{input}");
            assert_eq!(action.target, "Mom", "{input}");
            assert_eq!(action.value, "", "{input}");
            assert_eq!(
                action.reply,
                "Opening WhatsApp chat with Mom. What should I send?",
                "{input}"
            );
        }
        assert!(parse("whatsapp").is_none());
    }

    #[test]
    fn conversational_and_polite_open_app_phrases() {
        let fake = action("open the fake app please");
        assert_eq!(fake.action, "open_app");
        assert_eq!(fake.target, "fake");

        for input in [
            "go to YouTube",
            "can you go to WhatsApp",
            "could you please open the fake app",
            "hey maddy launch Spotify",
            "maddy start calculator",
            "switch to Instagram",
            "take me to Netflix",
            "show me Discord",
        ] {
            let action = action(input);
            assert_eq!(action.action, "open_app", "{input}");
        }

        assert_eq!(action("go to YouTube").target, "youtube");
        assert_eq!(action("can you go to WhatsApp").target, "whatsapp");
        assert_eq!(action("switch to Instagram").target, "instagram");
        assert_eq!(action("take me to Netflix").target, "netflix");
        assert_eq!(action("show me Discord").target, "discord");
        assert_eq!(action("open YouTube").target, "com.google.android.youtube");
    }

    #[test]
    fn json_has_every_key() {
        let json = action("toggle wifi").to_json();
        for key in ["action", "target", "value", "reply"] {
            assert!(json.contains(&format!("\"{key}\"")), "missing {key} in {json}");
        }
    }
}

