//! On-device tool-calling router backed by Cactus Needle 3 (`libcactus.a`).
//!
//! Android builds mmap `filesDir/needle3.cact` read-only and keep the mapping
//! alive for the lifetime of the loaded engine handle so weights stay paged
//! from disk instead of inflating the app heap.

use serde::Serialize;
use serde_json::{json, Value};

pub const CONFIDENCE_EXECUTE: f64 = 0.65;
pub const CONFIDENCE_CONFIRM: f64 = 0.45;
/// Below this confidence (or when no tool is returned), route to the Tier 2 agent.
pub const AGENT_FALLBACK_THRESHOLD: f64 = 0.45;
pub const WAKE_AGENT_TOOL: &str = "wake_maddy_agent";

pub const ALLOWED_TOOLS: &[&str] = &[
    "open_app",
    "set_wifi",
    "set_bluetooth",
    "open_settings",
    "find_duplicates",
    "search_pdfs",
    "scan_device_health",
    "web_search",
    "shop_search",
    "set_alarm",
    "add_reminder",
    "save_note",
    "search_notes",
    "wake_maddy_agent",
];

pub const ALLOWED_SETTINGS_SECTIONS: &[&str] = &["developer", "usb_debugging"];

#[cfg(target_os = "android")]
const SYSTEM_PROMPT: &str = "You are MaddyControl's fast on-device device-reflex router on Android. \
Pick the single best matching device tool for the user's command. \
Use set_alarm for alarms, add_reminder for reminders, save_note/search_notes for notes, \
find_duplicates for duplicate scans, search_pdfs to find, locate, pull up, or share PDFs/certificates, \
and scan_device_health for phone health, battery drain, RAM, temperature, or active app questions. \
Use web_search for searching the web, Google, or latest news, and shop_search for Amazon.in/Flipkart prices or shopping comparisons in India. \
Use wake_maddy_agent only for organizing files, summarizing/reading PDF contents, or general chat. \
Keep argument values faithful to what the user said.";

#[cfg(target_os = "android")]
const TOOL_INDEX_FILENAME: &str = "needle3_tools_v3.idx";
#[cfg(target_os = "android")]
const MAX_NEW_TOKENS: i32 = 256;
#[cfg(target_os = "android")]
const OUT_BUFFER_SIZE: usize = 65_536;

/// Flat JSON schema list consumed directly by `cactus_init`.
pub fn tool_schemas_json() -> &'static str {
    r#"[
  {
    "name": "open_app",
    "description": "Open, go to, launch, start, switch to, or take the user to an installed app.",
    "triggers": ["(?i)\\b(open|go to|launch|switch to|start|take me to)\\b(?!.*\\b(settings?|wi-?fi|bluetooth)\\b)"],
    "parameters": {
      "type": "object",
      "properties": {
        "app_name": {
          "type": "string",
          "description": "Name of the app to open, such as YouTube, WhatsApp, Chrome, Camera, Calculator, or Spotify."
        }
      },
      "required": ["app_name"]
    }
  },
  {
    "name": "set_wifi",
    "description": "Turn Wi-Fi on or off, enable or disable wireless internet.",
    "parameters": {
      "type": "object",
      "properties": {
        "state": {
          "type": "string",
          "enum": ["on", "off"],
          "description": "Desired Wi-Fi state."
        }
      },
      "required": ["state"]
    }
  },
  {
    "name": "set_bluetooth",
    "description": "Turn Bluetooth on or off, enable or disable Bluetooth.",
    "parameters": {
      "type": "object",
      "properties": {
        "state": {
          "type": "string",
          "enum": ["on", "off"],
          "description": "Desired Bluetooth state."
        }
      },
      "required": ["state"]
    }
  },
  {
    "name": "open_settings",
    "description": "Open Android Developer options or USB debugging settings.",
    "parameters": {
      "type": "object",
      "properties": {
        "section": {
          "type": "string",
          "enum": ["developer", "usb_debugging"],
          "description": "Settings section to open."
        },
        "action": {
          "type": "string",
          "enum": ["open", "on", "off", "toggle", "enable", "disable"],
          "description": "Requested action for the settings section. Use on/off for usb_debugging.",
          "default": "open"
        }
      },
      "required": ["section"]
    }
  },
  {
    "name": "find_duplicates",
    "description": "Find, scan, check, locate, or detect duplicate files across user folders or in a specific folder.",
    "triggers": ["(?i)\\b(duplicate|duplicates|dupes|same files)\\b"],
    "parameters": {
      "type": "object",
      "properties": {
        "folder": {
          "type": "string",
          "description": "Folder to scan (e.g. Downloads, Documents, Pictures, WhatsApp) or 'all' for all user folders.",
          "default": "all"
        }
      },
      "required": []
    }
  },
  {
    "name": "search_pdfs",
    "description": "Find, bring, give, get, show, or share any PDF, certificate, resume, marksheet, or document on the phone.",
    "triggers": ["(?i)\\b(pdf|pdfs|certificate|certificates|cert|document|documents|doc|resume|cv|marksheet|hall ticket|admit card|id card|aadhaar|pan|invoice|receipt|bill|syllabus|notes)\\b(?!.*\\b(summarize|summarise|summary|explain)\\b)"],
    "parameters": {
      "type": "object",
      "properties": {
        "query": {
          "type": "string",
          "description": "Keywords from the PDF filename or content."
        },
        "action": {
          "type": "string",
          "enum": ["find", "share"],
          "description": "Use 'share' when the user asks to share or send the PDF; otherwise 'find'.",
          "default": "find"
        }
      },
      "required": ["query"]
    }
  },
  {
    "name": "scan_device_health",
    "description": "Scan phone health: RAM, battery drain, temperature, voltage, and top active apps in the last 24 hours.",
    "triggers": ["(?i)\\b(scan (my )?phone|phone health|phone status|check (my )?(phone|battery|ram)|battery drain|what('s| is) draining (my )?battery|why is my phone hot)\\b"],
    "parameters": {
      "type": "object",
      "properties": {},
      "required": []
    }
  },
  {
    "name": "web_search",
    "description": "Search the live web, Google, look up current information, or read latest news online.",
    "triggers": ["(?i)\\b(search (the )?web for|search online for|google|look up|latest news on|search for)\\b"],
    "parameters": {
      "type": "object",
      "properties": {
        "query": {
          "type": "string",
          "description": "The web search query."
        }
      },
      "required": ["query"]
    }
  },
  {
    "name": "shop_search",
    "description": "Compare live product prices in India across Amazon.in, Flipkart, and web stores, optionally under an INR budget.",
    "triggers": ["(?i)\\b(best .* under|price of|price for|compare .* price|amazon|flipkart|buy|cheapest)\\b"],
    "parameters": {
      "type": "object",
      "properties": {
        "query": {
          "type": "string",
          "description": "Product name or shopping query."
        },
        "max_price_inr": {
          "type": "integer",
          "description": "Optional maximum budget in Indian rupees."
        }
      },
      "required": ["query"]
    }
  },
  {
    "name": "set_alarm",
    "description": "Set an alarm or wake-up call on the phone clock.",
    "triggers": ["(?i)\\b(alarm|wake me up)\\b"],
    "parameters": {
      "type": "object",
      "properties": {
        "hour": {
          "type": "integer",
          "description": "Hour in 24-hour format (0 to 23)."
        },
        "minute": {
          "type": "integer",
          "description": "Minute (0 to 59).",
          "default": 0
        },
        "label": {
          "type": "string",
          "description": "Optional alarm label.",
          "default": ""
        }
      },
      "required": ["hour"]
    }
  },
  {
    "name": "add_reminder",
    "description": "Create an offline reminder after a delay in minutes or at a specific time (HH:mm).",
    "triggers": ["(?i)\\b(remind|reminder)\\b"],
    "parameters": {
      "type": "object",
      "properties": {
        "title": {
          "type": "string",
          "description": "What to remind the user about."
        },
        "delay_minutes": {
          "type": "integer",
          "description": "Minutes from now, if relative delay was specified."
        },
        "time_hhmm": {
          "type": "string",
          "description": "Clock time in 24-hour HH:mm format, if a clock time was specified."
        }
      },
      "required": ["title"]
    }
  },
  {
    "name": "save_note",
    "description": "Save, write down, or take a personal offline note.",
    "triggers": ["(?i)\\b(take a note|save note|save a note|note that)\\b"],
    "parameters": {
      "type": "object",
      "properties": {
        "title": {
          "type": "string",
          "description": "Short note title (optional).",
          "default": ""
        },
        "body": {
          "type": "string",
          "description": "Text of the note to save."
        }
      },
      "required": ["body"]
    }
  },
  {
    "name": "search_notes",
    "description": "Search or find saved personal notes by keyword.",
    "parameters": {
      "type": "object",
      "properties": {
        "query": {
          "type": "string",
          "description": "Keywords to search in saved notes."
        }
      },
      "required": ["query"]
    }
  },
  {
    "name": "wake_maddy_agent",
    "description": "Wake Maddy for organizing files, summarizing or reading PDFs, research, or general conversation.",
    "parameters": {
      "type": "object",
      "properties": {
        "prompt": {
          "type": "string",
          "description": "The user's full request for Maddy."
        }
      },
      "required": ["prompt"]
    }
  }
]"#
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ToolCall {
    pub name: String,
    pub arguments: Value,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GateDecision {
    Execute,
    Confirm,
    NoMatch,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RouteResult {
    pub success: bool,
    pub error: Option<String>,
    #[serde(rename = "type")]
    pub response_type: String,
    pub confidence: f64,
    pub decision: GateDecision,
    pub tool_calls: Vec<ToolCall>,
    pub suppressed_calls: Vec<ToolCall>,
    pub reasoning: String,
    pub raw_response: String,
}

impl RouteResult {
    pub fn no_match(reasoning: impl Into<String>) -> Self {
        Self {
            success: true,
            error: None,
            response_type: "respond".to_string(),
            confidence: 0.0,
            decision: GateDecision::NoMatch,
            tool_calls: Vec::new(),
            suppressed_calls: Vec::new(),
            reasoning: reasoning.into(),
            raw_response: String::new(),
        }
    }

    pub fn error(message: impl Into<String>) -> Self {
        Self {
            success: false,
            error: Some(message.into()),
            response_type: "error".to_string(),
            confidence: 0.0,
            decision: GateDecision::NoMatch,
            tool_calls: Vec::new(),
            suppressed_calls: Vec::new(),
            reasoning: String::new(),
            raw_response: String::new(),
        }
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string(self).unwrap_or_else(|_| {
            r#"{"success":false,"error":"Serialization failed.","type":"error","confidence":0.0,"decision":"no_match","tool_calls":[],"suppressed_calls":[],"reasoning":"","raw_response":""}"#.to_string()
        })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct InitResult {
    pub ok: bool,
    pub error: Option<String>,
    pub model_path: Option<String>,
}

impl InitResult {
    pub fn ok(model_path: String) -> Self {
        Self {
            ok: true,
            error: None,
            model_path: Some(model_path),
        }
    }

    pub fn err(error: impl Into<String>) -> Self {
        Self {
            ok: false,
            error: Some(error.into()),
            model_path: None,
        }
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string(self).unwrap_or_else(|_| {
            r#"{"ok":false,"error":"Serialization failed.","model_path":null}"#.to_string()
        })
    }
}

/// Applies the confidence thresholds:
/// - `>= 0.65` with at least one call -> `Execute`
/// - `0.45..0.65` with at least one call -> `Confirm`
/// - empty or `< 0.45` -> `NoMatch` (and `route_with` falls back to `wake_maddy_agent`)
pub fn gate_decision(tool_calls: &[ToolCall], confidence: f64) -> GateDecision {
    if tool_calls.is_empty() || !confidence.is_finite() {
        return GateDecision::NoMatch;
    }
    if confidence >= CONFIDENCE_EXECUTE {
        GateDecision::Execute
    } else if confidence >= CONFIDENCE_CONFIRM {
        GateDecision::Confirm
    } else {
        GateDecision::NoMatch
    }
}

fn normalize_tool_call(raw: &Value) -> Option<ToolCall> {
    let name = raw.get("name")?.as_str()?.trim();
    if !ALLOWED_TOOLS.contains(&name) {
        return None;
    }

    let mut args = match raw.get("arguments") {
        Some(Value::Object(map)) => Value::Object(map.clone()),
        _ => json!({}),
    };

    if let Some(map) = args.as_object_mut() {
        match name {
            "open_settings" => {
                let missing_action = map
                    .get("action")
                    .and_then(Value::as_str)
                    .map(|s| s.trim().is_empty())
                    .unwrap_or(true);
                if missing_action {
                    map.insert("action".to_string(), Value::String("open".to_string()));
                }
                let section = map
                    .get("section")
                    .and_then(Value::as_str)
                    .map(|s| s.trim().to_lowercase().replace(['-', ' '], "_"))
                    .unwrap_or_default();
                let normalized = match section.as_str() {
                    "developer_options" => "developer",
                    "usb" | "adb" => "usb_debugging",
                    other => other,
                };
                // Only Developer options and USB debugging stay on Needle 3.
                if !ALLOWED_SETTINGS_SECTIONS.contains(&normalized) {
                    return None;
                }
                map.insert("section".to_string(), Value::String(normalized.to_string()));
            }
            "set_wifi" | "set_bluetooth" => {
                let raw_state = map
                    .get("state")
                    .and_then(Value::as_str)
                    .map(|s| s.trim().to_lowercase())
                    .unwrap_or_default();
                let normalized = match raw_state.as_str() {
                    "" | "on" | "enable" | "enabled" | "true" | "1" => "on",
                    "off" | "disable" | "disabled" | "false" | "0" => "off",
                    _ => return None,
                };
                map.insert("state".to_string(), Value::String(normalized.to_string()));
            }
            "find_duplicates" => {
                let missing_folder = map
                    .get("folder")
                    .and_then(Value::as_str)
                    .map(|s| s.trim().is_empty())
                    .unwrap_or(true);
                if missing_folder {
                    map.insert("folder".to_string(), Value::String("all".to_string()));
                }
            }
            "search_pdfs" => {
                let raw_action = map
                    .get("action")
                    .and_then(Value::as_str)
                    .map(|s| s.trim().to_lowercase())
                    .unwrap_or_default();
                let normalized = match raw_action.as_str() {
                    "share" | "send" | "export" => "share",
                    _ => "find",
                };
                map.insert("action".to_string(), Value::String(normalized.to_string()));
            }
            "web_search" => {
                let query = map
                    .get("query")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .unwrap_or_default();
                if query.is_empty() {
                    return None;
                }
                map.insert("query".to_string(), Value::String(query.to_string()));
            }
            "shop_search" => {
                let query = map
                    .get("query")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .unwrap_or_default();
                if query.is_empty() {
                    return None;
                }
                map.insert("query".to_string(), Value::String(query.to_string()));
                match map.get("max_price_inr").cloned() {
                    Some(Value::Number(n)) => {
                        let budget = n.as_i64().unwrap_or(0);
                        if budget > 0 {
                            map.insert("max_price_inr".to_string(), Value::from(budget));
                        } else {
                            map.remove("max_price_inr");
                        }
                    }
                    Some(Value::String(s)) => {
                        let cleaned: String = s.chars().filter(|c| c.is_ascii_digit()).collect();
                        match cleaned.parse::<i64>() {
                            Ok(budget) if budget > 50 => {
                                map.insert("max_price_inr".to_string(), Value::from(budget));
                            }
                            _ => {
                                map.remove("max_price_inr");
                            }
                        }
                    }
                    _ => {
                        map.remove("max_price_inr");
                    }
                }
            }
            "set_alarm" => {
                let hour = map.get("hour").and_then(Value::as_i64)?;
                let minute = map.get("minute").and_then(Value::as_i64).unwrap_or(0);
                if !(0..=23).contains(&hour) || !(0..=59).contains(&minute) {
                    return None;
                }
                map.insert("minute".to_string(), Value::from(minute));
                if !map.contains_key("label") {
                    map.insert("label".to_string(), Value::String(String::new()));
                }
            }
            "save_note" => {
                if !map.contains_key("title") {
                    map.insert("title".to_string(), Value::String(String::new()));
                }
            }
            _ => {}
        }
    }

    Some(ToolCall {
        name: name.to_string(),
        arguments: args,
    })
}

fn extract_calls(value: &Value, key: &str) -> Vec<ToolCall> {
    value
        .get(key)
        .and_then(Value::as_array)
        .map(|items| items.iter().filter_map(normalize_tool_call).collect())
        .unwrap_or_default()
}

/// Parses a Cactus 4.x `cactus_complete` JSON envelope and applies confidence gating.
pub fn parse_completion_envelope(raw_json: &str) -> RouteResult {
    let trimmed = raw_json.trim();
    if trimmed.is_empty() {
        return RouteResult::error("Needle 3 returned an empty response.");
    }

    let value: Value = match serde_json::from_str(trimmed) {
        Ok(parsed) => parsed,
        Err(err) => {
            let mut result = RouteResult::error(format!("Needle 3 returned invalid JSON: {err}"));
            result.raw_response = trimmed.to_string();
            return result;
        }
    };

    let success = value.get("success").and_then(Value::as_bool).unwrap_or(true);
    let error_code = value.get("error_code").and_then(Value::as_str);
    let error_msg = value
        .get("error")
        .and_then(Value::as_str)
        .map(str::to_string)
        .or_else(|| {
            if !success {
                error_code.map(|code| format!("Needle 3 error: {code}"))
            } else {
                None
            }
        });

    let response_type = value
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or("respond")
        .to_string();

    let confidence = value
        .get("confidence")
        .and_then(Value::as_f64)
        .filter(|score| score.is_finite())
        .map(|score| score.clamp(0.0, 1.0))
        .unwrap_or(0.0);

    let reasoning = value
        .get("reasoning")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();

    let tool_calls = extract_calls(&value, "function_calls");
    let suppressed_calls = extract_calls(&value, "suppressed_calls");

    let failed_or_truncated = !success || error_code == Some("truncated");
    let decision = if failed_or_truncated {
        GateDecision::NoMatch
    } else {
        gate_decision(&tool_calls, confidence)
    };

    RouteResult {
        success: !failed_or_truncated,
        error: if failed_or_truncated {
            error_msg.or_else(|| Some("Needle 3 output was truncated.".to_string()))
        } else {
            error_msg
        },
        response_type,
        confidence,
        decision,
        tool_calls: if failed_or_truncated {
            Vec::new()
        } else {
            tool_calls
        },
        suppressed_calls,
        reasoning,
        raw_response: trimmed.to_string(),
    }
}

/// Routes low-confidence or tool-less Needle 3 output to the Tier 2 agent so
/// file work, PDFs, research, and chat never fail at the gate.
fn with_agent_fallback(result: RouteResult, text: &str) -> RouteResult {
    let needs_fallback = !result.success
        || result.tool_calls.is_empty()
        || result.confidence < AGENT_FALLBACK_THRESHOLD;
    if !needs_fallback {
        return result;
    }

    let reasoning = if result.reasoning.is_empty() {
        "Fallback to wake_maddy_agent".to_string()
    } else {
        result.reasoning.clone()
    };

    RouteResult {
        success: true,
        error: None,
        response_type: "call".to_string(),
        confidence: result.confidence,
        decision: GateDecision::Execute,
        tool_calls: vec![ToolCall {
            name: WAKE_AGENT_TOOL.to_string(),
            arguments: json!({ "prompt": text }),
        }],
        suppressed_calls: result.suppressed_calls,
        reasoning,
        raw_response: result.raw_response,
    }
}

/// Shared routing entrypoint that accepts any backend closure (real Cactus or test stub).
pub fn route_with<F>(command: &str, complete: F) -> RouteResult
where
    F: FnOnce(&str) -> Result<String, String>,
{
    let text = command.trim();
    if text.is_empty() {
        return RouteResult::no_match("No matching tool");
    }
    let result = match complete(text) {
        Ok(raw_json) => parse_completion_envelope(&raw_json),
        Err(err) => RouteResult::error(err),
    };
    with_agent_fallback(result, text)
}

#[cfg(target_os = "android")]
mod platform {
    use super::*;
    use std::ffi::{c_char, c_int, c_void, CStr, CString};
    use std::fs::File;
    use std::os::unix::io::AsRawFd;
    use std::path::Path;
    use std::sync::{Mutex, OnceLock};

    const PROT_READ: i32 = 1;
    const MAP_PRIVATE: i32 = 2;
    const MAP_FAILED: *mut c_void = !0usize as *mut c_void;

    extern "C" {
        // POSIX bionic mmap/munmap (off_t is 64-bit signed on aarch64-linux-android).
        fn mmap(
            addr: *mut c_void,
            length: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, length: usize) -> i32;

        // Cactus 4.2.2 C ABI (`cactus.h`).
        fn cactus_load(cact: *const u8, n: u64) -> c_int;
        fn cactus_last_error() -> *const c_char;
        fn cactus_init(
            system_prompt: *const c_char,
            tools_json: *const c_char,
            tool_index_path: *const c_char,
        ) -> c_int;
        fn cactus_complete(
            input: *const c_char,
            pcm: *const f32,
            samples: c_int,
            max_new_tokens: c_int,
            out: *mut c_char,
            out_capacity: c_int,
        ) -> c_int;
        fn cactus_set_threads(threads: c_int);
        fn cactus_reset();
    }

    struct MappedFile {
        ptr: *const u8,
        len: usize,
    }

    // Read-only MAP_PRIVATE pages are immutable and safe to own across threads.
    unsafe impl Send for MappedFile {}

    impl MappedFile {
        fn open_readonly(path: &Path) -> Result<Self, String> {
            let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
            let len_u64 = file
                .metadata()
                .map_err(|e| format!("stat {}: {e}", path.display()))?
                .len();
            if len_u64 == 0 {
                return Err(format!("Needle 3 model file is empty: {}", path.display()));
            }
            let len = usize::try_from(len_u64)
                .map_err(|_| format!("Needle 3 model file is too large: {}", path.display()))?;

            // SAFETY: file descriptor is live for the mmap call; closing it after
            // mmap returns keeps the read-only mapping valid until munmap.
            let ptr = unsafe {
                mmap(
                    std::ptr::null_mut(),
                    len,
                    PROT_READ,
                    MAP_PRIVATE,
                    file.as_raw_fd(),
                    0,
                )
            };
            if ptr == MAP_FAILED || ptr.is_null() {
                return Err(format!(
                    "mmap failed for {}: {}",
                    path.display(),
                    std::io::Error::last_os_error()
                ));
            }
            Ok(Self {
                ptr: ptr as *const u8,
                len,
            })
        }

        fn as_ptr(&self) -> *const u8 {
            self.ptr
        }

        fn len(&self) -> usize {
            self.len
        }
    }

    impl Drop for MappedFile {
        fn drop(&mut self) {
            if !self.ptr.is_null() && self.len > 0 {
                // SAFETY: ptr/len came from a successful mmap call.
                unsafe {
                    munmap(self.ptr as *mut c_void, self.len);
                }
            }
        }
    }

    struct NeedleEngine {
        model_path: String,
        // Kept alive for the lifetime of the loaded Cactus engine handle.
        _weights: MappedFile,
    }

    static ENGINE: OnceLock<Mutex<Option<NeedleEngine>>> = OnceLock::new();

    fn engine_slot() -> &'static Mutex<Option<NeedleEngine>> {
        ENGINE.get_or_init(|| Mutex::new(None))
    }

    fn last_error(fallback: &str) -> String {
        // SAFETY: cactus_last_error returns a static/thread-local C string or null.
        let ptr = unsafe { cactus_last_error() };
        if ptr.is_null() {
            return fallback.to_string();
        }
        let msg = unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .trim()
            .to_string();
        if msg.is_empty() {
            fallback.to_string()
        } else {
            msg
        }
    }

    pub fn init_engine(model_path: &str) -> InitResult {
        let trimmed = model_path.trim();
        if trimmed.is_empty() {
            return InitResult::err("Model path is empty.");
        }

        let mut guard = match engine_slot().lock() {
            Ok(g) => g,
            Err(_) => return InitResult::err("Needle 3 engine mutex is poisoned."),
        };

        if let Some(existing) = guard.as_ref() {
            if existing.model_path == trimmed {
                return InitResult::ok(existing.model_path.clone());
            }
        }

        let path = Path::new(trimmed);
        let weights = match MappedFile::open_readonly(path) {
            Ok(mapped) => mapped,
            Err(err) => return InitResult::err(err),
        };

        let system_cstr = match CString::new(SYSTEM_PROMPT) {
            Ok(s) => s,
            Err(e) => return InitResult::err(format!("Invalid system prompt: {e}")),
        };
        let tools_cstr = match CString::new(tool_schemas_json()) {
            Ok(s) => s,
            Err(e) => return InitResult::err(format!("Invalid tool schema JSON: {e}")),
        };
        let index_cstr = path
            .parent()
            .map(|dir| dir.join(TOOL_INDEX_FILENAME))
            .and_then(|p| p.to_str().map(str::to_string))
            .and_then(|s| CString::new(s).ok());
        let index_ptr = index_cstr
            .as_ref()
            .map(|s| s.as_ptr())
            .unwrap_or(std::ptr::null());

        // SAFETY: serialized by ENGINE mutex; weights mapping outlives the global
        // Cactus state because it is stored inside NeedleEngine before returning.
        unsafe {
            cactus_set_threads(0);
            if cactus_load(weights.as_ptr(), weights.len() as u64) < 0 {
                return InitResult::err(last_error("cactus_load failed."));
            }
            if cactus_init(system_cstr.as_ptr(), tools_cstr.as_ptr(), index_ptr) < 0 {
                return InitResult::err(last_error("cactus_init failed."));
            }
        }

        *guard = Some(NeedleEngine {
            model_path: trimmed.to_string(),
            _weights: weights,
        });
        InitResult::ok(trimmed.to_string())
    }

    pub fn is_ready() -> bool {
        engine_slot()
            .lock()
            .map(|guard| guard.is_some())
            .unwrap_or(false)
    }

    pub fn route_command(command: &str) -> RouteResult {
        route_with(command, |text| {
            let guard = engine_slot()
                .lock()
                .map_err(|_| "Needle 3 engine mutex is poisoned.".to_string())?;
            if guard.is_none() {
                return Err("Needle 3 model is not initialized.".to_string());
            }

            let input =
                CString::new(text).map_err(|_| "Command contains an invalid NUL byte.".to_string())?;
            let mut out = vec![0u8; OUT_BUFFER_SIZE];

            // SAFETY: serialized by ENGINE mutex; buffer length fits in c_int.
            let rc = unsafe {
                cactus_reset();
                cactus_complete(
                    input.as_ptr(),
                    std::ptr::null(),
                    0,
                    MAX_NEW_TOKENS,
                    out.as_mut_ptr() as *mut c_char,
                    out.len() as c_int,
                )
            };
            if rc < 0 {
                return Err(last_error("cactus_complete failed."));
            }

            let raw = CStr::from_bytes_until_nul(&out)
                .map(|cstr| cstr.to_string_lossy().into_owned())
                .unwrap_or_else(|_| {
                    let end = out.iter().position(|&b| b == 0).unwrap_or(out.len());
                    String::from_utf8_lossy(&out[..end]).into_owned()
                });
            Ok(raw)
        })
    }
}

#[cfg(not(target_os = "android"))]
mod platform {
    use super::*;

    pub fn init_engine(_model_path: &str) -> InitResult {
        InitResult::err("Cactus Needle 3 android-arm64 engine is only linked on Android builds.")
    }

    pub fn is_ready() -> bool {
        false
    }

    pub fn route_command(command: &str) -> RouteResult {
        route_with(command, |_| {
            Err("Cactus Needle 3 engine is not linked on this host target.".to_string())
        })
    }
}

pub use platform::{init_engine, is_ready, route_command};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tool_schema_declares_fourteen_tools_and_constraints() {
        let parsed: Value = serde_json::from_str(tool_schemas_json()).expect("valid tool JSON");
        let tools = parsed.as_array().expect("tool list");
        let names: Vec<&str> = tools
            .iter()
            .filter_map(|t| t.get("name").and_then(Value::as_str))
            .collect();
        assert_eq!(names, ALLOWED_TOOLS);
        assert_eq!(names.len(), 14);
        assert!(names.contains(&"find_duplicates"));
        assert!(names.contains(&"search_pdfs"));
        assert!(names.contains(&"scan_device_health"));
        assert!(names.contains(&"web_search"));
        assert!(names.contains(&"shop_search"));
        assert!(names.contains(&"set_alarm"));
        assert!(names.contains(&"add_reminder"));
        assert!(names.contains(&"save_note"));
        assert!(names.contains(&"search_notes"));
        assert!(!names.contains(&"organize_files"));
        assert!(!names.contains(&"open_pdf"));
        assert!(!names.contains(&"wake_maddy_chat"));

        let open_app = tools
            .iter()
            .find(|t| t["name"] == "open_app")
            .expect("open_app schema");
        assert_eq!(
            open_app["description"],
            "Open, go to, launch, start, switch to, or take the user to an installed app."
        );
        let triggers: Vec<&str> = open_app["triggers"]
            .as_array()
            .expect("open_app triggers")
            .iter()
            .filter_map(Value::as_str)
            .collect();
        assert_eq!(
            triggers,
            vec![r"(?i)\b(open|go to|launch|switch to|start|take me to)\b(?!.*\b(settings?|wi-?fi|bluetooth)\b)"]
        );

        let settings = tools
            .iter()
            .find(|t| t["name"] == "open_settings")
            .expect("open_settings schema");
        let sections: Vec<&str> = settings["parameters"]["properties"]["section"]["enum"]
            .as_array()
            .expect("section enum")
            .iter()
            .filter_map(Value::as_str)
            .collect();
        assert_eq!(sections, ALLOWED_SETTINGS_SECTIONS);
        assert_eq!(sections, vec!["developer", "usb_debugging"]);
        assert!(!sections.contains(&"display"));
        assert!(!sections.contains(&"wifi"));
        assert!(!sections.contains(&"bluetooth"));
        assert_eq!(settings["parameters"]["properties"]["action"]["default"], "open");

        for tool_name in ["set_wifi", "set_bluetooth"] {
            let tool = tools
                .iter()
                .find(|t| t["name"] == tool_name)
                .unwrap_or_else(|| panic!("{tool_name} schema"));
            assert_eq!(tool["parameters"]["required"], json!(["state"]));
            assert_eq!(
                tool["parameters"]["properties"]["state"]["enum"],
                json!(["on", "off"])
            );
        }

        let dups = tools
            .iter()
            .find(|t| t["name"] == "find_duplicates")
            .expect("find_duplicates schema");
        assert_eq!(dups["parameters"]["properties"]["folder"]["default"], "all");

        let pdfs = tools
            .iter()
            .find(|t| t["name"] == "search_pdfs")
            .expect("search_pdfs schema");
        assert_eq!(pdfs["parameters"]["required"], json!(["query"]));
        assert_eq!(
            pdfs["parameters"]["properties"]["action"]["enum"],
            json!(["find", "share"])
        );
        assert_eq!(pdfs["parameters"]["properties"]["action"]["default"], "find");

        let agent = tools
            .iter()
            .find(|t| t["name"] == "wake_maddy_agent")
            .expect("wake_maddy_agent schema");
        assert_eq!(agent["parameters"]["required"], json!(["prompt"]));
    }

    #[test]
    fn confidence_gating_thresholds_are_exact() {
        let calls = vec![ToolCall {
            name: "open_app".to_string(),
            arguments: json!({"app_name": "YouTube"}),
        }];

        assert_eq!(gate_decision(&calls, 0.92), GateDecision::Execute);
        assert_eq!(gate_decision(&calls, 0.65), GateDecision::Execute);
        assert_eq!(gate_decision(&calls, 0.6499), GateDecision::Confirm);
        assert_eq!(gate_decision(&calls, 0.45), GateDecision::Confirm);
        assert_eq!(gate_decision(&calls, 0.4499), GateDecision::NoMatch);
        assert_eq!(gate_decision(&calls, 0.0), GateDecision::NoMatch);
        assert_eq!(gate_decision(&calls, f64::NAN), GateDecision::NoMatch);
        assert_eq!(gate_decision(&[], 0.99), GateDecision::NoMatch);
    }

    #[test]
    fn parses_execute_confirm_and_no_match_envelopes() {
        let high = parse_completion_envelope(
            r#"{"type":"call","success":true,"function_calls":[{"name":"open_app","arguments":{"app_name":"YouTube"}}],"reasoning":"launch yt","confidence":0.88}"#,
        );
        assert!(high.success);
        assert_eq!(high.decision, GateDecision::Execute);
        assert_eq!(high.tool_calls[0].name, "open_app");
        assert_eq!(high.tool_calls[0].arguments["app_name"], "YouTube");

        let mid = parse_completion_envelope(
            r#"{"type":"call","success":true,"function_calls":[{"name":"set_wifi","arguments":{"state":"on"}}],"confidence":0.50}"#,
        );
        assert_eq!(mid.decision, GateDecision::Confirm);
        assert_eq!(mid.tool_calls[0].arguments["state"], "on");

        let low = parse_completion_envelope(
            r#"{"type":"call","success":true,"function_calls":[{"name":"set_wifi","arguments":{"state":"on"}}],"confidence":0.22}"#,
        );
        assert_eq!(low.decision, GateDecision::NoMatch);

        let empty = parse_completion_envelope(
            r#"{"type":"call","success":true,"function_calls":[],"suppressed_calls":[{"name":"open_app","arguments":{"app_name":"X"}}],"confidence":0.08}"#,
        );
        assert_eq!(empty.decision, GateDecision::NoMatch);
        assert!(empty.tool_calls.is_empty());
        assert_eq!(empty.suppressed_calls.len(), 1);
    }

    #[test]
    fn applies_default_arguments_and_normalizes_settings_section() {
        let settings = parse_completion_envelope(
            r#"{"type":"call","success":true,"function_calls":[{"name":"open_settings","arguments":{"section":"Wi-Fi"}}],"confidence":0.9}"#,
        );
        assert!(settings.tool_calls.is_empty());
        assert_eq!(settings.decision, GateDecision::NoMatch);

        let bluetooth = parse_completion_envelope(
            r#"{"type":"call","success":true,"function_calls":[{"name":"open_settings","arguments":{"section":"bluetooth"}}],"confidence":0.9}"#,
        );
        assert!(bluetooth.tool_calls.is_empty());

        let display = parse_completion_envelope(
            r#"{"type":"call","success":true,"function_calls":[{"name":"open_settings","arguments":{"section":"display"}}],"confidence":0.9}"#,
        );
        assert!(display.tool_calls.is_empty());

        let developer = parse_completion_envelope(
            r#"{"type":"call","success":true,"function_calls":[{"name":"open_settings","arguments":{"section":"developer_options"}}],"confidence":0.9}"#,
        );
        assert_eq!(developer.tool_calls[0].arguments["section"], "developer");
        assert_eq!(developer.tool_calls[0].arguments["action"], "open");

        let usb = parse_completion_envelope(
            r#"{"type":"call","success":true,"function_calls":[{"name":"open_settings","arguments":{"section":"USB Debugging","action":"enable"}}],"confidence":0.9}"#,
        );
        assert_eq!(usb.tool_calls[0].arguments["section"], "usb_debugging");
        assert_eq!(usb.tool_calls[0].arguments["action"], "enable");

        let wifi_on = parse_completion_envelope(
            r#"{"type":"call","success":true,"function_calls":[{"name":"set_wifi","arguments":{"state":"enable"}}],"confidence":0.9}"#,
        );
        assert_eq!(wifi_on.tool_calls[0].name, "set_wifi");
        assert_eq!(wifi_on.tool_calls[0].arguments["state"], "on");

        let bt_off = parse_completion_envelope(
            r#"{"type":"call","success":true,"function_calls":[{"name":"set_bluetooth","arguments":{"state":"OFF"}}],"confidence":0.9}"#,
        );
        assert_eq!(bt_off.tool_calls[0].name, "set_bluetooth");
        assert_eq!(bt_off.tool_calls[0].arguments["state"], "off");

        let bt_default = parse_completion_envelope(
            r#"{"type":"call","success":true,"function_calls":[{"name":"set_bluetooth","arguments":{}}],"confidence":0.9}"#,
        );
        assert_eq!(bt_default.tool_calls[0].arguments["state"], "on");

        let invalid_state = parse_completion_envelope(
            r#"{"type":"call","success":true,"function_calls":[{"name":"set_wifi","arguments":{"state":"maybe"}}],"confidence":0.9}"#,
        );
        assert!(invalid_state.tool_calls.is_empty());
    }

    #[test]
    fn heavy_file_tools_stay_detached_while_reflex_tools_route_directly() {
        for raw in [
            r#"{"type":"call","success":true,"function_calls":[{"name":"organize_files","arguments":{"folder":"Downloads"}}],"confidence":0.9}"#,
            r#"{"type":"call","success":true,"function_calls":[{"name":"open_pdf","arguments":{"query":"invoice"}}],"confidence":0.9}"#,
        ] {
            let parsed = parse_completion_envelope(raw);
            assert!(parsed.tool_calls.is_empty());
            assert_eq!(parsed.decision, GateDecision::NoMatch);

            let routed = route_with("file request", |_| Ok(raw.to_string()));
            assert!(routed.success);
            assert_eq!(routed.decision, GateDecision::Execute);
            assert_eq!(routed.tool_calls[0].name, WAKE_AGENT_TOOL);
            assert_eq!(routed.tool_calls[0].arguments["prompt"], "file request");
        }

        let dups = parse_completion_envelope(
            r#"{"type":"call","success":true,"function_calls":[{"name":"find_duplicates","arguments":{}}],"confidence":0.88}"#,
        );
        assert_eq!(dups.decision, GateDecision::Execute);
        assert_eq!(dups.tool_calls[0].name, "find_duplicates");
        assert_eq!(dups.tool_calls[0].arguments["folder"], "all");

        let pdf_share = parse_completion_envelope(
            r#"{"type":"call","success":true,"function_calls":[{"name":"search_pdfs","arguments":{"query":"analytics certificate","action":"send"}}],"confidence":0.91}"#,
        );
        assert_eq!(pdf_share.decision, GateDecision::Execute);
        assert_eq!(pdf_share.tool_calls[0].name, "search_pdfs");
        assert_eq!(pdf_share.tool_calls[0].arguments["query"], "analytics certificate");
        assert_eq!(pdf_share.tool_calls[0].arguments["action"], "share");
    }

    #[test]
    fn null_confidence_and_truncated_responses_do_not_execute() {
        let uncalibrated = parse_completion_envelope(
            r#"{"type":"call","success":true,"function_calls":[{"name":"wake_maddy_agent","arguments":{"prompt":"hi"}}],"confidence":null}"#,
        );
        assert_eq!(uncalibrated.confidence, 0.0);
        assert_eq!(uncalibrated.decision, GateDecision::NoMatch);

        let truncated = parse_completion_envelope(
            r#"{"type":"call","success":false,"error_code":"truncated","function_calls":[{"name":"open_app","arguments":{"app_name":"Maps"}}],"confidence":0.95}"#,
        );
        assert!(!truncated.success);
        assert_eq!(truncated.decision, GateDecision::NoMatch);
        assert!(truncated.tool_calls.is_empty());
    }

    #[test]
    fn low_confidence_or_missing_tool_falls_back_to_wake_maddy_agent() {
        let low_with_tool = route_with("open youtube", |_| {
            Ok(r#"{"type":"call","success":true,"function_calls":[{"name":"open_app","arguments":{"app_name":"YouTube"}}],"confidence":0.44}"#.to_string())
        });
        assert!(low_with_tool.success);
        assert_eq!(low_with_tool.decision, GateDecision::Execute);
        assert_eq!(low_with_tool.tool_calls.len(), 1);
        assert_eq!(low_with_tool.tool_calls[0].name, WAKE_AGENT_TOOL);
        assert_eq!(low_with_tool.tool_calls[0].arguments["prompt"], "open youtube");

        let threshold_tool = route_with("open youtube", |_| {
            Ok(r#"{"type":"call","success":true,"function_calls":[{"name":"open_app","arguments":{"app_name":"YouTube"}}],"confidence":0.45}"#.to_string())
        });
        assert_eq!(threshold_tool.decision, GateDecision::Confirm);
        assert_eq!(threshold_tool.tool_calls[0].name, "open_app");

        let no_tool = route_with("research quantum computing", |_| {
            Ok(r#"{"type":"call","success":true,"function_calls":[],"confidence":0.95}"#.to_string())
        });
        assert!(no_tool.success);
        assert_eq!(no_tool.decision, GateDecision::Execute);
        assert_eq!(no_tool.tool_calls[0].name, WAKE_AGENT_TOOL);
        assert_eq!(
            no_tool.tool_calls[0].arguments["prompt"],
            "research quantum computing"
        );

        let engine_error = route_with("find duplicates", |_| Err("engine offline".to_string()));
        assert!(engine_error.success);
        assert_eq!(engine_error.error, None);
        assert_eq!(engine_error.decision, GateDecision::Execute);
        assert_eq!(engine_error.tool_calls[0].name, WAKE_AGENT_TOOL);
        assert_eq!(engine_error.tool_calls[0].arguments["prompt"], "find duplicates");
    }

    #[test]
    fn route_with_handles_empty_and_unknown_tools() {
        let empty = route_with("   ", |_| panic!("must not call engine"));
        assert_eq!(empty.decision, GateDecision::NoMatch);

        let unknown = route_with("do magic", |_| {
            Ok(r#"{"type":"call","success":true,"function_calls":[{"name":"delete_everything","arguments":{}}],"confidence":0.99}"#.to_string())
        });
        assert_eq!(unknown.decision, GateDecision::Execute);
        assert_eq!(unknown.tool_calls[0].name, WAKE_AGENT_TOOL);
        assert_eq!(unknown.tool_calls[0].arguments["prompt"], "do magic");

        let invalid = route_with("open youtube", |_| Ok("not-json".to_string()));
        assert!(invalid.success);
        assert_eq!(invalid.decision, GateDecision::Execute);
        assert_eq!(invalid.tool_calls[0].name, WAKE_AGENT_TOOL);
        assert_eq!(invalid.tool_calls[0].arguments["prompt"], "open youtube");
    }

    #[test]
    fn wake_maddy_agent_routes_cleanly() {
        let agent = parse_completion_envelope(
            r#"{"type":"call","success":true,"function_calls":[{"name":"wake_maddy_agent","arguments":{"prompt":"tell me a joke"}}],"confidence":0.82}"#,
        );
        assert_eq!(agent.decision, GateDecision::Execute);
        assert_eq!(agent.tool_calls[0].name, "wake_maddy_agent");
        assert_eq!(agent.tool_calls[0].arguments["prompt"], "tell me a joke");
    }
}
