//! On-device tool-calling router backed by Cactus Needle 3 (`libcactus.a`).
//!
//! Android builds mmap `filesDir/needle3.cact` read-only and keep the mapping
//! alive for the lifetime of the loaded engine handle so weights stay paged
//! from disk instead of inflating the app heap.

use serde::Serialize;
use serde_json::{json, Value};

pub const CONFIDENCE_EXECUTE: f64 = 0.65;
pub const CONFIDENCE_CONFIRM: f64 = 0.35;

pub const ALLOWED_TOOLS: &[&str] = &[
    "open_app",
    "find_duplicates",
    "organize_files",
    "open_pdf",
    "open_settings",
    "set_wifi",
    "set_bluetooth",
    "wake_maddy_chat",
];

pub const ALLOWED_SETTINGS_SECTIONS: &[&str] = &[
    "developer",
    "usb_debugging",
    "display",
];

#[cfg(target_os = "android")]
const SYSTEM_PROMPT: &str = "You are MaddyControl's on-device tool router on Android. \
Pick the single best matching tool for the user's command. \
Keep argument values faithful to what the user said.";

#[cfg(target_os = "android")]
const TOOL_INDEX_FILENAME: &str = "needle3_tools_v1.idx";
#[cfg(target_os = "android")]
const MAX_NEW_TOKENS: i32 = 256;
#[cfg(target_os = "android")]
const OUT_BUFFER_SIZE: usize = 65_536;

/// Flat JSON schema list consumed directly by `cactus_init`.
pub fn tool_schemas_json() -> &'static str {
    r#"[
  {
    "name": "open_app",
    "description": "Open, go to, launch, start, switch to, or take the user to an installed app on the phone.",
    "triggers": ["(?i)\\b(open|go to|launch|switch to|start|take me to)\\b(?!.*\\b(settings?|pdf|wi-?fi|bluetooth|bt)\\b)"],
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
    "name": "find_duplicates",
    "description": "Find, check, or scan for duplicate files in a folder.",
    "parameters": {
      "type": "object",
      "properties": {
        "folder": {
          "type": "string",
          "description": "Folder name to scan for duplicate files, such as Downloads, Documents, or DCIM.",
          "default": "Downloads"
        }
      },
      "required": []
    }
  },
  {
    "name": "organize_files",
    "description": "Organize and sort files by type inside a folder on the device.",
    "parameters": {
      "type": "object",
      "properties": {
        "folder": {
          "type": "string",
          "description": "Folder name to organize, such as Downloads, Documents, or Pictures.",
          "default": "Downloads"
        }
      },
      "required": []
    }
  },
  {
    "name": "open_pdf",
    "description": "Find, bring me, search for, or open a PDF document by name.",
    "parameters": {
      "type": "object",
      "properties": {
        "query": {
          "type": "string",
          "description": "Filename keywords or topic of the PDF document to open."
        }
      },
      "required": ["query"]
    }
  },
  {
    "name": "open_settings",
    "description": "Open a specific Android system settings screen (Developer options, USB debugging, or Display).",
    "parameters": {
      "type": "object",
      "properties": {
        "section": {
          "type": "string",
          "enum": ["developer", "usb_debugging", "display"],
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
    "name": "wake_maddy_chat",
    "description": "Answer a general question, have a conversation, or handle requests not covered by device tools.",
    "parameters": {
      "type": "object",
      "properties": {
        "prompt": {
          "type": "string",
          "description": "The user's question or conversational message for Maddy Chat."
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

/// Applies the Phase 2 confidence thresholds:
/// - `>= 0.65` with at least one call -> `Execute`
/// - `0.35..0.65` with at least one call -> `Confirm`
/// - empty or `< 0.35` -> `NoMatch`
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
            "find_duplicates" | "organize_files" => {
                let missing = map
                    .get("folder")
                    .and_then(Value::as_str)
                    .map(|s| s.trim().is_empty())
                    .unwrap_or(true);
                if missing {
                    map.insert("folder".to_string(), Value::String("Downloads".to_string()));
                }
            }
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
                    "screen" => "display",
                    other => other,
                };
                // Wi-Fi/Bluetooth moved to dedicated set_wifi/set_bluetooth tools; reject
                // unknown or removed sections instead of dispatching them here.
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

/// Shared routing entrypoint that accepts any backend closure (real Cactus or test stub).
pub fn route_with<F>(command: &str, complete: F) -> RouteResult
where
    F: FnOnce(&str) -> Result<String, String>,
{
    let text = command.trim();
    if text.is_empty() {
        return RouteResult::no_match("No matching tool");
    }
    match complete(text) {
        Ok(raw_json) => parse_completion_envelope(&raw_json),
        Err(err) => RouteResult::error(err),
    }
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
    fn tool_schema_declares_all_eight_tools_and_constraints() {
        let parsed: Value = serde_json::from_str(tool_schemas_json()).expect("valid tool JSON");
        let tools = parsed.as_array().expect("tool list");
        let names: Vec<&str> = tools
            .iter()
            .filter_map(|t| t.get("name").and_then(Value::as_str))
            .collect();
        assert_eq!(names, ALLOWED_TOOLS);
        assert_eq!(names.len(), 8);

        let open_app = tools
            .iter()
            .find(|t| t["name"] == "open_app")
            .expect("open_app schema");
        let triggers: Vec<&str> = open_app["triggers"]
            .as_array()
            .expect("open_app triggers")
            .iter()
            .filter_map(Value::as_str)
            .collect();
        assert_eq!(
            triggers,
            vec![r"(?i)\b(open|go to|launch|switch to|start|take me to)\b(?!.*\b(settings?|pdf|wi-?fi|bluetooth|bt)\b)"]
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

        let find_dup = tools
            .iter()
            .find(|t| t["name"] == "find_duplicates")
            .expect("find_duplicates schema");
        assert_eq!(find_dup["parameters"]["properties"]["folder"]["default"], "Downloads");

        let organize = tools
            .iter()
            .find(|t| t["name"] == "organize_files")
            .expect("organize_files schema");
        assert_eq!(organize["parameters"]["properties"]["folder"]["default"], "Downloads");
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
        assert_eq!(gate_decision(&calls, 0.35), GateDecision::Confirm);
        assert_eq!(gate_decision(&calls, 0.3499), GateDecision::NoMatch);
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
            r#"{"type":"call","success":true,"function_calls":[{"name":"open_pdf","arguments":{"query":"invoice"}}],"confidence":0.50}"#,
        );
        assert_eq!(mid.decision, GateDecision::Confirm);
        assert_eq!(mid.tool_calls[0].arguments["query"], "invoice");

        let low = parse_completion_envelope(
            r#"{"type":"call","success":true,"function_calls":[{"name":"open_pdf","arguments":{"query":"invoice"}}],"confidence":0.22}"#,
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
        let dup = parse_completion_envelope(
            r#"{"type":"call","success":true,"function_calls":[{"name":"find_duplicates","arguments":{}}],"confidence":0.8}"#,
        );
        assert_eq!(dup.tool_calls[0].arguments["folder"], "Downloads");

        let org = parse_completion_envelope(
            r#"{"type":"call","success":true,"function_calls":[{"name":"organize_files","arguments":{"folder":"Documents"}}],"confidence":0.8}"#,
        );
        assert_eq!(org.tool_calls[0].arguments["folder"], "Documents");

        let settings = parse_completion_envelope(
            r#"{"type":"call","success":true,"function_calls":[{"name":"open_settings","arguments":{"section":"Wi-Fi"}}],"confidence":0.9}"#,
        );
        assert!(settings.tool_calls.is_empty());
        assert_eq!(settings.decision, GateDecision::NoMatch);

        let bluetooth = parse_completion_envelope(
            r#"{"type":"call","success":true,"function_calls":[{"name":"open_settings","arguments":{"section":"bluetooth"}}],"confidence":0.9}"#,
        );
        assert!(bluetooth.tool_calls.is_empty());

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
    fn null_confidence_and_truncated_responses_do_not_execute() {
        let uncalibrated = parse_completion_envelope(
            r#"{"type":"call","success":true,"function_calls":[{"name":"wake_maddy_chat","arguments":{"prompt":"hi"}}],"confidence":null}"#,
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
    fn route_with_handles_empty_and_unknown_tools() {
        let empty = route_with("   ", |_| panic!("must not call engine"));
        assert_eq!(empty.decision, GateDecision::NoMatch);

        let unknown = route_with("do magic", |_| {
            Ok(r#"{"type":"call","success":true,"function_calls":[{"name":"delete_everything","arguments":{}}],"confidence":0.99}"#.to_string())
        });
        assert_eq!(unknown.decision, GateDecision::NoMatch);
        assert!(unknown.tool_calls.is_empty());

        let invalid = route_with("open youtube", |_| Ok("not-json".to_string()));
        assert!(!invalid.success);
        assert_eq!(invalid.decision, GateDecision::NoMatch);
    }

    #[test]
    fn wake_maddy_chat_routes_cleanly() {
        let chat = parse_completion_envelope(
            r#"{"type":"call","success":true,"function_calls":[{"name":"wake_maddy_chat","arguments":{"prompt":"tell me a joke"}}],"confidence":0.82}"#,
        );
        assert_eq!(chat.decision, GateDecision::Execute);
        assert_eq!(chat.tool_calls[0].name, "wake_maddy_chat");
        assert_eq!(chat.tool_calls[0].arguments["prompt"], "tell me a joke");
    }
}
