# MaddyControl

Minimal native Android shell for the OPPO K13 (`com.maddy.control`, `arm64-v8a` only).
Kotlin UI, offline `"Hey Maddy"` wake word (`openWakeWord` ONNX models), `SpeechRecognizer`
input, `TextToSpeech` readout, and a Rust/Cactus **Needle 3** on-device tool-calling router.

Accessibility Service and `llama-server` / Termux HTTP calls have been removed so UPI/banking
apps (such as Google Pay) are not blocked and routing runs 100% in-process.

- Package: `com.maddy.control`
- `compileSdk` / `targetSdk` 35, `minSdk` 26, ABI filter `arm64-v8a`
- Built and signed with the debug key by GitHub Actions — no Android Studio needed

## Build from GitHub

`.github/workflows/build-apk.yml` runs on every push to `main` and on manual `workflow_dispatch`:

1. Installs `cactus-compute` via Python and runs `cactus build --platform android-arm64 --out cactus_android`.
2. Copies the 20-layer `needle3.cact` (~29 MB) into `app/src/main/assets/needle3.cact`.
3. Builds `rust/` with `cargo ndk -t arm64-v8a --platform 26` linking statically against `cactus_android/libcactus.a` into `app/src/main/jniLibs/arm64-v8a/libmaddy_core.so`.
4. Downloads the `openWakeWord` backbone models (`melspectrogram.onnx`, `embedding_model.onnx`).
5. Assembles and uploads `app/build/outputs/apk/debug/app-debug.apk`.

## On-device Needle 3 router

On first launch, `NeedleRouter` copies `assets/needle3.cact` to `filesDir/needle3.cact`
(uncompressed in the APK via `noCompress += "cact"`) so Rust can `mmap` it read-only and pass it
to `cactus_load`.

### Tools (fast device reflexes only)

- `open_app(app_name: String)` — launches an installed app; regex `triggers` exclude Settings, Wi-Fi, and Bluetooth phrases so those route to their dedicated tools.
- `open_settings(section: String, action: String = "open")` (`developer`, `usb_debugging`)
  - `usb_debugging` with `on` / `off` writes `Settings.Global.ADB_ENABLED` directly when `WRITE_SECURE_SETTINGS` is granted (for example via `adb shell pm grant com.maddy.control android.permission.WRITE_SECURE_SETTINGS`), otherwise it opens Developer Options directly. No Accessibility Service is used.
- `set_wifi(state: "on" | "off")` — opens `Settings.Panel.ACTION_WIFI` on Android 10+, falling back to `Settings.ACTION_WIFI_SETTINGS`.
- `set_bluetooth(state: "on" | "off")` — for `on`, launches `BluetoothAdapter.ACTION_REQUEST_ENABLE` (requires `BLUETOOTH_CONNECT` on Android 12+, requested at runtime); for `off`, opens `Settings.ACTION_BLUETOOTH_SETTINGS`.
- `wake_maddy_agent(prompt: String)` — Tier 2 2B agent entrypoint for file organization, duplicate finding, PDF search/reading, research, and general conversation (stubbed until Phase 3).
- `web_search(query: String)` — live web/news lookup with a zero-key DuckDuckGo India default plus optional Serper.dev / Tavily API keys (Debug panel → Search Provider & API Key).
- `shop_search(query: String, max_price_inr: Int?)` — deterministic India shopping comparison across Amazon.in / Flipkart / Croma listings with an optional INR budget, rendered as a Top-3 card and a short spoken verdict.

The Rust file/duplicate/PDF functions (`find_duplicates`, `organize_files`, `open_pdf`) remain intact in `file_tools.rs` / `pdf.rs` and are detached from Needle 3 for Phase 3.

`MANAGE_EXTERNAL_STORAGE` ("All files access") is checked and prompted on launch. On first use, the PDF FTS5 index is built and refreshed once when a query misses.

### Confidence gating and fallback

- `>= 0.65`: execute automatically
- `0.45–0.64`: ask for user confirmation via dialog
- No tool returned or `< 0.45`: fall back to `wake_maddy_agent` with the user's original text instead of failing
- Empty input: show `"No matching tool"`

## Code map

- `app/src/main/java/com/maddy/control/MainActivity.kt` — chat UI, wake-word toggle, `SpeechRecognizer`, TTS, confirmation dialog, and tool dispatch.
- `app/src/main/java/com/maddy/control/NeedleRouter.kt` — first-launch asset extraction to `filesDir` and JNI bridge to `libmaddy_core.so`.
- `app/src/main/java/com/maddy/control/WakeWordService.kt` — offline `"Hey Maddy"` wake-word foreground service (`openWakeWord` ONNX).
- `app/src/main/java/com/maddy/control/DeviceActions.kt` — app launcher, Settings intents/direct USB toggle, flashlight, FileProvider PDF open, and native duplicate/organize wrapper.
- `rust/build.rs` — links `cactus_android/libcactus.a`, `libc++_static`, and `libc++abi` for `aarch64-linux-android`.
- `rust/src/needle.rs` — Cactus 4.x C FFI, read-only `mmap`, tool schemas, confidence gating, and unit tests.
- `rust/src/file_tools.rs` — staged `blake3` duplicate finder and loose-file organizer.
- `rust/src/pdf.rs` — SQLite FTS5 PDF index/query ("Bring Me This PDF").
- `rust/src/lib.rs` — JNI exports for `NeedleRouter`.
