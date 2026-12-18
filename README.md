# MaddyControl

Minimal native Android shell for the OPPO K13. Kotlin UI, no AndroidX, no third-party
libraries, plus a small Rust core (`rust/`) that parses commands and talks to a local
`llama-server`. Phase 1 proves the accessibility foundation, Phase 2 makes it
conversational, and Phase 3 adds a chat UI with voice input, spoken replies, any-app
launching and hands-free WhatsApp messages.

- Package: `com.maddy.control`
- `compileSdk` / `targetSdk` 35, `minSdk` 26, ABI filter `arm64-v8a`
- Built and signed with the debug key by GitHub Actions — no Android Studio needed

## Build from GitHub

The workflow `.github/workflows/build-apk.yml` runs on every push to `main` and on manual
`workflow_dispatch`.

1. Push this folder to a GitHub repository (default branch `main`).
2. Open **Actions → Build APK → Run workflow** (or just push).
3. Download the `MaddyControl-debug-apk` artifact: `app/build/outputs/apk/debug/app-debug.apk`.

Local build (optional, needs JDK 17, Android SDK platform 35 + NDK 27, Rust with
`aarch64-linux-android`, and `cargo-ndk`):

```bash
rustup target add aarch64-linux-android
cargo install cargo-ndk
cargo ndk -t arm64-v8a -o app/src/main/jniLibs build --release --manifest-path rust/Cargo.toml
./gradlew assembleDebug
```

The Gradle step alone produces an APK without the native library; the bridge then reports
"unavailable" and every Phase 1 button still works.

## Install and enable on the K13

1. Copy `app-debug.apk` to the phone and install it (allow "install unknown apps" for the
   file manager / browser you use).
2. Open **MaddyControl** and tap **Open Accessibility Settings**.
3. Enable **MaddyControl** under *Downloaded apps*.

### ColorOS / Android 13+: "Allow restricted settings"

Apps installed outside the Play Store cannot turn on Accessibility until you lift the
restriction — the toggle is greyed out and no dialog appears.

1. **Settings → Apps → App management → MaddyControl**.
2. Tap **⋮** (top-right) → **Allow restricted settings** → confirm with your PIN / pattern.
3. Go back to **Settings → Accessibility → Downloaded apps → MaddyControl** and turn it on.

If the ⋮ entry is missing, open the Accessibility entry for MaddyControl once and return;
ColorOS only offers the option after the app has asked for accessibility.

Also allow **auto-start / don't optimize battery** for MaddyControl (Settings → Battery →
App battery management) if you want the service to survive ColorOS's background killing.

## Phase 2 — local agent

`libmaddy_core.so` (built from `rust/` with `cargo-ndk`) exposes two JNI calls to
`MaddyBridge.kt`:

- `processInput(text)` runs the deterministic parser first. Device commands return JSON
  immediately; everything else is forwarded to `llama-server` on
  `http://127.0.0.1:8080/v1/chat/completions` with a 15 s timeout.
- `checkServer()` polls `http://127.0.0.1:8080/health` (2 s timeout) for the dashboard dot.

The parser understands contrastive negation, so "turn off Bluetooth not Wi-Fi" only touches
Bluetooth and "turn on Wi-Fi, don't touch Bluetooth" only touches Wi-Fi. It also tolerates
common STT spellings (`wi fi`, `blue tooth`, `flash light`).

### Run the model on the phone

1. Install Termux (F-Droid) and, inside it,
   `pkg install llama-cpp` (or build llama.cpp from source).
2. Put a small GGUF model on the device and start the server:

   ```bash
   llama-server -m ~/models/qwen2.5-1.5b-instruct-q4_k_m.gguf --port 8080 -c 2048
   ```

3. Open MaddyControl. Within ~5 s the second status row shows
   `llama-server · ONLINE` (red `OFFLINE` when the server is stopped). Requests are plain
   HTTP to loopback, which the manifest allows via `android:usesCleartextTraffic="true"`.

Without the server the app still works: every direct device command is answered locally,
and chat questions show a clean "local model is offline" reply instead of hanging.

### Phase 2 checks

Type into the box and press **Send** (or the keyboard send key):

| Input | Expected |
| --- | --- |
| `turn off Bluetooth not Wi-Fi` | Only Bluetooth changes; reply says so. |
| `turn on Wi-Fi, don't touch Bluetooth` | Only Wi-Fi changes. |
| `toggle flashlight` | Torch flips next to the reply. |
| `open YouTube` / `open the camera` | Launches the app by package name. |
| `go home` / `press back` | Global navigation action. |
| `tap Send` / `click the Allow button` | Clicks the matching label on screen. |
| `dump the screen` | Fills the SCREEN DUMP box below. |
| `how do I save battery?` | Forwarded to llama-server; answer appears under the input. |

Notes:

- Wi-Fi toggles through the internet panel (`Settings.Panel.ACTION_INTERNET_CONNECTIVITY`)
  with a fallback to Wi-Fi settings; Bluetooth opens Bluetooth settings. Both click the
  switch nearest the matching label, wait 350 ms, and press Back. Mobile data still taps
  its Quick Settings tile, since Android 10+ blocks silent radio writes.
- `open camera` maps to `com.oppo.camera`. If your K13 exposes a different camera package,
  adjust `APP_ALIASES` in `rust/src/parser.rs`.
- `cargo test --manifest-path rust/Cargo.toml` runs the parser and JSON tests on the host.

## Phase 3 — chat, voice, WhatsApp and any app

The dashboard is now a chat: your commands and Maddy's replies are stacked as scrollable
bubbles (`You · 14:02` / `Maddy · 14:02`), the newest one is scrolled into view, and the
Phase 1 test buttons live in a collapsible **Debug & Phase 1 Tests** section at the bottom
(collapsed by default).

| Feature | How it works |
| --- | --- |
| Mic / Talk | `SpeechRecognizer` with `EXTRA_PREFER_OFFLINE`; partial results fill the box live, the final result runs the same `MaddyBridge.processInput` pipeline as Send. `RECORD_AUDIO` is requested on the first tap. |
| Voice Reply chip | Header toggle, default ON, persisted in `SharedPreferences` (`voice_reply`). Every reply — parser or llama-server — is spoken with `QUEUE_FLUSH`; tapping the mic stops playback first so Maddy cannot hear itself. |
| Any-app launching | `open <anything>` returns `open_app` with the spoken name when no alias exists. `DeviceActions.resolveAndLaunch` tries a package directly, then the alias map (`yt`, `wa`, `cam`, `calc`, …), then an exact and finally a `contains` match over every `CATEGORY_LAUNCHER` activity. Failure answers "I couldn't find an app named …". |
| WhatsApp | `send whatsapp to Riya saying I'm late`, `message Riya on whatsapp …`, `whatsapp Riya …`. The number comes from `ContactsContract.CommonDataKinds.Phone` (needs `READ_CONTACTS`, requested on demand); the chat opens through `https://api.whatsapp.com/send?phone=…&text=…`, and `autoClickSendButton()` waits ~1 s, verifies WhatsApp is in front with a composer visible, then taps `com.whatsapp:id/send` **once**. |

Phase 3 checks:

| Input | Expected |
| --- | --- |
| `open calculator` / `launch tesla` | Any installed app is matched by label. |
| `open flurble` | Bubble says "I couldn't find an app named "flurble"." |
| `send whatsapp to mom saying I'm late` | WhatsApp chat opens pre-filled, Send tapped once. |
| Tap 🎤, say `turn off Bluetooth` | Text appears in the box and the command runs. |
| Any reply with Voice Reply ON | Reply is read aloud; tapping the mic interrupts it. |

Notes:

- WhatsApp needs the full international number in Contacts. Numbers stored without a country
  code open the chat but WhatsApp may not deliver; store contacts as `+91…` and similar.
- `READ_CONTACTS` denial is not fatal: Maddy opens WhatsApp itself and tells you the number
  could not be resolved.
- The accessibility service is required for the automatic Send tap. Without it the chat still
  opens pre-filled, and you press Send yourself.

## Phase 1 checks

The dashboard shows a live status row (`Accessibility · ENABLED` in green, `DISABLED` in red,
refreshed every second) and these buttons:

| Button | What it proves |
| --- | --- |
| Open Accessibility Settings | Jump to the system toggle. |
| Test Tap Center | `dispatchGesture` tap in the middle of the screen after a 2 s delay. |
| Toggle Flashlight | `CameraManager.setTorchMode` without the accessibility service. |
| Toggle Wi-Fi (Settings) | Opens the internet panel (fallback: Wi-Fi settings), clicks the Wi-Fi switch, presses Back. |
| Toggle Bluetooth (Settings) | Opens Bluetooth settings, clicks the header switch, presses Back. |
| Dump Screen JSON | Shows the active window's visible nodes as compact JSON in the monospace box. |

The `Last toggle · …` line above the input shows the switch node that was found
(`Switch @x,y`) or `No switch node found`, so the result is visible on the device.

Things to know:

- The dump shows the **active window**. While the dashboard is in front, that is the
  dashboard itself — that is the point of the test (`canRetrieveWindowContent`).
- Only the Mobile data tile is matched in Quick Settings, so its label must match the
  phone's display language. Wi-Fi and Bluetooth find their switches by label in the
  system settings surface instead.
- Toggling blocks for one to two seconds and runs off the main thread.

## Code map

- `app/src/main/java/com/maddy/control/MaddyAccessibilityService.kt` — the service; keeps a
  static `instance` for `MainActivity` and future automation, and exposes
  `clickByText`, `tap`, `swipe`, `pressBack`, `pressHome`, `openQuickSettings`,
  `dumpScreen`, `toggleQuickSettingTile`, `autoClickSendButton`.
- `app/src/main/java/com/maddy/control/DeviceActions.kt` — `launchApp`, `resolveAndLaunch`
  (any app by spoken name), `openAppByName`, `resolveContactNumber`, `sendWhatsAppMessage`,
  `openWhatsApp`, `setTorch`, `setVolumePercent`, `openSettingsPanel`.
- `app/src/main/java/com/maddy/control/MaddyBridge.kt` — JNI declarations for
  `libmaddy_core.so` (`processInput`, `checkServer`).
- `app/src/main/java/com/maddy/control/MainActivity.kt` — chat history, mic input, TTS
  readout, the collapsed Phase 1 test section, status rows and health polling, built in code
  with framework widgets only.
- `rust/src/parser.rs` — deterministic parser, contrastive negation, app aliases, WhatsApp
  intents, tests.
- `rust/src/llm.rs` — loopback HTTP client for llama-server (`ask_llama`,
  `check_llama_health`), TLS disabled.
- `rust/src/lib.rs` — JNI exports consumed by `MaddyBridge`.
- `app/src/main/res/xml/accessibility_service_config.xml` — window-content and gesture flags.
- `.github/workflows/build-apk.yml` — installs NDK + Rust, builds the `.so` into
  `app/src/main/jniLibs`, then assembles and uploads the APK.
