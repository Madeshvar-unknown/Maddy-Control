# MaddyControl

Minimal native Android shell for the OPPO K13. Kotlin only, no AndroidX, no third-party
libraries. Phase 1 proves the foundation: an accessibility service that can read the screen
and inject taps, swipes and quick-setting toggles.

- Package: `com.maddy.control`
- `compileSdk` / `targetSdk` 35, `minSdk` 26, ABI filter `arm64-v8a`
- Built and signed with the debug key by GitHub Actions — no Android Studio needed

## Build from GitHub

The workflow `.github/workflows/build-apk.yml` runs on every push to `main` and on manual
`workflow_dispatch`.

1. Push this folder to a GitHub repository (default branch `main`).
2. Open **Actions → Build APK → Run workflow** (or just push).
3. Download the `MaddyControl-debug-apk` artifact: `app/build/outputs/apk/debug/app-debug.apk`.

Local build (optional, needs JDK 17 and an Android SDK with platform 35):

```bash
./gradlew assembleDebug
```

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

## Phase 1 checks

The dashboard shows a live status row (`Accessibility · ENABLED` in green, `DISABLED` in red,
refreshed every second) and these buttons:

| Button | What it proves |
| --- | --- |
| Open Accessibility Settings | Jump to the system toggle. |
| Test Tap Center | `dispatchGesture` tap in the middle of the screen after a 2 s delay. |
| Toggle Flashlight | `CameraManager.setTorchMode` without the accessibility service. |
| Toggle Wi-Fi Tile / Bluetooth Tile | Opens Quick Settings, clicks the matching tile by label, presses Back. |
| Dump Screen JSON | Shows the active window's visible nodes as compact JSON in the monospace box. |

Things to know:

- The dump shows the **active window**. While the dashboard is in front, that is the
  dashboard itself — that is the point of the test (`canRetrieveWindowContent`).
- Quick Settings tiles are matched by label (`Wi-Fi`, `Bluetooth`, `Mobile data`), so the
  label must match the phone's display language.
- Tile toggling blocks for about two seconds and runs off the main thread.

## Code map

- `app/src/main/java/com/maddy/control/MaddyAccessibilityService.kt` — the service; keeps a
  static `instance` for `MainActivity` and future automation, and exposes
  `clickByText`, `tap`, `swipe`, `pressBack`, `pressHome`, `openQuickSettings`,
  `dumpScreen`, `toggleQuickSettingTile`.
- `app/src/main/java/com/maddy/control/DeviceActions.kt` — `launchApp`, `setTorch`,
  `setVolumePercent`, `openSettingsPanel`.
- `app/src/main/java/com/maddy/control/MainActivity.kt` — the test dashboard, built in code
  with framework widgets only.
- `app/src/main/res/xml/accessibility_service_config.xml` — window-content and gesture flags.
