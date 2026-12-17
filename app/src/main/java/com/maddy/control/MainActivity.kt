package com.maddy.control

import android.app.Activity
import android.content.ComponentName
import android.content.Intent
import android.graphics.Typeface
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.provider.Settings
import android.util.Log
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.view.inputmethod.EditorInfo
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import org.json.JSONObject
import java.util.concurrent.Executors
import java.util.concurrent.ScheduledFuture
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.roundToInt

/**
 * Phase 2 dashboard: the same Phase 1 device proofs plus a live status row for
 * the local llama-server and a command box wired to the Rust core.
 */
class MainActivity : Activity() {

    private lateinit var actions: DeviceActions
    private lateinit var statusDot: TextView
    private lateinit var statusText: TextView
    private lateinit var serverDot: TextView
    private lateinit var serverText: TextView
    private lateinit var toggleText: TextView
    private lateinit var inputView: EditText
    private lateinit var replyView: TextView
    private lateinit var logView: TextView
    private lateinit var dumpView: TextView

    private val main = Handler(Looper.getMainLooper())
    private val torchOn = AtomicBoolean(false)

    /** Parsing + model calls + blocking UI automation run here, never on the UI thread. */
    private val worker = Executors.newSingleThreadExecutor()
    private val health = Executors.newSingleThreadScheduledExecutor()
    private var healthTick: ScheduledFuture<*>? = null

    private val statusTick = object : Runnable {
        override fun run() {
            refreshStatus()
            main.postDelayed(this, 1_000L)
        }
    }

    private data class StatusRow(val view: LinearLayout, val dot: TextView, val label: TextView)

    private data class Reply(val action: String, val target: String, val value: String, val reply: String)

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        actions = DeviceActions(this)
        setContentView(buildDashboard())
    }

    override fun onResume() {
        super.onResume()
        refreshStatus()
        main.removeCallbacks(statusTick)
        main.post(statusTick)
        startHealthPolling()
    }

    override fun onPause() {
        super.onPause()
        main.removeCallbacks(statusTick)
        healthTick?.cancel(false)
        healthTick = null
    }

    override fun onDestroy() {
        main.removeCallbacks(statusTick)
        worker.shutdownNow()
        health.shutdownNow()
        super.onDestroy()
    }

    private fun buildDashboard(): View {
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(24), dp(32), dp(24), dp(16))
            setBackgroundColor(getColor(R.color.background))
        }

        val content = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }

        content.addView(TextView(this).apply {
            text = getString(R.string.app_name)
            setTextColor(getColor(R.color.text_primary))
            textSize = 26f
            setTypeface(typeface, Typeface.BOLD)
        })
        content.addView(TextView(this).apply {
            text = "Phase 2 · local agent"
            setTextColor(getColor(R.color.text_secondary))
            textSize = 13f
            setPadding(0, dp(2), 0, dp(20))
        })

        val accessibility = statusRow()
        statusDot = accessibility.dot
        statusText = accessibility.label
        content.addView(accessibility.view)

        val server = statusRow()
        serverDot = server.dot
        serverText = server.label
        server.label.text = "llama-server · …"
        content.addView(server.view)

        toggleText = TextView(this).apply {
            text = "Last toggle · ${MaddyAccessibilityService.lastToggleReport}"
            setTextColor(getColor(R.color.text_secondary))
            typeface = Typeface.MONOSPACE
            textSize = 12f
            setPadding(0, 0, 0, dp(8))
        }
        content.addView(toggleText)

        content.addView(buildInputRow())
        content.addView(buildReplyView())

        content.addView(sectionLabel("PHASE 1 TESTS"))
        content.addView(actionButton("Open Accessibility Settings") { openAccessibilitySettings() })
        content.addView(actionButton("Test Tap Center") { testTapCenter() })
        content.addView(actionButton("Toggle Flashlight") { toggleTorch() })
        content.addView(actionButton("Toggle Wi-Fi (Settings)") { toggleQuickTile("Wi-Fi") })
        content.addView(actionButton("Toggle Bluetooth (Settings)") { toggleQuickTile("Bluetooth") })
        content.addView(actionButton("Dump Screen JSON") { dumpScreen() })

        logView = TextView(this).apply {
            text = "Ready."
            setTextColor(getColor(R.color.text_secondary))
            typeface = Typeface.MONOSPACE
            textSize = 12f
            setPadding(0, dp(12), 0, 0)
        }
        content.addView(logView)

        root.addView(ScrollView(this).apply {
            addView(content)
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f)
        })

        root.addView(TextView(this).apply {
            text = "SCREEN DUMP"
            setTextColor(getColor(R.color.text_secondary))
            textSize = 11f
            letterSpacing = 0.1f
            setPadding(0, dp(16), 0, dp(8))
        })

        dumpView = TextView(this).apply {
            text = "[]"
            setTextColor(getColor(R.color.text_primary))
            typeface = Typeface.MONOSPACE
            textSize = 10f
            setTextIsSelectable(true)
            setPadding(dp(12), dp(12), dp(12), dp(12))
        }
        root.addView(ScrollView(this).apply {
            setBackgroundColor(getColor(R.color.surface))
            addView(dumpView)
        }, LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(200)))

        return root
    }

    private fun statusRow(): StatusRow {
        val row = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(0, 0, 0, dp(8))
        }
        val dot = TextView(this).apply {
            text = "●"
            textSize = 16f
            setPadding(0, 0, dp(8), 0)
        }
        val label = TextView(this).apply {
            textSize = 14f
            setTypeface(typeface, Typeface.BOLD)
        }
        row.addView(dot)
        row.addView(label)
        return StatusRow(row, dot, label)
    }

    private fun buildInputRow(): View {
        val row = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(0, dp(8), 0, dp(8))
        }
        inputView = EditText(this).apply {
            hint = "Tell Maddy what to do…"
            setSingleLine()
            setTextColor(getColor(R.color.text_primary))
            setHintTextColor(getColor(R.color.text_secondary))
            imeOptions = EditorInfo.IME_ACTION_SEND
            setOnEditorActionListener { _, actionId, _ ->
                if (actionId == EditorInfo.IME_ACTION_SEND) {
                    sendInput()
                    true
                } else {
                    false
                }
            }
        }
        row.addView(inputView, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
        row.addView(Button(this).apply {
            text = "Send"
            isAllCaps = false
            setOnClickListener { sendInput() }
        })
        return row
    }

    private fun buildReplyView(): View = TextView(this).apply {
        replyView = this
        text = "Maddy: ready."
        setTextColor(getColor(R.color.text_primary))
        textSize = 14f
        setPadding(dp(12), dp(12), dp(12), dp(12))
        setBackgroundColor(getColor(R.color.surface))
    }

    private fun sectionLabel(label: String): TextView = TextView(this).apply {
        text = label
        setTextColor(getColor(R.color.text_secondary))
        textSize = 11f
        letterSpacing = 0.1f
        setPadding(0, dp(16), 0, dp(8))
    }

    private fun actionButton(label: String, onClick: () -> Unit): Button =
        Button(this).apply {
            text = label
            isAllCaps = false
            textSize = 14f
            setOnClickListener { onClick() }
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply { bottomMargin = dp(8) }
        }

    private fun refreshStatus() {
        val enabled = isServiceEnabled()
        val color = getColor(if (enabled) R.color.accent else R.color.danger)
        statusDot.setTextColor(color)
        statusText.setTextColor(color)
        statusText.text = if (enabled) "Accessibility · ENABLED" else "Accessibility · DISABLED"
    }

    private fun isServiceEnabled(): Boolean {
        if (MaddyAccessibilityService.instance != null) return true
        val enabled = Settings.Secure.getString(
            contentResolver,
            Settings.Secure.ENABLED_ACCESSIBILITY_SERVICES,
        ) ?: return false
        val component = ComponentName(this, MaddyAccessibilityService::class.java).flattenToString()
        return enabled.split(':').any { it.equals(component, ignoreCase = true) }
    }

    private fun startHealthPolling() {
        healthTick?.cancel(false)
        healthTick = health.scheduleWithFixedDelay({ refreshServerStatus() }, 0L, 5L, TimeUnit.SECONDS)
    }

    private fun refreshServerStatus() {
        val online = runCatching { MaddyBridge.checkServer() }.getOrDefault(false)
        main.post { showServerOnline(online) }
    }

    private fun showServerOnline(online: Boolean) {
        val color = getColor(if (online) R.color.accent else R.color.danger)
        serverDot.setTextColor(color)
        serverText.setTextColor(color)
        serverText.text = if (online) "llama-server · ONLINE" else "llama-server · OFFLINE"
    }

    // -----------------------------------------------------------------------
    // Phase 2: text -> Rust -> device action.
    // -----------------------------------------------------------------------

    private fun sendInput() {
        val text = inputView.text.toString().trim()
        if (text.isEmpty()) return
        inputView.setText("")
        replyView.text = "Maddy: …"
        log("You: $text")

        worker.execute {
            val reply = runCatching { parse(MaddyBridge.processInput(text)) }
                .getOrElse { Reply("chat", "", "", "Native bridge unavailable: ${it.message}") }
            val outcome = runCatching { dispatch(reply) }
                .getOrElse { "action failed: ${it.message}" }

            main.post {
                replyView.text = "Maddy: ${reply.reply.ifBlank { "Done." }}"
                if (outcome.isNotEmpty()) log(outcome)
            }
        }
    }

    private fun parse(raw: String): Reply {
        val json = JSONObject(raw.ifBlank { "{}" })
        return Reply(
            action = json.optString("action", "chat"),
            target = json.optString("target"),
            value = json.optString("value"),
            reply = json.optString("reply"),
        )
    }

    /** Runs [reply] on the worker thread; returns a one-line result for the log. */
    private fun dispatch(reply: Reply): String {
        val service = MaddyAccessibilityService.instance
        return when (reply.action) {
            "chat" -> ""
            "toggle_wifi" -> toggleTile(listOf("Wi-Fi"), service)
            "toggle_bluetooth" -> toggleTile(listOf("Bluetooth"), service)
            "toggle_data" -> toggleTile(listOf("Mobile data", "Mobile Data", "Data"), service)
            "toggle_torch" -> {
                val next = when (reply.value) {
                    "on" -> true
                    "off" -> false
                    else -> !torchOn.get()
                }
                val ok = actions.setTorch(next)
                if (ok) torchOn.set(next)
                "torch ${if (next) "ON" else "OFF"} -> $ok"
            }
            "open_app" -> "launch ${reply.target} -> ${actions.launchApp(reply.target)}"
            "press_back" -> "back -> ${service?.pressBack() ?: false}"
            "press_home" -> "home -> ${service?.pressHome() ?: false}"
            "click_text" -> "click \"${reply.target}\" -> ${service?.clickByText(reply.target) ?: false}"
            "dump_screen" -> {
                if (service == null) {
                    SERVICE_DISABLED
                } else {
                    val json = service.dumpScreen()
                    main.post { dumpView.text = json }
                    "dumped ${json.length} chars"
                }
            }
            else -> "unknown action ${reply.action}"
        }
    }

    private fun toggleTile(labels: List<String>, service: MaddyAccessibilityService?): String {
        if (service == null) return SERVICE_DISABLED
        val result = labels.firstOrNull { service.toggleQuickSettingTile(it) }
        val report = MaddyAccessibilityService.lastToggleReport
        runOnUiThread { toggleText.text = "Last toggle · $report" }
        return if (result != null) {
            "\"$result\" -> true · $report"
        } else {
            "\"${labels.first()}\" -> false · $report"
        }
    }

    // -----------------------------------------------------------------------
    // Phase 1 proofs (unchanged).
    // -----------------------------------------------------------------------

    private fun openAccessibilitySettings() {
        val intent = Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS)
            .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        runCatching { startActivity(intent) }
            .onFailure { log("Could not open accessibility settings.") }
    }

    private fun testTapCenter() {
        val service = MaddyAccessibilityService.instance ?: return log("Service is not enabled.")
        val metrics = resources.displayMetrics
        val x = metrics.widthPixels / 2f
        val y = metrics.heightPixels / 2f
        log("Tap at (${x.toInt()}, ${y.toInt()}) in 2s…")
        main.postDelayed({
            log("tap() -> ${service.tap(x, y)}")
        }, 2_000L)
    }

    private fun toggleTorch() {
        val next = !torchOn.get()
        val ok = actions.setTorch(next)
        if (ok) torchOn.set(next)
        log("Torch ${if (next) "ON" else "OFF"} -> $ok")
    }

    private fun toggleQuickTile(label: String) {
        val service = MaddyAccessibilityService.instance ?: return log("Service is not enabled.")
        log("Toggling '$label' via settings…")
        Thread {
            val ok = service.toggleQuickSettingTile(label)
            runOnUiThread {
                toggleText.text = "Last toggle · ${MaddyAccessibilityService.lastToggleReport}"
                log("'$label' -> $ok · ${MaddyAccessibilityService.lastToggleReport}")
            }
        }.start()
    }

    private fun dumpScreen() {
        val service = MaddyAccessibilityService.instance ?: return log("Service is not enabled.")
        val json = service.dumpScreen()
        dumpView.text = json
        log("Dumped ${json.length} chars.")
    }

    private fun log(message: String) {
        Log.d(TAG, message)
        logView.text = message
    }

    private fun dp(value: Int): Int = (value * resources.displayMetrics.density).roundToInt()

    private companion object {
        const val TAG = "MaddyControl"
        const val SERVICE_DISABLED = "Accessibility service is not enabled."
    }
}

