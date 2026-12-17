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
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.roundToInt

/** Phase 1 dashboard: service status plus five on-device proofs of touch control. */
class MainActivity : Activity() {

    private lateinit var actions: DeviceActions
    private lateinit var statusDot: TextView
    private lateinit var statusText: TextView
    private lateinit var logView: TextView
    private lateinit var dumpView: TextView

    private val main = Handler(Looper.getMainLooper())
    private val torchOn = AtomicBoolean(false)

    private val statusTick = object : Runnable {
        override fun run() {
            refreshStatus()
            main.postDelayed(this, 1_000L)
        }
    }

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
    }

    override fun onPause() {
        super.onPause()
        main.removeCallbacks(statusTick)
    }

    override fun onDestroy() {
        main.removeCallbacks(statusTick)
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
            text = "Phase 1 · accessibility shell"
            setTextColor(getColor(R.color.text_secondary))
            textSize = 13f
            setPadding(0, dp(2), 0, dp(24))
        })

        val statusRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(0, 0, 0, dp(20))
        }
        statusDot = TextView(this).apply {
            text = "●"
            textSize = 16f
            setPadding(0, 0, dp(8), 0)
        }
        statusText = TextView(this).apply {
            textSize = 15f
            setTypeface(typeface, Typeface.BOLD)
        }
        statusRow.addView(statusDot)
        statusRow.addView(statusText)
        content.addView(statusRow)

        content.addView(actionButton("Open Accessibility Settings") { openAccessibilitySettings() })
        content.addView(actionButton("Test Tap Center") { testTapCenter() })
        content.addView(actionButton("Toggle Flashlight") { toggleTorch() })
        content.addView(actionButton("Toggle Wi-Fi Tile") { toggleQuickTile("Wi-Fi") })
        content.addView(actionButton("Toggle Bluetooth Tile") { toggleQuickTile("Bluetooth") })
        content.addView(actionButton("Dump Screen JSON") { dumpScreen() })

        logView = TextView(this).apply {
            text = "Ready."
            setTextColor(getColor(R.color.text_secondary))
            typeface = Typeface.MONOSPACE
            textSize = 12f
            setPadding(0, dp(16), 0, 0)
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
        log("Toggling '$label' tile…")
        Thread {
            val ok = service.toggleQuickSettingTile(label)
            runOnUiThread { log("'$label' tile -> $ok") }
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
    }
}
