package com.maddy.control

import android.accessibilityservice.AccessibilityService
import android.accessibilityservice.GestureDescription
import android.content.Intent
import android.graphics.Path
import android.graphics.Rect
import android.os.Build
import android.os.SystemClock
import android.provider.Settings
import android.view.accessibility.AccessibilityEvent
import android.view.accessibility.AccessibilityNodeInfo
import org.json.JSONArray
import org.json.JSONObject

/**
 * Single accessibility service for Phase 1. It proves that MaddyControl can read the
 * screen, click by label, and inject taps/swipes on the device.
 *
 * All methods may be called from any thread. [toggleQuickSettingTile] and
 * [toggleBluetoothViaSettings] block while they wait for the panel or the settings
 * screen, so call them off the main thread.
 */
class MaddyAccessibilityService : AccessibilityService() {

    override fun onServiceConnected() {
        instance = this
    }

    override fun onAccessibilityEvent(event: AccessibilityEvent?) = Unit

    override fun onInterrupt() = Unit

    override fun onUnbind(intent: Intent?): Boolean {
        instance = null
        return super.onUnbind(intent)
    }

    override fun onDestroy() {
        instance = null
        super.onDestroy()
    }

    /**
     * Clicks the first node whose text or contentDescription matches [text]
     * (case-insensitive). Falls back to the nearest clickable ancestor.
     */
    fun clickByText(text: String): Boolean = clickByText(text.trim(), rootsFor(null))

    private fun clickByText(query: String, roots: List<AccessibilityNodeInfo>): Boolean {
        if (query.isEmpty()) return false
        val node = findNode(query, roots) ?: return false
        return clickNode(node)
    }

    private fun findNode(query: String, roots: List<AccessibilityNodeInfo>): AccessibilityNodeInfo? {
        var partialMatch: AccessibilityNodeInfo? = null
        for (root in roots) {
            val queue = ArrayDeque<AccessibilityNodeInfo>()
            queue.addLast(root)
            while (queue.isNotEmpty()) {
                val node = queue.removeFirst()
                val labels = listOfNotNull(node.text?.toString(), node.contentDescription?.toString())
                if (labels.any { it.equals(query, ignoreCase = true) }) return node
                if (partialMatch == null && labels.any { it.contains(query, ignoreCase = true) }) {
                    partialMatch = node
                }
                for (index in 0 until node.childCount) {
                    node.getChild(index)?.let(queue::addLast)
                }
            }
        }
        return partialMatch
    }

    /** Roots of the active window and every other interactive window, newest first. */
    private fun rootsFor(packages: Set<String>?): List<AccessibilityNodeInfo> {
        val roots = ArrayList<AccessibilityNodeInfo>()
        rootInActiveWindow?.let { root -> if (packages.isNullOrContains(root)) roots.add(root) }
        windows.asReversed().forEach { window ->
            val root = window.root ?: return@forEach
            if (packages.isNullOrContains(root)) roots.add(root)
        }
        return roots
    }

    private fun Set<String>?.isNullOrContains(root: AccessibilityNodeInfo): Boolean =
        this == null || contains(root.packageName?.toString())

    private fun clickNode(node: AccessibilityNodeInfo): Boolean {
        val clickable = clickableAncestor(node) ?: return false
        return clickable.performAction(AccessibilityNodeInfo.ACTION_CLICK)
    }

    /** The node itself or its nearest clickable ancestor (a tile label, then the tile). */
    private fun clickableAncestor(node: AccessibilityNodeInfo): AccessibilityNodeInfo? {
        var current: AccessibilityNodeInfo? = node
        while (current != null) {
            if (current.isClickable) return current
            current = current.parent
        }
        return null
    }

    /** Taps screen pixel ([x], [y]) with a 50 ms stroke. */
    fun tap(x: Float, y: Float): Boolean {
        val path = Path().apply { moveTo(x, y) }
        return dispatchGesture(path, 50L)
    }

    /** Swipes from ([x1], [y1]) to ([x2], [y2]) over [durationMs]. */
    fun swipe(x1: Float, y1: Float, x2: Float, y2: Float, durationMs: Long): Boolean {
        val path = Path().apply {
            moveTo(x1, y1)
            lineTo(x2, y2)
        }
        return dispatchGesture(path, durationMs)
    }

    private fun dispatchGesture(path: Path, durationMs: Long): Boolean {
        val stroke = GestureDescription.StrokeDescription(path, 0L, durationMs.coerceAtLeast(1L))
        val gesture = GestureDescription.Builder().addStroke(stroke).build()
        return runCatching { dispatchGesture(gesture, null, null) }.getOrDefault(false)
    }

    fun pressBack(): Boolean = performGlobalAction(GLOBAL_ACTION_BACK)

    fun pressHome(): Boolean = performGlobalAction(GLOBAL_ACTION_HOME)

    /** Opens the Quick Settings shade, with a top-edge swipe fallback before Android 12. */
    fun openQuickSettings(): Boolean {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S &&
            performGlobalAction(GLOBAL_ACTION_QUICK_SETTINGS)
        ) {
            return true
        }
        val metrics = resources.displayMetrics
        val centerX = metrics.widthPixels / 2f
        return swipe(centerX, 0f, centerX, metrics.heightPixels * 0.7f, 300L)
    }

    /**
     * Toggles the radio behind [label] ("Wi-Fi", "Bluetooth", "Mobile data").
     * Blocks for about two seconds; call it off the main thread.
     *
     * Wi-Fi and Bluetooth drive the system settings switches, because ColorOS's
     * Quick Settings pills open settings from every reachable part of the label
     * area. Mobile data keeps the Quick Settings tile tap.
     */
    fun toggleQuickSettingTile(label: String): Boolean = when {
        label.equals("Wi-Fi", ignoreCase = true) ||
            label.equals("Wifi", ignoreCase = true) -> toggleWifiViaSettings()
        label.equals("Bluetooth", ignoreCase = true) -> toggleBluetoothViaSettings()
        else -> toggleQuickSettingsTile(label)
    }

    /** Quick Settings tile tap, kept for the tiles ColorOS still toggles this way. */
    private fun toggleQuickSettingsTile(label: String): Boolean {
        if (!openQuickSettings()) return false

        var clicked = false
        repeat(5) {
            if (!clicked) {
                Thread.sleep(400L)
                clicked = clickQuickSettingsTile(label)
            }
        }

        // Give the radio state a moment to settle before closing the panel.
        Thread.sleep(300L)
        backOutIfElsewhere()
        return clicked
    }

    /** Clicks the toggle area of a tile without matching MaddyControl's own dashboard. */
    private fun clickQuickSettingsTile(label: String): Boolean {
        val roots = rootsFor(SYSTEM_UI_PACKAGES).ifEmpty {
            rootsFor(null).filterNot { it.packageName?.toString() == packageName }
        }
        val node = findNode(label, roots) ?: return false
        val tile = clickableAncestor(node) ?: node

        val bounds = Rect()
        tile.getBoundsInScreen(bounds)
        if (bounds.width() > bounds.height() * WIDE_TILE_RATIO) {
            // Wide ColorOS pill: tap the left icon so the label cannot open settings.
            return tap(
                bounds.left + bounds.width() * LEFT_ICON_FRACTION,
                bounds.centerY().toFloat(),
            )
        }

        if (tile.performAction(AccessibilityNodeInfo.ACTION_CLICK)) return true

        val center = Rect()
        node.getBoundsInScreen(center)
        if (center.isEmpty) center.set(bounds)
        return tap(center.centerX().toFloat(), center.centerY().toFloat())
    }

    /** Opens the internet panel (or Wi-Fi settings) and flips the Wi-Fi switch. */
    fun toggleWifiViaSettings(): Boolean {
        val surfaces = buildList {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                add(Settings.Panel.ACTION_INTERNET_CONNECTIVITY)
            }
            add(Settings.ACTION_WIFI_SETTINGS)
        }
        return toggleRadioViaSettings("Wi-Fi", surfaces)
    }

    /** Opens Bluetooth settings and flips its header switch. */
    fun toggleBluetoothViaSettings(): Boolean =
        toggleRadioViaSettings("Bluetooth", listOf(Settings.ACTION_BLUETOOTH_SETTINGS))

    /**
     * Tries each settings surface in order: launch, wait ~500 ms, click the switch
     * nearest [label], wait 350 ms for the radio, then back out.
     *
     * Blocks for one to two seconds; call it off the main thread.
     */
    private fun toggleRadioViaSettings(label: String, actions: List<String>): Boolean {
        var report = "$label: No switch node found"

        for (action in actions) {
            val intent = Intent(action).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            if (runCatching { startActivity(intent) }.isFailure) {
                report = "$label: could not open $action"
                continue
            }

            val node = waitForSwitch(label)
            if (node == null) {
                report = "$label: No switch node found"
                backOutIfElsewhere()
                continue
            }

            val clicked = clickSwitch(node)
            report = "$label: ${describe(node)} -> $clicked"
            // Give the radio time to flip before leaving the screen.
            Thread.sleep(350L)
            backOutIfElsewhere()
            lastToggleReport = report
            return clicked
        }

        lastToggleReport = report
        return false
    }

    /** Waits for the panel/screen to render, then searches it for the switch. */
    private fun waitForSwitch(label: String): AccessibilityNodeInfo? {
        repeat(3) { attempt ->
            Thread.sleep(if (attempt == 0) 500L else 250L)
            val root = rootInActiveWindow ?: return@repeat
            // Ignore our own dashboard while the surface is still opening.
            if (root.packageName?.toString() == packageName) return@repeat
            findSwitch(label, root)?.let { return it }
        }
        return null
    }

    /**
     * Switch closest to the [label] text (the Wi-Fi row / Bluetooth header), or the
     * first visible switch when no label node is exposed.
     */
    private fun findSwitch(label: String, root: AccessibilityNodeInfo): AccessibilityNodeInfo? {
        val anchors = ArrayList<AccessibilityNodeInfo>()
        val switches = ArrayList<AccessibilityNodeInfo>()
        collectCandidates(root, intArrayOf(NODE_SCAN_BUDGET), label, anchors, switches)

        val anchor = anchors.firstOrNull() ?: return switches.firstOrNull()
        val anchorBounds = Rect().also { anchor.getBoundsInScreen(it) }

        return switches.minByOrNull { node ->
            val bounds = Rect()
            node.getBoundsInScreen(bounds)
            val dx = (bounds.centerX() - anchorBounds.centerX()).toLong()
            val dy = (bounds.centerY() - anchorBounds.centerY()).toLong()
            dx * dx + dy * dy
        }
    }

    private fun collectCandidates(
        node: AccessibilityNodeInfo,
        budget: IntArray,
        label: String,
        anchors: MutableList<AccessibilityNodeInfo>,
        switches: MutableList<AccessibilityNodeInfo>,
    ) {
        if (budget[0] <= 0 || !node.isVisibleToUser) return
        budget[0] -= 1

        val bounds = Rect()
        node.getBoundsInScreen(bounds)
        if (bounds.width() > 0 && bounds.height() > 0) {
            val text = node.text?.toString().orEmpty()
            val description = node.contentDescription?.toString().orEmpty()
            if (text.contains(label, ignoreCase = true) ||
                description.contains(label, ignoreCase = true)
            ) {
                anchors.add(node)
            }
            if (isSwitch(node)) switches.add(node)
        }

        for (index in 0 until node.childCount) {
            node.getChild(index)?.let { collectCandidates(it, budget, label, anchors, switches) }
        }
    }

    private fun isSwitch(node: AccessibilityNodeInfo): Boolean {
        val className = node.className?.toString().orEmpty()
        return className.contains("Switch", ignoreCase = true) ||
            className.contains("ToggleButton", ignoreCase = true) ||
            node.isCheckable
    }

    private fun clickSwitch(node: AccessibilityNodeInfo): Boolean =
        node.performAction(AccessibilityNodeInfo.ACTION_CLICK) || clickNode(node)

    /** Short node description for the dashboard status line. */
    private fun describe(node: AccessibilityNodeInfo): String {
        val bounds = Rect()
        node.getBoundsInScreen(bounds)
        val className = node.className?.toString().orEmpty().substringAfterLast('.')
        return "$className @${bounds.centerX()},${bounds.centerY()}"
    }

    /** Presses Back only while another window is in front, never on our dashboard. */
    private fun backOutIfElsewhere() {
        val activePackage = rootInActiveWindow?.packageName?.toString().orEmpty()
        if (activePackage.isNotEmpty() && activePackage != packageName) pressBack()
    }

    // -----------------------------------------------------------------------
    // Phase 3: hands-free WhatsApp "Send".
    // -----------------------------------------------------------------------

    /**
     * Waits about a second for the WhatsApp chat to render, then taps its Send
     * button once. Returns false when the chat never became ready, so a missing
     * screen never turns into repeated taps.
     *
     * Blocks for up to ~2.5 s; call it off the main thread.
     */
    fun autoClickSendButton(): Boolean {
        if (lastSendClickAt != 0L && SystemClock.uptimeMillis() - lastSendClickAt < SEND_COOLDOWN_MS) {
            return false
        }

        repeat(SEND_ATTEMPTS) { attempt ->
            Thread.sleep(if (attempt == 0) 1_000L else 250L)
            // The chat screen is only ready when WhatsApp is in front, has a
            // composer, and is showing a clickable Send affordance.
            if (!whatsAppInFront() || !chatComposerVisible()) return@repeat
            val send = findSendButton() ?: return@repeat
            lastSendClickAt = SystemClock.uptimeMillis()
            return clickNode(send) || tapCentre(send)
        }
        return false
    }

    private fun whatsAppInFront(): Boolean {
        val active = rootInActiveWindow?.packageName?.toString().orEmpty()
        return active == WHATSAPP_PACKAGE
    }

    /** True while the message composer (an editable field) is on screen. */
    private fun chatComposerVisible(): Boolean {
        val roots = rootsFor(setOf(WHATSAPP_PACKAGE))
        for (root in roots) {
            val queue = ArrayDeque<AccessibilityNodeInfo>()
            queue.addLast(root)
            while (queue.isNotEmpty()) {
                val node = queue.removeFirst()
                if (node.isVisibleToUser && node.isEditable && node.isEnabled) return true
                for (index in 0 until node.childCount) {
                    node.getChild(index)?.let(queue::addLast)
                }
            }
        }
        return false
    }

    /** The WhatsApp send button: `com.whatsapp:id/send` or a "Send" description. */
    private fun findSendButton(): AccessibilityNodeInfo? {
        var byId: AccessibilityNodeInfo? = null
        for (root in rootsFor(setOf(WHATSAPP_PACKAGE))) {
            val queue = ArrayDeque<AccessibilityNodeInfo>()
            queue.addLast(root)
            while (queue.isNotEmpty()) {
                val node = queue.removeFirst()
                if (node.isVisibleToUser) {
                    val viewId = node.viewIdResourceName.orEmpty()
                    if (viewId == WHATSAPP_SEND_ID) return node
                    if (byId == null) {
                        val description = node.contentDescription?.toString().orEmpty()
                        if (description.contains("send", ignoreCase = true) &&
                            (node.isClickable || clickableAncestor(node) != null)
                        ) {
                            byId = node
                        }
                    }
                }
                for (index in 0 until node.childCount) {
                    node.getChild(index)?.let(queue::addLast)
                }
            }
        }
        return byId
    }

    /** Last resort for a node with no click action: tap the middle of its bounds. */
    private fun tapCentre(node: AccessibilityNodeInfo): Boolean {
        val bounds = Rect()
        node.getBoundsInScreen(bounds)
        if (bounds.isEmpty) return false
        return tap(bounds.centerX().toFloat(), bounds.centerY().toFloat())
    }

    /** Returns a compact JSON array of the visible nodes in the active window. */
    fun dumpScreen(): String {
        val nodes = JSONArray()
        rootInActiveWindow?.let { collectNodes(it, nodes) }
        return nodes.toString()
    }

    private fun collectNodes(node: AccessibilityNodeInfo, out: JSONArray) {
        if (node.isVisibleToUser) {
            val text = node.text?.toString().orEmpty()
            val description = node.contentDescription?.toString().orEmpty()
            val viewId = node.viewIdResourceName.orEmpty()
            if (text.isNotEmpty() || description.isNotEmpty() || viewId.isNotEmpty()) {
                val bounds = Rect()
                node.getBoundsInScreen(bounds)
                out.put(JSONObject().apply {
                    put("text", text)
                    put("contentDescription", description)
                    put("viewIdResourceName", viewId)
                    put("bounds", JSONArray(listOf(bounds.left, bounds.top, bounds.right, bounds.bottom)))
                    put("clickable", node.isClickable)
                })
            }
        }
        for (index in 0 until node.childCount) {
            node.getChild(index)?.let { collectNodes(it, out) }
        }
    }

    companion object {
        private val SYSTEM_UI_PACKAGES = setOf("com.android.systemui")

        /** A ColorOS tile wider than this is split into icon (toggle) + label (settings). */
        private const val WIDE_TILE_RATIO = 1.4f

        /** Hit point inside a wide tile that lands on the leading icon, not the label. */
        private const val LEFT_ICON_FRACTION = 0.22f

        /** Nodes inspected when looking for a settings switch. */
        private const val NODE_SCAN_BUDGET = 400

        /** WhatsApp's chat package and send-button view id. */
        private const val WHATSAPP_PACKAGE = "com.whatsapp"
        private const val WHATSAPP_SEND_ID = "com.whatsapp:id/send"

        /** Composer checks before giving up on a chat that never opened. */
        private const val SEND_ATTEMPTS = 8

        /** Minimum gap between two Send taps, so a stale screen cannot be spammed. */
        private const val SEND_COOLDOWN_MS = 2_000L

        /** Uptime of the last Send tap; 0 while nothing was tapped yet. */
        @Volatile
        private var lastSendClickAt: Long = 0L

        /** Result of the last settings toggle; shown on the dashboard status line. */
        @Volatile
        var lastToggleReport: String = "No toggle attempted yet."

        /** The connected service, or null while the user has it disabled. */
        @Volatile
        var instance: MaddyAccessibilityService? = null
            private set
    }
}
