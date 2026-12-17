package com.maddy.control

import android.accessibilityservice.AccessibilityService
import android.accessibilityservice.GestureDescription
import android.content.Intent
import android.graphics.Path
import android.graphics.Rect
import android.os.Build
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
     * Opens Quick Settings, toggles the tile labelled [label] ("Wi-Fi", "Bluetooth",
     * "Mobile data", ...) and closes the panel again. Blocks for roughly two seconds.
     *
     * ColorOS splits wide tiles: the leading icon toggles the radio while the label
     * opens the matching settings screen, so a plain click on the label is wrong.
     *
     * Bluetooth is handled by [toggleBluetoothViaSettings] instead: ColorOS's pill
     * still lands on the settings screen from the tap area we can reach.
     */
    fun toggleQuickSettingTile(label: String): Boolean {
        if (label.equals("Bluetooth", ignoreCase = true)) {
            return toggleBluetoothViaSettings()
        }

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
        pressBack()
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

    /**
     * Opens Bluetooth settings, flips the header switch and returns to the previous
     * screen. ColorOS's Quick Settings Bluetooth pill opens settings no matter where
     * the tile is tapped, so the settings switch is the only reliable target.
     *
     * Blocks for about a second; call it off the main thread.
     */
    fun toggleBluetoothViaSettings(): Boolean {
        val intent = Intent(Settings.ACTION_BLUETOOTH_SETTINGS)
            .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        if (runCatching { startActivity(intent) }.isFailure) return false

        val switch = findBluetoothSwitch()
        if (switch == null) {
            // Do not leave the user stranded on the settings screen.
            pressBack()
            return false
        }

        val clicked = switch.performAction(AccessibilityNodeInfo.ACTION_CLICK) ||
            clickNode(switch)

        // Give the radio time to flip before leaving the screen.
        Thread.sleep(350L)
        pressBack()
        return clicked
    }

    /** Waits for the settings screen to render, then finds the header switch. */
    private fun findBluetoothSwitch(): AccessibilityNodeInfo? {
        repeat(3) { attempt ->
            Thread.sleep(if (attempt == 0) 500L else 250L)
            val root = rootInActiveWindow ?: return@repeat
            if (!root.packageName?.toString().orEmpty().contains("settings", ignoreCase = true)) {
                return@repeat
            }
            findSwitchNearTop(root, intArrayOf(SWITCH_SCAN_BUDGET))?.let { return it }
        }
        return null
    }

    /**
     * Pre-order walk (top of the screen first) bounded to the first screenful, so a
     * paired-device switch further down can never be clicked instead of the header.
     */
    private fun findSwitchNearTop(node: AccessibilityNodeInfo, budget: IntArray): AccessibilityNodeInfo? {
        if (budget[0] <= 0) return null
        budget[0] -= 1

        if (node.isVisibleToUser && isSwitch(node)) {
            val bounds = Rect()
            node.getBoundsInScreen(bounds)
            if (bounds.width() > 0 && bounds.height() > 0) return node
        }

        for (index in 0 until node.childCount) {
            val child = node.getChild(index) ?: continue
            findSwitchNearTop(child, budget)?.let { return it }
        }
        return null
    }

    private fun isSwitch(node: AccessibilityNodeInfo): Boolean {
        val className = node.className?.toString().orEmpty()
        return className.contains("Switch", ignoreCase = true) ||
            className.contains("ToggleButton", ignoreCase = true) ||
            node.isCheckable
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

        /** Nodes inspected when looking for the Bluetooth header switch. */
        private const val SWITCH_SCAN_BUDGET = 250

        /** The connected service, or null while the user has it disabled. */
        @Volatile
        var instance: MaddyAccessibilityService? = null
            private set
    }
}
