package com.maddy.control

import android.accessibilityservice.AccessibilityService
import android.accessibilityservice.GestureDescription
import android.content.Intent
import android.graphics.Path
import android.graphics.Rect
import android.os.Build
import android.view.accessibility.AccessibilityEvent
import android.view.accessibility.AccessibilityNodeInfo
import org.json.JSONArray
import org.json.JSONObject

/**
 * Single accessibility service for Phase 1. It proves that MaddyControl can read the
 * screen, click by label, and inject taps/swipes on the device.
 *
 * All methods may be called from any thread. [toggleQuickSettingTile] blocks while it
 * waits for the Quick Settings panel, so call it off the main thread.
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
        var current: AccessibilityNodeInfo? = node
        while (current != null) {
            if (current.isClickable && current.performAction(AccessibilityNodeInfo.ACTION_CLICK)) {
                return true
            }
            current = current.parent
        }
        return false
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
     * Opens Quick Settings, clicks the tile labelled [label] ("Wi-Fi", "Bluetooth",
     * "Mobile data", ...) and closes the panel again. Blocks for roughly two seconds.
     */
    fun toggleQuickSettingTile(label: String): Boolean {
        if (!openQuickSettings()) return false

        var clicked = false
        repeat(5) {
            if (!clicked) {
                Thread.sleep(400L)
                clicked = clickQuickSettingsTile(label)
            }
        }

        Thread.sleep(300L)
        pressBack()
        return clicked
    }

    /** Clicks a tile without matching the same words on MaddyControl's own dashboard. */
    private fun clickQuickSettingsTile(label: String): Boolean {
        val roots = rootsFor(SYSTEM_UI_PACKAGES).ifEmpty {
            rootsFor(null).filterNot { it.packageName?.toString() == packageName }
        }
        return clickByText(label, roots)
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

        /** The connected service, or null while the user has it disabled. */
        @Volatile
        var instance: MaddyAccessibilityService? = null
            private set
    }
}
