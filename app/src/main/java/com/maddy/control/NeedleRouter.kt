package com.maddy.control

import android.content.Context
import android.util.Log
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream

/**
 * Kotlin wrapper around the Rust/Cactus Needle 3 router in `libmaddy_core.so`.
 *
 * Call [ensureInitialized] and [route] off the UI thread: first-launch
 * extraction copies `assets/needle3.cact` to `filesDir` for `mmap`, and
 * routing runs on-device Needle 3 inference with grammar-constrained schemas.
 */
object NeedleRouter {

    private const val TAG = "MaddyNeedle"
    const val MODEL_ASSET = "needle3.cact"
    private const val TEMP_MODEL_NAME = "needle3.cact.tmp"
    private const val COPY_BUFFER_BYTES = 64 * 1024

    const val EXECUTE_THRESHOLD = 0.65
    const val CONFIRM_THRESHOLD = 0.35

    enum class GateDecision {
        EXECUTE,
        CONFIRM,
        NO_MATCH,
        ;

        companion object {
            fun fromWire(value: String): GateDecision = when (value.lowercase()) {
                "execute" -> EXECUTE
                "confirm" -> CONFIRM
                else -> NO_MATCH
            }
        }
    }

    data class ToolCall(
        val name: String,
        val arguments: JSONObject,
    )

    data class InitResult(
        val ok: Boolean,
        val modelPath: String? = null,
        val error: String? = null,
    )

    data class RouteResult(
        val success: Boolean,
        val confidence: Double,
        val decision: GateDecision,
        val toolCalls: List<ToolCall>,
        val suppressedCalls: List<ToolCall>,
        val reasoning: String,
        val rawJson: String,
        val error: String? = null,
    )

    private val nativeLoadError: String?
    private val nativeLoaded: Boolean

    init {
        val loaded = runCatching { System.loadLibrary("maddy_core") }
        nativeLoaded = loaded.isSuccess
        nativeLoadError = loaded.exceptionOrNull()?.let { it.message ?: it.toString() }
        if (!nativeLoaded) {
            Log.w(TAG, "libmaddy_core.so unavailable: $nativeLoadError")
        }
    }

    private val initLock = Any()

    private external fun nativeInit(modelPath: String): String
    private external fun nativeRoute(command: String): String
    private external fun nativeIsReady(): Boolean
    private external fun nativeToolSchemas(): String

    fun getModelFile(context: Context): File = File(context.applicationContext.filesDir, MODEL_ASSET)

    fun isReady(): Boolean =
        nativeLoaded && runCatching { nativeIsReady() }.getOrDefault(false)

    fun toolSchemasJson(): String =
        if (nativeLoaded) runCatching { nativeToolSchemas() }.getOrDefault("[]") else "[]"

    /**
     * Copies `assets/needle3.cact` into `filesDir` on first launch (or if a
     * prior copy was incomplete) and initializes the mmap-backed Cactus engine.
     */
    fun ensureInitialized(context: Context): InitResult = synchronized(initLock) {
        if (!nativeLoaded) {
            return InitResult(
                ok = false,
                error = nativeLoadError ?: "libmaddy_core.so is not loaded.",
            )
        }
        val appContext = context.applicationContext
        val modelFile = runCatching { ensureModelExtracted(appContext) }
            .getOrElse { error ->
                val message = "Model extraction failed: ${error.message ?: error.toString()}"
                Log.e(TAG, message, error)
                return InitResult(ok = false, error = message)
            }

        val raw = runCatching { nativeInit(modelFile.absolutePath) }
            .getOrElse { error ->
                val message = "Needle 3 init failed: ${error.message ?: error.toString()}"
                Log.e(TAG, message, error)
                return InitResult(ok = false, error = message)
            }

        val json = runCatching { JSONObject(raw) }.getOrNull()
            ?: return InitResult(ok = false, error = "Invalid init JSON from native bridge.")

        return if (json.optBoolean("ok", false)) {
            val path = json.optString("model_path", modelFile.absolutePath)
            Log.d(TAG, "Needle 3 ready (mmap: $path)")
            InitResult(ok = true, modelPath = path)
        } else {
            val error = json.optString("error", "Unknown Needle 3 init error.")
            Log.e(TAG, "Needle 3 init error: $error")
            InitResult(ok = false, error = error)
        }
    }

    /**
     * Routes one transcribed/typed command through Needle 3 and applies
     * confidence gating (`>= 0.65` execute, `0.35..0.64` confirm, `< 0.35` or
     * empty -> no match).
     */
    fun route(command: String): RouteResult {
        val text = command.trim()
        if (text.isEmpty()) {
            return RouteResult(
                success = true,
                confidence = 0.0,
                decision = GateDecision.NO_MATCH,
                toolCalls = emptyList(),
                suppressedCalls = emptyList(),
                reasoning = "Empty command",
                rawJson = "",
            )
        }
        if (!nativeLoaded) {
            return RouteResult(
                success = false,
                confidence = 0.0,
                decision = GateDecision.NO_MATCH,
                toolCalls = emptyList(),
                suppressedCalls = emptyList(),
                reasoning = "",
                rawJson = "",
                error = nativeLoadError ?: "libmaddy_core.so is not loaded.",
            )
        }

        val raw = runCatching { nativeRoute(text) }
            .getOrElse { error ->
                return RouteResult(
                    success = false,
                    confidence = 0.0,
                    decision = GateDecision.NO_MATCH,
                    toolCalls = emptyList(),
                    suppressedCalls = emptyList(),
                    reasoning = "",
                    rawJson = "",
                    error = "Needle 3 call failed: ${error.message ?: error.toString()}",
                )
            }

        return parseRouteResult(raw)
    }

    fun formatCall(call: ToolCall): String {
        val keys = call.arguments.keys().asSequence().toList()
        if (keys.isEmpty()) return "${call.name}()"
        val args = keys.joinToString(", ") { key ->
            val value = call.arguments.opt(key)
            val rendered = if (value is String) "\"$value\"" else value?.toString() ?: "null"
            "$key=$rendered"
        }
        return "${call.name}($args)"
    }

    private fun ensureModelExtracted(context: Context): File {
        val target = getModelFile(context)
        val expectedBytes = runCatching {
            context.assets.openFd(MODEL_ASSET).use { it.length }
        }.getOrDefault(-1L)

        if (target.isFile && target.length() > 0L &&
            (expectedBytes <= 0L || target.length() == expectedBytes)
        ) {
            return target
        }

        target.parentFile?.mkdirs()
        val temp = File(target.parentFile, TEMP_MODEL_NAME)
        if (temp.exists()) temp.delete()

        Log.d(TAG, "Copying assets/$MODEL_ASSET -> ${target.absolutePath}")
        context.assets.open(MODEL_ASSET).use { input ->
            FileOutputStream(temp).use { output ->
                val buffer = ByteArray(COPY_BUFFER_BYTES)
                while (true) {
                    val read = input.read(buffer)
                    if (read <= 0) break
                    output.write(buffer, 0, read)
                }
                output.fd.sync()
            }
        }

        if (target.exists() && !target.delete()) {
            Log.w(TAG, "Could not remove old ${target.absolutePath} before rename")
        }
        if (!temp.renameTo(target)) {
            temp.copyTo(target, overwrite = true)
            temp.delete()
        }
        return target
    }

    private fun parseRouteResult(raw: String): RouteResult {
        val json = runCatching { JSONObject(raw.ifBlank { "{}" }) }.getOrNull()
            ?: return RouteResult(
                success = false,
                confidence = 0.0,
                decision = GateDecision.NO_MATCH,
                toolCalls = emptyList(),
                suppressedCalls = emptyList(),
                reasoning = "",
                rawJson = raw,
                error = "Needle 3 returned invalid JSON.",
            )

        val success = json.optBoolean("success", false)
        val error = json.optString("error").takeIf { it.isNotBlank() && it != "null" }
        val confidence = json.optDouble("confidence", 0.0)
            .let { if (it.isFinite()) it.coerceIn(0.0, 1.0) else 0.0 }
        val toolCalls = parseCalls(json.optJSONArray("tool_calls"))
        val suppressedCalls = parseCalls(json.optJSONArray("suppressed_calls"))
        val reasoning = json.optString("reasoning")

        val decision = when {
            !success || toolCalls.isEmpty() -> GateDecision.NO_MATCH
            confidence >= EXECUTE_THRESHOLD -> GateDecision.EXECUTE
            confidence >= CONFIRM_THRESHOLD -> GateDecision.CONFIRM
            else -> GateDecision.NO_MATCH
        }

        return RouteResult(
            success = success,
            confidence = confidence,
            decision = decision,
            toolCalls = toolCalls,
            suppressedCalls = suppressedCalls,
            reasoning = reasoning,
            rawJson = raw,
            error = error,
        )
    }

    private fun parseCalls(array: JSONArray?): List<ToolCall> {
        if (array == null) return emptyList()
        return buildList {
            for (index in 0 until array.length()) {
                val obj = array.optJSONObject(index) ?: continue
                val name = obj.optString("name").trim()
                if (name.isEmpty()) continue
                val args = obj.optJSONObject("arguments") ?: JSONObject()
                add(ToolCall(name = name, arguments = args))
            }
        }
    }
}
