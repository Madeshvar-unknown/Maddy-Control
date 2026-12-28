package com.maddy.control

import android.util.Log
import java.io.File
import java.util.concurrent.Executors

/**
 * Kotlin JNI bridge for the lazy-loaded in-process `llama.cpp` runtime
 * (`libmaddy_llama.so`, built from `app/src/main/cpp/maddy_llama.cpp`).
 *
 * Weights are mapped read-only via `LLAMA_LOAD_MODE_MMAP` so idle RAM stays
 * minimal when [unload] is called.
 */
object MaddyLlmEngine {

    private const val TAG = "MaddyLlm"
    const val DEFAULT_CONTEXT_SIZE = 2048
    const val DEFAULT_THREADS = 4
    const val DEFAULT_MAX_TOKENS = 192
    const val PDF_SUMMARY_MAX_TOKENS = 450

    /** Telemetry snapshot for the most recent generation. */
    data class Metrics(
        val ttftMs: Double,
        val tokPerSec: Double,
        val tokens: Int,
        val prefixReused: Int,
        val promptEval: Int,
        val ppTokPerSec: Double = 0.0,
        val threads: Int = DEFAULT_THREADS,
        val cancelled: Boolean = false,
        val error: String? = null,
        val rawPromptTokens: Int = 0,
        val stopReason: String? = null,
        val promptTokenDebug: String = "",
    )

    /** Invoked from native C++ code for each complete UTF-8/UTF-16 token piece. */
    fun interface TokenCallback {
        fun onToken(token: String)
    }

    private val streamExecutor = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "MaddyLlamaStream").apply { isDaemon = true }
    }

    private val nativeLoaded: Boolean
    private val nativeLoadError: String?

    @Volatile private var modelLoaded = false
    @Volatile private var currentModelPath: String? = null
    @Volatile private var cancelRequested = false
    @Volatile private var lastFailureReason: String? = null

    init {
        val result = runCatching { System.loadLibrary("maddy_llama") }
        nativeLoaded = result.isSuccess
        nativeLoadError = result.exceptionOrNull()?.let { it.message ?: it.toString() }
        if (!nativeLoaded) {
            Log.w(TAG, "libmaddy_llama.so unavailable: $nativeLoadError")
        }
    }

    private external fun nativeLoadModel(modelPath: String, contextSize: Int, threads: Int): Boolean
    private external fun nativeGenerateStream(
        prompt: String,
        maxTokens: Int,
        callback: TokenCallback,
    )
    private external fun nativeStop()
    private external fun nativeUnload()
    private external fun nativeSetThreads(threads: Int)
    private external fun nativeGetLastMetrics(): String

    fun isNativeAvailable(): Boolean = nativeLoaded

    fun unavailableReason(): String? = nativeLoadError

    fun isLoaded(): Boolean = modelLoaded

    fun loadedModelPath(): String? = currentModelPath

    fun loadedModelName(): String? = currentModelPath?.let { File(it).name }

    /**
     * Loads a `.gguf` model via `mmap`. Safe to call off the UI thread.
     * Returns `true` when loaded and ready for generation.
     */
    fun loadModel(
        modelPath: String,
        contextSize: Int = DEFAULT_CONTEXT_SIZE,
        threads: Int = DEFAULT_THREADS,
    ): Boolean {
        if (!nativeLoaded) {
            Log.w(TAG, "loadModel skipped — native library unavailable: $nativeLoadError")
            return false
        }
        val file = File(modelPath)
        if (!file.isFile || file.length() <= 0L) {
            Log.w(TAG, "loadModel skipped — file missing or empty: $modelPath")
            return false
        }
        if (modelLoaded && currentModelPath == file.absolutePath) {
            return true
        }
        val ok = runCatching {
            nativeLoadModel(file.absolutePath, contextSize, threads)
        }.getOrElse { error ->
            Log.e(TAG, "nativeLoadModel failed: ${error.message}", error)
            false
        }
        modelLoaded = ok
        currentModelPath = if (ok) file.absolutePath else null
        return ok
    }

    /**
     * Streams tokens asynchronously on a dedicated background thread.
     * Cancel an active stream with [stop].
     */
    fun generateStream(
        prompt: String,
        onToken: (String) -> Unit,
    ) {
        streamExecutor.execute {
            generateStreamBlocking(prompt, DEFAULT_MAX_TOKENS, onToken)
        }
    }

    fun wasCancelled(): Boolean = cancelRequested

    fun lastFailureReason(): String? = lastFailureReason

    /**
     * Synchronous streaming decode for background agent loops that need to
     * inspect the completed output for `<tool_call>` blocks.
     */
    fun generateStreamBlocking(
        prompt: String,
        maxTokens: Int = DEFAULT_MAX_TOKENS,
        onToken: (String) -> Unit,
    ): String {
        cancelRequested = false
        lastFailureReason = null
        if (!nativeLoaded) {
            lastFailureReason = nativeLoadError ?: "native library unavailable"
            return ""
        }
        if (!modelLoaded) {
            lastFailureReason = "model not loaded"
            return ""
        }
        val builder = StringBuilder()
        runCatching {
            nativeGenerateStream(prompt, maxTokens) { token ->
                builder.append(token)
                onToken(token)
            }
        }.onFailure { error ->
            lastFailureReason = error.message ?: error.toString()
            Log.e(TAG, "nativeGenerateStream failed: ${error.message}", error)
        }
        return builder.toString()
    }

    /** Requests immediate cancellation of an in-flight generation. */
    fun stop() {
        cancelRequested = true
        if (!nativeLoaded) return
        runCatching { nativeStop() }
            .onFailure { Log.w(TAG, "nativeStop failed: ${it.message}") }
    }

    /** Updates generation/batch thread count immediately (clamped to 1..8). */
    fun setThreads(threads: Int) {
        val clamped = threads.coerceIn(1, 8)
        if (!nativeLoaded) return
        runCatching { nativeSetThreads(clamped) }
            .onFailure { Log.w(TAG, "nativeSetThreads failed: ${it.message}") }
    }

    /** Returns the latest TTFT (ms), PP tok/s, and pure decode tok/s telemetry. */
    fun getLastMetrics(): Metrics? {
        if (!nativeLoaded) return null
        val raw = runCatching { nativeGetLastMetrics() }.getOrNull() ?: return null
        val json = runCatching { org.json.JSONObject(raw) }.getOrNull() ?: return null
        val err = json.optString("error").takeIf { it.isNotBlank() && it != "null" }
        val stopReason = json.optString("stop_reason").takeIf { it.isNotBlank() && it != "null" }
        return Metrics(
            ttftMs = json.optDouble("ttft_ms", 0.0),
            tokPerSec = json.optDouble("tok_per_s", 0.0),
            tokens = json.optInt("tokens", 0),
            prefixReused = json.optInt("prefix_reused", 0),
            promptEval = json.optInt("prompt_eval", 0),
            ppTokPerSec = json.optDouble("pp_tok_per_s", 0.0),
            threads = json.optInt("threads", DEFAULT_THREADS),
            cancelled = json.optBoolean("cancelled", false),
            error = err,
            rawPromptTokens = json.optInt("raw_prompt_tokens", 0),
            stopReason = stopReason,
            promptTokenDebug = json.optString("prompt_token_debug"),
        )
    }

    /** Cancels generation and frees the native model and context memory immediately. */
    fun unload() {
        if (!nativeLoaded) {
            modelLoaded = false
            currentModelPath = null
            return
        }
        runCatching { nativeUnload() }
            .onFailure { Log.w(TAG, "nativeUnload failed: ${it.message}") }
        modelLoaded = false
        currentModelPath = null
    }
}
