package com.maddy.control

import android.content.Context
import android.os.Handler
import android.os.Looper
import android.util.Log
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Lazy-loaded lifecycle manager for the Tier 2 in-process 1B GGUF agent.
 *
 * - Never loads the model at startup or while [WakeWordService] is idle.
 * - Loads only on `wake_maddy_agent(prompt)` or when the user sends a message
 *   in the Maddy Chat tab.
 * - Automatically calls [MaddyLlmEngine.unload] after [IDLE_UNLOAD_MS] (3 min)
 *   of inactivity so idle RAM stays near ~50 MB.
 * - Parses `<tool_call>{"name": "...", "args": {...}}</tool_call>` blocks and
 *   wires them to the existing Rust blake3/organizer/FTS5 PDF, Notes, Alarm & Reminder tools.
 */
class MaddyAgentManager(
    context: Context,
    private val actions: DeviceActions,
    private val listener: Listener,
) {

    enum class AgentState(val badge: String) {
        IDLE("1B Agent · IDLE (~50MB)"),
        LOADING("LOADING 1B…"),
        LOADED("1B LOADED"),
        NO_MODEL("1B NO GGUF"),
    }

    interface Listener {
        fun onStateChanged(state: AgentState, detail: String?)
        fun onStreamStart()
        fun onStreamToken(delta: String, fullText: String)
        fun onStreamComplete(finalText: String)
        fun onStatusMessage(message: String)
        fun onDuplicatesFound(scan: NeedleRouter.DuplicateScan)
        fun onPdfMatchesFound(query: String, matches: List<NeedleRouter.PdfMatch>)
        fun onHealthScanReady(report: DeviceHealthScanner.HealthReport)
        fun onToolActivity(label: String?)
        fun onMetricsUpdated(metrics: MaddyLlmEngine.Metrics)
    }

    private data class ParsedToolCall(val name: String, val args: JSONObject)
    private data class HistoryTurn(val user: String, val assistant: String)

    private val appContext: Context = context.applicationContext
    private val main = Handler(Looper.getMainLooper())
    private val worker = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "MaddyAgentWorker").apply { isDaemon = true }
    }
    private val busy = AtomicBoolean(false)
    private val destroyed = AtomicBoolean(false)
    private val history = ArrayDeque<HistoryTurn>()

    @Volatile private var state: AgentState = AgentState.IDLE
    @Volatile private var backgrounded = false
    @Volatile private var activeModelName: String? = null
    @Volatile private var configuredThreads: Int = MaddyLlmEngine.DEFAULT_THREADS

    fun setThreads(count: Int) {
        val clamped = count.coerceIn(1, 8)
        configuredThreads = clamped
        MaddyLlmEngine.setThreads(clamped)
    }

    fun getThreads(): Int = configuredThreads

    private val idleUnloadRunnable = Runnable {
        if (!busy.get() && MaddyLlmEngine.isLoaded()) {
            Log.i(TAG, "Idle timeout reached (3 min); unloading GGUF model.")
            worker.execute { unloadInternal("Unloaded after 3 min inactivity.") }
        }
    }

    fun currentState(): AgentState = state

    fun activeModelFileName(): String? =
        MaddyLlmEngine.loadedModelName() ?: activeModelName ?: findGgufModel()?.name

    /** Returns the first `.gguf` file in [MODELS_DIR], or `null` if none is placed yet. */
    fun findGgufModel(): File? {
        val dir = File(MODELS_DIR)
        if (!dir.exists() || !dir.isDirectory) return null
        val files = runCatching { dir.listFiles() }.getOrNull() ?: return null
        return files
            .filter { it.isFile && it.extension.equals("gguf", ignoreCase = true) && it.length() > 0L }
            .sortedBy { it.name.lowercase(Locale.US) }
            .firstOrNull()
    }

    /** Called when the user switches to the Maddy Chat tab (checks availability without eagerly loading). */
    fun onChatTabOpened() {
        if (MaddyLlmEngine.isLoaded()) {
            val name = MaddyLlmEngine.loadedModelName().orEmpty()
            activeModelName = name.ifBlank { activeModelName }
            publishState(AgentState.LOADED, name)
            return
        }
        val model = findGgufModel()
        if (model == null) {
            activeModelName = null
            publishState(AgentState.NO_MODEL, "No .gguf found in $MODELS_DIR")
        } else {
            activeModelName = model.name
            publishState(AgentState.IDLE, "Ready to load ${model.name}")
        }
    }

    fun onAppForegrounded() {
        backgrounded = false
    }

    fun onAppBackgrounded() {
        backgrounded = true
        if (!busy.get() && MaddyLlmEngine.isLoaded()) {
            scheduleIdleUnload()
        }
    }

    fun isGenerating(): Boolean = busy.get()

    /** Explicitly wakes the 1.2B model to explain a compact Phone Health JSON report. */
    fun explainHealthReport(reportJson: String) {
        val prompt =
            "Explain this phone health report in 2-3 short plain-English actionable sentences. " +
                "Name the biggest battery or RAM drain and one concrete step. Do not call tools.\n" +
                reportJson
        submitPrompt(prompt)
    }

    /** Handles a user message or `wake_maddy_agent(prompt)` call. */
    fun submitPrompt(rawPrompt: String) {
        val userPrompt = rawPrompt.trim()
        if (userPrompt.isEmpty()) return
        if (destroyed.get()) return

        if (!busy.compareAndSet(false, true)) {
            main.post { listener.onStatusMessage("Maddy is still responding — tap Stop to interrupt.") }
            return
        }

        cancelIdleUnload()
        worker.execute {
            try {
                runTurn(userPrompt)
            } catch (error: Throwable) {
                Log.e(TAG, "Agent turn failed: ${error.message}", error)
                main.post {
                    listener.onStreamComplete("Agent error: ${error.message ?: error}")
                }
            } finally {
                busy.set(false)
                if (!destroyed.get() && MaddyLlmEngine.isLoaded()) {
                    scheduleIdleUnload()
                }
            }
        }
    }

    fun stopGeneration() {
        MaddyLlmEngine.stop()
        if (!busy.get() && MaddyLlmEngine.isLoaded()) {
            scheduleIdleUnload()
        }
    }

    /** Immediately stops generation and frees the GGUF model memory. */
    fun unload() {
        cancelIdleUnload()
        MaddyLlmEngine.stop()
        worker.execute { unloadInternal("Model unloaded.") }
    }

    fun destroy() {
        if (!destroyed.compareAndSet(false, true)) return
        cancelIdleUnload()
        MaddyLlmEngine.stop()
        MaddyLlmEngine.unload()
        worker.shutdownNow()
    }

    private fun runTurn(userPrompt: String) {
        if (!ensureModelLoaded()) return

        main.post { listener.onStreamStart() }

        val firstPrompt = buildChatPrompt(
            userPrompt = userPrompt,
            toolResult = null,
        )
        val firstMaxTokens = if (looksLikePdfSummary(userPrompt)) {
            PDF_SUMMARY_MAX_TOKENS
        } else {
            CHAT_MAX_TOKENS
        }

        val firstStream = StringBuilder()
        val firstOutput = MaddyLlmEngine.generateStreamBlocking(
            prompt = firstPrompt,
            maxTokens = firstMaxTokens,
        ) { token ->
            firstStream.append(token)
            val visible = sanitizeOutput(firstStream.toString())
            if (visible.isNotEmpty()) {
                main.post { listener.onStreamToken(token, visible) }
            }
        }
        publishMetrics()

        val toolCall = parseToolCall(firstOutput)
        if (toolCall == null) {
            val reply = sanitizeOutput(firstOutput).ifBlank { "Stopped." }
            recordHistory(userPrompt, reply)
            main.post { listener.onStreamComplete(reply) }
            return
        }

        main.post { listener.onToolActivity(toolActivityLabel(toolCall)) }
        val toolResultJson = try {
            executeTool(toolCall)
        } finally {
            main.post { listener.onToolActivity(null) }
        }

        // Reuse the same system prompt so KV cache keeps the prefix warm.
        val followUpPrompt = buildChatPrompt(
            userPrompt = userPrompt,
            toolResult = toolResultJson,
        )
        val followUpMaxTokens = if (toolCall.name == "read_pdf_text") {
            PDF_SUMMARY_MAX_TOKENS
        } else {
            CHAT_MAX_TOKENS
        }

        val secondStream = StringBuilder()
        val secondOutput = MaddyLlmEngine.generateStreamBlocking(
            prompt = followUpPrompt,
            maxTokens = followUpMaxTokens,
        ) { token ->
            secondStream.append(token)
            val visible = sanitizeOutput(secondStream.toString())
            if (visible.isNotEmpty()) {
                main.post { listener.onStreamToken(token, visible) }
            }
        }
        publishMetrics()

        val finalReply = sanitizeOutput(secondOutput).ifBlank {
            fallbackSummary(toolCall.name, toolResultJson)
        }
        recordHistory(userPrompt, finalReply)
        main.post { listener.onStreamComplete(finalReply) }
    }

    private fun publishMetrics() {
        val metrics = MaddyLlmEngine.getLastMetrics() ?: return
        Log.i(
            TAG,
            String.format(
                Locale.US,
                "Speed: TTFT %.0f ms (pp %.1f tok/s) · Decode %.1f tok/s (%d tok, %dt, kv_reused=%d, eval=%d)",
                metrics.ttftMs,
                metrics.ppTokPerSec,
                metrics.tokPerSec,
                metrics.tokens,
                metrics.threads,
                metrics.prefixReused,
                metrics.promptEval,
            ),
        )
        main.post { listener.onMetricsUpdated(metrics) }
    }

    private fun looksLikePdfSummary(prompt: String): Boolean {
        val lower = prompt.lowercase(Locale.US)
        return lower.contains("summarize") && lower.contains("pdf")
    }

    private fun recordHistory(user: String, assistant: String) {
        val cleanUser = user.trim()
        val cleanAssistant = assistant.trim()
        if (cleanUser.isEmpty() || cleanAssistant.isEmpty() || cleanAssistant == "Stopped.") return
        synchronized(history) {
            history.addLast(HistoryTurn(cleanUser, cleanAssistant))
            while (history.size > MAX_HISTORY_TURNS) {
                history.removeFirst()
            }
        }
    }

    private fun ensureModelLoaded(): Boolean {
        if (MaddyLlmEngine.isLoaded()) {
            val name = MaddyLlmEngine.loadedModelName().orEmpty()
            activeModelName = name.ifBlank { activeModelName }
            publishState(AgentState.LOADED, name)
            return true
        }
        if (!MaddyLlmEngine.isNativeAvailable()) {
            val reason = MaddyLlmEngine.unavailableReason() ?: "libmaddy_llama.so not loaded"
            publishState(AgentState.NO_MODEL, reason)
            main.post { listener.onStatusMessage("1B runtime unavailable: $reason") }
            return false
        }
        if (!actions.hasStorageAccess()) {
            publishState(AgentState.NO_MODEL, "All files access required")
            main.post {
                listener.onStatusMessage(
                    "Grant All files access so Maddy can load a .gguf model from $MODELS_DIR.",
                )
            }
            return false
        }
        val modelFile = findGgufModel()
        if (modelFile == null) {
            activeModelName = null
            publishState(AgentState.NO_MODEL, "No .gguf in $MODELS_DIR")
            main.post {
                listener.onStatusMessage(
                    "No .gguf model found. Place a model (e.g. LFM2-1.2B-Q4_K_M.gguf or Llama-3.2-1B-Q4_K_M.gguf) in $MODELS_DIR.",
                )
            }
            return false
        }

        activeModelName = modelFile.name
        publishState(AgentState.LOADING, modelFile.name)
        val ok = MaddyLlmEngine.loadModel(
            modelPath = modelFile.absolutePath,
            contextSize = MaddyLlmEngine.DEFAULT_CONTEXT_SIZE,
            threads = configuredThreads,
        )
        if (!ok) {
            publishState(AgentState.IDLE, "Failed to load ${modelFile.name}")
            main.post { listener.onStatusMessage("Failed to load ${modelFile.name}.") }
            return false
        }
        publishState(AgentState.LOADED, modelFile.name)
        return true
    }

    private fun toolActivityLabel(call: ParsedToolCall): String = when (call.name) {
        "find_duplicates" -> {
            val folder = call.args.optString("folder", "Downloads").ifBlank { "Downloads" }
            "Scanning $folder with blake3…"
        }
        "organize_files" -> {
            val folder = call.args.optString("folder", "Downloads").ifBlank { "Downloads" }
            "Organizing $folder…"
        }
        "search_pdfs" -> {
            val query = call.args.optString("query").trim()
            if (query.isEmpty()) "Searching PDFs…" else "Searching PDFs for \"$query\"…"
        }
        "scan_device_health" -> "Scanning phone health…"
        "read_pdf_text" -> "Reading PDF…"
        "open_pdf" -> "Opening PDF…"
        "set_alarm" -> "Setting alarm…"
        "add_reminder" -> "Saving reminder…"
        "list_reminders" -> "Loading reminders…"
        "save_note" -> "Saving note…"
        "search_notes" -> "Searching notes…"
        "list_notes" -> "Loading notes…"
        else -> "Running ${call.name}…"
    }

    private fun executeTool(call: ParsedToolCall): String = when (call.name) {
        "find_duplicates" -> {
            val folder = call.args.optString("folder", "Downloads").ifBlank { "Downloads" }
            val search = actions.findDuplicates(folder)
            val scan = search.scan
            if (scan != null && scan.ok && scan.groups.isNotEmpty()) {
                main.post { listener.onDuplicatesFound(scan) }
            }
            buildDuplicatesToolJson(search)
        }
        "organize_files" -> {
            val folder = call.args.optString("folder", "Downloads").ifBlank { "Downloads" }
            val report = actions.organizeFiles(folder)
            JSONObject()
                .put("tool", "organize_files")
                .put("folder", folder)
                .put("ok", report.ok)
                .put("summary", report.message)
                .toString()
        }
        "search_pdfs" -> {
            val query = call.args.optString("query").trim()
            val result = actions.searchPdfs(query)
            if (result.matches.isNotEmpty()) {
                main.post { listener.onPdfMatchesFound(query, result.matches) }
            }
            val paths = JSONArray()
            result.matches.take(8).forEach { match ->
                paths.put(
                    JSONObject()
                        .put("filename", match.filename)
                        .put("path", match.path),
                )
            }
            JSONObject()
                .put("tool", "search_pdfs")
                .put("query", query)
                .put("ok", result.report.ok)
                .put("count", result.matches.size)
                .put("matches", paths)
                .put("summary", result.report.message)
                .toString()
        }
        "scan_device_health" -> {
            val report = DeviceHealthScanner.scan(appContext)
            main.post { listener.onHealthScanReady(report) }
            report.json
        }
        "read_pdf_text" -> {
            val path = call.args.optString("path").trim()
            val result = actions.readPdfText(path)
            val obj = JSONObject()
                .put("tool", "read_pdf_text")
                .put("path", path)
                .put("ok", result.report.ok)
                .put("summary", result.report.message)
            if (result.scannedOrEmpty) {
                obj.put("scanned_or_empty", true)
                obj.put("text", NeedleRouter.SCANNED_OR_EMPTY_PDF)
            } else if (result.text != null) {
                obj.put("characters", result.text.length)
                obj.put("text", result.text)
            }
            obj.toString()
        }
        "open_pdf" -> {
            val path = call.args.optString("path").trim()
            val report = actions.openPdfByPath(path)
            JSONObject()
                .put("tool", "open_pdf")
                .put("path", path)
                .put("ok", report.ok)
                .put("summary", report.message)
                .toString()
        }
        "set_alarm" -> {
            val hour = call.args.optInt("hour", -1)
            val minute = call.args.optInt("minute", 0)
            val label = call.args.optString("label", "")
            val report = actions.setAlarm(hour, minute, label)
            JSONObject()
                .put("tool", "set_alarm")
                .put("ok", report.ok)
                .put("summary", report.message)
                .toString()
        }
        "add_reminder" -> {
            val title = call.args.optString("title", "Reminder")
            val delay = if (call.args.has("delay_minutes") && !call.args.isNull("delay_minutes")) {
                call.args.optInt("delay_minutes").takeIf { it > 0 }
            } else {
                null
            }
            val hhmm = call.args.optString("time_hhmm").takeIf { it.isNotBlank() }
            val report = actions.addReminder(title, delay, hhmm)
            JSONObject()
                .put("tool", "add_reminder")
                .put("ok", report.ok)
                .put("summary", report.message)
                .toString()
        }
        "list_reminders" -> {
            val report = actions.listReminders()
            JSONObject()
                .put("tool", "list_reminders")
                .put("ok", report.ok)
                .put("summary", report.message)
                .toString()
        }
        "save_note" -> {
            val title = call.args.optString("title", "")
            val body = call.args.optString("body", "")
            val report = actions.saveNote(title, body)
            JSONObject()
                .put("tool", "save_note")
                .put("ok", report.ok)
                .put("summary", report.message)
                .toString()
        }
        "search_notes" -> {
            val query = call.args.optString("query", "")
            val report = actions.searchNotes(query)
            JSONObject()
                .put("tool", "search_notes")
                .put("ok", report.ok)
                .put("summary", report.message)
                .toString()
        }
        "list_notes" -> {
            val limit = call.args.optInt("limit", 10)
            val report = actions.listNotes(limit)
            JSONObject()
                .put("tool", "list_notes")
                .put("ok", report.ok)
                .put("summary", report.message)
                .toString()
        }
        else -> JSONObject()
            .put("tool", call.name)
            .put("ok", false)
            .put("summary", "Unknown tool: ${call.name}")
            .toString()
    }

    private fun buildDuplicatesToolJson(search: DeviceActions.DuplicateSearch): String {
        val scan = search.scan
        val obj = JSONObject()
            .put("tool", "find_duplicates")
            .put("ok", search.report.ok)
            .put("summary", search.report.message)
        if (scan != null && scan.ok && scan.groups.isNotEmpty()) {
            val extraCount = scan.groups.sumOf { it.paths.size - 1 }
            val extraBytes = scan.groups.sumOf { it.size * (it.paths.size - 1) }
            val groupsJson = JSONArray()
            for (group in scan.groups.take(5)) {
                val pathsJson = JSONArray()
                group.paths.take(4).forEach { pathsJson.put(it) }
                groupsJson.put(
                    JSONObject()
                        .put("size_bytes", group.size)
                        .put("paths", pathsJson),
                )
            }
            obj.put("duplicate_groups", scan.groups.size)
            obj.put("extra_files", extraCount)
            obj.put("reclaimable_bytes", extraBytes)
            obj.put("reclaimable_human", formatBytes(extraBytes))
            obj.put("groups_preview", groupsJson)
        }
        return obj.toString()
    }

    private fun fallbackSummary(toolName: String, toolResultJson: String): String {
        val json = runCatching { JSONObject(toolResultJson) }.getOrNull()
        return json?.optString("summary")?.takeIf { it.isNotBlank() }
            ?: "Finished $toolName."
    }

    private fun parseToolCall(output: String): ParsedToolCall? {
        val jsonMatch = TOOL_CALL_REGEX.find(output)
        if (jsonMatch != null) {
            val jsonText = jsonMatch.groupValues.getOrNull(1)?.trim()
            val json = jsonText?.let { runCatching { JSONObject(it) }.getOrNull() }
            if (json != null) {
                val name = json.optString("name").trim()
                if (name in ALLOWED_TOOLS) {
                    val args = json.optJSONObject("args")
                        ?: json.optJSONObject("arguments")
                        ?: JSONObject()
                    return ParsedToolCall(name, args)
                }
            }
        }

        // LFM2.5 Pythonic syntax: <|tool_call_start|>[tool_name(key="value")]<|tool_call_end|>
        val pythonicMatch = PYTHONIC_TOOL_CALL_REGEX.find(output) ?: return null
        val body = pythonicMatch.groupValues.getOrNull(1)?.trim().orEmpty()
        for (fn in PYTHONIC_FN_REGEX.findAll(body)) {
            val name = fn.groupValues[1].trim()
            if (name !in ALLOWED_TOOLS) continue
            val args = parsePythonicArgs(fn.groupValues[2])
            return ParsedToolCall(name, args)
        }
        return null
    }

    private fun parsePythonicArgs(text: String): JSONObject {
        val args = JSONObject()
        if (text.isBlank()) return args
        var i = 0
        while (i < text.length) {
            while (i < text.length && (text[i] == ',' || text[i].isWhitespace())) i++
            if (i >= text.length) break
            val keyStart = i
            while (i < text.length && (text[i].isLetterOrDigit() || text[i] == '_')) i++
            if (i == keyStart) break
            val key = text.substring(keyStart, i)
            while (i < text.length && text[i].isWhitespace()) i++
            if (i >= text.length || text[i] != '=') {
                while (i < text.length && text[i] != ',') i++
                continue
            }
            i++ // skip '='
            while (i < text.length && text[i].isWhitespace()) i++
            if (i >= text.length) {
                args.put(key, "")
                break
            }
            val c = text[i]
            if (c == '"' || c == '\'') {
                val quote = c
                i++
                val sb = StringBuilder()
                while (i < text.length && text[i] != quote) {
                    if (text[i] == '\\' && i + 1 < text.length) {
                        i++
                        sb.append(text[i])
                    } else {
                        sb.append(text[i])
                    }
                    i++
                }
                if (i < text.length) i++
                args.put(key, sb.toString())
            } else if (c == '[' || c == '{') {
                val open = c
                val close = if (c == '[') ']' else '}'
                var depth = 0
                val start = i
                while (i < text.length) {
                    if (text[i] == open) {
                        depth++
                    } else if (text[i] == close) {
                        depth--
                        if (depth == 0) {
                            i++
                            break
                        }
                    }
                    i++
                }
                args.put(key, text.substring(start, i))
            } else {
                val start = i
                while (i < text.length && text[i] != ',') i++
                val raw = text.substring(start, i).trim()
                when {
                    raw.equals("true", ignoreCase = true) -> args.put(key, true)
                    raw.equals("false", ignoreCase = true) -> args.put(key, false)
                    raw.equals("null", ignoreCase = true) || raw.equals("none", ignoreCase = true) ->
                        args.put(key, JSONObject.NULL)
                    raw.toLongOrNull() != null -> args.put(key, raw.toLong())
                    raw.toDoubleOrNull() != null -> args.put(key, raw.toDouble())
                    else -> args.put(key, raw.trim('"', '\''))
                }
            }
        }
        return args
    }

    private fun buildChatPrompt(
        userPrompt: String,
        toolResult: String?,
    ): String {
        val thinkingModel = isThinkingModel(activeModelName)
        return buildString {
            append("<|im_start|>system\n")
            append(SYSTEM_PROMPT)
            append("<|im_end|>\n")
            val snapshot = synchronized(history) { history.toList() }
            for (turn in snapshot) {
                append("<|im_start|>user\n")
                append(turn.user)
                append("<|im_end|>\n")
                append("<|im_start|>assistant\n")
                if (thinkingModel) append("<think>\n\n</think>\n\n")
                append(turn.assistant)
                append("<|im_end|>\n")
            }
            append("<|im_start|>user\n")
            append(userPrompt)
            append("<|im_end|>\n")
            if (toolResult != null) {
                append("<|im_start|>tool\n")
                append(toolResult)
                append("<|im_end|>\n")
            }
            // Only prefill empty <think> on thinking models (e.g. Qwen3); non-thinking
            // 1B models like LFM2-1.2B and Llama-3.2-1B start cleanly without stray tags.
            append("<|im_start|>assistant\n")
            if (thinkingModel) append("<think>\n\n</think>\n\n")
        }
    }

    private fun scheduleIdleUnload() {
        cancelIdleUnload()
        main.postDelayed(idleUnloadRunnable, IDLE_UNLOAD_MS)
    }

    private fun cancelIdleUnload() {
        main.removeCallbacks(idleUnloadRunnable)
    }

    private fun unloadInternal(detail: String) {
        synchronized(history) { history.clear() }
        if (MaddyLlmEngine.isLoaded()) {
            MaddyLlmEngine.unload()
        }
        publishState(AgentState.IDLE, detail)
    }

    private fun publishState(newState: AgentState, detail: String?) {
        state = newState
        main.post { listener.onStateChanged(newState, detail) }
    }

    private fun formatBytes(bytes: Long): String {
        if (bytes < 1024L) return "$bytes B"
        val units = arrayOf("KB", "MB", "GB", "TB")
        var value = bytes.toDouble()
        var unit = 0
        while (value >= 1024.0 && unit < units.lastIndex) {
            value /= 1024.0
            unit += 1
        }
        return String.format(Locale.US, "%.1f %s", value, units[unit])
    }

    companion object {
        private const val TAG = "MaddyAgent"
        const val MODELS_DIR = "/storage/emulated/0/MaddyControl/models"
        const val IDLE_UNLOAD_MS = 3L * 60L * 1000L
        private const val CHAT_MAX_TOKENS = 192
        private const val PDF_SUMMARY_MAX_TOKENS = 450
        private const val MAX_HISTORY_TURNS = 4

        private val ALLOWED_TOOLS = setOf(
            "find_duplicates",
            "organize_files",
            "search_pdfs",
            "scan_device_health",
            "read_pdf_text",
            "open_pdf",
            "set_alarm",
            "add_reminder",
            "list_reminders",
            "save_note",
            "search_notes",
            "list_notes",
        )

        private val TOOL_CALL_REGEX = Regex(
            "<tool_call>\\s*(\\{[\\s\\S]*?\\})\\s*</tool_call>",
            setOf(RegexOption.IGNORE_CASE),
        )

        private val PYTHONIC_TOOL_CALL_REGEX = Regex(
            "<\\|tool_call_start\\|>\\s*(.*?)\\s*(?:<\\|tool_call_end\\|>|$)",
            setOf(RegexOption.IGNORE_CASE, RegexOption.DOT_MATCHES_ALL),
        )

        private val PYTHONIC_TOOL_BLOCK_REGEX = Regex(
            "<\\|tool_call_start\\|>[\\s\\S]*?(?:<\\|tool_call_end\\|>|$)",
            setOf(RegexOption.IGNORE_CASE),
        )

        private val PYTHONIC_FN_REGEX = Regex(
            "([A-Za-z_][A-Za-z0-9_]*)\\s*\\(([^()]*)\\)",
            RegexOption.DOT_MATCHES_ALL,
        )

        private val THINK_BLOCK_REGEX = Regex(
            "<think>[\\s\\S]*?</think>",
            setOf(RegexOption.IGNORE_CASE),
        )

        private val STOP_TOKEN_REGEX = Regex("<\\|(?:im_end|endoftext)\\|>|</s>")

        /** Only known reasoning/thinking checkpoints get the empty `<think>` prefill. */
        fun isThinkingModel(modelFileName: String?): Boolean {
            val lower = modelFileName?.lowercase(Locale.US) ?: return false
            return lower.contains("qwen3") ||
                lower.contains("deepseek-r1") ||
                lower.contains("-r1") ||
                lower.contains("think") ||
                lower.contains("reasoning")
        }

        /** Strips `<think>...</think>`, `<tool_call>...</tool_call>`, and stop markers. */
        fun sanitizeOutput(text: String): String {
            var clean = THINK_BLOCK_REGEX.replace(text, "")
            val openThink = clean.indexOf("<think>", ignoreCase = true)
            if (openThink >= 0) clean = clean.substring(0, openThink)
            clean = clean.replace("</think>", "", ignoreCase = true)
            clean = TOOL_CALL_REGEX.replace(clean, "")
            val openTool = clean.indexOf("<tool_call>", ignoreCase = true)
            if (openTool >= 0) clean = clean.substring(0, openTool)
            clean = PYTHONIC_TOOL_BLOCK_REGEX.replace(clean, "")
            val openPythonic = clean.indexOf("<|tool_call_start|>", ignoreCase = true)
            if (openPythonic >= 0) clean = clean.substring(0, openPythonic)
            clean = clean.replace("<|tool_call_end|>", "", ignoreCase = true)
            clean = STOP_TOKEN_REGEX.replace(clean, "")
            return clean.trim()
        }

        // Ultra-short so initial prompt eval finishes under 1 s on Cortex-A720.
        private const val SYSTEM_PROMPT =
            "You are Maddy, a fast offline Android assistant. Reply concisely. " +
                "To run a tool, emit ONLY: <tool_call>{\"name\":\"...\",\"args\":{...}}</tool_call>\n" +
                "Tools: find_duplicates(folder=\"Downloads\"), organize_files(folder=\"Downloads\"), " +
                "search_pdfs(query), read_pdf_text(path), open_pdf(path), " +
                "scan_device_health(), " +
                "set_alarm(hour,minute,label), add_reminder(title,delay_minutes,time_hhmm), list_reminders(), " +
                "save_note(title,body), search_notes(query), list_notes(limit).\n" +
                "When given tool JSON, summarize it clearly; for SCANNED_OR_EMPTY_PDF say it has no extractable text."
    }
}
