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
 * - Parses Liquid AI LFM2.5 `<|tool_call_start|>[func(arg="val")]<|tool_call_end|>` blocks
 *   (only when tool definitions were injected for an actionable request) and wires them to
 *   the existing Rust blake3/organizer/FTS5 PDF, Notes, Alarm & Reminder tools.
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
        fun onPromptDebug(
            prompt: String,
            rawPromptTokens: Int,
            generatedTokens: Int,
            stopReason: String?,
            promptTokenDebug: String = "",
        ) {}
        fun onShoppingResults(result: ShoppingSearchEngine.ShoppingResult)
        fun onWebResults(response: WebSearchClient.SearchResponse)
        fun onShoppingVerdict(verdict: String)
        fun onWebAnswer(answer: String)
    }

    private data class ParsedToolCall(val name: String, val args: JSONObject)
    private data class HistoryTurn(val user: String, val assistant: String)

    private val appContext: Context = context.applicationContext
    private val main = Handler(Looper.getMainLooper())
    private val worker = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "MaddyAgentWorker").apply { isDaemon = true }
    }
    private val preloadExecutor = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "MaddyAgentPreload").apply { isDaemon = true }
    }
    private val modelLoadLock = Any()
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

    /** Warms the 1.2B model in parallel with live search; no-op if already loaded/busy. */
    fun preload() {
        if (destroyed.get() || MaddyLlmEngine.isLoaded()) return
        preloadExecutor.execute {
            if (destroyed.get() || busy.get() || MaddyLlmEngine.isLoaded()) return@execute
            cancelIdleUnload()
            ensureModelLoaded()
        }
    }

    /** Generates a short spoken shopping verdict from the deterministic Top-3 JSON. */
    fun submitShoppingVerdict(result: ShoppingSearchEngine.ShoppingResult) {
        if (result.offline || !result.ok || result.items.isEmpty()) return
        val prompt =
            "Compare these top 3 Indian shopping results for \"${result.query}\". " +
                "Reply with a 2-3 sentence spoken-friendly verdict: name the best pick with its " +
                "price in rupees, then one alternative. Do NOT read or mention raw URLs or links. " +
                "No markdown or bullet lists.\n" + result.toLlmJson()
        submitTurn(prompt, VERDICT_SHOPPING)
    }

    /** Generates a 2-3 sentence web answer from top snippets (raw URLs omitted). */
    fun submitWebAnswer(response: WebSearchClient.SearchResponse) {
        if (response.offline || !response.ok || response.results.isEmpty()) return
        val prompt =
            "Answer this question in 2-3 short plain-English sentences using ONLY these search " +
                "snippets. Do NOT read or mention raw URLs or links. No markdown.\n" +
                "Question: ${response.query}\nSnippets: ${response.toLlmJson(5)}"
        submitTurn(prompt, VERDICT_WEB)
    }

    /** Explicitly wakes the 1.2B model to explain a compact Phone Health JSON report. */
    fun explainHealthReport(reportJson: String) {
        val prompt =
            "Explain this phone health report in 2-3 short plain-English actionable sentences. " +
                "Name the biggest battery or RAM drain and one concrete step.\n" +
                reportJson
        submitTurn(prompt, VERDICT_HEALTH)
    }

    /** Handles a user message or `wake_maddy_agent(prompt)` call. */
    fun submitPrompt(rawPrompt: String) {
        submitTurn(rawPrompt, null)
    }

    private fun submitTurn(rawPrompt: String, verdictKind: String?) {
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
                runTurn(userPrompt, verdictKind)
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
        preloadExecutor.shutdownNow()
    }

    private fun runTurn(userPrompt: String, verdictKind: String? = null) {
        if (!ensureModelLoaded()) return

        main.post { listener.onStreamStart() }

        val selectedTools = if (verdictKind != null) {
            emptyList()
        } else {
            selectToolsForPrompt(userPrompt)
        }
        val selectedToolNames = selectedTools.map { it.name }.toSet()
        val firstSystemPrompt = when {
            verdictKind != null -> VERDICT_SYSTEM_PROMPT
            selectedTools.isEmpty() -> CASUAL_SYSTEM_PROMPT
            else -> buildToolSystemPrompt(selectedTools)
        }

        val firstPrompt = buildChatPrompt(
            userPrompt = userPrompt,
            systemPrompt = firstSystemPrompt,
            includeHistory = true,
        )
        val firstMaxTokens = when {
            looksLikePdfSummary(userPrompt) -> PDF_SUMMARY_MAX_TOKENS
            verdictKind != null -> VERDICT_MAX_TOKENS
            else -> CHAT_MAX_TOKENS
        }

        val firstStream = StringBuilder()
        val firstOutput = MaddyLlmEngine.generateStreamBlocking(
            prompt = firstPrompt,
            maxTokens = firstMaxTokens,
        ) { token ->
            firstStream.append(token)
            val rawSoFar = firstStream.toString()
            if (containsToolCallMarker(rawSoFar) || hasPendingControlPrefix(rawSoFar)) {
                return@generateStreamBlocking
            }
            val visible = sanitizeOutput(rawSoFar)
            if (visible.isNotEmpty()) {
                main.post { listener.onStreamToken(token, visible) }
            }
        }
        publishMetrics(firstPrompt)

        if (verdictKind != null) {
            val reply = if (containsToolCallMarker(firstOutput)) {
                Log.w(TAG, "Verdict turn emitted tool tag; retrying cleanly without tools.")
                retryWithCasualPrompt(userPrompt)
                    .ifBlank { verdictFallback(verdictKind) }
            } else {
                sanitizeOutput(firstOutput).ifBlank { verdictFallback(verdictKind) }
            }
            main.post {
                notifyVerdict(verdictKind, reply)
                listener.onStreamComplete(reply)
            }
            return
        }

        val hasToolMarker = containsToolCallMarker(firstOutput)
        val toolCall = if (selectedTools.isNotEmpty()) {
            parseToolCall(firstOutput, selectedToolNames)
        } else {
            null
        }

        if (toolCall == null) {
            if (hasToolMarker) {
                Log.w(
                    TAG,
                    "Malformed or unrequested tool call emitted (toolsAllowed=${selectedTools.isNotEmpty()}); retrying with clean conversational prompt.",
                )
                val retryReply = retryWithCasualPrompt(userPrompt)
                val finalRetry = sanitizeOutput(retryReply).ifBlank {
                    describeRetryFailure(retryReply)
                }
                if (!isErrorMessage(finalRetry) && finalRetry != "Stopped.") {
                    recordHistory(userPrompt, finalRetry)
                }
                main.post { listener.onStreamComplete(finalRetry) }
                return
            }

            val cleaned = sanitizeOutput(firstOutput)
            val reply = if (cleaned.isNotBlank()) {
                cleaned
            } else {
                describeBlankOutput(firstOutput)
            }
            if (cleaned.isNotBlank()) {
                recordHistory(userPrompt, reply)
            } else {
                Log.w(TAG, "Blank 1.2B output: $reply")
            }
            main.post { listener.onStreamComplete(reply) }
            return
        }

        main.post { listener.onToolActivity(toolActivityLabel(toolCall)) }
        val toolResultJson = try {
            executeTool(toolCall, userPrompt)
        } finally {
            main.post { listener.onToolActivity(null) }
        }

        // Reuse the same system prompt so KV cache keeps the prefix warm,
        // and pass the tool response using LFM2.5's official tags.
        val followUpPrompt = buildChatPrompt(
            userPrompt = userPrompt,
            toolCallText = formatCanonicalToolCall(toolCall),
            toolResult = toolResultJson,
            systemPrompt = firstSystemPrompt,
            includeHistory = true,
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
            val rawSoFar = secondStream.toString()
            if (containsToolCallMarker(rawSoFar) || hasPendingControlPrefix(rawSoFar)) {
                return@generateStreamBlocking
            }
            val visible = sanitizeOutput(rawSoFar)
            if (visible.isNotEmpty()) {
                main.post { listener.onStreamToken(token, visible) }
            }
        }
        publishMetrics(followUpPrompt)

        val finalReply = if (containsToolCallMarker(secondOutput)) {
            Log.w(TAG, "Follow-up turn emitted tool marker; falling back to tool summary.")
            sanitizeOutput(secondOutput).ifBlank { fallbackSummary(toolCall.name, toolResultJson) }
        } else {
            sanitizeOutput(secondOutput).ifBlank { fallbackSummary(toolCall.name, toolResultJson) }
        }
        recordHistory(userPrompt, finalReply)
        main.post {
            when (toolCall.name) {
                "shop_search" -> listener.onShoppingVerdict(finalReply)
                "web_search" -> listener.onWebAnswer(finalReply)
            }
            listener.onStreamComplete(finalReply)
        }
    }

    private fun retryWithCasualPrompt(userPrompt: String): String {
        val retryPrompt = buildChatPrompt(
            userPrompt = userPrompt,
            systemPrompt = CASUAL_SYSTEM_PROMPT,
            includeHistory = false,
        )
        val retryStream = StringBuilder()
        val retryOutput = MaddyLlmEngine.generateStreamBlocking(
            prompt = retryPrompt,
            maxTokens = CHAT_MAX_TOKENS,
        ) { token ->
            retryStream.append(token)
            val rawSoFar = retryStream.toString()
            if (containsToolCallMarker(rawSoFar) || hasPendingControlPrefix(rawSoFar)) {
                return@generateStreamBlocking
            }
            val visible = sanitizeOutput(rawSoFar)
            if (visible.isNotEmpty()) {
                main.post { listener.onStreamToken(token, visible) }
            }
        }
        publishMetrics(retryPrompt)
        if (containsToolCallMarker(retryOutput)) {
            Log.w(TAG, "Clean no-tools retry still emitted a tool marker; suppressing output.")
            return sanitizeOutput(retryOutput)
        }
        return retryOutput
    }

    private fun verdictFallback(kind: String): String = when (kind) {
        VERDICT_SHOPPING -> "Here are the top shopping picks for your budget."
        VERDICT_WEB -> "Here is what I found online."
        else -> "Here is your phone health summary."
    }

    private fun describeRetryFailure(rawRetryOutput: String): String {
        val metrics = MaddyLlmEngine.getLastMetrics()
        if (MaddyLlmEngine.wasCancelled() || metrics?.cancelled == true) {
            return "Stopped."
        }
        val nativeErr = metrics?.error?.takeIf { it.isNotBlank() }
        val engineErr = MaddyLlmEngine.lastFailureReason()?.takeIf { it.isNotBlank() }
        return when {
            nativeErr != null && !containsToolCallMarker(rawRetryOutput) -> "1.2B error: $nativeErr"
            engineErr != null && !containsToolCallMarker(rawRetryOutput) -> "1.2B error: $engineErr"
            else -> SAFE_FALLBACK_REPLY
        }
    }

    private fun isErrorMessage(text: String): Boolean =
        text.startsWith("1.2B error:") || text == SAFE_FALLBACK_REPLY

    private fun notifyVerdict(kind: String, text: String) {
        when (kind) {
            VERDICT_SHOPPING -> listener.onShoppingVerdict(text)
            VERDICT_WEB -> listener.onWebAnswer(text)
        }
    }

    private fun publishMetrics(formattedPrompt: String) {
        val metrics = MaddyLlmEngine.getLastMetrics() ?: return
        Log.i(
            TAG,
            String.format(
                Locale.US,
                "Speed: TTFT %.0f ms (pp %.1f tok/s) · Decode %.1f tok/s (%d tok, %dt, raw_prompt_tok=%d, kv_reused=%d, eval=%d, stop=%s)",
                metrics.ttftMs,
                metrics.ppTokPerSec,
                metrics.tokPerSec,
                metrics.tokens,
                metrics.threads,
                metrics.rawPromptTokens,
                metrics.prefixReused,
                metrics.promptEval,
                metrics.stopReason ?: "-",
            ),
        )
        Log.i(TAG, "Formatted prompt (${metrics.rawPromptTokens} raw tokens):\n$formattedPrompt")
        if (metrics.promptTokenDebug.isNotBlank()) {
            Log.i(TAG, "Prompt token preview:\n${metrics.promptTokenDebug}")
        }
        main.post {
            listener.onMetricsUpdated(metrics)
            listener.onPromptDebug(
                prompt = formattedPrompt,
                rawPromptTokens = metrics.rawPromptTokens,
                generatedTokens = metrics.tokens,
                stopReason = metrics.stopReason,
                promptTokenDebug = metrics.promptTokenDebug,
            )
        }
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

    private fun ensureModelLoaded(): Boolean = synchronized(modelLoadLock) {
        ensureModelLoadedLocked()
    }

    private fun ensureModelLoadedLocked(): Boolean {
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
        "web_search" -> {
            val query = call.args.optString("query").trim()
            if (query.isEmpty()) "Searching the web…" else "Searching web for \"$query\"…"
        }
        "shop_search" -> {
            val query = call.args.optString("query").trim()
            if (query.isEmpty()) "Comparing prices…" else "Comparing prices for \"$query\"…"
        }
        else -> "Running ${call.name}…"
    }

    private fun describeBlankOutput(rawOutput: String): String {
        val metrics = MaddyLlmEngine.getLastMetrics()
        if (MaddyLlmEngine.wasCancelled() || metrics?.cancelled == true) {
            return "Stopped."
        }
        val nativeErr = metrics?.error?.takeIf { it.isNotBlank() }
        val engineErr = MaddyLlmEngine.lastFailureReason()?.takeIf { it.isNotBlank() }
        return when {
            nativeErr != null -> "1.2B error: $nativeErr"
            engineErr != null -> "1.2B error: $engineErr"
            metrics != null && metrics.tokens == 0 -> "1.2B error: 0 tokens generated (check model/template)"
            rawOutput.isNotBlank() -> "1.2B error: empty response after stripping tags"
            else -> "1.2B error: 0 tokens generated (check model/template)"
        }
    }

    private fun executeTool(call: ParsedToolCall, userPrompt: String): String = when (call.name) {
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
            if (!NeedleRouter.hasTimeExpression(userPrompt)) {
                JSONObject()
                    .put("tool", "set_alarm")
                    .put("ok", false)
                    .put("summary", "What time should I set the alarm for?")
                    .toString()
            } else {
                val hour = call.args.optInt("hour", -1)
                val minute = call.args.optInt("minute", 0)
                val rawLabel = call.args.optString("label", "")
                val safeLabel = NeedleRouter.sanitizeAlarmLabel(rawLabel, userPrompt)
                val report = actions.setAlarm(hour, minute, safeLabel)
                JSONObject()
                    .put("tool", "set_alarm")
                    .put("ok", report.ok)
                    .put("summary", report.message)
                    .toString()
            }
        }
        "add_reminder" -> {
            if (!NeedleRouter.hasTimeExpression(userPrompt)) {
                JSONObject()
                    .put("tool", "add_reminder")
                    .put("ok", false)
                    .put("summary", "What time should I set the reminder for?")
                    .toString()
            } else {
                val rawTitle = call.args.optString("title", "Reminder")
                val safeTitle = NeedleRouter.sanitizeAlarmLabel(rawTitle, userPrompt).ifBlank { "Reminder" }
                val delay = if (call.args.has("delay_minutes") && !call.args.isNull("delay_minutes")) {
                    call.args.optInt("delay_minutes").takeIf { it > 0 }
                } else {
                    null
                }
                val hhmm = call.args.optString("time_hhmm").takeIf { it.isNotBlank() }
                val report = actions.addReminder(safeTitle, delay, hhmm)
                JSONObject()
                    .put("tool", "add_reminder")
                    .put("ok", report.ok)
                    .put("summary", report.message)
                    .toString()
            }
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
        "web_search" -> {
            val query = call.args.optString("query").trim()
            if (WebSearchClient.isOnline(appContext)) preload()
            val response = WebSearchClient.search(appContext, query, 6)
            main.post { listener.onWebResults(response) }
            JSONObject(response.toLlmJson(5))
                .put("tool", "web_search")
                .put("ok", response.ok)
                .put("summary", webSummary(response))
                .toString()
        }
        "shop_search" -> {
            val query = call.args.optString("query").trim()
            val maxPrice = optionalInt(call.args, "max_price_inr")
            if (WebSearchClient.isOnline(appContext)) preload()
            val result = ShoppingSearchEngine.search(appContext, query, maxPrice)
            main.post { listener.onShoppingResults(result) }
            JSONObject(result.toLlmJson())
                .put("tool", "shop_search")
                .put("ok", result.ok)
                .put("summary", shoppingSummary(result))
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

    private fun optionalInt(args: JSONObject, key: String): Int? {
        if (!args.has(key) || args.isNull(key)) return null
        return when (val value = args.opt(key)) {
            is Number -> value.toInt().takeIf { it > 0 }
            is String -> value.replace(",", "").trim().toIntOrNull()?.takeIf { it > 0 }
            else -> null
        }
    }

    private fun webSummary(response: WebSearchClient.SearchResponse): String {
        if (response.offline) return "offline"
        if (!response.ok) return response.error ?: "Web search failed"
        val top = response.results.firstOrNull()?.title?.take(80).orEmpty()
        return "${response.results.size} web result(s) from ${response.provider}: $top"
    }

    private fun shoppingSummary(result: ShoppingSearchEngine.ShoppingResult): String {
        if (result.offline) return "offline"
        if (!result.ok || result.items.isEmpty()) return result.error ?: "No matching products found"
        return result.items.joinToString("; ") { item ->
            val price = item.priceInr?.let { "₹$it" } ?: "check store"
            "#${item.rank} ${item.title} (${item.store}, $price)"
        }
    }

    private fun fallbackSummary(toolName: String, toolResultJson: String): String {
        val json = runCatching { JSONObject(toolResultJson) }.getOrNull()
        return json?.optString("summary")?.takeIf { it.isNotBlank() }
            ?: "Finished $toolName."
    }

    private fun formatCanonicalToolCall(call: ParsedToolCall): String {
        val keys = call.args.keys().asSequence().toList()
        val argsText = keys.joinToString(", ") { key ->
            val value = call.args.opt(key)
            val rendered = when (value) {
                null, JSONObject.NULL -> "None"
                is Boolean -> if (value) "True" else "False"
                is Number -> value.toString()
                else -> {
                    val escaped = value.toString()
                        .replace("\\", "\\\\")
                        .replace("\"", "\\\"")
                    "\"$escaped\""
                }
            }
            "$key=$rendered"
        }
        return "<|tool_call_start|>[${call.name}($argsText)]<|tool_call_end|>"
    }

    private fun parseToolCall(
        output: String,
        allowedTools: Set<String> = ALLOWED_TOOLS,
    ): ParsedToolCall? = parseToolCallStatic(output, allowedTools)

    private fun buildChatPrompt(
        userPrompt: String,
        toolCallText: String? = null,
        toolResult: String? = null,
        systemPrompt: String = CASUAL_SYSTEM_PROMPT,
        includeHistory: Boolean = true,
    ): String {
        val thinkingModel = isThinkingModel(activeModelName)
        return buildString {
            // LFM2.5's official template starts with <|startoftext|>. Emit it explicitly so
            // the native tokenizer runs with add_special=false (never missing or doubled BOS).
            if (isLfmModel(activeModelName)) append("<|startoftext|>")
            append("<|im_start|>system\n")
            append(systemPrompt)
            append("<|im_end|>\n")
            if (includeHistory) {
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
            }
            append("<|im_start|>user\n")
            append(userPrompt)
            append("<|im_end|>\n")
            if (toolResult != null) {
                if (!toolCallText.isNullOrBlank()) {
                    append("<|im_start|>assistant\n")
                    append(toolCallText)
                    append("<|im_end|>\n")
                }
                append("<|im_start|>tool\n")
                append("<|tool_response_start|>")
                append(toolResult)
                append("<|tool_response_end|><|im_end|>\n")
            }
            // Only prefill empty <think> on thinking models (e.g. Qwen3); non-thinking
            // 1B models like LFM2.5-1.2B and Llama-3.2-1B start cleanly without stray tags.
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
        private const val VERDICT_MAX_TOKENS = 150
        private const val PDF_SUMMARY_MAX_TOKENS = 450
        private const val MAX_HISTORY_TURNS = 4
        private const val VERDICT_SHOPPING = "shop_search"
        private const val VERDICT_WEB = "web_search"
        private const val VERDICT_HEALTH = "health_explain"
        private const val SAFE_FALLBACK_REPLY =
            "I'm here and ready to help. Could you rephrase that?"

        data class ToolSpec(
            val name: String,
            val description: String,
            val propertiesJson: String,
            val requiredJson: String = "[]",
        ) {
            fun toSchemaJson(): String =
                "{\"name\":${JSONObject.quote(name)},\"description\":${JSONObject.quote(description)}," +
                    "\"parameters\":{\"type\":\"object\",\"properties\":{$propertiesJson}," +
                    "\"required\":$requiredJson}}"
        }

        private val TOOL_SPECS: Map<String, ToolSpec> = linkedMapOf(
            "find_duplicates" to ToolSpec(
                name = "find_duplicates",
                description = "Find duplicate files in a device folder or all folders.",
                propertiesJson = "\"folder\":{\"type\":\"string\",\"description\":\"Target folder name or all.\"}",
                requiredJson = "[\"folder\"]",
            ),
            "organize_files" to ToolSpec(
                name = "organize_files",
                description = "Organize loose files inside a device folder by file type.",
                propertiesJson = "\"folder\":{\"type\":\"string\",\"description\":\"Target folder name.\"}",
                requiredJson = "[\"folder\"]",
            ),
            "search_pdfs" to ToolSpec(
                name = "search_pdfs",
                description = "Search indexed PDFs and documents by keyword.",
                propertiesJson = "\"query\":{\"type\":\"string\",\"description\":\"Search keywords.\"}",
                requiredJson = "[\"query\"]",
            ),
            "read_pdf_text" to ToolSpec(
                name = "read_pdf_text",
                description = "Extract plain text from a PDF file path or filename.",
                propertiesJson = "\"path\":{\"type\":\"string\",\"description\":\"PDF path or filename.\"}",
                requiredJson = "[\"path\"]",
            ),
            "open_pdf" to ToolSpec(
                name = "open_pdf",
                description = "Open a PDF file on the device.",
                propertiesJson = "\"path\":{\"type\":\"string\",\"description\":\"PDF path or filename.\"}",
                requiredJson = "[\"path\"]",
            ),
            "scan_device_health" to ToolSpec(
                name = "scan_device_health",
                description = "Scan battery, RAM, temperature, and recent app usage.",
                propertiesJson = "",
            ),
            "web_search" to ToolSpec(
                name = "web_search",
                description = "Search the live web for current information.",
                propertiesJson = "\"query\":{\"type\":\"string\",\"description\":\"Search query.\"}",
                requiredJson = "[\"query\"]",
            ),
            "shop_search" to ToolSpec(
                name = "shop_search",
                description = "Compare product prices in India.",
                propertiesJson = "\"query\":{\"type\":\"string\",\"description\":\"Product query.\"}," +
                    "\"max_price_inr\":{\"type\":\"integer\",\"description\":\"Optional maximum price in INR.\"}",
                requiredJson = "[\"query\"]",
            ),
            "set_alarm" to ToolSpec(
                name = "set_alarm",
                description = "Set a device alarm using 24-hour time.",
                propertiesJson = "\"hour\":{\"type\":\"integer\",\"description\":\"Hour from 0 to 23.\"}," +
                    "\"minute\":{\"type\":\"integer\",\"description\":\"Minute from 0 to 59.\"}," +
                    "\"label\":{\"type\":\"string\",\"description\":\"Optional alarm label.\"}",
                requiredJson = "[\"hour\",\"minute\"]",
            ),
            "add_reminder" to ToolSpec(
                name = "add_reminder",
                description = "Create a reminder with a relative delay or HH:MM time.",
                propertiesJson = "\"title\":{\"type\":\"string\",\"description\":\"Reminder title.\"}," +
                    "\"delay_minutes\":{\"type\":\"integer\",\"description\":\"Minutes from now.\"}," +
                    "\"time_hhmm\":{\"type\":\"string\",\"description\":\"24-hour HH:MM time.\"}",
                requiredJson = "[\"title\"]",
            ),
            "list_reminders" to ToolSpec(
                name = "list_reminders",
                description = "List upcoming reminders.",
                propertiesJson = "",
            ),
            "save_note" to ToolSpec(
                name = "save_note",
                description = "Save a local note.",
                propertiesJson = "\"title\":{\"type\":\"string\",\"description\":\"Optional title.\"}," +
                    "\"body\":{\"type\":\"string\",\"description\":\"Note content.\"}",
                requiredJson = "[\"body\"]",
            ),
            "search_notes" to ToolSpec(
                name = "search_notes",
                description = "Search saved notes.",
                propertiesJson = "\"query\":{\"type\":\"string\",\"description\":\"Search query.\"}",
                requiredJson = "[\"query\"]",
            ),
            "list_notes" to ToolSpec(
                name = "list_notes",
                description = "List recent saved notes.",
                propertiesJson = "\"limit\":{\"type\":\"integer\",\"description\":\"Max notes to return.\"}",
            ),
        )

        private val ALLOWED_TOOLS = TOOL_SPECS.keys

        private val FILE_DUPLICATE_REGEX = Regex(
            "\\b(?:duplicate|duplicates|dupes|identical\\s+files?|same\\s+files?|repeated\\s+files?|free\\s+up\\s+space)\\b",
            RegexOption.IGNORE_CASE,
        )
        private val FILE_ORGANIZE_REGEX = Regex(
            "\\b(?:organize|organise|declutter|tidy\\s+up|sort\\s+(?:my\\s+)?(?:files?|downloads?|documents?|folders?|photos?|pictures?|videos?)|clean\\s+up\\s+(?:my\\s+)?(?:files?|downloads?|documents?|folders?|storage))\\b",
            RegexOption.IGNORE_CASE,
        )
        private val FOLDER_ACTION_REGEX = Regex(
            "\\b(?:scan|check|clean|find|delete|remove|clear|manage|move|inspect|sort|organize|organise)\\b.*\\b(?:downloads?|documents?|dcim|pictures?|photos?|videos?|whatsapp|folders?|storage)\\b|" +
                "\\b(?:downloads?|documents?|dcim|pictures?|photos?|videos?|whatsapp|folders?|storage)\\b.*\\b(?:scan|check|clean|find|delete|remove|clear|manage|move|inspect|sort|organize|organise|clutter|messy)\\b",
            RegexOption.IGNORE_CASE,
        )
        private val PDF_DOC_REGEX = Regex(
            "\\b(?:pdf|pdfs|certificate|certificates|cert|resume|cv|marksheet|hall\\s+ticket|admit\\s+card|id\\s+card|aadhaar|pan\\s+card|invoice|receipt|bill|syllabus|document|documents)\\b|/storage/|\\.pdf\\b",
            RegexOption.IGNORE_CASE,
        )
        private val HEALTH_REGEX = Regex(
            "\\b(?:phone\\s+health|device\\s+health|battery|ram|memory\\s+usage|overheating|heating|phone\\s+(?:is\\s+)?(?:hot|slow|lagging|status)|battery\\s+drain|draining\\s+(?:my\\s+)?battery|diagnostics?|scan\\s+(?:my\\s+)?phone|check\\s+(?:my\\s+)?(?:phone|battery|ram|memory))\\b",
            RegexOption.IGNORE_CASE,
        )
        private val ALARM_REGEX = Regex(
            "\\b(?:alarm|alarms|wake\\s+me)\\b",
            RegexOption.IGNORE_CASE,
        )
        private val REMINDER_REGEX = Regex(
            "\\b(?:remind|reminder|reminders)\\b",
            RegexOption.IGNORE_CASE,
        )
        private val NOTE_ACTION_REGEX = Regex(
            "\\b(?:(?:save|take|make|add|create|show|list|view|read|find|search|open|get)\\s+(?:a\\s+|all\\s+|my\\s+)?notes?|my\\s+notes?|note\\s+about|jot\\s+down|write\\s+down|memo|memos)\\b",
            RegexOption.IGNORE_CASE,
        )
        private val SHOP_REGEX = Regex(
            "\\b(?:buy|purchase|price|prices|cheapest|cheap|amazon(?:\\.in)?|flipkart(?:\\.com)?|shopping|compare\\s+prices?|deals?|budget\\s+(?:of|under|is)|under\\s*(?:₹|rs\\.?|inr)?\\s*\\d)\\b",
            RegexOption.IGNORE_CASE,
        )
        private val WEB_REGEX = Regex(
            "\\b(?:search\\s+(?:the\\s+)?web|search\\s+online|google|look\\s+up|latest\\s+news|news\\s+(?:about|on)|current\\s+weather|weather\\s+(?:in|today|tomorrow)|stock\\s+price|match\\s+score|who\\s+won|search\\s+for)\\b",
            RegexOption.IGNORE_CASE,
        )

        /**
         * Returns the minimal subset of tool definitions relevant to [userPrompt],
         * or an empty list for casual chat so no tool schemas are injected.
         */
        fun selectToolsForPrompt(userPrompt: String): List<ToolSpec> {
            val text = userPrompt.trim()
            if (text.isEmpty()) return emptyList()
            val selected = linkedSetOf<String>()

            if (FILE_DUPLICATE_REGEX.containsMatchIn(text)) {
                selected += "find_duplicates"
            }
            if (FILE_ORGANIZE_REGEX.containsMatchIn(text)) {
                selected += "organize_files"
            }
            if (FOLDER_ACTION_REGEX.containsMatchIn(text)) {
                selected += "find_duplicates"
                selected += "organize_files"
            }
            if (PDF_DOC_REGEX.containsMatchIn(text)) {
                selected += "search_pdfs"
                selected += "read_pdf_text"
                selected += "open_pdf"
            }
            if (HEALTH_REGEX.containsMatchIn(text)) {
                selected += "scan_device_health"
            }
            if (ALARM_REGEX.containsMatchIn(text)) {
                selected += "set_alarm"
            }
            if (REMINDER_REGEX.containsMatchIn(text)) {
                selected += "add_reminder"
                selected += "list_reminders"
            }
            if (NOTE_ACTION_REGEX.containsMatchIn(text)) {
                selected += "save_note"
                selected += "search_notes"
                selected += "list_notes"
            }
            if (SHOP_REGEX.containsMatchIn(text)) {
                selected += "shop_search"
            }
            if (WEB_REGEX.containsMatchIn(text)) {
                selected += "web_search"
            }

            return selected.mapNotNull { TOOL_SPECS[it] }
        }

        /** Builds the official LFM2.5 tool system prompt using `<|tool_list_start|>...<|tool_list_end|>`. */
        fun buildToolSystemPrompt(tools: List<ToolSpec>): String {
            val listJson = tools.joinToString(prefix = "[", postfix = "]", separator = ",") { it.toSchemaJson() }
            return "You are Maddy, a concise on-device Android assistant. " +
                "Use a tool only when needed to fulfill the user's request.\n" +
                "List of tools: <|tool_list_start|>$listJson<|tool_list_end|>\n" +
                "When summarizing a tool response, reply in 1-3 short plain sentences, " +
                "never read raw URLs aloud, and for SCANNED_OR_EMPTY_PDF say it has no extractable text."
        }

        /** Selects either [CASUAL_SYSTEM_PROMPT] (no tools) or the LFM2.5 tool prompt with relevant subset. */
        fun buildSystemPromptForPrompt(userPrompt: String): String {
            val tools = selectToolsForPrompt(userPrompt)
            return if (tools.isEmpty()) CASUAL_SYSTEM_PROMPT else buildToolSystemPrompt(tools)
        }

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

        private val TOOL_MARKER_TOKENS = listOf(
            "<tool_call",
            "<|tool_call_start|",
            "<|tool_call_end|",
        )

        private val CONTROL_OPEN_PREFIXES = listOf(
            "<tool_call",
            "<|tool_call_start|>",
            "<|tool_call_end|>",
            "<think>",
            "</think>",
            "<|im_end|>",
            "<|im_start|>",
            "<|endoftext|>",
            "<|startoftext|>",
        )

        private val THINK_BLOCK_REGEX = Regex(
            "<think>[\\s\\S]*?</think>",
            setOf(RegexOption.IGNORE_CASE),
        )

        private val STOP_TOKEN_REGEX = Regex(
            "<\\|(?:im_end|im_start|endoftext|startoftext|tool_response_start|tool_response_end|tool_list_start|tool_list_end)\\|>|</s>",
            setOf(RegexOption.IGNORE_CASE),
        )

        private val STYLE_TAG_REGEX = Regex(
            "\\[(?:calm|excited|soft|slow_low)\\]",
            setOf(RegexOption.IGNORE_CASE),
        )

        /** Returns true if [text] contains any `<tool_call` or `<|tool_call_start|>`/`<|tool_call_end|>` marker. */
        fun containsToolCallMarker(text: String): Boolean {
            if (text.isEmpty()) return false
            val lower = text.lowercase(Locale.US)
            return TOOL_MARKER_TOKENS.any { lower.contains(it) }
        }

        /**
         * Returns true while the tail of [text] is still a partial prefix of a tool/control tag
         * so streaming UI does not flash `<t` or `<tool` before the full tag arrives.
         */
        fun hasPendingControlPrefix(text: String): Boolean {
            val lastLt = text.lastIndexOf('<')
            if (lastLt < 0) return false
            val tail = text.substring(lastLt).lowercase(Locale.US)
            if (tail.contains('\n') || tail.length > 24) return false
            return CONTROL_OPEN_PREFIXES.any { prefix ->
                prefix.startsWith(tail)
            }
        }

        /** Parses an official LFM2.5 `<|tool_call_start|>[func(arg="val")]<|tool_call_end|>` call. */
        internal fun parseToolCallJson(
            output: String,
            allowedTools: Set<String> = ALLOWED_TOOLS,
        ): Pair<String, JSONObject>? {
            val parsed = parseToolCallStatic(output, allowedTools) ?: return null
            return parsed.name to parsed.args
        }

        private fun parseToolCallStatic(
            output: String,
            allowedTools: Set<String>,
        ): ParsedToolCall? {
            if (allowedTools.isEmpty()) return null

            // Primary: LFM2.5 Pythonic syntax <|tool_call_start|>[tool_name(key="value")]<|tool_call_end|>
            val pythonicMatch = PYTHONIC_TOOL_CALL_REGEX.find(output)
            if (pythonicMatch != null) {
                val body = pythonicMatch.groupValues.getOrNull(1)?.trim().orEmpty()
                val parsed = parseFirstPythonicCall(body, allowedTools)
                if (parsed != null) return parsed
            }

            // Secondary: strictly closed, valid JSON <tool_call>{"name":...,"args":...}</tool_call>
            val jsonMatch = TOOL_CALL_REGEX.find(output)
            if (jsonMatch != null) {
                val jsonText = jsonMatch.groupValues.getOrNull(1)?.trim()
                val json = jsonText?.let { runCatching { JSONObject(it) }.getOrNull() }
                if (json != null) {
                    val name = json.optString("name").trim()
                    if (name in allowedTools) {
                        val args = json.optJSONObject("args")
                            ?: json.optJSONObject("arguments")
                            ?: JSONObject()
                        return ParsedToolCall(name, args)
                    }
                }
            }
            return null
        }

        private fun parseFirstPythonicCall(
            body: String,
            allowedTools: Set<String>,
        ): ParsedToolCall? {
            var i = 0
            while (i < body.length) {
                if (!body[i].isLetter() && body[i] != '_') {
                    i++
                    continue
                }
                val nameStart = i
                while (i < body.length && (body[i].isLetterOrDigit() || body[i] == '_')) i++
                val name = body.substring(nameStart, i)
                var j = i
                while (j < body.length && body[j].isWhitespace()) j++
                if (j >= body.length || body[j] != '(') continue

                val argsStart = j + 1
                var k = argsStart
                var depth = 1
                var inQuote: Char? = null
                while (k < body.length && depth > 0) {
                    val ch = body[k]
                    if (inQuote != null) {
                        if (ch == '\\' && k + 1 < body.length) {
                            k += 2
                            continue
                        }
                        if (ch == inQuote) inQuote = null
                    } else {
                        when (ch) {
                            '"', '\'' -> inQuote = ch
                            '(' -> depth++
                            ')' -> depth--
                        }
                    }
                    k++
                }
                // Reject truncated calls missing a closing ')'
                if (depth != 0) return null
                val argsText = body.substring(argsStart, k - 1)
                if (name in allowedTools) {
                    return ParsedToolCall(name, parsePythonicArgs(argsText))
                }
                i = k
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

        /** LFM2/LFM2.5 chat template uses an explicit `<|startoftext|>` BOS token. */
        fun isLfmModel(modelFileName: String?): Boolean {
            val lower = modelFileName?.lowercase(Locale.US) ?: return false
            return lower.contains("lfm")
        }

        /** Only known reasoning/thinking checkpoints get the empty ` thinking` prefill. */
        fun isThinkingModel(modelFileName: String?): Boolean {
            val lower = modelFileName?.lowercase(Locale.US) ?: return false
            return lower.contains("qwen3") ||
                lower.contains("deepseek-r1") ||
                lower.contains("-r1") ||
                lower.contains("think") ||
                lower.contains("reasoning")
        }

        /** Strips `<think>...</think>`, `<tool_call` (valid or malformed), `<|tool_call_start|>`, stop markers, and optional style tags. */
        fun sanitizeOutput(text: String): String {
            var clean = THINK_BLOCK_REGEX.replace(text, "")
            val openThink = clean.indexOf("<think", ignoreCase = true)
            if (openThink >= 0) clean = clean.substring(0, openThink)
            clean = clean.replace("</think>", "", ignoreCase = true)
            clean = TOOL_CALL_REGEX.replace(clean, "")
            val openTool = clean.indexOf("<tool_call", ignoreCase = true)
            if (openTool >= 0) clean = clean.substring(0, openTool)
            clean = PYTHONIC_TOOL_BLOCK_REGEX.replace(clean, "")
            val openPythonic = clean.indexOf("<|tool_call_start|", ignoreCase = true)
            if (openPythonic >= 0) clean = clean.substring(0, openPythonic)
            val closePythonic = clean.indexOf("<|tool_call_end|", ignoreCase = true)
            if (closePythonic >= 0) clean = clean.substring(0, closePythonic)
            clean = STOP_TOKEN_REGEX.replace(clean, "")
            clean = clean.trim()
            if (clean.isNotEmpty()) {
                val withoutStyleTags = STYLE_TAG_REGEX.replace(clean, "").replace(Regex("[ \\t]{2,}"), " ").trim()
                if (withoutStyleTags.isNotEmpty()) {
                    clean = withoutStyleTags
                }
            }
            return clean
        }

        // Clean conversational prompt with NO tool definitions for casual chat.
        const val CASUAL_SYSTEM_PROMPT =
            "You are Maddy, a warm, concise on-device Android assistant. " +
                "Reply naturally in 1-3 short plain sentences. Never output JSON, code blocks, or tool tags."

        // Verdict turns must answer from supplied data only — never emit tool calls.
        private const val VERDICT_SYSTEM_PROMPT =
            "You are Maddy, a helpful assistant. Answer in 2-3 short spoken English sentences " +
                "using only the supplied data. Never call tools, never read raw URLs or links, " +
                "and use no markdown or bullet lists."
    }
}
