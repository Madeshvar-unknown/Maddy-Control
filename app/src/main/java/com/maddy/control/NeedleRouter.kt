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
    const val PDF_INDEX_FILE = "pdf_index.db"
    private const val TEMP_MODEL_NAME = "needle3.cact.tmp"
    private const val COPY_BUFFER_BYTES = 64 * 1024

    const val EXECUTE_THRESHOLD = 0.65
    const val CONFIRM_THRESHOLD = 0.45
    const val AGENT_FALLBACK_THRESHOLD = 0.45
    const val AGENT_TOOL = "wake_maddy_agent"

    const val SCANNED_OR_EMPTY_PDF = "SCANNED_OR_EMPTY_PDF"
    const val PDF_READ_ERROR_PREFIX = "PDF_READ_ERROR:"

    private val DOC_TRIGGER_REGEX = Regex(
        "\\b(certificate|certificates|cert|pdf|pdfs|document|documents|doc|docs|resume|cv|marksheet|hall\\s+ticket|admit\\s+card|id\\s+card|aadhaar|pan|invoice|receipt|bill|syllabus|notes)\\b",
        RegexOption.IGNORE_CASE,
    )
    private val DOC_EXCLUDE_REGEX = Regex(
        "\\b(summarize|summarise|summary|explain|organize|organise|sort|duplicate|duplicates|dupes)\\b",
        RegexOption.IGNORE_CASE,
    )
    private val DOC_SHARE_REGEX = Regex("\\b(share|send)\\b", RegexOption.IGNORE_CASE)
    private val DOC_FILLER_WORDS = setOf(
        "give", "bring", "get", "find", "show", "open", "share", "send", "fetch",
        "me", "my", "the", "a", "an", "please", "hey", "maddy",
        "file", "files", "copy", "of", "for",
    )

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

    data class DuplicateGroup(
        val size: Long,
        val hash: String,
        val paths: List<String>,
        val relativePaths: List<String> = emptyList(),
    )

    data class DuplicateScan(
        val ok: Boolean,
        val folder: String,
        val scanned: Int,
        val groups: List<DuplicateGroup>,
        val error: String? = null,
    )

    data class MovedFile(
        val from: String,
        val to: String,
        val bucket: String,
    )

    data class OrganizeResult(
        val ok: Boolean,
        val folder: String,
        val moved: Int,
        val skipped: Int,
        val counts: Map<String, Int>,
        val movedFiles: List<MovedFile>,
        val error: String? = null,
    )

    data class PdfIndexResult(
        val ok: Boolean,
        val indexed: Int,
        val error: String? = null,
    )

    data class PdfOpenResult(
        val ok: Boolean,
        val found: Boolean,
        val path: String? = null,
        val filename: String? = null,
        val folder: String? = null,
        val relativePath: String? = null,
        val snippet: String? = null,
        val error: String? = null,
    )

    data class PdfMatch(
        val path: String,
        val filename: String,
        val folder: String,
        val relativePath: String = "",
        val snippet: String = "",
        val blake3Hash: String = "",
    )

    data class PdfSearchResult(
        val ok: Boolean,
        val query: String,
        val matches: List<PdfMatch>,
        val error: String? = null,
    )

    data class PdfIndexStats(
        val ok: Boolean,
        val total: Int,
        val ocrPending: Int,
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
    private external fun nativeFindDuplicates(folder: String): String
    private external fun nativeOrganizeFiles(folder: String): String
    private external fun nativeIndexPdfs(dbPath: String): String
    private external fun nativeOpenPdf(dbPath: String, query: String): String
    private external fun nativeSearchPdfs(dbPath: String, query: String): String
    private external fun nativeReadPdfText(path: String): String
    private external fun nativeListPdfsNeedingOcr(dbPath: String, limit: Int): String
    private external fun nativeUpsertPdfOcrText(dbPath: String, path: String, ocrText: String): String
    private external fun nativePdfIndexStats(dbPath: String): String

    fun getModelFile(context: Context): File = File(context.applicationContext.filesDir, MODEL_ASSET)

    fun getPdfIndexFile(context: Context): File =
        File(context.applicationContext.filesDir, PDF_INDEX_FILE)

    fun findDuplicates(folder: String): DuplicateScan {
        if (!nativeLoaded) {
            return DuplicateScan(
                ok = false,
                folder = folder,
                scanned = 0,
                groups = emptyList(),
                error = nativeLoadError ?: "libmaddy_core.so is not loaded.",
            )
        }
        val raw = runCatching { nativeFindDuplicates(folder) }
            .getOrElse { error ->
                return DuplicateScan(
                    ok = false,
                    folder = folder,
                    scanned = 0,
                    groups = emptyList(),
                    error = "Duplicate scan failed: ${error.message ?: error}",
                )
            }
        return parseDuplicateScan(raw, folder)
    }

    fun organizeFiles(folder: String): OrganizeResult {
        if (!nativeLoaded) {
            return OrganizeResult(
                ok = false,
                folder = folder,
                moved = 0,
                skipped = 0,
                counts = emptyMap(),
                movedFiles = emptyList(),
                error = nativeLoadError ?: "libmaddy_core.so is not loaded.",
            )
        }
        val raw = runCatching { nativeOrganizeFiles(folder) }
            .getOrElse { error ->
                return OrganizeResult(
                    ok = false,
                    folder = folder,
                    moved = 0,
                    skipped = 0,
                    counts = emptyMap(),
                    movedFiles = emptyList(),
                    error = "Organize failed: ${error.message ?: error}",
                )
            }
        return parseOrganizeResult(raw, folder)
    }

    fun indexPdfs(context: Context): PdfIndexResult =
        indexPdfsAt(getPdfIndexFile(context).absolutePath)

    fun indexPdfsAt(dbPath: String): PdfIndexResult {
        if (!nativeLoaded) {
            return PdfIndexResult(
                ok = false,
                indexed = 0,
                error = nativeLoadError ?: "libmaddy_core.so is not loaded.",
            )
        }
        val raw = runCatching { nativeIndexPdfs(dbPath) }
            .getOrElse { error ->
                return PdfIndexResult(
                    ok = false,
                    indexed = 0,
                    error = "PDF indexing failed: ${error.message ?: error}",
                )
            }
        return parsePdfIndexResult(raw)
    }

    fun openPdf(context: Context, query: String): PdfOpenResult =
        openPdfAt(getPdfIndexFile(context).absolutePath, query)

    fun openPdfAt(dbPath: String, query: String): PdfOpenResult {
        if (!nativeLoaded) {
            return PdfOpenResult(
                ok = false,
                found = false,
                error = nativeLoadError ?: "libmaddy_core.so is not loaded.",
            )
        }
        val raw = runCatching { nativeOpenPdf(dbPath, query) }
            .getOrElse { error ->
                return PdfOpenResult(
                    ok = false,
                    found = false,
                    error = "PDF search failed: ${error.message ?: error}",
                )
            }
        return parsePdfOpenResult(raw)
    }

    fun searchPdfs(context: Context, query: String): PdfSearchResult =
        searchPdfsAt(getPdfIndexFile(context).absolutePath, query)

    fun searchPdfsAt(dbPath: String, query: String): PdfSearchResult {
        if (!nativeLoaded) {
            return PdfSearchResult(
                ok = false,
                query = query,
                matches = emptyList(),
                error = nativeLoadError ?: "libmaddy_core.so is not loaded.",
            )
        }
        val raw = runCatching { nativeSearchPdfs(dbPath, query) }
            .getOrElse { error ->
                return PdfSearchResult(
                    ok = false,
                    query = query,
                    matches = emptyList(),
                    error = "PDF search failed: ${error.message ?: error}",
                )
            }
        return parsePdfSearchResult(raw, query)
    }

    /** Lists up to [limit] indexed PDF paths currently flagged with `needs_ocr = 1`. */
    fun listPdfsNeedingOcr(context: Context, limit: Int = 20): List<String> {
        if (!nativeLoaded) return emptyList()
        val dbPath = getPdfIndexFile(context).absolutePath
        val raw = runCatching { nativeListPdfsNeedingOcr(dbPath, limit) }.getOrNull() ?: return emptyList()
        val array = runCatching { JSONArray(raw) }.getOrNull() ?: return emptyList()
        return buildList {
            for (index in 0 until array.length()) {
                val path = array.optString(index).trim()
                if (path.isNotEmpty()) add(path)
            }
        }
    }

    /** Saves offline OCR text for [path], updates FTS5, and clears `needs_ocr`. */
    fun upsertPdfOcrText(context: Context, path: String, ocrText: String): Boolean {
        if (!nativeLoaded) return false
        val dbPath = getPdfIndexFile(context).absolutePath
        val raw = runCatching { nativeUpsertPdfOcrText(dbPath, path, ocrText) }.getOrNull() ?: return false
        return runCatching { JSONObject(raw).optBoolean("ok", false) }.getOrDefault(false)
    }

    /** Returns total indexed PDFs and how many are still pending offline OCR. */
    fun getPdfIndexStats(context: Context): PdfIndexStats {
        if (!nativeLoaded) {
            return PdfIndexStats(
                ok = false,
                total = 0,
                ocrPending = 0,
                error = nativeLoadError ?: "libmaddy_core.so is not loaded.",
            )
        }
        val dbPath = getPdfIndexFile(context).absolutePath
        val raw = runCatching { nativePdfIndexStats(dbPath) }.getOrNull()
            ?: return PdfIndexStats(ok = false, total = 0, ocrPending = 0, error = "Stats call failed.")
        val json = runCatching { JSONObject(raw) }.getOrNull()
            ?: return PdfIndexStats(ok = false, total = 0, ocrPending = 0, error = "Invalid stats JSON.")
        return PdfIndexStats(
            ok = json.optBoolean("ok", false),
            total = json.optInt("total", 0),
            ocrPending = json.optInt("ocr_pending", 0),
            error = json.nullableString("error"),
        )
    }

    /**
     * Fast deterministic pre-router for natural document/certificate requests.
     * Runs before `Needle 3` so queries like "give me Java compilation certificate"
     * or "share my resume" route directly to `search_pdfs` and never wake the 2B model.
     */
    fun matchDocumentPreRoute(command: String): RouteResult? {
        val text = command.trim()
        if (text.isEmpty()) return null
        if (DOC_EXCLUDE_REGEX.containsMatchIn(text)) return null
        if (!DOC_TRIGGER_REGEX.containsMatchIn(text)) return null

        val action = if (DOC_SHARE_REGEX.containsMatchIn(text)) "share" else "find"
        val cleaned = text
            .replace(Regex("[^\\p{L}\\p{N}\\s-]"), " ")
            .split(Regex("\\s+"))
            .filter { token ->
                token.isNotBlank() && token.lowercase() !in DOC_FILLER_WORDS
            }
            .joinToString(" ")
            .trim()
            .ifBlank { text }

        val args = JSONObject()
            .put("query", cleaned)
            .put("action", action)
        return RouteResult(
            success = true,
            confidence = 1.0,
            decision = GateDecision.EXECUTE,
            toolCalls = listOf(ToolCall(name = "search_pdfs", arguments = args)),
            suppressedCalls = emptyList(),
            reasoning = "Deterministic document pre-router ($action)",
            rawJson = "",
        )
    }

    /** Extracts cleaned plain text from [path] using the Rust `pdf-extract` core. */
    fun readPdfText(path: String): String {
        if (!nativeLoaded) {
            return "$PDF_READ_ERROR_PREFIX ${nativeLoadError ?: "libmaddy_core.so is not loaded."}"
        }
        return runCatching { nativeReadPdfText(path) }
            .getOrElse { error ->
                "$PDF_READ_ERROR_PREFIX ${error.message ?: error}"
            }
    }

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
     * confidence gating (`>= 0.65` execute, `0.45..0.64` confirm). If Needle 3
     * returns no tool or confidence `< 0.45`, the original text is routed to
     * `wake_maddy_agent(prompt)` instead of failing.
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
        matchDocumentPreRoute(text)?.let { return it }
        if (!nativeLoaded) {
            return fallbackToAgent(
                text,
                RouteResult(
                    success = false,
                    confidence = 0.0,
                    decision = GateDecision.NO_MATCH,
                    toolCalls = emptyList(),
                    suppressedCalls = emptyList(),
                    reasoning = "",
                    rawJson = "",
                    error = nativeLoadError ?: "libmaddy_core.so is not loaded.",
                ),
            )
        }

        val raw = runCatching { nativeRoute(text) }
            .getOrElse { error ->
                return fallbackToAgent(
                    text,
                    RouteResult(
                        success = false,
                        confidence = 0.0,
                        decision = GateDecision.NO_MATCH,
                        toolCalls = emptyList(),
                        suppressedCalls = emptyList(),
                        reasoning = "",
                        rawJson = "",
                        error = "Needle 3 call failed: ${error.message ?: error.toString()}",
                    ),
                )
            }

        return applyAgentFallback(parseRouteResult(raw), text)
    }

    private fun applyAgentFallback(result: RouteResult, text: String): RouteResult {
        val noTool = result.toolCalls.isEmpty() || result.decision == GateDecision.NO_MATCH
        if (!result.success || noTool || result.confidence < AGENT_FALLBACK_THRESHOLD) {
            return fallbackToAgent(text, result)
        }
        return result
    }

    private fun fallbackToAgent(text: String, base: RouteResult?): RouteResult {
        val arguments = JSONObject().put("prompt", text)
        return RouteResult(
            success = true,
            confidence = base?.confidence ?: 0.0,
            decision = GateDecision.EXECUTE,
            toolCalls = listOf(ToolCall(name = AGENT_TOOL, arguments = arguments)),
            suppressedCalls = base?.suppressedCalls ?: emptyList(),
            reasoning = base?.reasoning?.takeIf { it.isNotBlank() } ?: "Fallback to $AGENT_TOOL",
            rawJson = base?.rawJson ?: "",
            error = null,
        )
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

        val computedDecision = when {
            !success || toolCalls.isEmpty() -> GateDecision.NO_MATCH
            confidence >= EXECUTE_THRESHOLD -> GateDecision.EXECUTE
            confidence >= CONFIRM_THRESHOLD -> GateDecision.CONFIRM
            else -> GateDecision.NO_MATCH
        }
        val wireDecision = json.optString("decision")
            .takeIf { it.isNotBlank() }
            ?.let { GateDecision.fromWire(it) }
        val decision = when {
            !success || toolCalls.isEmpty() -> GateDecision.NO_MATCH
            else -> wireDecision ?: computedDecision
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

    private fun parseDuplicateScan(raw: String, fallbackFolder: String): DuplicateScan {
        val json = runCatching { JSONObject(raw.ifBlank { "{}" }) }.getOrNull()
            ?: return DuplicateScan(
                ok = false,
                folder = fallbackFolder,
                scanned = 0,
                groups = emptyList(),
                error = "Native duplicate scan returned invalid JSON.",
            )
        val groups = buildList {
            val array = json.optJSONArray("groups") ?: return@buildList
            for (index in 0 until array.length()) {
                val group = array.optJSONObject(index) ?: continue
                val paths = buildList {
                    val pathArray = group.optJSONArray("paths") ?: return@buildList
                    for (pathIndex in 0 until pathArray.length()) {
                        val path = pathArray.optString(pathIndex)
                        if (path.isNotBlank()) add(path)
                    }
                }
                val relativePaths = buildList {
                    val relArray = group.optJSONArray("relative_paths") ?: return@buildList
                    for (relIndex in 0 until relArray.length()) {
                        val rel = relArray.optString(relIndex)
                        if (rel.isNotBlank()) add(rel)
                    }
                }
                if (paths.size >= 2) {
                    add(
                        DuplicateGroup(
                            size = group.optLong("size", 0L),
                            hash = group.optString("hash"),
                            paths = paths,
                            relativePaths = relativePaths,
                        ),
                    )
                }
            }
        }
        return DuplicateScan(
            ok = json.optBoolean("ok", false),
            folder = json.optString("folder").ifBlank { fallbackFolder },
            scanned = json.optInt("scanned", 0),
            groups = groups,
            error = json.nullableString("error"),
        )
    }

    private fun parseOrganizeResult(raw: String, fallbackFolder: String): OrganizeResult {
        val json = runCatching { JSONObject(raw.ifBlank { "{}" }) }.getOrNull()
            ?: return OrganizeResult(
                ok = false,
                folder = fallbackFolder,
                moved = 0,
                skipped = 0,
                counts = emptyMap(),
                movedFiles = emptyList(),
                error = "Native organizer returned invalid JSON.",
            )
        val counts = linkedMapOf<String, Int>()
        json.optJSONObject("counts")?.let { objectValue ->
            for (key in objectValue.keys()) {
                counts[key] = objectValue.optInt(key, 0)
            }
        }
        val movedFiles = buildList {
            val array = json.optJSONArray("moved_files") ?: return@buildList
            for (index in 0 until array.length()) {
                val item = array.optJSONObject(index) ?: continue
                add(
                    MovedFile(
                        from = item.optString("from"),
                        to = item.optString("to"),
                        bucket = item.optString("bucket"),
                    ),
                )
            }
        }
        return OrganizeResult(
            ok = json.optBoolean("ok", false),
            folder = json.optString("folder").ifBlank { fallbackFolder },
            moved = json.optInt("moved", 0),
            skipped = json.optInt("skipped", 0),
            counts = counts,
            movedFiles = movedFiles,
            error = json.nullableString("error"),
        )
    }

    private fun parsePdfIndexResult(raw: String): PdfIndexResult {
        val json = runCatching { JSONObject(raw.ifBlank { "{}" }) }.getOrNull()
            ?: return PdfIndexResult(
                ok = false,
                indexed = 0,
                error = "Native PDF indexer returned invalid JSON.",
            )
        return PdfIndexResult(
            ok = json.optBoolean("ok", false),
            indexed = json.optInt("indexed", 0),
            error = json.nullableString("error"),
        )
    }

    private fun parsePdfOpenResult(raw: String): PdfOpenResult {
        val json = runCatching { JSONObject(raw.ifBlank { "{}" }) }.getOrNull()
            ?: return PdfOpenResult(
                ok = false,
                found = false,
                error = "Native PDF search returned invalid JSON.",
            )
        return PdfOpenResult(
            ok = json.optBoolean("ok", false),
            found = json.optBoolean("found", false),
            path = json.nullableString("path"),
            filename = json.nullableString("filename"),
            folder = json.nullableString("folder"),
            relativePath = json.nullableString("relative_path"),
            snippet = json.nullableString("snippet"),
            error = json.nullableString("error"),
        )
    }

    private fun parsePdfSearchResult(raw: String, fallbackQuery: String): PdfSearchResult {
        val json = runCatching { JSONObject(raw.ifBlank { "{}" }) }.getOrNull()
            ?: return PdfSearchResult(
                ok = false,
                query = fallbackQuery,
                matches = emptyList(),
                error = "Native PDF search returned invalid JSON.",
            )
        val matches = buildList {
            val array = json.optJSONArray("matches") ?: return@buildList
            for (index in 0 until array.length()) {
                val item = array.optJSONObject(index) ?: continue
                val path = item.optString("path").trim()
                if (path.isEmpty()) continue
                add(
                    PdfMatch(
                        path = path,
                        filename = item.optString("filename").ifBlank { File(path).name },
                        folder = item.optString("folder"),
                        relativePath = item.optString("relative_path"),
                        snippet = item.optString("snippet"),
                        blake3Hash = item.optString("blake3_hash"),
                    ),
                )
            }
        }
        return PdfSearchResult(
            ok = json.optBoolean("ok", false),
            query = json.optString("query").ifBlank { fallbackQuery },
            matches = matches,
            error = json.nullableString("error"),
        )
    }

    private fun JSONObject.nullableString(key: String): String? =
        if (!has(key) || isNull(key)) null else optString(key).takeIf { it.isNotBlank() }
}
