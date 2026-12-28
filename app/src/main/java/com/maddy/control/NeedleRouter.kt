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

    private val LIST_REMINDERS_REGEX = Regex(
        "\\b(?:my|show|list|view|get|what\\s+are\\s+my|upcoming)\\s+(?:my\\s+)?reminders?\\b|^reminders?$",
        RegexOption.IGNORE_CASE,
    )
    private val ALARM_TRIGGER_REGEX = Regex(
        "\\b(?:set|create|add|schedule)?\\s*(?:an?\\s+)?alarm\\b|\\bwake\\s+me\\s+up\\b",
        RegexOption.IGNORE_CASE,
    )
    private val REMINDER_TRIGGER_REGEX = Regex(
        "\\bremind(?:\\s+me)?\\b|\\bset\\s+(?:a\\s+)?reminder\\b|\\badd\\s+(?:a\\s+)?reminder\\b",
        RegexOption.IGNORE_CASE,
    )
    private const val MERIDIEM_PATTERN = "(?:a\\.?\\s*m\\.?|p\\.?\\s*m\\.?)"
    private val MERIDIEM_CLEAN_REGEX = Regex("[.\\s]+")
    private val TIME_TOKEN_REGEX = Regex(
        "(?<![\\d:.])(\\d{1,2})(?:[:.](\\d{2}))?\\s*($MERIDIEM_PATTERN)?(?![A-Za-z])",
        RegexOption.IGNORE_CASE,
    )
    private val HALF_PAST_REGEX = Regex(
        "\\bhalf\\s+past\\s+(\\d{1,2})(?:\\s*($MERIDIEM_PATTERN))?(?![A-Za-z])",
        RegexOption.IGNORE_CASE,
    )
    private val TIME_HINT_REGEX = Regex(
        "\\b$MERIDIEM_PATTERN(?![A-Za-z])|\\b(?:morning|evening|afternoon|noon|midnight|tonight|half\\s+past)\\b|\\bin\\s+\\d+\\s*(?:minutes?|mins?|min|hours?|hrs?|hr)\\b|\\d{1,2}[:.]\\d{2}",
        RegexOption.IGNORE_CASE,
    )
    private val LABEL_STOP_WORDS = setOf(
        "a", "an", "the", "my", "to", "for", "at", "on", "in", "of", "and",
        "set", "alarm", "reminder", "remind", "me", "wake", "up", "tomorrow", "tommorow",
        "today", "tonight", "morning", "evening", "afternoon", "am", "pm", "please", "hey", "maddy",
    )
    private val DELAY_REGEX = Regex(
        "\\bin\\s+(\\d+)\\s*(minutes?|mins?|min|hours?|hrs?|hr)\\b",
        RegexOption.IGNORE_CASE,
    )
    private val SAVE_NOTE_REGEX = Regex(
        "^(?:hey\\s+maddy[,\\s]+|please\\s+)?(?:take\\s+a\\s+note|save\\s+(?:a\\s+)?note|make\\s+(?:a\\s+)?note|add\\s+(?:a\\s+)?note|note\\s+that|jot\\s+down)(?:\\s+(?:that|saying|about))?\\s*[:\\-]?\\s*(.+)$",
        setOf(RegexOption.IGNORE_CASE, RegexOption.DOT_MATCHES_ALL),
    )
    private val LIST_NOTES_REGEX = Regex(
        "^(?:hey\\s+maddy[,\\s]+|please\\s+)?(?:show|list|view|read|get|open|display)?\\s*(?:all\\s+)?(?:my\\s+)?notes\\s*$",
        RegexOption.IGNORE_CASE,
    )
    private val SEARCH_NOTES_REGEX = Regex(
        "^(?:hey\\s+maddy[,\\s]+|please\\s+)?(?:find|search|look\\s+up|show|get|open)\\s+(?:my\\s+)?notes?\\s+(?:about|for|on|with|mentioning)\\s+(.+)$",
        RegexOption.IGNORE_CASE,
    )
    private val NOTE_ABOUT_REGEX = Regex(
        "^(?:hey\\s+maddy[,\\s]+)?(?:my\\s+)?note\\s+about\\s+(.+)$",
        RegexOption.IGNORE_CASE,
    )
    private val DEVICE_HEALTH_REGEX = Regex(
        "\\b(?:scan\\s+(?:my\\s+)?phone|phone\\s+health|phone\\s+status|check\\s+(?:my\\s+)?(?:phone(?:\\s+(?:health|status|battery|ram))?|battery|ram)|battery\\s+drain|what(?:\\s+is|'s)\\s+draining\\s+(?:my\\s+)?battery|why\\s+is\\s+my\\s+phone\\s+hot)\\b",
        RegexOption.IGNORE_CASE,
    )
    private val EXPLAIN_REGEX = Regex("\\bexplain\\b", RegexOption.IGNORE_CASE)
    private val SHOPPING_TRIGGER_REGEX = Regex(
        "\\b(?:best\\b.*\\b(?:under|below|less\\s+than|within|budget)\\b" +
            "|price\\s+(?:of|for)\\b" +
            "|compare\\b.*\\b(?:price|prices|cost|deal|deals)\\b" +
            "|price\\b.*\\bcompare\\b" +
            "|amazon(?:\\.in)?\\b" +
            "|flipkart(?:\\.com)?\\b" +
            "|buy\\b" +
            "|cheapest\\b)",
        RegexOption.IGNORE_CASE,
    )
    private val SHOPPING_EXCLUDE_REGEX = Regex(
        "\\b(?:pdf|pdfs|certificate|certificates|resume|marksheet|invoice|receipt|duplicate|duplicates|organize|organise|reminder|alarm|my\\s+notes?)\\b",
        RegexOption.IGNORE_CASE,
    )
    private val BUDGET_REGEX = Regex(
        "\\b(?:under|below|less\\s+than|within|max(?:imum)?(?:\\s+budget)?(?:\\s+of)?|budget\\s+(?:of|under|is)?)" +
            "\\s*(?:₹|rs\\.?|inr)?\\s*([0-9][0-9,]*(?:\\.[0-9]+)?)\\s*(k|thousand)?\\b",
        RegexOption.IGNORE_CASE,
    )
    private val SHOPPING_QUERY_STOP_REGEX = Regex(
        "\\b(?:best|top|cheapest|cheap|lowest|price\\s+of|price\\s+for|price|prices|compare|comparison" +
            "|buy|purchase|amazon(?:\\.in)?|flipkart(?:\\.com)?|from|in\\s+india|india|under|below|less\\s+than|within)\\b",
        RegexOption.IGNORE_CASE,
    )
    private val WEB_SEARCH_TRIGGER_REGEX = Regex(
        "^(?:hey\\s+maddy[,\\s]+|please\\s+)?(?:search\\s+(?:the\\s+)?web\\s+for" +
            "|search\\s+online\\s+for|google|look\\s+up|latest\\s+news\\s+on|search\\s+for)\\s+(.+)$",
        setOf(RegexOption.IGNORE_CASE, RegexOption.DOT_MATCHES_ALL),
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

    data class NoteEntry(
        val id: Long,
        val title: String,
        val body: String,
        val createdAt: Long,
    )

    data class NoteSaveResult(
        val ok: Boolean,
        val note: NoteEntry? = null,
        val error: String? = null,
    )

    data class NoteSearchResult(
        val ok: Boolean,
        val query: String? = null,
        val notes: List<NoteEntry> = emptyList(),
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
    private external fun nativeSaveNote(dbPath: String, title: String, body: String): String
    private external fun nativeSearchNotes(dbPath: String, query: String): String
    private external fun nativeListNotes(dbPath: String, limit: Int): String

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

    /** Saves an offline note into the Rust SQLite FTS5 notes table. */
    fun saveNote(context: Context, title: String, body: String): NoteSaveResult {
        if (!nativeLoaded) {
            return NoteSaveResult(ok = false, error = nativeLoadError ?: "libmaddy_core.so is not loaded.")
        }
        val dbPath = getPdfIndexFile(context).absolutePath
        val raw = runCatching { nativeSaveNote(dbPath, title, body) }.getOrNull()
            ?: return NoteSaveResult(ok = false, error = "save_note call failed.")
        val json = runCatching { JSONObject(raw) }.getOrNull()
            ?: return NoteSaveResult(ok = false, error = "Invalid save_note JSON.")
        val noteObj = json.optJSONObject("note")
        val entry = noteObj?.let {
            NoteEntry(
                id = it.optLong("id", 0L),
                title = it.optString("title"),
                body = it.optString("body"),
                createdAt = it.optLong("created_at", 0L),
            )
        }
        return NoteSaveResult(
            ok = json.optBoolean("ok", false),
            note = entry,
            error = json.nullableString("error"),
        )
    }

    /** Searches offline notes via Rust FTS5 (BM25 + OR fallback). */
    fun searchNotes(context: Context, query: String): NoteSearchResult {
        if (!nativeLoaded) {
            return NoteSearchResult(ok = false, query = query, error = nativeLoadError ?: "libmaddy_core.so is not loaded.")
        }
        val dbPath = getPdfIndexFile(context).absolutePath
        val raw = runCatching { nativeSearchNotes(dbPath, query) }.getOrNull()
            ?: return NoteSearchResult(ok = false, query = query, error = "search_notes call failed.")
        return parseNoteListResult(raw)
    }

    /** Lists the most recent offline notes. */
    fun listNotes(context: Context, limit: Int = 10): NoteSearchResult {
        if (!nativeLoaded) {
            return NoteSearchResult(ok = false, error = nativeLoadError ?: "libmaddy_core.so is not loaded.")
        }
        val dbPath = getPdfIndexFile(context).absolutePath
        val raw = runCatching { nativeListNotes(dbPath, limit) }.getOrNull()
            ?: return NoteSearchResult(ok = false, error = "list_notes call failed.")
        return parseNoteListResult(raw)
    }

    private fun parseNoteListResult(raw: String): NoteSearchResult {
        val json = runCatching { JSONObject(raw) }.getOrNull()
            ?: return NoteSearchResult(ok = false, error = "Invalid notes JSON.")
        val array = json.optJSONArray("notes")
        val notes = buildList {
            if (array != null) {
                for (i in 0 until array.length()) {
                    val item = array.optJSONObject(i) ?: continue
                    add(
                        NoteEntry(
                            id = item.optLong("id", 0L),
                            title = item.optString("title"),
                            body = item.optString("body"),
                            createdAt = item.optLong("created_at", 0L),
                        ),
                    )
                }
            }
        }
        return NoteSearchResult(
            ok = json.optBoolean("ok", false),
            query = json.nullableString("query"),
            notes = notes,
            error = json.nullableString("error"),
        )
    }

    /**
     * Unified deterministic pre-router running BEFORE `Needle 3`.
     * Executes Alarms, Reminders, Notes, and Document lookups in <100 ms at ~50 MB RAM
     * without ever waking the 1B GGUF model.
     */
    fun matchFastPreRoute(command: String): RouteResult? {
        val text = command.trim()
        if (text.isEmpty()) return null

        matchDeviceHealthPreRoute(text)?.let { return it }
        matchWebSearchPreRoute(text)?.let { return it }
        matchShoppingPreRoute(text)?.let { return it }
        matchAlarmPreRoute(text)?.let { return it }
        matchReminderPreRoute(text)?.let { return it }
        matchNotePreRoute(text)?.let { return it }
        matchDocumentPreRoute(text)?.let { return it }
        return null
    }

    /** Deterministic pre-router for live web search / latest news commands. */
    fun matchWebSearchPreRoute(command: String): RouteResult? {
        val text = command.trim()
        if (text.isEmpty()) return null
        val match = WEB_SEARCH_TRIGGER_REGEX.matchEntire(text) ?: return null
        val query = match.groupValues[1].trim().trim('?', '.', '!')
        if (query.isEmpty()) return null
        val args = JSONObject().put("query", query)
        return fastRouteResult("web_search", args, "Deterministic web search pre-router")
    }

    /** Deterministic pre-router for Amazon.in / Flipkart / India price comparisons. */
    fun matchShoppingPreRoute(command: String): RouteResult? {
        val text = command.trim()
        if (text.isEmpty()) return null
        if (SHOPPING_EXCLUDE_REGEX.containsMatchIn(text)) return null
        if (!SHOPPING_TRIGGER_REGEX.containsMatchIn(text)) return null
        val budget = parseBudgetInr(text)
        val query = extractShoppingQuery(text)
        if (query.isEmpty()) return null
        val args = JSONObject()
            .put("query", query)
            .put("max_price_inr", budget ?: JSONObject.NULL)
        val reason = if (budget != null) {
            "Deterministic shopping pre-router (budget ₹$budget)"
        } else {
            "Deterministic shopping pre-router"
        }
        return fastRouteResult("shop_search", args, reason)
    }

    fun parseBudgetInr(text: String): Int? {
        val match = BUDGET_REGEX.find(text) ?: return null
        val rawNumber = match.groupValues[1].replace(",", "").toDoubleOrNull() ?: return null
        val suffix = match.groupValues[2].lowercase()
        val value = if (suffix.startsWith("k") || suffix.startsWith("thousand")) {
            rawNumber * 1000.0
        } else {
            rawNumber
        }
        val budget = value.toInt()
        return budget.takeIf { it in 50..100_000_000 }
    }

    private fun extractShoppingQuery(text: String): String {
        val stripped = text
            .replace(Regex("^(?:hey\\s+maddy[,\\s]+|please\\s+)?", RegexOption.IGNORE_CASE), "")
            .replace(BUDGET_REGEX, " ")
            .replace(SHOPPING_QUERY_STOP_REGEX, " ")
            .replace(Regex("\\s+"), " ")
            .trim(' ', '-', ',', '.', '?', '!')
        return stripped.ifBlank { text.trim() }
    }

    private fun fastRouteResult(name: String, args: JSONObject, reason: String): RouteResult =
        RouteResult(
            success = true,
            confidence = 1.0,
            decision = GateDecision.EXECUTE,
            toolCalls = listOf(ToolCall(name = name, arguments = args)),
            suppressedCalls = emptyList(),
            reasoning = reason,
            rawJson = "",
        )

    /**
     * Fast deterministic pre-router for phone health / battery / RAM / drain questions.
     * Runs before `Needle 3` and before the 1.2B model so the Phone Health Card renders
     * instantly at ~50 MB RAM. The 1.2B model is only woken when the user says "explain".
     */
    fun matchDeviceHealthPreRoute(command: String): RouteResult? {
        val text = command.trim()
        if (text.isEmpty()) return null
        if (!DEVICE_HEALTH_REGEX.containsMatchIn(text)) return null
        val explain = EXPLAIN_REGEX.containsMatchIn(text)
        val args = JSONObject().put("explain", explain)
        val reason = if (explain) {
            "Deterministic phone health pre-router (explain)"
        } else {
            "Deterministic phone health pre-router"
        }
        return fastRouteResult("scan_device_health", args, reason)
    }

    private fun matchAlarmPreRoute(text: String): RouteResult? {
        if (!ALARM_TRIGGER_REGEX.containsMatchIn(text)) return null
        val time = parseClockTime(text)
        if (time == null) {
            return fastRouteResult(
                "ask_alarm_time",
                JSONObject().put("prompt", text),
                "Deterministic alarm pre-router (missing time)",
            )
        }
        val (hour, minute, matchedSpan) = time
        val label = extractAlarmLabel(text, matchedSpan)
        val args = JSONObject()
            .put("hour", hour)
            .put("minute", minute)
            .put("label", label)
        return fastRouteResult("set_alarm", args, "Deterministic alarm pre-router")
    }

    private fun matchReminderPreRoute(text: String): RouteResult? {
        if (LIST_REMINDERS_REGEX.containsMatchIn(text)) {
            return fastRouteResult("list_reminders", JSONObject(), "Deterministic reminders list pre-router")
        }
        if (!REMINDER_TRIGGER_REGEX.containsMatchIn(text)) return null

        val delayMatch = DELAY_REGEX.find(text)
        if (delayMatch != null) {
            val amount = delayMatch.groupValues[1].toIntOrNull()?.coerceAtLeast(1) ?: return null
            val unit = delayMatch.groupValues[2].lowercase()
            val delayMinutes = if (unit.startsWith("h")) amount * 60 else amount
            val title = cleanReminderTitle(
                text.replaceRange(delayMatch.range, " "),
            )
            val args = JSONObject()
                .put("title", title)
                .put("delay_minutes", delayMinutes)
            return fastRouteResult("add_reminder", args, "Deterministic reminder delay pre-router")
        }

        val clock = parseClockTime(text)
        if (clock == null) {
            return fastRouteResult(
                "ask_reminder_time",
                JSONObject()
                    .put("prompt", text)
                    .put("title", cleanReminderTitle(text)),
                "Deterministic reminder pre-router (missing time)",
            )
        }
        val (hour, minute, matchedSpan) = clock
        val hhmm = String.format("%02d:%02d", hour, minute)
        val title = cleanReminderTitle(
            text.replaceRange(matchedSpan, " "),
        )
        val args = JSONObject()
            .put("title", title)
            .put("time_hhmm", hhmm)
        return fastRouteResult("add_reminder", args, "Deterministic reminder clock pre-router")
    }

    private fun matchNotePreRoute(text: String): RouteResult? {
        val saveMatch = SAVE_NOTE_REGEX.matchEntire(text)
        if (saveMatch != null) {
            val content = saveMatch.groupValues[1].trim()
            if (content.isNotEmpty()) {
                val (title, body) = if (content.contains(':') && content.indexOf(':') < 40) {
                    val parts = content.split(':', limit = 2)
                    parts[0].trim() to parts[1].trim().ifEmpty { parts[0].trim() }
                } else {
                    "" to content
                }
                val args = JSONObject()
                    .put("title", title)
                    .put("body", body)
                return fastRouteResult("save_note", args, "Deterministic save_note pre-router")
            }
        }
        if (LIST_NOTES_REGEX.matches(text)) {
            return fastRouteResult(
                "list_notes",
                JSONObject().put("limit", 10),
                "Deterministic list_notes pre-router",
            )
        }
        val searchMatch = SEARCH_NOTES_REGEX.matchEntire(text) ?: NOTE_ABOUT_REGEX.matchEntire(text)
        if (searchMatch != null) {
            val query = searchMatch.groupValues[1].trim()
            if (query.isNotEmpty()) {
                return fastRouteResult(
                    "search_notes",
                    JSONObject().put("query", query),
                    "Deterministic search_notes pre-router",
                )
            }
        }
        return null
    }

    data class ParsedClock(val hour: Int, val minute: Int, val range: IntRange)

    /** Returns true if [text] contains an explicit time or relative delay expression. */
    fun hasTimeExpression(text: String): Boolean {
        val trimmed = text.trim()
        if (trimmed.isEmpty()) return false
        return parseClockTime(trimmed) != null ||
            DELAY_REGEX.containsMatchIn(trimmed) ||
            TIME_HINT_REGEX.containsMatchIn(trimmed)
    }

    /**
     * Rejects hallucinated alarm/reminder labels from `Needle 3` (e.g. `"Buy groceries"`)
     * that do not appear in the user's original prompt.
     */
    fun sanitizeAlarmLabel(candidateLabel: String?, userPrompt: String): String {
        val candidate = candidateLabel?.trim().orEmpty()
        if (candidate.isEmpty()) return ""
        val promptLower = userPrompt.lowercase()
        val candidateLower = candidate.lowercase()
        if (promptLower.contains(candidateLower)) return candidate

        val candidateWords = candidateLower
            .split(Regex("[^a-z0-9]+"))
            .filter { it.length >= 2 && it !in LABEL_STOP_WORDS }
        if (candidateWords.isEmpty()) return ""
        val promptWords = promptLower
            .split(Regex("[^a-z0-9]+"))
            .filter { it.isNotEmpty() }
            .toSet()
        return if (candidateWords.all { it in promptWords }) candidate else ""
    }

    fun parseDelayMinutes(text: String): Int? {
        val match = DELAY_REGEX.find(text) ?: return null
        val amount = match.groupValues[1].toIntOrNull()?.coerceAtLeast(1) ?: return null
        val unit = match.groupValues[2].lowercase()
        return if (unit.startsWith("h")) amount * 60 else amount
    }

    fun parseClockTime(text: String): ParsedClock? {
        val lower = text.lowercase()
        val hasMorningHint = Regex("\\b(morning|tomorrow\\s+morning|tommorow\\s+morning)\\b").containsMatchIn(lower)
        val hasEveningHint = Regex("\\b(evening|tonight|night|afternoon)\\b").containsMatchIn(lower)

        val halfPast = HALF_PAST_REGEX.find(text)
        if (halfPast != null) {
            val rawHour = halfPast.groupValues[1].toIntOrNull()
            val meridiem = halfPast.groupValues[2].lowercase().replace(MERIDIEM_CLEAN_REGEX, "")
            if (rawHour != null) {
                val hour = when {
                    meridiem == "am" && rawHour in 1..12 -> if (rawHour == 12) 0 else rawHour
                    meridiem == "pm" && rawHour in 1..12 -> if (rawHour == 12) 12 else rawHour + 12
                    rawHour in 0..23 -> {
                        if (hasEveningHint && rawHour in 1..11) rawHour + 12
                        else if (hasMorningHint && rawHour == 12) 0
                        else rawHour
                    }
                    else -> null
                }
                if (hour != null) return ParsedClock(hour, 30, halfPast.range)
            }
        }

        val candidates = TIME_TOKEN_REGEX.findAll(text).toList()
        for (match in candidates) {
            val rawHour = match.groupValues[1].toIntOrNull() ?: continue
            val hasMinute = match.groupValues[2].isNotEmpty()
            val minute = match.groupValues[2].toIntOrNull() ?: 0
            val meridiem = match.groupValues[3].lowercase().replace(MERIDIEM_CLEAN_REGEX, "")

            // Skip bare numbers without separator or am/pm unless preceded by at/for or alone.
            if (!hasMinute && meridiem.isEmpty()) {
                val prefix = text.substring(0, match.range.first).trimEnd().lowercase()
                val wholeIsNumber = text.trim() == match.value.trim()
                if (!wholeIsNumber && !prefix.endsWith("at") && !prefix.endsWith("for")) continue
            }
            if (minute !in 0..59) continue

            val hour = when {
                meridiem == "am" -> {
                    if (rawHour !in 1..12) continue
                    if (rawHour == 12) 0 else rawHour
                }
                meridiem == "pm" -> {
                    if (rawHour !in 1..12) continue
                    if (rawHour == 12) 12 else rawHour + 12
                }
                rawHour in 0..23 -> {
                    if (hasEveningHint && rawHour in 1..11) rawHour + 12
                    else if (hasMorningHint && rawHour == 12) 0
                    else rawHour
                }
                else -> continue
            }
            return ParsedClock(hour, minute, match.range)
        }
        return null
    }

    private fun extractAlarmLabel(text: String, timeRange: IntRange): String {
        val after = text.substring((timeRange.last + 1).coerceAtMost(text.length)).trim()
        val labelMatch = Regex("^(?:for|to|called|labeled|named)\\s+(.+)$", RegexOption.IGNORE_CASE)
            .matchEntire(after)
        return labelMatch?.groupValues?.get(1)?.trim().orEmpty()
    }

    private fun cleanReminderTitle(raw: String): String {
        val cleaned = raw
            .replace(Regex("^(?:hey\\s+maddy[,\\s]+|please\\s+)?", RegexOption.IGNORE_CASE), "")
            .replace(
                Regex("\\b(?:remind(?:\\s+me)?|set\\s+(?:a\\s+)?reminder|add\\s+(?:a\\s+)?reminder)\\b", RegexOption.IGNORE_CASE),
                " ",
            )
            .replace(Regex("\\b(?:at|for|on|tomorrow|tonight|morning|evening|afternoon)\\s*$", RegexOption.IGNORE_CASE), " ")
            .replace(Regex("^(?:\\s*(?:to|about|that|for|at)\\s+)+", RegexOption.IGNORE_CASE), "")
            .replace(Regex("\\s+(?:at|for)\\s*$", RegexOption.IGNORE_CASE), "")
            .replace(Regex("\\s+"), " ")
            .trim()
        return cleaned.ifEmpty { "Reminder" }
            .replaceFirstChar { ch -> if (ch.isLowerCase()) ch.titlecase() else ch.toString() }
    }

    /**
     * Fast deterministic pre-router for natural document/certificate requests.
     * Runs before `Needle 3` so queries like "give me Java compilation certificate"
     * or "share my resume" route directly to `search_pdfs` and never wake the 1B model.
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
        matchFastPreRoute(text)?.let { return it }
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
