package com.maddy.control

import android.Manifest
import android.annotation.SuppressLint
import android.app.Activity
import android.app.AlertDialog
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.SharedPreferences
import android.content.pm.PackageManager
import android.content.res.ColorStateList
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.net.Uri
import android.os.Build
import android.text.InputType
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.provider.Settings
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import android.util.Log
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.view.inputmethod.EditorInfo
import android.widget.Button
import android.widget.CheckBox
import android.widget.EditText
import android.widget.HorizontalScrollView
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.roundToInt

/**
 * MaddyControl assistant UI:
 * - On-device "Hey Maddy" wake word via [WakeWordService] (openWakeWord ONNX).
 * - Dictation via [SpeechRecognizer] and spoken replies via [TextToSpeech].
 * - On-device tool calling via [NeedleRouter] (Cactus Needle 3, no Accessibility Service).
 */
class MainActivity : Activity() {

    private lateinit var actions: DeviceActions
    private lateinit var agentManager: MaddyAgentManager
    private lateinit var modelDot: TextView
    private lateinit var modelText: TextView
    private lateinit var agentDot: TextView
    private lateinit var agentText: TextView
    private lateinit var tabReflex: TextView
    private lateinit var tabChat: TextView
    private lateinit var unloadAgentButton: TextView
    private lateinit var wakeStatusText: TextView
    private lateinit var wakeDebugText: TextView
    private lateinit var inputView: EditText
    private lateinit var micButton: TextView
    private lateinit var sendStopButton: TextView
    private lateinit var chatScroll: ScrollView
    private lateinit var chatContainer: LinearLayout
    private lateinit var logView: TextView
    private lateinit var modelFileText: TextView
    private lateinit var speedTelemetryText: TextView
    private lateinit var lastPromptDebugText: TextView
    private lateinit var thread3Button: TextView
    private lateinit var thread4Button: TextView
    private lateinit var pdfStatsText: TextView
    private lateinit var searchProviderSelector: TextView
    private lateinit var searchApiKeyInput: EditText
    private lateinit var searchTestText: TextView
    private lateinit var debugPanel: LinearLayout
    private lateinit var debugHeader: TextView
    private lateinit var voiceChip: TextView
    private lateinit var wakeChip: TextView

    private var onChatTab = false
    private var generating = false
    private var streamingBubbleText: TextView? = null
    private var toolBadgeRow: LinearLayout? = null
    private var lastUserBubbleText: String? = null

    private data class PendingTimeSlot(
        val isReminder: Boolean,
        val originalPrompt: String,
        val savedTitle: String = "",
    )
    private var pendingTimeSlot: PendingTimeSlot? = null
    private var pendingShoppingVerdictUi: ((String) -> Unit)? = null
    private var pendingWebAnswerUi: ((String) -> Unit)? = null

    private lateinit var prefs: SharedPreferences
    private var voiceReplyOn = true
    private var wakeWordOn = false
    private var llmThreads = MaddyLlmEngine.DEFAULT_THREADS

    /** A wake-word permission request is in flight; start the service if granted. */
    private var pendingWakeWordStart = false

    /** EXTRA_AUTO_LISTEN arrived while paused; consume it in onResume. */
    private var pendingAutoListen = false
    private var resumed = false

    /**
     * A wake-initiated command cycle is in progress (auto-listen → routing →
     * execution → spoken reply). Wake-word sleep resumes only when this cycle
     * finishes, so manual Talk sessions never trigger a spurious resume.
     */
    private var wakeSessionActive = false

    /** Reply speech for [wakeSessionActive] is playing; sleep resumes on its completion. */
    private var awaitingReplySpeech = false
    private var expectedReplyUtteranceId: String? = null
    private var utteranceCounter = 0

    private var confirmDialog: AlertDialog? = null
    private var duplicateDialog: AlertDialog? = null
    private var storageDialog: AlertDialog? = null
    private var storageAccessGranted = false

    /** Live wake-word status lines from WakeWordService ("Wake: listening", …). */
    private val wakeStatusReceiver = object : BroadcastReceiver() {
        override fun onReceive(context: Context?, intent: Intent?) {
            val status = intent?.getStringExtra(WakeWordService.EXTRA_WAKE_STATUS) ?: return
            showWakeStatus(status, persist = false)
        }
    }

    /** Live diagnostic lines from WakeWordService ("Wake score: …", …), shown on the UI thread. */
    private val wakeDebugReceiver = object : BroadcastReceiver() {
        override fun onReceive(context: Context?, intent: Intent?) {
            val text = intent?.getStringExtra(WakeWordService.EXTRA_WAKE_DEBUG_TEXT) ?: return
            runOnUiThread { showWakeDebug(text) }
        }
    }

    private var tts: TextToSpeech? = null
    private var ttsReady = false

    private var recognizer: SpeechRecognizer? = null
    private var listening = false

    private val main = Handler(Looper.getMainLooper())
    private val torchOn = AtomicBoolean(false)

    /** Model extraction/init, Needle 3 inference, and file actions run here, never on the UI thread. */
    private val worker = Executors.newSingleThreadExecutor()

    private data class StatusRow(val view: LinearLayout, val dot: TextView, val label: TextView)

    /** One dispatcher result: a status line, a chat bubble message, and an optional toast. */
    private data class Outcome(
        val log: String,
        val message: String? = null,
        val toast: String? = null,
        val duplicateScan: NeedleRouter.DuplicateScan? = null,
        val pdfQuery: String? = null,
        val pdfMatches: List<NeedleRouter.PdfMatch> = emptyList(),
        val healthReport: DeviceHealthScanner.HealthReport? = null,
        val explainHealth: Boolean = false,
        val shoppingResult: ShoppingSearchEngine.ShoppingResult? = null,
        val webResult: WebSearchClient.SearchResponse? = null,
        val deferWakeFinish: Boolean = false,
    )

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        actions = DeviceActions(this)
        prefs = getSharedPreferences(PREFS, MODE_PRIVATE)
        voiceReplyOn = prefs.getBoolean(KEY_VOICE_REPLY, true)
        wakeWordOn = prefs.getBoolean(KEY_WAKE_WORD, false)
        llmThreads = prefs.getInt(KEY_LLM_THREADS, MaddyLlmEngine.DEFAULT_THREADS).let {
            if (it == 3 || it == 4) it else MaddyLlmEngine.DEFAULT_THREADS
        }
        setContentView(buildDashboard())
        initTts()
        registerWakeStatusReceiver()
        registerWakeDebugReceiver()
        refreshWakeStatusFromPrefs()
        refreshWakeDebugFromPrefs()
        addBubble(LABEL_MADDY, "Ready. Tap the mic or type a command.")
        initAgentManager()
        initNeedleRouter()
        storageAccessGranted = hasStorageAccess()
        main.post { promptForStorageAccessIfNeeded() }

        // Wake launch arrives here when no live instance exists to take onNewIntent.
        val launchingFromWake =
            intent?.getBooleanExtra(WakeWordService.EXTRA_AUTO_LISTEN, false) == true
        handleAutoListenIntent(intent)

        // Restore a persisted Wake Word ON across launches. A wake launch is
        // excluded: the service is already running (paused) and re-starting it
        // here would resume its microphone underneath the coming dictation.
        if (wakeWordOn && !launchingFromWake) {
            if (hasPermission(Manifest.permission.RECORD_AUDIO)) {
                startWakeWordService()
            } else {
                setWakeWordEnabled(false)
                showWakeStatus("Wake: failed — RECORD_AUDIO not granted")
                log("Wake word was on, but microphone access is missing. Tap Wake Word to re-enable.")
            }
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        handleAutoListenIntent(intent)
    }

    override fun onResume() {
        super.onResume()
        resumed = true
        agentManager.onAppForegrounded()
        refreshWakeStatusFromPrefs()
        refreshWakeDebugFromPrefs()
        val granted = hasStorageAccess()
        if (granted && !storageAccessGranted) {
            log("All files access granted.")
            triggerPdfIndexAndRefreshStats()
        }
        storageAccessGranted = granted
        if (pendingAutoListen) {
            pendingAutoListen = false
            autoListenFromWake()
        }
    }

    override fun onPause() {
        resumed = false
        agentManager.onAppBackgrounded()
        val dictationAborted = listening
        stopListening()
        // Dictation was cut short by leaving the app: return to wake sleep
        // instead of leaving the service paused with no cycle to finish it.
        if (dictationAborted) finishWakeSession()
        super.onPause()
    }

    override fun onDestroy() {
        runCatching { unregisterReceiver(wakeStatusReceiver) }
        runCatching { unregisterReceiver(wakeDebugReceiver) }
        main.removeCallbacks(listenTimeout)
        confirmDialog?.dismiss()
        confirmDialog = null
        duplicateDialog?.dismiss()
        duplicateDialog = null
        storageDialog?.dismiss()
        storageDialog = null
        stopListening()
        recognizer?.destroy()
        recognizer = null
        stopSpeaking()
        tts?.shutdown()
        tts = null
        agentManager.destroy()
        worker.shutdownNow()
        super.onDestroy()
    }

    private fun buildDashboard(): View {
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(16), dp(22), dp(16), dp(10))
            background = GradientDrawable(
                GradientDrawable.Orientation.TOP_BOTTOM,
                intArrayOf(Color.parseColor("#FF10161C"), getColor(R.color.background)),
            )
        }

        root.addView(buildHeader())
        root.addView(buildStatusBar())
        root.addView(buildTabBar())

        wakeStatusText = TextView(this).apply {
            text = "Wake: off"
            setTextColor(getColor(R.color.text_secondary))
            typeface = Typeface.MONOSPACE
            textSize = 11f
            setPadding(0, dp(2), 0, dp(6))
        }
        root.addView(wakeStatusText)

        wakeDebugText = TextView(this).apply {
            text = "Wake debug: idle"
            setTextColor(getColor(R.color.text_secondary))
            typeface = Typeface.MONOSPACE
            textSize = 11f
            setPadding(0, dp(2), 0, dp(6))
        }
        root.addView(wakeDebugText)

        chatContainer = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        chatScroll = ScrollView(this).apply {
            addView(chatContainer)
            isFillViewport = true
            setPadding(0, dp(4), 0, dp(4))
        }
        root.addView(
            chatScroll,
            LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f),
        )

        logView = TextView(this).apply {
            text = "Ready."
            setTextColor(getColor(R.color.text_secondary))
            typeface = Typeface.MONOSPACE
            textSize = 11f
            setPadding(0, dp(4), 0, dp(4))
        }
        root.addView(logView)

        root.addView(buildInputRow())
        root.addView(buildDebugSection())
        return root
    }

    /** Translucent glass status bar: Needle pill, 1B engine pill, Unload button, TTS toggle. */
    private fun buildStatusBar(): View {
        val bar = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(12), dp(9), dp(12), dp(9))
            background = glassBackground(20, getColor(R.color.glass_card_bright), getColor(R.color.glass_card), getColor(R.color.glass_border))
            elevation = dp(2).toFloat()
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply { bottomMargin = dp(10) }
        }
        val model = statusRow()
        modelDot = model.dot
        modelText = model.label
        showModelStatus(ready = false, label = "Needle 3 · Loading…")
        bar.addView(model.view)

        val row = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(0, dp(2), 0, 0)
        }
        val engine = statusRow()
        agentDot = engine.dot
        agentText = engine.label
        showAgentStatus(MaddyAgentManager.AgentState.IDLE, detail = null)
        engine.view.background = glassBackground(20, getColor(R.color.accent_soft), getColor(R.color.glass_card), getColor(R.color.accent))
        engine.view.setPadding(dp(10), dp(6), dp(10), dp(6))
        row.addView(engine.view, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply { marginEnd = dp(8) })

        unloadAgentButton = pillButton("Unload 1B", getColor(R.color.text_secondary)).apply {
            visibility = View.GONE
            setOnClickListener { agentManager.unload() }
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply { marginEnd = dp(6) }
        }
        row.addView(unloadAgentButton)

        voiceChip = pillButton("TTS: ${if (voiceReplyOn) "ON" else "OFF"}", getColor(R.color.text_secondary)).apply {
            setOnClickListener { toggleVoiceReply() }
        }
        styleVoiceChip()
        row.addView(voiceChip)
        bar.addView(row)
        return bar
    }

    private fun glassBackground(
        radiusDp: Int,
        topColor: Int,
        bottomColor: Int,
        strokeColor: Int,
    ): GradientDrawable = GradientDrawable(
        GradientDrawable.Orientation.TOP_BOTTOM,
        intArrayOf(topColor, bottomColor),
    ).apply {
        cornerRadius = dp(radiusDp).toFloat()
        setStroke(dp(1), strokeColor)
    }

    private fun pillButton(label: String, color: Int): TextView = TextView(this).apply {
        text = label
        textSize = 10.5f
        typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
        setTextColor(color)
        setPadding(dp(10), dp(6), dp(10), dp(6))
        background = glassBackground(18, getColor(R.color.glass_card_bright), getColor(R.color.glass_card), color)
        isClickable = true
    }

    private fun buildHeader(): View {
        val row = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(0, 0, 0, dp(14))
        }

        val titles = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        titles.addView(TextView(this).apply {
            text = getString(R.string.app_name)
            setTextColor(getColor(R.color.text_primary))
            textSize = 24f
            setTypeface(typeface, Typeface.BOLD)
        })
        titles.addView(TextView(this).apply {
            text = "Phase 3 · Needle 3 + 1B agent"
            setTextColor(getColor(R.color.text_secondary))
            textSize = 12f
        })
        row.addView(titles, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))

        wakeChip = TextView(this).apply {
            textSize = 11f
            setTypeface(typeface, Typeface.BOLD)
            setPadding(dp(10), dp(7), dp(10), dp(7))
            setOnClickListener { toggleWakeWord() }
        }
        styleWakeChip()
        row.addView(wakeChip)
        return row
    }

    private fun statusRow(): StatusRow {
        val row = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(0, 0, 0, dp(6))
        }
        val dot = TextView(this).apply {
            text = "●"
            textSize = 15f
            setPadding(0, 0, dp(8), 0)
        }
        val label = TextView(this).apply {
            textSize = 13f
            setTypeface(typeface, Typeface.BOLD)
        }
        row.addView(dot)
        row.addView(label)
        return StatusRow(row, dot, label)
    }

    private fun buildInputRow(): View {
        val row = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(10), dp(6), dp(8), dp(6))
            background = glassBackground(22, getColor(R.color.glass_card_bright), getColor(R.color.glass_card), getColor(R.color.glass_border))
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply { topMargin = dp(4) }
        }
        inputView = EditText(this).apply {
            hint = if (onChatTab) "Ask Maddy or research a PDF…" else "Tell Maddy what to do…"
            setSingleLine()
            background = null
            setTextColor(getColor(R.color.text_primary))
            setHintTextColor(getColor(R.color.text_secondary))
            imeOptions = EditorInfo.IME_ACTION_SEND
            setOnEditorActionListener { _, actionId, _ ->
                if (actionId == EditorInfo.IME_ACTION_SEND) {
                    sendInput()
                    true
                } else {
                    false
                }
            }
        }
        row.addView(inputView, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))

        micButton = pillButton(MIC_IDLE, getColor(R.color.text_primary)).apply {
            textSize = 11.5f
            setOnClickListener { onMicTapped() }
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply { marginEnd = dp(5) }
        }
        row.addView(micButton)

        sendStopButton = pillButton("Send", getColor(R.color.accent)).apply {
            textSize = 11.5f
            setPadding(dp(13), dp(7), dp(13), dp(7))
            setOnClickListener {
                if (generating) {
                    agentManager.stopGeneration()
                    MaddyLlmEngine.stop()
                } else {
                    sendInput()
                }
            }
        }
        row.addView(sendStopButton)
        return row
    }

    private fun updateGenerating(active: Boolean) {
        generating = active
        if (!::sendStopButton.isInitialized) return
        val color = getColor(if (active) R.color.danger else R.color.accent)
        sendStopButton.text = if (active) "Stop" else "Send"
        sendStopButton.setTextColor(color)
        sendStopButton.background = glassBackground(
            18,
            getColor(R.color.glass_card_bright),
            getColor(R.color.glass_card),
            color,
        )
    }

    /** Collapsed by default so the chat stays the focus of the screen. */
    private fun buildDebugSection(): View {
        val wrapper = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }

        debugHeader = TextView(this).apply {
            text = "$DEBUG_COLLAPSED  Debug & Quick Actions"
            setTextColor(getColor(R.color.text_secondary))
            textSize = 12f
            letterSpacing = 0.06f
            setPadding(0, dp(10), 0, dp(8))
            setOnClickListener { setDebugExpanded(debugPanel.visibility != View.VISIBLE) }
        }
        wrapper.addView(debugHeader)

        debugPanel = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            visibility = View.GONE
        }

        val content = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(0, 0, 0, dp(4))
        }

        content.addView(actionButton("Toggle Flashlight") { toggleTorch() })
        content.addView(actionButton("Open Wi-Fi Settings") { openSettingsSection("wifi") })
        content.addView(actionButton("Open Bluetooth Settings") { openSettingsSection("bluetooth") })
        content.addView(actionButton("Open Developer Options") { openSettingsSection("developer") })
        content.addView(actionButton("Grant All Files Access") {
            if (hasStorageAccess()) {
                log("All files access already granted.")
            } else {
                promptForStorageAccessIfNeeded()
            }
        })
        content.addView(actionButton("Re-index PDFs") {
            if (!hasStorageAccess()) {
                promptForStorageAccessIfNeeded()
            } else {
                pdfStatsText.text = "PDFs indexed: … | OCR pending: … (scanning)"
                log("Re-indexing PDFs and running offline OCR…")
                triggerPdfIndexAndRefreshStats()
            }
        })
        content.addView(actionButton("Needle 3 Model Status") { reportModelStatus() })

        pdfStatsText = TextView(this).apply {
            text = "PDFs indexed: — | OCR pending: —"
            setTextColor(getColor(R.color.text_secondary))
            typeface = Typeface.MONOSPACE
            textSize = 11f
            setPadding(dp(4), dp(4), dp(4), dp(2))
        }
        content.addView(pdfStatsText)

        modelFileText = TextView(this).apply {
            text = "Active GGUF: —"
            setTextColor(getColor(R.color.text_secondary))
            typeface = Typeface.MONOSPACE
            textSize = 11f
            setPadding(dp(4), dp(4), dp(4), dp(2))
        }
        content.addView(modelFileText)

        val threadRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(4), dp(4), dp(4), dp(4))
        }
        threadRow.addView(TextView(this).apply {
            text = "CPU Threads: "
            setTextColor(getColor(R.color.text_secondary))
            typeface = Typeface.MONOSPACE
            textSize = 11f
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply { marginEnd = dp(6) }
        })
        thread3Button = pillButton("3 Threads", getColor(R.color.text_secondary)).apply {
            setOnClickListener { selectLlmThreads(3) }
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply { marginEnd = dp(6) }
        }
        thread4Button = pillButton("4 Threads", getColor(R.color.text_secondary)).apply {
            setOnClickListener { selectLlmThreads(4) }
        }
        threadRow.addView(thread3Button)
        threadRow.addView(thread4Button)
        content.addView(threadRow)
        styleThreadButtons()

        speedTelemetryText = TextView(this).apply {
            text = "1B Speed · TTFT: — ms · Decode: — tok/s (${llmThreads}t)"
            setTextColor(getColor(R.color.text_secondary))
            typeface = Typeface.MONOSPACE
            textSize = 11f
            setPadding(dp(4), dp(2), dp(4), dp(4))
        }
        content.addView(speedTelemetryText)

        lastPromptDebugText = TextView(this).apply {
            text = "Last LLM prompt: —"
            setTextColor(getColor(R.color.text_secondary))
            typeface = Typeface.MONOSPACE
            textSize = 10f
            setTextIsSelectable(true)
            setPadding(dp(4), dp(2), dp(4), dp(6))
        }
        content.addView(lastPromptDebugText)

        content.addView(TextView(this).apply {
            text = "Search Provider & API Key (Optional)"
            setTextColor(getColor(R.color.text_primary))
            textSize = 12f
            setTypeface(typeface, Typeface.BOLD)
            setPadding(dp(4), dp(10), dp(4), dp(4))
        })
        searchProviderSelector = pillButton(WebSearchClient.getProvider(this).label, getColor(R.color.accent)).apply {
            gravity = Gravity.CENTER
            textSize = 12f
            setPadding(dp(10), dp(7), dp(10), dp(7))
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply { bottomMargin = dp(5) }
            setOnClickListener { showSearchProviderPicker() }
        }
        content.addView(searchProviderSelector)

        searchApiKeyInput = EditText(this).apply {
            hint = "Optional API key (Serper or Tavily)"
            setTextColor(getColor(R.color.text_primary))
            setHintTextColor(getColor(R.color.text_secondary))
            textSize = 12f
            setSingleLine()
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_VISIBLE_PASSWORD
            setPadding(dp(9), dp(8), dp(9), dp(8))
            background = glassBackground(
                12,
                getColor(R.color.glass_card_bright),
                getColor(R.color.glass_card),
                getColor(R.color.glass_border),
            )
            setText(WebSearchClient.getKeyForEditing(this@MainActivity, WebSearchClient.getProvider(this@MainActivity)))
        }
        content.addView(
            searchApiKeyInput,
            LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply { bottomMargin = dp(4) },
        )

        searchTestText = TextView(this).apply {
            setTextColor(getColor(R.color.text_secondary))
            typeface = Typeface.MONOSPACE
            textSize = 11f
            setPadding(dp(4), dp(2), dp(4), dp(4))
        }
        content.addView(searchTestText)
        refreshSearchProviderStatus()
        content.addView(actionButton("Test Search") { runSearchProviderTest() })

        debugPanel.addView(
            ScrollView(this).apply { addView(content) },
            LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT),
        )
        wrapper.addView(debugPanel)
        return wrapper
    }

    private fun setDebugExpanded(expanded: Boolean) {
        debugPanel.visibility = if (expanded) View.VISIBLE else View.GONE
        debugHeader.text = "${if (expanded) DEBUG_EXPANDED else DEBUG_COLLAPSED}  Debug & Quick Actions"
        if (expanded) {
            refreshPdfStats()
            refreshActiveModelInfo()
        }
    }

    private fun selectLlmThreads(count: Int) {
        val chosen = if (count == 3) 3 else 4
        llmThreads = chosen
        prefs.edit().putInt(KEY_LLM_THREADS, chosen).apply()
        if (::agentManager.isInitialized) {
            agentManager.setThreads(chosen)
        }
        styleThreadButtons()
        log("LLM CPU threads set to $chosen.")
    }

    private fun styleThreadButtons() {
        if (!::thread3Button.isInitialized || !::thread4Button.isInitialized) return
        listOf(thread3Button to 3, thread4Button to 4).forEach { (button, count) ->
            val active = llmThreads == count
            val color = getColor(if (active) R.color.accent else R.color.text_secondary)
            button.setTextColor(color)
            button.background = glassBackground(
                16,
                getColor(if (active) R.color.accent_soft else R.color.glass_card_bright),
                getColor(R.color.glass_card),
                color,
            )
        }
    }

    private fun refreshActiveModelInfo() {
        if (!::modelFileText.isInitialized || !::agentManager.isInitialized) return
        val name = agentManager.activeModelFileName()
        modelFileText.text = if (!name.isNullOrBlank()) {
            "Active GGUF: $name"
        } else {
            "Active GGUF: none in ${MaddyAgentManager.MODELS_DIR}"
        }
    }

    private fun refreshPdfStats() {
        worker.execute {
            val stats = NeedleRouter.getPdfIndexStats(this)
            main.post {
                if (!::pdfStatsText.isInitialized) return@post
                pdfStatsText.text = if (stats.ok) {
                    "PDFs indexed: ${stats.total} | OCR pending: ${stats.ocrPending}"
                } else {
                    "PDFs indexed: — | OCR pending: — (${stats.error ?: "unavailable"})"
                }
            }
        }
    }

    private fun triggerPdfIndexAndRefreshStats() {
        PdfOcrIndexer.scheduleIndexAndOcr(this) { indexed, ocr ->
            main.post {
                log("PDF index ready ($indexed updated, $ocr OCR)")
                refreshPdfStats()
            }
        }
    }

    private fun showSearchProviderPicker() {
        if (isFinishing || isDestroyed) return
        val oldProvider = WebSearchClient.getProvider(this)
        WebSearchClient.setKeyForEditing(this, oldProvider, searchApiKeyInput.text.toString())
        val providers = WebSearchClient.Provider.entries
        val labels = providers.map { it.label }.toTypedArray()
        AlertDialog.Builder(this)
            .setTitle("Search Provider")
            .setSingleChoiceItems(labels, oldProvider.ordinal) { dialog, which ->
                val chosen = providers.getOrNull(which) ?: WebSearchClient.Provider.AUTO
                WebSearchClient.setProvider(this, chosen)
                searchProviderSelector.text = chosen.label
                searchApiKeyInput.setText(WebSearchClient.getKeyForEditing(this, chosen))
                refreshSearchProviderStatus()
                dialog.dismiss()
            }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private fun refreshSearchProviderStatus() {
        if (!::searchTestText.isInitialized) return
        val provider = WebSearchClient.getProvider(this)
        val key = WebSearchClient.getKeyForEditing(this, provider)
        val active = WebSearchClient.activeProviderLabel(this)
        val keyState = if (key.isBlank()) "not set" else "set"
        searchTestText.text = "Selected: ${provider.label}\nActive: $active · Key: $keyState"
    }

    private fun runSearchProviderTest() {
        val provider = WebSearchClient.getProvider(this)
        WebSearchClient.setKeyForEditing(this, provider, searchApiKeyInput.text.toString())
        refreshSearchProviderStatus()
        searchTestText.text = "Testing ${provider.label}…"
        worker.execute {
            val response = WebSearchClient.search(this, "wireless earbuds price India", 5)
            main.post {
                val line = if (response.ok) {
                    val top = response.results.firstOrNull()
                    val topLabel = top?.let { " · top: ${it.title.take(50)} (${it.domain})" }.orEmpty()
                    "Test OK · ${response.provider} · ${response.results.size} result(s)$topLabel"
                } else {
                    "Test failed · ${response.provider}: ${response.error ?: "unknown error"}"
                }
                searchTestText.text = line
                log(line)
                addBubble(LABEL_MADDY, line)
            }
        }
    }

    private fun actionButton(label: String, onClick: () -> Unit): Button =
        Button(this).apply {
            text = label
            isAllCaps = false
            textSize = 13f
            setOnClickListener { onClick() }
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply { bottomMargin = dp(6) }
        }

    private fun buildTabBar(): View {
        val row = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(0, dp(2), 0, dp(6))
        }

        tabReflex = TextView(this).apply {
            text = "Reflex"
            textSize = 12f
            setTypeface(typeface, Typeface.BOLD)
            setPadding(dp(12), dp(6), dp(12), dp(6))
            setOnClickListener { selectTab(chat = false) }
        }
        tabChat = TextView(this).apply {
            text = "Wake Maddy"
            textSize = 12f
            setTypeface(typeface, Typeface.BOLD)
            setPadding(dp(14), dp(6), dp(14), dp(6))
            setOnClickListener { selectTab(chat = true) }
        }

        val tabParams = LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.WRAP_CONTENT,
            ViewGroup.LayoutParams.WRAP_CONTENT,
        ).apply { marginEnd = dp(6) }
        row.addView(tabReflex, tabParams)
        row.addView(tabChat, tabParams)
        styleTabs()
        return row
    }

    private fun selectTab(chat: Boolean) {
        onChatTab = chat
        styleTabs()
        if (::inputView.isInitialized) {
            inputView.hint = if (chat) "Ask Maddy or research a PDF…" else "Tell Maddy what to do…"
        }
        if (chat) {
            agentManager.onChatTabOpened()
        }
    }

    private fun styleTabs() {
        if (!::tabReflex.isInitialized || !::tabChat.isInitialized) return
        val activeColor = getColor(R.color.accent)
        val inactiveColor = getColor(R.color.text_secondary)
        val surface = getColor(R.color.surface)

        listOf(tabReflex to !onChatTab, tabChat to onChatTab).forEach { (tab, active) ->
            val color = if (active) activeColor else inactiveColor
            tab.setTextColor(color)
            tab.background = GradientDrawable().apply {
                setColor(surface)
                cornerRadius = dp(16).toFloat()
                setStroke(dp(1), color)
            }
        }
    }

    /** Appends one labelled bubble ("You · 12:04" / "Maddy · 12:04"). */
    private fun addBubble(who: String, message: String): TextView? {
        if (!::chatContainer.isInitialized) return null
        val isUser = who == LABEL_YOU
        val body = message.trim().ifEmpty { "…" }

        val row = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = if (isUser) Gravity.END else Gravity.START
            setPadding(0, dp(3), 0, dp(3))
        }

        val bubble = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(13), dp(9), dp(13), dp(10))
            background = if (isUser) {
                glassBackground(16, getColor(R.color.bubble_you), getColor(R.color.glass_card), getColor(R.color.accent))
            } else {
                glassBackground(16, getColor(R.color.glass_card_bright), getColor(R.color.bubble_maddy), getColor(R.color.glass_border))
            }
            elevation = dp(1).toFloat()
        }

        bubble.addView(TextView(this).apply {
            text = "$who · ${clock()}"
            setTextColor(if (isUser) getColor(R.color.accent) else getColor(R.color.text_secondary))
            textSize = 10f
            letterSpacing = 0.06f
        })

        val bodyView = TextView(this).apply {
            text = body
            setTextColor(getColor(R.color.text_primary))
            textSize = 15f
            setLineSpacing(0f, 1.15f)
            setTextIsSelectable(true)
            maxWidth = resources.displayMetrics.widthPixels - dp(120)
        }
        bubble.addView(bodyView)

        row.addView(
            bubble,
            LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ),
        )
        chatContainer.addView(row)
        if (isUser) lastUserBubbleText = body
        scrollChatToBottom()
        return bodyView
    }

    private fun scrollChatToBottom() {
        chatScroll.post { chatScroll.fullScroll(View.FOCUS_DOWN) }
    }

    private fun roundedBackground(color: Int): GradientDrawable = GradientDrawable().apply {
        setColor(color)
        cornerRadius = dp(14).toFloat()
    }

    private fun clock(): String =
        SimpleDateFormat("HH:mm", Locale.getDefault()).format(Date())

    // -----------------------------------------------------------------------
    // Tier 2: Lazy-loaded 1B GGUF Agent lifecycle & streaming callbacks.
    // -----------------------------------------------------------------------

    private fun initAgentManager() {
        agentManager = MaddyAgentManager(
            context = this,
            actions = actions,
            listener = object : MaddyAgentManager.Listener {
                override fun onStateChanged(state: MaddyAgentManager.AgentState, detail: String?) {
                    showAgentStatus(state, detail)
                }

                override fun onStreamStart() {
                    updateGenerating(true)
                    streamingBubbleText = addBubble(LABEL_MADDY, "…")
                }

                override fun onStreamToken(delta: String, fullText: String) {
                    val target = streamingBubbleText ?: addBubble(LABEL_MADDY, fullText).also {
                        streamingBubbleText = it
                    }
                    target?.text = fullText
                    pendingShoppingVerdictUi?.invoke(fullText)
                    pendingWebAnswerUi?.invoke(fullText)
                    scrollChatToBottom()
                }

                override fun onStreamComplete(finalText: String) {
                    updateGenerating(false)
                    pendingShoppingVerdictUi = null
                    pendingWebAnswerUi = null
                    val target = streamingBubbleText
                    if (target != null) {
                        target.text = finalText
                        streamingBubbleText = null
                    } else {
                        addBubble(LABEL_MADDY, finalText)
                    }
                    scrollChatToBottom()
                    val spoke = speak(finalText)
                    if (wakeSessionActive) {
                        if (voiceReplyOn && spoke) {
                            awaitingReplySpeech = true
                        } else {
                            finishWakeSession()
                        }
                    }
                }

                override fun onStatusMessage(message: String) {
                    pendingShoppingVerdictUi = null
                    pendingWebAnswerUi = null
                    log(message)
                    addBubble(LABEL_MADDY, message)
                    if (!agentManager.isGenerating() || !MaddyLlmEngine.isLoaded()) {
                        updateGenerating(false)
                        finishWakeSession()
                    }
                }

                override fun onDuplicatesFound(scan: NeedleRouter.DuplicateScan) {
                    addDuplicateCard(scan)
                }

                override fun onPdfMatchesFound(query: String, matches: List<NeedleRouter.PdfMatch>) {
                    addPdfMatchCard(query, matches)
                }

                override fun onHealthScanReady(report: DeviceHealthScanner.HealthReport) {
                    addPhoneHealthCard(report)
                }

                override fun onShoppingResults(result: ShoppingSearchEngine.ShoppingResult) {
                    addShoppingCard(result)
                }

                override fun onWebResults(response: WebSearchClient.SearchResponse) {
                    addWebAnswerCard(response)
                }

                override fun onShoppingVerdict(verdict: String) {
                    pendingShoppingVerdictUi?.invoke(verdict)
                    pendingShoppingVerdictUi = null
                }

                override fun onWebAnswer(answer: String) {
                    pendingWebAnswerUi?.invoke(answer)
                    pendingWebAnswerUi = null
                }

                override fun onToolActivity(label: String?) {
                    updateToolBadge(label)
                }

                override fun onMetricsUpdated(metrics: MaddyLlmEngine.Metrics) {
                    val label = dynamicModelTag(agentManager.activeModelFileName())
                    val line = String.format(
                        Locale.US,
                        "%s Speed · TTFT: %.0f ms (PP %.1f) · Decode: %.1f tok/s (%dt, %d tok, KV %d/%d)",
                        label,
                        metrics.ttftMs,
                        metrics.ppTokPerSec,
                        metrics.tokPerSec,
                        metrics.threads,
                        metrics.tokens,
                        metrics.prefixReused,
                        metrics.prefixReused + metrics.promptEval,
                    )
                    if (::speedTelemetryText.isInitialized) {
                        speedTelemetryText.text = line
                    }
                    refreshActiveModelInfo()
                    Log.d(TAG, line)
                }

                override fun onPromptDebug(
                    prompt: String,
                    rawPromptTokens: Int,
                    generatedTokens: Int,
                    stopReason: String?,
                    promptTokenDebug: String,
                ) {
                    if (!::lastPromptDebugText.isInitialized) return
                    val stop = stopReason?.takeIf { it.isNotBlank() } ?: "-"
                    val preview = promptTokenDebug.takeIf { it.isNotBlank() }?.let {
                        "\n\nTokenized preview:\n$it"
                    }.orEmpty()
                    lastPromptDebugText.text =
                        "Last LLM prompt ($rawPromptTokens raw tok · $generatedTokens gen · stop=$stop):\n$prompt$preview"
                }
            },
        )
        agentManager.setThreads(llmThreads)
    }

    private fun dynamicModelTag(fileName: String?): String {
        if (fileName.isNullOrBlank()) return "1B"
        val match = Regex("(\\d+(?:\\.\\d+)?[bBmM])").find(fileName)
        return match?.groupValues?.get(1)?.uppercase(Locale.US) ?: "1B"
    }

    private fun showAgentStatus(state: MaddyAgentManager.AgentState, detail: String?) {
        if (!::agentDot.isInitialized || !::agentText.isInitialized) return
        val color = when (state) {
            MaddyAgentManager.AgentState.LOADED -> getColor(R.color.accent)
            MaddyAgentManager.AgentState.LOADING -> getColor(R.color.text_primary)
            MaddyAgentManager.AgentState.NO_MODEL -> getColor(R.color.danger)
            MaddyAgentManager.AgentState.IDLE -> getColor(R.color.text_secondary)
        }
        val modelName = if (::agentManager.isInitialized) agentManager.activeModelFileName() else null
        val tag = dynamicModelTag(modelName)
        agentDot.setTextColor(color)
        agentText.setTextColor(color)
        agentText.text = when (state) {
            MaddyAgentManager.AgentState.IDLE -> "$tag Agent · IDLE (~50MB)"
            MaddyAgentManager.AgentState.LOADING -> "LOADING $tag…"
            MaddyAgentManager.AgentState.LOADED -> "$tag LOADED"
            MaddyAgentManager.AgentState.NO_MODEL -> "$tag NO GGUF"
        }
        if (::unloadAgentButton.isInitialized) {
            unloadAgentButton.text = "Unload $tag"
            unloadAgentButton.visibility = when (state) {
                MaddyAgentManager.AgentState.LOADED,
                MaddyAgentManager.AgentState.LOADING -> View.VISIBLE
                else -> View.GONE
            }
        }
        refreshActiveModelInfo()
        if (!detail.isNullOrBlank()) {
            log("$tag Agent: $detail")
        }
    }

    // -----------------------------------------------------------------------
    // Inline tool badge & interactive action cards inside chat.
    // -----------------------------------------------------------------------

    private fun updateToolBadge(label: String?) {
        if (!::chatContainer.isInitialized) return
        val existing = toolBadgeRow
        if (label.isNullOrBlank()) {
            if (existing != null) {
                chatContainer.removeView(existing)
                toolBadgeRow = null
            }
            return
        }

        if (existing != null) {
            val textView = existing.getChildAt(1) as? TextView
            textView?.text = label
            scrollChatToBottom()
            return
        }

        val badge = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(12), dp(7), dp(12), dp(7))
            background = glassBackground(
                18,
                getColor(R.color.accent_soft),
                getColor(R.color.glass_card),
                getColor(R.color.accent),
            )
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply {
                topMargin = dp(4)
                bottomMargin = dp(4)
            }
        }
        badge.addView(TextView(this).apply {
            text = "●"
            textSize = 10f
            setTextColor(getColor(R.color.accent))
            setPadding(0, 0, dp(7), 0)
        })
        badge.addView(TextView(this).apply {
            text = label
            textSize = 12f
            typeface = Typeface.MONOSPACE
            setTextColor(getColor(R.color.text_primary))
        })
        toolBadgeRow = badge
        chatContainer.addView(badge)
        scrollChatToBottom()
    }

    private fun addDuplicateCard(scan: NeedleRouter.DuplicateScan) {
        if (!::chatContainer.isInitialized || !scan.ok || scan.groups.isEmpty()) return

        val extraCount = scan.groups.sumOf { (it.paths.size - 1).coerceAtLeast(0) }
        val reclaimableBytes = scan.groups.sumOf { group ->
            group.size * (group.paths.size - 1).coerceAtLeast(0)
        }
        val folderLabel = File(scan.folder).name.ifBlank { scan.folder }

        val card = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(14), dp(12), dp(14), dp(12))
            background = glassBackground(
                18,
                getColor(R.color.glass_card_bright),
                getColor(R.color.glass_card),
                getColor(R.color.glass_border),
            )
            elevation = dp(2).toFloat()
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply {
                topMargin = dp(6)
                bottomMargin = dp(6)
            }
        }

        card.addView(TextView(this).apply {
            text = "Duplicates in $folderLabel"
            setTextColor(getColor(R.color.text_primary))
            textSize = 15f
            setTypeface(typeface, Typeface.BOLD)
        })
        card.addView(TextView(this).apply {
            text = "${scan.groups.size} group(s) · $extraCount extra copy/copies · ${formatBytes(reclaimableBytes)} reclaimable"
            setTextColor(getColor(R.color.accent))
            textSize = 12f
            setPadding(0, dp(2), 0, dp(8))
        })

        val checkboxes = mutableListOf<Pair<CheckBox, String>>()
        val deleteButton = pillButton("Delete Selected", getColor(R.color.danger)).apply {
            gravity = Gravity.CENTER
            setPadding(dp(14), dp(8), dp(14), dp(8))
        }

        fun refreshDeleteButton() {
            val selectedCount = checkboxes.count { it.first.isChecked }
            deleteButton.isEnabled = selectedCount > 0
            deleteButton.alpha = if (selectedCount > 0) 1f else 0.45f
            deleteButton.text = if (selectedCount > 0) {
                "Delete Selected ($selectedCount)"
            } else {
                "Delete Selected"
            }
        }

        for ((groupIndex, group) in scan.groups.withIndex()) {
            card.addView(TextView(this).apply {
                text = "Group ${groupIndex + 1} · ${formatBytes(group.size)} each"
                setTextColor(getColor(R.color.text_secondary))
                textSize = 11f
                setTypeface(typeface, Typeface.BOLD)
                setPadding(0, dp(6), 0, dp(2))
            })

            for ((copyIndex, path) in group.paths.withIndex()) {
                val relPath = group.relativePaths.getOrNull(copyIndex)
                    ?.takeIf { it.isNotBlank() }
                    ?: path.removePrefix(STORAGE_ROOT_PREFIX)
                val fileName = File(relPath).name.ifBlank { File(path).name }
                val relFolder = File(relPath).parent?.replace('\\', '/') ?: ""

                val itemRow = LinearLayout(this).apply {
                    orientation = LinearLayout.HORIZONTAL
                    gravity = Gravity.CENTER_VERTICAL
                    setPadding(0, dp(2), 0, dp(2))
                }
                val box = CheckBox(this).apply {
                    // Keep index 0 (the smart-sorted original) unchecked and labeled clearly.
                    isChecked = copyIndex > 0
                    setOnCheckedChangeListener { _, _ -> refreshDeleteButton() }
                }
                val labelColumn = LinearLayout(this).apply {
                    orientation = LinearLayout.VERTICAL
                    setPadding(dp(2), 0, 0, 0)
                }
                val titleText = if (copyIndex == 0) {
                    "$fileName  ·  Keep (Original)"
                } else {
                    fileName
                }
                labelColumn.addView(TextView(this).apply {
                    text = titleText
                    textSize = 12.5f
                    setTypeface(typeface, if (copyIndex == 0) Typeface.BOLD else Typeface.NORMAL)
                    setTextColor(
                        getColor(if (copyIndex == 0) R.color.accent else R.color.text_primary),
                    )
                })
                labelColumn.addView(TextView(this).apply {
                    text = if (relFolder.isNotEmpty()) relFolder else relPath
                    textSize = 11f
                    typeface = Typeface.MONOSPACE
                    setTextColor(getColor(R.color.text_secondary))
                })

                itemRow.addView(box)
                itemRow.addView(
                    labelColumn,
                    LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f),
                )
                labelColumn.setOnClickListener { box.isChecked = !box.isChecked }
                checkboxes += box to path
                card.addView(itemRow)
            }
        }

        refreshDeleteButton()

        deleteButton.setOnClickListener {
            val selected = checkboxes.filter { it.first.isChecked }.map { it.second }
            if (selected.isEmpty() || isFinishing || isDestroyed) return@setOnClickListener
            val dialog = AlertDialog.Builder(this)
                .setTitle("Delete ${selected.size} duplicate file(s)?")
                .setMessage("This permanently deletes only the checked copies. Unchecked originals stay untouched.")
                .setPositiveButton("Delete") { _, _ ->
                    deleteButton.isEnabled = false
                    deleteButton.alpha = 0.45f
                    checkboxes.forEach { it.first.isEnabled = false }
                    worker.execute {
                        val report = runCatching { actions.deleteFiles(selected) }
                            .getOrElse { error ->
                                DeviceActions.ActionReport(
                                    ok = false,
                                    log = "delete_files failed: ${error.message}",
                                    message = "Delete failed: ${error.message}",
                                )
                            }
                        main.post {
                            finishWithReply(Outcome(log = report.log, message = report.message))
                        }
                    }
                }
                .setNegativeButton("Cancel", null)
                .create()
            dialog.show()
        }

        val actionRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.END
            setPadding(0, dp(10), 0, 0)
        }
        actionRow.addView(deleteButton)
        card.addView(actionRow)

        chatContainer.addView(card)
        scrollChatToBottom()
    }

    private fun addPhoneHealthCard(report: DeviceHealthScanner.HealthReport) {
        if (!::chatContainer.isInitialized) return

        val card = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(14), dp(12), dp(14), dp(12))
            background = glassBackground(
                18,
                getColor(R.color.glass_card_bright),
                getColor(R.color.glass_card),
                getColor(R.color.glass_border),
            )
            elevation = dp(2).toFloat()
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply {
                topMargin = dp(6)
                bottomMargin = dp(6)
            }
        }

        card.addView(TextView(this).apply {
            text = "Phone Health · Standard Mode"
            setTextColor(getColor(R.color.text_primary))
            textSize = 15f
            setTypeface(typeface, Typeface.BOLD)
        })
        card.addView(TextView(this).apply {
            text = "Live snapshot · No Accessibility · No Shizuku"
            setTextColor(getColor(R.color.text_secondary))
            textSize = 10.5f
            setPadding(0, dp(2), 0, dp(8))
        })

        // RAM section
        val ram = report.ram
        val ramColor = if (ram.lowMemory || ram.usedPct >= 85) {
            getColor(R.color.danger)
        } else {
            getColor(R.color.accent)
        }
        val ramHeader = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        ramHeader.addView(
            TextView(this).apply {
                text = String.format(
                    Locale.US,
                    "RAM  %.1f / %.1f GB (%d%%)",
                    ram.usedMb / 1024.0,
                    ram.totalMb / 1024.0,
                    ram.usedPct,
                )
                setTextColor(getColor(R.color.text_primary))
                textSize = 13f
                setTypeface(typeface, Typeface.BOLD)
            },
            LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f),
        )
        if (ram.lowMemory) {
            ramHeader.addView(TextView(this).apply {
                text = "LOW MEMORY"
                textSize = 9.5f
                setTypeface(typeface, Typeface.BOLD)
                setTextColor(getColor(R.color.danger))
                setPadding(dp(6), dp(2), dp(6), dp(2))
                background = glassBackground(
                    10,
                    getColor(R.color.glass_card_bright),
                    getColor(R.color.glass_card),
                    getColor(R.color.danger),
                )
            })
        }
        card.addView(ramHeader)
        card.addView(ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal).apply {
            max = 100
            progress = ram.usedPct
            progressTintList = ColorStateList.valueOf(ramColor)
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                dp(8),
            ).apply { topMargin = dp(4) }
        })
        card.addView(TextView(this).apply {
            text = "Available ${formatHealthMb(ram.availMb)} · low-memory threshold ${formatHealthMb(ram.thresholdMb)}"
            setTextColor(getColor(R.color.text_secondary))
            textSize = 11f
            setPadding(0, dp(3), 0, 0)
        })

        // Battery section
        card.addView(TextView(this).apply {
            text = "Battery"
            setTextColor(getColor(R.color.text_primary))
            textSize = 13f
            setTypeface(typeface, Typeface.BOLD)
            setPadding(0, dp(10), 0, dp(2))
        })
        val battery = report.battery
        val batteryParts = mutableListOf<String>()
        batteryParts += "${battery.percent}%"
        battery.temperatureC?.let {
            batteryParts += String.format(Locale.US, "%.1f°C", it)
        }
        val current = battery.currentNowMa ?: battery.currentAvgMa
        if (current != null) {
            val direction = when {
                current > 0f -> "charging"
                current < 0f -> "discharging"
                battery.statusLabel == "charging" -> "charging"
                battery.statusLabel == "full" -> "full"
                else -> "idle"
            }
            val averageTag = if (battery.currentNowMa != null) "" else "avg "
            batteryParts += String.format(
                Locale.US,
                "%.0f mA %s%s",
                kotlin.math.abs(current),
                averageTag,
                direction,
            )
        }
        battery.voltageMv?.let {
            batteryParts += String.format(Locale.US, "%.2f V", it / 1000.0)
        }
        batteryParts += battery.healthLabel.replace('_', ' ')
        battery.cycleCount?.let { batteryParts += "$it cycles" }
        card.addView(TextView(this).apply {
            text = batteryParts.joinToString(" · ")
            setTextColor(
                if ((battery.temperatureC ?: 0f) >= 40f) getColor(R.color.danger) else getColor(R.color.text_primary),
            )
            textSize = 12.5f
        })
        if (battery.currentNowMa != null && battery.currentAvgMa != null) {
            card.addView(TextView(this).apply {
                text = String.format(
                    Locale.US,
                    "Avg current %.0f mA · status %s",
                    battery.currentAvgMa,
                    battery.statusLabel.replace('_', ' '),
                )
                setTextColor(getColor(R.color.text_secondary))
                textSize = 11f
                setPadding(0, dp(2), 0, 0)
            })
        }

        // Top active apps section
        card.addView(TextView(this).apply {
            text = "Top Active Apps · last 24h"
            setTextColor(getColor(R.color.text_primary))
            textSize = 13f
            setTypeface(typeface, Typeface.BOLD)
            setPadding(0, dp(10), 0, dp(2))
        })
        if (!report.hasUsageAccess) {
            card.addView(TextView(this).apply {
                text = "Usage Access not granted — RAM and battery still work. Grant it to see top active apps and cache sizes."
                setTextColor(getColor(R.color.text_secondary))
                textSize = 11.5f
                setPadding(0, 0, 0, dp(6))
            })
            val grantButton = pillButton("Grant Usage Access", getColor(R.color.accent)).apply {
                gravity = Gravity.CENTER
                setOnClickListener {
                    if (!DeviceHealthScanner.openUsageAccessSettings(this@MainActivity)) {
                        log("Could not open Usage Access settings.")
                    }
                }
            }
            card.addView(
                grantButton,
                LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                ).apply { bottomMargin = dp(4) },
            )
        } else if (report.topApps.isEmpty()) {
            card.addView(TextView(this).apply {
                text = "No foreground app usage recorded in the last 24 hours."
                setTextColor(getColor(R.color.text_secondary))
                textSize = 11.5f
            })
        } else {
            for (app in report.topApps) {
                val row = LinearLayout(this).apply {
                    orientation = LinearLayout.HORIZONTAL
                    gravity = Gravity.CENTER_VERTICAL
                    setPadding(0, dp(4), 0, dp(4))
                }
                val column = LinearLayout(this).apply {
                    orientation = LinearLayout.VERTICAL
                }
                column.addView(TextView(this).apply {
                    text = app.label
                    setTextColor(getColor(R.color.text_primary))
                    textSize = 12.5f
                    setTypeface(typeface, Typeface.BOLD)
                })
                val cacheText = app.cacheMb?.let {
                    String.format(Locale.US, "%.1f MB", it)
                } ?: "n/a"
                val dataText = app.dataMb?.let {
                    String.format(Locale.US, "%.1f MB", it)
                } ?: "n/a"
                column.addView(TextView(this).apply {
                    text = "${formatForeground(app.foregroundSeconds)} foreground · cache $cacheText · data $dataText"
                    setTextColor(getColor(R.color.text_secondary))
                    textSize = 11f
                })
                row.addView(
                    column,
                    LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f),
                )
                val infoButton = pillButton("App Info", getColor(R.color.text_primary)).apply {
                    setOnClickListener {
                        if (!DeviceHealthScanner.openAppSettings(this@MainActivity, app.packageName)) {
                            log("Could not open App Info for ${app.packageName}.")
                        }
                    }
                }
                row.addView(infoButton)
                card.addView(row)
            }
        }

        card.addView(TextView(this).apply {
            text = DeviceHealthScanner.LIMITS_NOTE
            setTextColor(getColor(R.color.text_secondary))
            textSize = 10.5f
            setPadding(0, dp(8), 0, dp(8))
        })

        val explainButton = pillButton("Explain with Maddy", getColor(R.color.accent)).apply {
            setOnClickListener {
                selectTab(chat = true)
                addBubble(LABEL_YOU, "Explain my phone health")
                agentManager.explainHealthReport(report.json)
            }
        }
        val actionRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.END
        }
        actionRow.addView(explainButton)
        card.addView(actionRow)

        chatContainer.addView(card)
        scrollChatToBottom()
    }

    private fun formatHealthMb(mb: Long): String =
        if (mb >= 1024L) {
            String.format(Locale.US, "%.1f GB", mb / 1024.0)
        } else {
            "$mb MB"
        }

    private fun formatForeground(seconds: Long): String {
        val totalMinutes = seconds / 60L
        val hours = totalMinutes / 60L
        val minutes = totalMinutes % 60L
        return if (hours > 0L) "${hours}h ${minutes}m" else "${minutes}m"
    }

    private fun addPdfMatchCard(query: String, matches: List<NeedleRouter.PdfMatch>) {
        if (!::chatContainer.isInitialized || matches.isEmpty()) return

        val card = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(14), dp(12), dp(14), dp(12))
            background = glassBackground(
                18,
                getColor(R.color.glass_card_bright),
                getColor(R.color.glass_card),
                getColor(R.color.glass_border),
            )
            elevation = dp(2).toFloat()
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply {
                topMargin = dp(6)
                bottomMargin = dp(6)
            }
        }

        card.addView(TextView(this).apply {
            val title = if (query.isBlank()) "PDF Matches" else "PDF Matches · \"$query\""
            text = title
            setTextColor(getColor(R.color.text_primary))
            textSize = 14f
            setTypeface(typeface, Typeface.BOLD)
            setPadding(0, 0, 0, dp(6))
        })

        for (match in matches.take(8)) {
            val chip = LinearLayout(this).apply {
                orientation = LinearLayout.VERTICAL
                setPadding(dp(10), dp(8), dp(10), dp(8))
                background = glassBackground(
                    14,
                    getColor(R.color.surface),
                    getColor(R.color.glass_card),
                    getColor(R.color.glass_border),
                )
                layoutParams = LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                ).apply { bottomMargin = dp(6) }
            }

            chip.addView(TextView(this).apply {
                text = match.filename
                setTextColor(getColor(R.color.text_primary))
                textSize = 13f
                setTypeface(typeface, Typeface.BOLD)
            })
            val folderDisplay = match.relativePath
                .takeIf { it.isNotBlank() }
                ?.let { File(it).parent?.replace('\\', '/') }
                ?.takeIf { it.isNotBlank() }
                ?: match.folder.removePrefix(STORAGE_ROOT_PREFIX)
            if (folderDisplay.isNotBlank()) {
                chip.addView(TextView(this).apply {
                    text = folderDisplay
                    setTextColor(getColor(R.color.text_secondary))
                    textSize = 11f
                    typeface = Typeface.MONOSPACE
                    setPadding(0, dp(1), 0, dp(2))
                })
            }
            if (match.snippet.isNotBlank()) {
                chip.addView(TextView(this).apply {
                    text = match.snippet
                    setTextColor(getColor(R.color.text_secondary))
                    textSize = 11.5f
                    setTypeface(typeface, Typeface.ITALIC)
                    setPadding(0, dp(2), 0, dp(6))
                })
            }

            val buttons = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.END
            }
            val openBtn = pillButton("Open", getColor(R.color.text_primary)).apply {
                layoutParams = LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                ).apply { marginEnd = dp(6) }
                setOnClickListener {
                    worker.execute {
                        val report = actions.openPdfByPath(match.path)
                        main.post {
                            finishWithReply(Outcome(log = report.log, message = report.message))
                        }
                    }
                }
            }
            val shareBtn = pillButton("Share", getColor(R.color.text_primary)).apply {
                layoutParams = LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                ).apply { marginEnd = dp(6) }
                setOnClickListener {
                    worker.execute {
                        val report = actions.sharePdf(match.path)
                        main.post {
                            finishWithReply(Outcome(log = report.log, message = report.message))
                        }
                    }
                }
            }
            val summarizeBtn = pillButton("Summarize", getColor(R.color.accent)).apply {
                setOnClickListener {
                    selectTab(chat = true)
                    val prompt =
                        "Summarize the PDF at exact path \"${match.path}\". Call read_pdf_text with that path first."
                    addBubble(LABEL_YOU, "Summarize ${match.filename}")
                    agentManager.submitPrompt(prompt)
                }
            }
            buttons.addView(openBtn)
            buttons.addView(shareBtn)
            buttons.addView(summarizeBtn)
            chip.addView(buttons)
            card.addView(chip)
        }

        chatContainer.addView(card)
        scrollChatToBottom()
    }

    private fun searchResultCard(): LinearLayout = LinearLayout(this).apply {
        orientation = LinearLayout.VERTICAL
        setPadding(dp(14), dp(12), dp(14), dp(12))
        background = glassBackground(
            18,
            getColor(R.color.glass_card_bright),
            getColor(R.color.glass_card),
            getColor(R.color.glass_border),
        )
        elevation = dp(2).toFloat()
        layoutParams = LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT,
            ViewGroup.LayoutParams.WRAP_CONTENT,
        ).apply {
            topMargin = dp(6)
            bottomMargin = dp(6)
        }
    }

    private fun searchResultChip(): LinearLayout = LinearLayout(this).apply {
        orientation = LinearLayout.VERTICAL
        setPadding(dp(10), dp(8), dp(10), dp(8))
        background = glassBackground(
            14,
            getColor(R.color.surface),
            getColor(R.color.glass_card),
            getColor(R.color.glass_border),
        )
        layoutParams = LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT,
            ViewGroup.LayoutParams.WRAP_CONTENT,
        ).apply { bottomMargin = dp(6) }
    }

    private fun formatInr(value: Int): String = String.format(Locale.US, "%,d", value)

    private fun openUrl(url: String) {
        if (url.isBlank()) return
        val opened = runCatching {
            startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(url)))
        }.isSuccess
        if (!opened) addBubble(LABEL_MADDY, "Couldn't open that link.")
    }

    private fun verdictView(label: String): TextView = TextView(this).apply {
        visibility = View.GONE
        setTextColor(getColor(R.color.accent))
        textSize = 12f
        setTypeface(typeface, Typeface.BOLD)
        setPadding(0, dp(8), 0, 0)
        tag = label
    }

    private fun addShoppingCard(result: ShoppingSearchEngine.ShoppingResult) {
        if (!::chatContainer.isInitialized) return
        val card = searchResultCard()

        card.addView(TextView(this).apply {
            text = if (result.query.isBlank()) "Shopping Compare" else "Shopping Compare · \"${result.query}\""
            setTextColor(getColor(R.color.text_primary))
            textSize = 15f
            setTypeface(typeface, Typeface.BOLD)
        })
        val meta = listOfNotNull(
            result.budgetInr?.let { "Budget under ₹${formatInr(it)}" },
            result.provider.takeIf { it.isNotBlank() && !result.offline },
        ).joinToString(" · ")
        if (meta.isNotEmpty()) {
            card.addView(TextView(this).apply {
                text = meta
                setTextColor(getColor(R.color.text_secondary))
                textSize = 10.5f
                setPadding(0, dp(2), 0, dp(8))
            })
        }

        when {
            result.offline -> card.addView(TextView(this).apply {
                text = "Offline — connect to the internet to compare live prices."
                setTextColor(getColor(R.color.danger))
                textSize = 12.5f
                setPadding(0, dp(4), 0, 0)
            })
            !result.ok || result.items.isEmpty() -> card.addView(TextView(this).apply {
                text = result.error ?: "No matching products found."
                setTextColor(getColor(R.color.text_secondary))
                textSize = 12.5f
                setPadding(0, dp(4), 0, 0)
            })
            else -> for (item in result.items) {
                val chip = searchResultChip()
                val header = LinearLayout(this).apply {
                    orientation = LinearLayout.HORIZONTAL
                    gravity = Gravity.CENTER_VERTICAL
                }
                header.addView(
                    TextView(this).apply {
                        text = "#${item.rank}"
                        setTextColor(getColor(R.color.accent))
                        textSize = 13f
                        setTypeface(typeface, Typeface.BOLD)
                        setPadding(0, 0, dp(8), 0)
                    },
                )
                header.addView(
                    TextView(this).apply {
                        text = item.title
                        setTextColor(getColor(R.color.text_primary))
                        textSize = 13f
                        setTypeface(typeface, Typeface.BOLD)
                    },
                    LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f),
                )
                chip.addView(header)
                val details = buildString {
                    append(item.store)
                    item.priceInr?.let { append(" · ₹${formatInr(it)}") } ?: append(" · check store")
                    item.rating?.let { append(String.format(Locale.US, " · ★%.1f", it)) }
                }
                chip.addView(TextView(this).apply {
                    text = details
                    setTextColor(getColor(R.color.text_primary))
                    textSize = 12f
                    setPadding(0, dp(3), 0, 0)
                })
                if (item.snippet.isNotBlank()) {
                    chip.addView(TextView(this).apply {
                        text = item.snippet
                        setTextColor(getColor(R.color.text_secondary))
                        textSize = 11.5f
                        setTypeface(typeface, Typeface.ITALIC)
                        setPadding(0, dp(3), 0, dp(6))
                    })
                }
                val buttonRow = LinearLayout(this).apply {
                    orientation = LinearLayout.HORIZONTAL
                    gravity = Gravity.END
                }
                buttonRow.addView(pillButton("Open", getColor(R.color.accent)).apply {
                    setOnClickListener { openUrl(item.url) }
                })
                chip.addView(buttonRow)
                card.addView(chip)
            }
        }

        val verdict = verdictView("shopping").apply {
            text = "Maddy"
            setTextColor(getColor(R.color.text_primary))
            textSize = 12.5f
            setTypeface(typeface, Typeface.NORMAL)
        }
        card.addView(verdict)
        pendingShoppingVerdictUi = { text ->
            if (text.isNotBlank()) {
                verdict.visibility = View.VISIBLE
                verdict.text = "Maddy: $text"
            }
        }

        chatContainer.addView(card)
        scrollChatToBottom()
    }

    private fun addWebAnswerCard(response: WebSearchClient.SearchResponse) {
        if (!::chatContainer.isInitialized) return
        val card = searchResultCard()

        card.addView(TextView(this).apply {
            text = if (response.query.isBlank()) "Web Search" else "Web Search · \"${response.query}\""
            setTextColor(getColor(R.color.text_primary))
            textSize = 15f
            setTypeface(typeface, Typeface.BOLD)
        })
        if (response.provider.isNotBlank() && !response.offline) {
            card.addView(TextView(this).apply {
                text = response.provider
                setTextColor(getColor(R.color.text_secondary))
                textSize = 10.5f
                setPadding(0, dp(2), 0, dp(8))
            })
        }

        when {
            response.offline -> card.addView(TextView(this).apply {
                text = "Offline — connect to the internet to search the web."
                setTextColor(getColor(R.color.danger))
                textSize = 12.5f
                setPadding(0, dp(4), 0, 0)
            })
            !response.ok || response.results.isEmpty() -> card.addView(TextView(this).apply {
                text = response.error ?: "No web results found."
                setTextColor(getColor(R.color.text_secondary))
                textSize = 12.5f
                setPadding(0, dp(4), 0, 0)
            })
            else -> for (result in response.results.take(5)) {
                val chip = searchResultChip()
                chip.addView(TextView(this).apply {
                    text = result.title
                    setTextColor(getColor(R.color.text_primary))
                    textSize = 13f
                    setTypeface(typeface, Typeface.BOLD)
                })
                if (result.domain.isNotBlank()) {
                    chip.addView(TextView(this).apply {
                        text = result.domain
                        setTextColor(getColor(R.color.text_secondary))
                        textSize = 10.5f
                        typeface = Typeface.MONOSPACE
                        setPadding(0, dp(1), 0, dp(2))
                    })
                }
                if (result.snippet.isNotBlank()) {
                    chip.addView(TextView(this).apply {
                        text = result.snippet
                        setTextColor(getColor(R.color.text_secondary))
                        textSize = 11.5f
                        setPadding(0, dp(2), 0, dp(6))
                    })
                }
                val buttonRow = LinearLayout(this).apply {
                    orientation = LinearLayout.HORIZONTAL
                    gravity = Gravity.END
                }
                buttonRow.addView(pillButton("Open", getColor(R.color.accent)).apply {
                    setOnClickListener { openUrl(result.url) }
                })
                chip.addView(buttonRow)
                card.addView(chip)
            }
        }

        val verdict = verdictView("web").apply {
            setTextColor(getColor(R.color.text_primary))
            textSize = 12.5f
            setTypeface(typeface, Typeface.NORMAL)
        }
        card.addView(verdict)
        pendingWebAnswerUi = { text ->
            if (text.isNotBlank()) {
                verdict.visibility = View.VISIBLE
                verdict.text = "Maddy: $text"
            }
        }

        chatContainer.addView(card)
        scrollChatToBottom()
    }

    // -----------------------------------------------------------------------
    // Needle 3 initialization and status.
    // -----------------------------------------------------------------------

    private fun initNeedleRouter() {
        worker.execute {
            val result = NeedleRouter.ensureInitialized(this)
            main.post {
                if (result.ok) {
                    showModelStatus(ready = true, label = "Needle 3 · READY")
                    if (hasStorageAccess()) {
                        triggerPdfIndexAndRefreshStats()
                    }
                } else {
                    val detail = result.error ?: "unavailable"
                    showModelStatus(ready = false, label = "Needle 3 · OFFLINE")
                    log("Needle 3: $detail")
                }
            }
        }
    }

    private fun showModelStatus(ready: Boolean, label: String) {
        val color = getColor(if (ready) R.color.accent else R.color.danger)
        modelDot.setTextColor(color)
        modelText.setTextColor(color)
        modelText.text = label
    }

    private fun reportModelStatus() {
        val file = NeedleRouter.getModelFile(this)
        val sizeMb = if (file.isFile) String.format(Locale.US, "%.1f MB", file.length() / 1_000_000.0) else "missing"
        val ready = NeedleRouter.isReady()
        val msg = "Needle 3 ready=$ready · ${file.name} ($sizeMb) @ ${file.absolutePath}"
        log(msg)
        addBubble(LABEL_MADDY, msg)
    }

    // -----------------------------------------------------------------------
    // Text-to-Speech readout.
    // -----------------------------------------------------------------------

    private fun initTts() {
        tts = runCatching { TextToSpeech(this) { status -> onTtsReady(status) } }.getOrNull()
    }

    private fun onTtsReady(status: Int) {
        ttsReady = status == TextToSpeech.SUCCESS
        val engine = tts ?: return
        if (!ttsReady) {
            log("Text-to-speech is unavailable; replies stay on screen.")
            return
        }
        engine.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
            override fun onStart(utteranceId: String?) = Unit

            override fun onDone(utteranceId: String?) = onUtteranceFinished(utteranceId)

            @Suppress("DEPRECATION")
            override fun onError(utteranceId: String?) = onUtteranceFinished(utteranceId)
        })
        val result = runCatching { engine.setLanguage(Locale.getDefault()) }
            .getOrDefault(TextToSpeech.LANG_NOT_SUPPORTED)
        if (result == TextToSpeech.LANG_MISSING_DATA || result == TextToSpeech.LANG_NOT_SUPPORTED) {
            runCatching { engine.setLanguage(Locale.US) }
        }
        if (!voiceReplyOn) runCatching { engine.stop() }
    }

    private fun speak(reply: String): Boolean {
        if (!voiceReplyOn || !ttsReady) return false
        val text = MaddyAgentManager.sanitizeOutput(reply)
        if (text.isEmpty()) return false
        val engine = tts ?: return false
        val utteranceId = "$UTTERANCE_ID-${++utteranceCounter}"
        val result = try {
            engine.speak(text, TextToSpeech.QUEUE_FLUSH, null, utteranceId)
        } catch (e: Exception) {
            Log.w(TAG, "TTS failed: ${e.message}")
            TextToSpeech.ERROR
        }
        if (result == TextToSpeech.SUCCESS) {
            expectedReplyUtteranceId = utteranceId
            return true
        }
        Log.w(TAG, "TTS speak failed with code $result")
        return false
    }

    private fun onUtteranceFinished(utteranceId: String?) {
        main.post {
            if (!awaitingReplySpeech) return@post
            val expected = expectedReplyUtteranceId
            if (expected != null && utteranceId != null && utteranceId != expected) return@post
            finishWakeSession()
        }
    }

    private fun stopSpeaking() {
        runCatching { tts?.stop() }
    }

    private fun toggleVoiceReply() {
        voiceReplyOn = !voiceReplyOn
        prefs.edit().putBoolean(KEY_VOICE_REPLY, voiceReplyOn).apply()
        styleVoiceChip()
        if (voiceReplyOn) {
            speak("Voice reply on.")
        } else {
            stopSpeaking()
        }
    }

    private fun styleVoiceChip() = styleChip(voiceChip, voiceReplyOn, "TTS")

    private fun styleWakeChip() = styleChip(wakeChip, wakeWordOn, "Wake Word")

    private fun styleChip(chip: TextView, on: Boolean, label: String) {
        val color = getColor(if (on) R.color.accent else R.color.text_secondary)
        chip.text = "$label: ${if (on) "ON" else "OFF"}"
        chip.setTextColor(color)
        chip.background = glassBackground(20, getColor(R.color.glass_card_bright), getColor(R.color.glass_card), color)
    }

    // -----------------------------------------------------------------------
    // "Hey Maddy" wake-word toggle (service lifecycle + return to sleep).
    // -----------------------------------------------------------------------

    private fun showWakeStatus(status: String, persist: Boolean = true) {
        if (::wakeStatusText.isInitialized) wakeStatusText.text = status
        if (persist && ::prefs.isInitialized) {
            prefs.edit().putString(WakeWordService.KEY_WAKE_STATUS, status).apply()
        }
    }

    private fun refreshWakeStatusFromPrefs() {
        val saved = prefs.getString(WakeWordService.KEY_WAKE_STATUS, null)
        if (!saved.isNullOrBlank() && ::wakeStatusText.isInitialized) {
            wakeStatusText.text = saved
        }
    }

    private fun showWakeDebug(text: String) {
        if (::wakeDebugText.isInitialized) wakeDebugText.text = text
    }

    private fun refreshWakeDebugFromPrefs() {
        val saved = prefs.getString(WakeWordService.KEY_WAKE_DEBUG_TEXT, null)
        if (!saved.isNullOrBlank()) showWakeDebug(saved)
    }

    @SuppressLint("UnspecifiedRegisterReceiverFlag")
    private fun registerWakeStatusReceiver() {
        val filter = IntentFilter(WakeWordService.ACTION_WAKE_STATUS)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            registerReceiver(wakeStatusReceiver, filter, Context.RECEIVER_NOT_EXPORTED)
        } else {
            @Suppress("DEPRECATION")
            registerReceiver(wakeStatusReceiver, filter)
        }
    }

    @SuppressLint("UnspecifiedRegisterReceiverFlag")
    private fun registerWakeDebugReceiver() {
        val filter = IntentFilter(WakeWordService.ACTION_WAKE_DEBUG)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            registerReceiver(wakeDebugReceiver, filter, Context.RECEIVER_NOT_EXPORTED)
        } else {
            @Suppress("DEPRECATION")
            registerReceiver(wakeDebugReceiver, filter)
        }
    }

    private fun toggleWakeWord() {
        if (wakeWordOn) {
            setWakeWordEnabled(false)
            stopWakeWordService()
            showWakeStatus("Wake: off")
            log("Wake word OFF.")
            return
        }

        val missing = mutableListOf<String>()
        if (!hasPermission(Manifest.permission.RECORD_AUDIO)) {
            missing += Manifest.permission.RECORD_AUDIO
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
            !hasPermission(Manifest.permission.POST_NOTIFICATIONS)
        ) {
            missing += Manifest.permission.POST_NOTIFICATIONS
        }

        if (missing.isEmpty()) {
            setWakeWordEnabled(true)
            startWakeWordService()
        } else {
            pendingWakeWordStart = true
            requestPermissions(missing.toTypedArray(), REQUEST_WAKE_WORD)
            log("Allow microphone access (and notifications) to use the wake word.")
        }
    }

    private fun setWakeWordEnabled(on: Boolean) {
        wakeWordOn = on
        prefs.edit().putBoolean(KEY_WAKE_WORD, on).apply()
        if (::wakeChip.isInitialized) styleWakeChip()
    }

    private fun startWakeWordService() {
        val intent = Intent(this, WakeWordService::class.java)
            .setAction(WakeWordService.ACTION_START_WAKE_WORD)
        val started = runCatching { startForegroundService(intent) }
        if (started.isSuccess) {
            showWakeStatus("Wake: model loading")
            log("Wake word ON — say \"Hey Maddy\".")
        } else {
            val error = started.exceptionOrNull()
            Log.w(TAG, "WakeWordService failed to start: ${error?.message}")
            showWakeStatus("Wake: failed — ${error?.message ?: error?.toString() ?: "service start failed"}")
            setWakeWordEnabled(false)
            log("Wake word could not start.")
        }
    }

    private fun stopWakeWordService() {
        pendingWakeWordStart = false
        wakeSessionActive = false
        awaitingReplySpeech = false
        expectedReplyUtteranceId = null
        runCatching { stopService(Intent(this, WakeWordService::class.java)) }
            .onFailure { Log.w(TAG, "Stop WakeWordService failed: ${it.message}") }
    }

    private fun handleAutoListenIntent(intent: Intent?) {
        if (intent?.getBooleanExtra(WakeWordService.EXTRA_AUTO_LISTEN, false) != true) return
        intent.removeExtra(WakeWordService.EXTRA_AUTO_LISTEN)
        if (resumed) {
            autoListenFromWake()
        } else {
            pendingAutoListen = true
        }
    }

    private fun autoListenFromWake() {
        wakeSessionActive = true
        awaitingReplySpeech = false
        expectedReplyUtteranceId = null
        stopSpeaking()
        if (listening) stopListening()
        if (!hasPermission(Manifest.permission.RECORD_AUDIO)) {
            requestPermissions(arrayOf(Manifest.permission.RECORD_AUDIO), REQUEST_AUDIO)
            log("Microphone access needed for the wake command.")
            return
        }
        startListening()
    }

    private fun finishWakeSession() {
        if (!wakeSessionActive) return
        wakeSessionActive = false
        awaitingReplySpeech = false
        expectedReplyUtteranceId = null
        resumeWakeWordIfEnabled()
    }

    private fun resumeWakeWordIfEnabled() {
        if (!wakeWordOn) return
        val intent = Intent(WakeWordService.ACTION_RESUME_WAKE_WORD).setPackage(packageName)
        runCatching { applicationContext.sendBroadcast(intent) }
            .onFailure { Log.w(TAG, "Resume wake word failed: ${it.message}") }
        Log.d(TAG, "Wake-word resume sent; returning to sleep.")
    }

    // -----------------------------------------------------------------------
    // SpeechRecognizer mic input.
    // -----------------------------------------------------------------------

    private fun onMicTapped() {
        awaitingReplySpeech = false
        expectedReplyUtteranceId = null
        stopSpeaking()
        if (listening) {
            stopListening()
            finishWakeSession()
            return
        }
        if (!hasPermission(Manifest.permission.RECORD_AUDIO)) {
            requestPermissions(arrayOf(Manifest.permission.RECORD_AUDIO), REQUEST_AUDIO)
            log("Allow microphone access, then tap the mic again.")
            return
        }
        startListening()
    }

    private fun startListening() {
        if (!SpeechRecognizer.isRecognitionAvailable(this)) {
            log("Speech recognition is not available on this device.")
            addBubble(LABEL_MADDY, "Voice input is not available here — you can still type.")
            finishWakeSession()
            return
        }
        val engine = recognizer ?: createRecognizer()
        if (engine == null) {
            log("Speech recognizer could not start.")
            finishWakeSession()
            return
        }

        val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
            putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
            putExtra(RecognizerIntent.EXTRA_LANGUAGE, Locale.getDefault().toLanguageTag())
            putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true)
            putExtra(RecognizerIntent.EXTRA_MAX_RESULTS, 1)
            putExtra(RecognizerIntent.EXTRA_CALLING_PACKAGE, packageName)
            putExtra(RecognizerIntent.EXTRA_PREFER_OFFLINE, true)
        }

        val started = runCatching { engine.startListening(intent) }.isSuccess
        if (!started) {
            releaseRecognizer()
            setListening(false)
            log("Voice input failed to start.")
            finishWakeSession()
            return
        }
        setListening(true)
        main.removeCallbacks(listenTimeout)
        main.postDelayed(listenTimeout, LISTEN_TIMEOUT_MS)
        log("Listening…")
    }

    private fun createRecognizer(): SpeechRecognizer? {
        val created = runCatching { SpeechRecognizer.createSpeechRecognizer(this) }.getOrNull()
            ?: return null
        created.setRecognitionListener(recognitionListener)
        recognizer = created
        return created
    }

    private fun stopListening() {
        releaseRecognizer()
        setListening(false)
    }

    private fun releaseRecognizer() {
        val old = recognizer ?: return
        recognizer = null
        runCatching { old.setRecognitionListener(null) }
        runCatching { old.cancel() }
        runCatching { old.destroy() }
    }

    private fun setListening(active: Boolean) {
        listening = active
        if (!active) main.removeCallbacks(listenTimeout)
        if (!::micButton.isInitialized) return
        micButton.text = if (active) MIC_LISTENING else MIC_IDLE
        micButton.setTextColor(getColor(if (active) R.color.accent else R.color.text_primary))
    }

    private val listenTimeout = Runnable {
        if (listening) {
            releaseRecognizer()
            setListening(false)
            log("Voice input timed out.")
            finishWakeSession()
        }
    }

    private val recognitionListener = object : RecognitionListener {
        override fun onReadyForSpeech(params: Bundle?) = setListening(true)
        override fun onBeginningOfSpeech() = Unit
        override fun onRmsChanged(rmsdB: Float) = Unit
        override fun onBufferReceived(buffer: ByteArray?) = Unit
        override fun onEndOfSpeech() = setListening(false)

        override fun onError(error: Int) {
            setListening(false)
            releaseRecognizer()
            val reason = speechError(error)
            log("Voice input: $reason")
            addBubble(LABEL_MADDY, "I didn't catch that ($reason). Try again or type it.")
            finishWakeSession()
        }

        override fun onPartialResults(partialResults: Bundle?) {
            val partial = firstResult(partialResults)
            if (partial.isNotEmpty()) {
                inputView.setText(partial)
                inputView.setSelection(inputView.text.length)
            }
        }

        override fun onResults(results: Bundle?) {
            setListening(false)
            val text = firstResult(results)
            if (text.isEmpty()) {
                log("Voice input returned nothing.")
                finishWakeSession()
                return
            }
            inputView.setText(text)
            inputView.setSelection(text.length)
            runInput(text)
        }

        override fun onEvent(eventType: Int, params: Bundle?) = Unit
    }

    private fun firstResult(bundle: Bundle?): String =
        bundle?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)
            ?.firstOrNull()
            ?.trim()
            .orEmpty()

    private fun speechError(error: Int): String = when (error) {
        SpeechRecognizer.ERROR_AUDIO -> "audio problem"
        SpeechRecognizer.ERROR_CLIENT -> "stalled"
        SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS -> "microphone blocked"
        SpeechRecognizer.ERROR_NETWORK -> "network error"
        SpeechRecognizer.ERROR_NETWORK_TIMEOUT -> "network timeout"
        SpeechRecognizer.ERROR_NO_MATCH -> "no match"
        SpeechRecognizer.ERROR_RECOGNIZER_BUSY -> "recognizer busy"
        SpeechRecognizer.ERROR_SERVER -> "service error"
        SpeechRecognizer.ERROR_SPEECH_TIMEOUT -> "no speech"
        else -> "unknown error"
    }

    private fun hasPermission(permission: String): Boolean =
        checkSelfPermission(permission) == PackageManager.PERMISSION_GRANTED

    override fun onRequestPermissionsResult(
        requestCode: Int,
        permissions: Array<out String>,
        grantResults: IntArray,
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        val granted = grantResults.isNotEmpty() &&
            grantResults[0] == PackageManager.PERMISSION_GRANTED

        when (requestCode) {
            REQUEST_AUDIO -> {
                if (granted) {
                    startListening()
                } else {
                    log("Microphone permission denied.")
                    addBubble(LABEL_MADDY, "I need microphone access for voice input. The keyboard still works.")
                    finishWakeSession()
                }
            }
            REQUEST_WAKE_WORD -> {
                val wantStart = pendingWakeWordStart
                pendingWakeWordStart = false
                if (!wantStart) return

                val byPermission = mutableMapOf<String, Boolean>()
                for (index in permissions.indices) {
                    if (index < grantResults.size) {
                        byPermission[permissions[index]] =
                            grantResults[index] == PackageManager.PERMISSION_GRANTED
                    }
                }
                val micGranted = byPermission[Manifest.permission.RECORD_AUDIO]
                    ?: hasPermission(Manifest.permission.RECORD_AUDIO)
                val notificationsGranted =
                    Build.VERSION.SDK_INT < Build.VERSION_CODES.TIRAMISU ||
                        (byPermission[Manifest.permission.POST_NOTIFICATIONS]
                            ?: hasPermission(Manifest.permission.POST_NOTIFICATIONS))

                if (micGranted) {
                    if (!notificationsGranted) {
                        log("Notifications denied; the wake-word status notification may be hidden.")
                    }
                    setWakeWordEnabled(true)
                    startWakeWordService()
                } else {
                    setWakeWordEnabled(false)
                    log("Microphone permission denied; wake word stays OFF.")
                    addBubble(LABEL_MADDY, "I need microphone access to hear \"Hey Maddy\".")
                }
            }
            REQUEST_STORAGE -> {
                storageAccessGranted = hasStorageAccess()
                if (storageAccessGranted) {
                    log("Storage access granted.")
                } else {
                    log("Storage access denied.")
                    addBubble(LABEL_MADDY, "All files access is needed for file tools.")
                }
            }
            REQUEST_BLUETOOTH -> {
                log(if (granted) "Bluetooth permission granted." else "Bluetooth permission denied.")
            }
            REQUEST_NOTIFICATIONS -> {
                log(
                    if (granted) {
                        "Notifications granted — reminders will alert with sound and vibration."
                    } else {
                        "Notifications denied — reminders are saved, but alerts stay hidden."
                    },
                )
            }
        }
    }

    // -----------------------------------------------------------------------
    // Text -> Needle 3 router -> confidence gate -> tool execution.
    // -----------------------------------------------------------------------

    private fun sendInput() {
        runInput(inputView.text.toString())
    }

    /** Single pipeline for typed and dictated commands. */
    private fun runInput(raw: String) {
        val text = raw.trim()
        if (text.isEmpty()) return
        inputView.setText("")
        addBubble(LABEL_YOU, text)

        // Complete a pending alarm/reminder time slot directly without calling Needle 3 or 1.2B.
        val slot = pendingTimeSlot
        if (slot != null) {
            val clock = NeedleRouter.parseClockTime(text)
            val delay = if (slot.isReminder) NeedleRouter.parseDelayMinutes(text) else null
            if (clock != null || delay != null) {
                pendingTimeSlot = null
                worker.execute {
                    val outcome = if (slot.isReminder) {
                        val title = slot.savedTitle.ifBlank { "Reminder" }
                        val report = if (delay != null) {
                            actions.addReminder(title, delayMinutes = delay, timeHhmm = null)
                        } else {
                            val hhmm = String.format(Locale.US, "%02d:%02d", clock!!.hour, clock.minute)
                            actions.addReminder(title, delayMinutes = null, timeHhmm = hhmm)
                        }
                        Outcome(log = "${report.log} [slot]", message = report.message)
                    } else {
                        val report = actions.setAlarm(clock!!.hour, clock.minute, slot.savedTitle)
                        Outcome(log = "${report.log} [slot]", message = report.message)
                    }
                    main.post { finishWithReply(outcome) }
                }
                return
            } else {
                // User moved on to a different command; drop the pending slot.
                pendingTimeSlot = null
            }
        }

        // Phone health / battery / RAM phrases run the deterministic pre-router
        // first even on the chat tab so the card renders at ~50 MB RAM without
        // waking the 1.2B model (unless the user explicitly asked "explain").
        val healthPreRoute = NeedleRouter.matchDeviceHealthPreRoute(text)
        if (healthPreRoute != null) {
            worker.execute { main.post { handleRouteResult(healthPreRoute) } }
            return
        }

        if (onChatTab) {
            agentManager.submitPrompt(text)
            return
        }

        worker.execute {
            // Fast deterministic pre-router runs BEFORE Needle 3 so alarms,
            // reminders, notes, and certificate/PDF lookups execute in <100 ms
            // at ~50 MB RAM without ever waking the 1B GGUF model.
            NeedleRouter.matchFastPreRoute(text)?.let { preRouted ->
                main.post { handleRouteResult(preRouted) }
                return@execute
            }

            if (!NeedleRouter.isReady()) {
                val init = NeedleRouter.ensureInitialized(this)
                main.post {
                    if (init.ok) {
                        showModelStatus(ready = true, label = "Needle 3 · READY")
                    } else {
                        showModelStatus(ready = false, label = "Needle 3 · OFFLINE")
                    }
                }
                if (!init.ok) {
                    val msg = "Needle 3 unavailable: ${init.error ?: "init failed"}"
                    main.post { finishWithReply(Outcome(log = msg, message = msg)) }
                    return@execute
                }
            }

            val result = NeedleRouter.route(text)
            main.post { handleRouteResult(result) }
        }
    }

    private fun handleRouteResult(result: NeedleRouter.RouteResult) {
        if (!result.success) {
            val detail = result.error ?: "Needle 3 failed."
            finishWithReply(Outcome(log = detail, message = detail))
            return
        }

        val scoreText = String.format(Locale.US, "%.2f", result.confidence)
        val firstCall = result.toolCalls.firstOrNull()

        when {
            result.decision == NeedleRouter.GateDecision.NO_MATCH || firstCall == null -> {
                val logLine = if (firstCall != null) {
                    "Needle 3 · ${firstCall.name} ($scoreText) -> no_match"
                } else {
                    "Needle 3 · empty ($scoreText) -> no_match"
                }
                finishWithReply(
                    Outcome(
                        log = logLine,
                        message = NO_MATCH_MESSAGE,
                        toast = NO_MATCH_MESSAGE,
                    ),
                )
            }
            result.decision == NeedleRouter.GateDecision.CONFIRM -> {
                val summary = NeedleRouter.formatCall(firstCall)
                val logLine = "Needle 3 · $summary ($scoreText) -> confirm"
                log(logLine)
                addBubble(LABEL_MADDY, "Confirm ($scoreText): run $summary?")
                showConfirmDialog(firstCall, result.confidence)
            }
            else -> {
                val summary = NeedleRouter.formatCall(firstCall)
                log("Needle 3 · $summary ($scoreText) -> execute")
                executeToolCall(firstCall, result.confidence)
            }
        }
    }

    private fun showConfirmDialog(call: NeedleRouter.ToolCall, confidence: Double) {
        if (isFinishing || isDestroyed) {
            finishWakeSession()
            return
        }
        val summary = NeedleRouter.formatCall(call)
        val percent = (confidence * 100.0).toInt()
        confirmDialog?.dismiss()
        var handled = false
        val dialog = AlertDialog.Builder(this)
            .setTitle("Confirm action ($percent% confidence)")
            .setMessage("Run $summary?")
            .setPositiveButton("Run") { _, _ ->
                handled = true
                executeToolCall(call, confidence)
            }
            .setNegativeButton("Cancel") { _, _ ->
                handled = true
                finishWithReply(Outcome(log = "Cancelled $summary.", message = "Cancelled."))
            }
            .setOnDismissListener {
                confirmDialog = null
                if (!handled) finishWakeSession()
            }
            .create()
        confirmDialog = dialog
        dialog.show()
    }

    private fun executeToolCall(call: NeedleRouter.ToolCall, confidence: Double) {
        val scoreText = String.format(Locale.US, "%.2f", confidence)
        val btState = call.arguments.optString("state").trim().lowercase(Locale.US)
        if (call.name == "set_bluetooth" && btState != "off" &&
            Build.VERSION.SDK_INT >= Build.VERSION_CODES.S &&
            !hasPermission(Manifest.permission.BLUETOOTH_CONNECT)
        ) {
            requestPermissions(arrayOf(Manifest.permission.BLUETOOTH_CONNECT), REQUEST_BLUETOOTH)
            finishWithReply(
                Outcome(
                    log = "${call.name} [$scoreText]: BLUETOOTH_CONNECT required",
                    message = "Allow the Bluetooth permission, then try again.",
                ),
            )
            return
        }
        worker.execute {
            val outcome = runCatching { dispatchTool(call, scoreText) }
                .getOrElse { error ->
                    Outcome(
                        log = "${call.name} [$scoreText] failed: ${error.message}",
                        message = "Action failed: ${error.message}",
                    )
                }
            main.post { finishWithReply(outcome) }
        }
    }

    private fun dispatchTool(call: NeedleRouter.ToolCall, scoreText: String): Outcome =
        when (call.name) {
            "open_app" -> {
                val appName = call.arguments.optString("app_name").trim()
                val launch = actions.resolveAndLaunch(appName)
                if (launch.launched) {
                    val label = launch.label?.takeIf { it.isNotBlank() } ?: appName
                    Outcome(
                        log = "${call.name}($appName) [$scoreText] -> ${launch.packageName}",
                        message = "Opening $label.",
                    )
                } else {
                    Outcome(
                        log = "${call.name}($appName) [$scoreText] -> false",
                        message = "I couldn't find an app named \"$appName\".",
                    )
                }
            }
            "open_settings" -> {
                val section = call.arguments.optString("section").trim()
                val action = call.arguments.optString("action", "open").ifBlank { "open" }
                val result = actions.openSettings(section, action)
                Outcome(
                    log = "${call.name}($section, action=$action) [$scoreText] -> ${result.method}: ${result.message}",
                    message = result.message,
                )
            }
            "set_wifi" -> {
                val state = call.arguments.optString("state", "on").trim().ifBlank { "on" }
                val result = actions.setWifi(state)
                Outcome(
                    log = "${call.name}($state) [$scoreText] -> ${result.method}: ${result.message}",
                    message = result.message,
                )
            }
            "set_bluetooth" -> {
                val state = call.arguments.optString("state", "on").trim().ifBlank { "on" }
                val result = actions.setBluetooth(state)
                Outcome(
                    log = "${call.name}($state) [$scoreText] -> ${result.method}: ${result.message}",
                    message = result.message,
                )
            }
            "find_duplicates" -> {
                val folder = call.arguments.optString("folder", "all").trim().ifBlank { "all" }
                val search = actions.findDuplicates(folder)
                Outcome(
                    log = "${call.name}($folder) [$scoreText] -> ${search.report.log}",
                    message = search.report.message,
                    duplicateScan = search.scan,
                )
            }
            "search_pdfs" -> {
                val query = call.arguments.optString("query").trim()
                val action = call.arguments.optString("action", "find").trim().lowercase(Locale.US)
                val search = actions.searchPdfs(query)
                if (action == "share" && search.matches.isNotEmpty()) {
                    val top = search.matches.first()
                    val shareReport = actions.sharePdf(top.path)
                    Outcome(
                        log = "${call.name}($query, action=share) [$scoreText] -> ${shareReport.log}",
                        message = shareReport.message,
                        pdfQuery = query,
                        pdfMatches = search.matches,
                    )
                } else {
                    Outcome(
                        log = "${call.name}($query, action=$action) [$scoreText] -> ${search.report.log}",
                        message = search.report.message,
                        pdfQuery = query,
                        pdfMatches = search.matches,
                    )
                }
            }
            "ask_alarm_time" -> {
                val prompt = call.arguments.optString("prompt", lastUserBubbleText.orEmpty())
                pendingTimeSlot = PendingTimeSlot(isReminder = false, originalPrompt = prompt)
                Outcome(
                    log = "ask_alarm_time [$scoreText] -> awaiting user time",
                    message = "What time should I set the alarm for?",
                )
            }
            "ask_reminder_time" -> {
                val prompt = call.arguments.optString("prompt", lastUserBubbleText.orEmpty())
                val rawTitle = call.arguments.optString("title", "")
                val safeTitle = NeedleRouter.sanitizeAlarmLabel(rawTitle, prompt)
                pendingTimeSlot = PendingTimeSlot(isReminder = true, originalPrompt = prompt, savedTitle = safeTitle)
                Outcome(
                    log = "ask_reminder_time [$scoreText] -> awaiting user time",
                    message = "What time should I set the reminder for?",
                )
            }
            "set_alarm" -> {
                val rawPrompt = lastUserBubbleText.orEmpty()
                if (!NeedleRouter.hasTimeExpression(rawPrompt)) {
                    pendingTimeSlot = PendingTimeSlot(isReminder = false, originalPrompt = rawPrompt)
                    Outcome(
                        log = "set_alarm blocked [$scoreText]: missing time in user prompt",
                        message = "What time should I set the alarm for?",
                    )
                } else {
                    val hour = call.arguments.optInt("hour", -1)
                    val minute = call.arguments.optInt("minute", 0)
                    val rawLabel = call.arguments.optString("label", "")
                    val safeLabel = NeedleRouter.sanitizeAlarmLabel(rawLabel, rawPrompt)
                    val result = actions.setAlarm(hour, minute, safeLabel)
                    Outcome(log = "${result.log} [$scoreText]", message = result.message)
                }
            }
            "add_reminder" -> {
                val rawPrompt = lastUserBubbleText.orEmpty()
                if (!NeedleRouter.hasTimeExpression(rawPrompt)) {
                    pendingTimeSlot = PendingTimeSlot(isReminder = true, originalPrompt = rawPrompt)
                    Outcome(
                        log = "add_reminder blocked [$scoreText]: missing time in user prompt",
                        message = "What time should I set the reminder for?",
                    )
                } else {
                    val rawTitle = call.arguments.optString("title", "Reminder")
                    val safeTitle = NeedleRouter.sanitizeAlarmLabel(rawTitle, rawPrompt).ifBlank { "Reminder" }
                    val delay = if (call.arguments.has("delay_minutes") && !call.arguments.isNull("delay_minutes")) {
                        call.arguments.optInt("delay_minutes").takeIf { it > 0 }
                    } else {
                        null
                    }
                    val hhmm = call.arguments.optString("time_hhmm").takeIf { it.isNotBlank() }
                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
                        !hasPermission(Manifest.permission.POST_NOTIFICATIONS)
                    ) {
                        main.post {
                            requestPermissions(
                                arrayOf(Manifest.permission.POST_NOTIFICATIONS),
                                REQUEST_NOTIFICATIONS,
                            )
                        }
                    }
                    val result = actions.addReminder(safeTitle, delay, hhmm)
                    Outcome(log = "${result.log} [$scoreText]", message = result.message)
                }
            }
            "list_reminders" -> {
                val result = actions.listReminders()
                Outcome(log = "${result.log} [$scoreText]", message = result.message)
            }
            "save_note" -> {
                val title = call.arguments.optString("title", "")
                val body = call.arguments.optString("body", "")
                val result = actions.saveNote(title, body)
                Outcome(log = "${result.log} [$scoreText]", message = result.message)
            }
            "search_notes" -> {
                val query = call.arguments.optString("query", "")
                val result = actions.searchNotes(query)
                Outcome(log = "${result.log} [$scoreText]", message = result.message)
            }
            "list_notes" -> {
                val limit = call.arguments.optInt("limit", 10)
                val result = actions.listNotes(limit)
                Outcome(log = "${result.log} [$scoreText]", message = result.message)
            }
            "scan_device_health" -> {
                val report = DeviceHealthScanner.scan(this)
                val explain = call.arguments.optBoolean("explain", false)
                Outcome(
                    log = "scan_device_health [$scoreText] -> ${report.ram.usedPct}% RAM, " +
                        "${report.battery.percent}% battery, ${report.topApps.size} top app(s)",
                    message = null,
                    healthReport = report,
                    explainHealth = explain,
                    deferWakeFinish = explain,
                )
            }
            "web_search" -> {
                val query = call.arguments.optString("query").trim()
                if (WebSearchClient.isOnline(this)) agentManager.preload()
                val response = WebSearchClient.search(this, query, 6)
                val okWithResults = response.ok && response.results.isNotEmpty()
                val logLine = if (okWithResults) {
                    "web_search($query) [$scoreText] -> ${response.results.size} result(s) via ${response.provider}"
                } else {
                    "web_search($query) [$scoreText] -> ${response.error ?: "no results"}"
                }
                Outcome(
                    log = logLine,
                    message = when {
                        response.offline -> "You're offline. Connect to the internet to search the web."
                        !okWithResults -> "Web search failed: ${response.error ?: "no results"}"
                        else -> null
                    },
                    webResult = response,
                    deferWakeFinish = okWithResults,
                )
            }
            "shop_search" -> {
                val query = call.arguments.optString("query").trim()
                val maxPrice = call.arguments.optString("max_price_inr").replace(",", "").trim().toIntOrNull()
                    ?.takeIf { it > 0 }
                if (WebSearchClient.isOnline(this)) agentManager.preload()
                val result = ShoppingSearchEngine.search(this, query, maxPrice)
                val okWithItems = result.ok && result.items.isNotEmpty()
                val logLine = if (okWithItems) {
                    "shop_search($query, budget=${maxPrice ?: "-"}) [$scoreText] -> ${result.items.size} item(s) via ${result.provider}"
                } else {
                    "shop_search($query, budget=${maxPrice ?: "-"}) [$scoreText] -> ${result.error ?: "no items"}"
                }
                Outcome(
                    log = logLine,
                    message = when {
                        result.offline -> "You're offline. Connect to the internet to compare live prices."
                        !okWithItems -> "Shopping search failed: ${result.error ?: "no matching products found"}"
                        else -> null
                    },
                    shoppingResult = result,
                    deferWakeFinish = okWithItems,
                )
            }
            "wake_maddy_agent" -> {
                val prompt = call.arguments.optString("prompt").trim()
                main.post {
                    selectTab(chat = true)
                    agentManager.submitPrompt(prompt)
                }
                Outcome(
                    log = "${call.name}($prompt) [$scoreText] -> waking 1B agent",
                    message = null,
                    deferWakeFinish = true,
                )
            }
            else -> Outcome(
                log = "unknown tool ${call.name} [$scoreText]",
                message = NO_MATCH_MESSAGE,
                toast = NO_MATCH_MESSAGE,
            )
        }

    private fun finishWithReply(outcome: Outcome) {
        if (outcome.log.isNotEmpty()) log(outcome.log)
        outcome.toast?.let { Toast.makeText(this, it, Toast.LENGTH_SHORT).show() }
        val message = outcome.message?.takeIf { it.isNotBlank() }
        var spoke = false
        if (message != null) {
            addBubble(LABEL_MADDY, message)
            spoke = speak(message)
        }
        val scan = outcome.duplicateScan
        if (scan != null && scan.ok && scan.groups.isNotEmpty()) {
            addDuplicateCard(scan)
        }
        if (outcome.pdfMatches.isNotEmpty()) {
            addPdfMatchCard(outcome.pdfQuery.orEmpty(), outcome.pdfMatches)
        }
        val healthReport = outcome.healthReport
        if (healthReport != null) {
            addPhoneHealthCard(healthReport)
            if (outcome.explainHealth) {
                selectTab(chat = true)
                addBubble(LABEL_YOU, "Explain my phone health")
                agentManager.explainHealthReport(healthReport.json)
            }
        }
        outcome.webResult?.let { response ->
            addWebAnswerCard(response)
            if (response.ok && response.results.isNotEmpty()) {
                selectTab(chat = true)
                agentManager.submitWebAnswer(response)
            }
        }
        outcome.shoppingResult?.let { result ->
            addShoppingCard(result)
            if (result.ok && result.items.isNotEmpty()) {
                selectTab(chat = true)
                agentManager.submitShoppingVerdict(result)
            }
        }
        if (wakeSessionActive && !outcome.deferWakeFinish) {
            if (voiceReplyOn && spoke) {
                awaitingReplySpeech = true
            } else {
                finishWakeSession()
            }
        }
    }

    // -----------------------------------------------------------------------
    // Duplicate preview: user picks files, then confirms deletion.
    // Native Rust never deletes anything.
    // -----------------------------------------------------------------------

    private fun showDuplicatePreview(scan: NeedleRouter.DuplicateScan) {
        if (isFinishing || isDestroyed) {
            finishWakeSession()
            return
        }
        val entries = mutableListOf<Pair<String, String>>()
        val initialChecked = mutableListOf<Boolean>()
        for ((groupIndex, group) in scan.groups.withIndex()) {
            val sizeLabel = formatBytes(group.size)
            for ((copyIndex, path) in group.paths.withIndex()) {
                val displayPath = group.relativePaths.getOrNull(copyIndex)
                    ?.takeIf { it.isNotBlank() }
                    ?: path.removePrefix(STORAGE_ROOT_PREFIX)
                val tag = if (copyIndex == 0) " · Keep (Original)" else ""
                val label = "Group ${groupIndex + 1} · $sizeLabel · $displayPath$tag"
                entries += label to path
                initialChecked += copyIndex > 0
            }
        }
        if (entries.isEmpty()) return

        val labels = entries.map { it.first }.toTypedArray()
        val paths = entries.map { it.second }
        val checked = initialChecked.toBooleanArray()
        duplicateDialog?.dismiss()
        var handled = false
        var dialogRef: AlertDialog? = null

        val alert = AlertDialog.Builder(this)
            .setTitle("Duplicates in ${File(scan.folder).name} (${scan.groups.size} groups)")
            .setMultiChoiceItems(labels, checked) { _, which, isChecked ->
                checked[which] = isChecked
                dialogRef?.getButton(AlertDialog.BUTTON_POSITIVE)?.isEnabled = checked.any { it }
            }
            .setPositiveButton("Delete Selected") { _, _ ->
                val selected = paths.filterIndexed { index, _ -> checked[index] }
                handled = true
                if (selected.isEmpty()) {
                    finishWithReply(
                        Outcome(
                            log = "delete_files: nothing selected",
                            message = "No files were selected.",
                        ),
                    )
                } else {
                    worker.execute {
                        val report = runCatching { actions.deleteFiles(selected) }
                            .getOrElse { error ->
                                DeviceActions.ActionReport(
                                    ok = false,
                                    log = "delete_files failed: ${error.message}",
                                    message = "Delete failed: ${error.message}",
                                )
                            }
                        main.post { finishWithReply(Outcome(log = report.log, message = report.message)) }
                    }
                }
            }
            .setNegativeButton("Cancel") { _, _ ->
                handled = true
                finishWithReply(
                    Outcome(log = "Duplicate deletion cancelled.", message = "No files deleted."),
                )
            }
            .setOnDismissListener {
                duplicateDialog = null
                if (!handled) finishWakeSession()
            }
            .create()
        dialogRef = alert
        duplicateDialog = alert
        alert.setOnShowListener {
            alert.getButton(AlertDialog.BUTTON_POSITIVE)?.isEnabled = checked.any { it }
        }
        alert.show()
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

    // -----------------------------------------------------------------------
    // All files access (MANAGE_EXTERNAL_STORAGE, API 30+).
    // -----------------------------------------------------------------------

    private fun hasStorageAccess(): Boolean = actions.hasStorageAccess()

    /** Shows the storage-access rationale dialog if access is still missing. */
    private fun promptForStorageAccessIfNeeded(): Boolean {
        if (hasStorageAccess()) {
            storageAccessGranted = true
            return true
        }
        if (isFinishing || isDestroyed) return false
        if (storageDialog?.isShowing == true) return false

        val dialog = AlertDialog.Builder(this)
            .setTitle("All files access required")
            .setMessage(
                "MaddyControl needs All files access to find duplicates, organize files, and search PDFs on this phone.",
            )
            .setPositiveButton("Grant") { _, _ -> openAllFilesAccessSettings() }
            .setNegativeButton("Not now", null)
            .setOnDismissListener { storageDialog = null }
            .create()
        storageDialog = dialog
        dialog.show()
        return false
    }

    private fun openAllFilesAccessSettings(): Boolean {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.R) {
            requestPermissions(
                arrayOf(Manifest.permission.WRITE_EXTERNAL_STORAGE),
                REQUEST_STORAGE,
            )
            return true
        }
        val packageUri = Uri.parse("package:$packageName")
        val candidates = listOf(
            Intent(Settings.ACTION_MANAGE_APP_ALL_FILES_ACCESS_PERMISSION, packageUri),
            Intent(Settings.ACTION_MANAGE_ALL_FILES_ACCESS_PERMISSION),
            Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS, packageUri),
        )
        for (intent in candidates) {
            val started = runCatching { startActivity(intent) }.isSuccess
            if (started) return true
        }
        log("Could not open All files access settings.")
        return false
    }

    // -----------------------------------------------------------------------
    // Non-accessibility debug quick actions.
    // -----------------------------------------------------------------------

    private fun toggleTorch() {
        val next = !torchOn.get()
        val ok = actions.setTorch(next)
        if (ok) torchOn.set(next)
        log("Torch ${if (next) "ON" else "OFF"} -> $ok")
    }

    private fun openSettingsSection(section: String) {
        val ok = actions.openSettingsPanel(section)
        log("Open settings '$section' -> $ok")
    }

    private fun log(message: String) {
        Log.d(TAG, message)
        logView.text = message
    }

    private fun dp(value: Int): Int = (value * resources.displayMetrics.density).roundToInt()

    private companion object {
        const val TAG = "MaddyControl"
        const val NO_MATCH_MESSAGE = "No matching tool"

        const val PREFS = "maddy_prefs"
        const val KEY_VOICE_REPLY = "voice_reply"
        const val KEY_WAKE_WORD = "wake_word"
        const val KEY_LLM_THREADS = "llm_threads"
        const val UTTERANCE_ID = "maddy-reply"

        const val REQUEST_AUDIO = 101
        const val REQUEST_WAKE_WORD = 103
        const val REQUEST_STORAGE = 104
        const val REQUEST_BLUETOOTH = 105
        const val REQUEST_NOTIFICATIONS = 106

        const val STORAGE_ROOT_PREFIX = "/storage/emulated/0/"

        const val LABEL_YOU = "You"
        const val LABEL_MADDY = "Maddy"

        const val MIC_IDLE = "🎤 Talk"
        const val MIC_LISTENING = "● Listening…"

        const val DEBUG_COLLAPSED = "▸"
        const val DEBUG_EXPANDED = "▾"

        /** Longest a single dictation may run before the mic resets. */
        const val LISTEN_TIMEOUT_MS = 15_000L
    }
}
