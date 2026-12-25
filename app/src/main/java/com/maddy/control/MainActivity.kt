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
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.net.Uri
import android.os.Build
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
import android.widget.EditText
import android.widget.LinearLayout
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
    private lateinit var stopAgentButton: TextView
    private lateinit var unloadAgentButton: TextView
    private lateinit var wakeStatusText: TextView
    private lateinit var wakeDebugText: TextView
    private lateinit var inputView: EditText
    private lateinit var micButton: Button
    private lateinit var chatScroll: ScrollView
    private lateinit var chatContainer: LinearLayout
    private lateinit var logView: TextView
    private lateinit var debugPanel: LinearLayout
    private lateinit var debugHeader: TextView
    private lateinit var voiceChip: TextView
    private lateinit var wakeChip: TextView

    private var onChatTab = false
    private var streamingBubbleText: TextView? = null

    private lateinit var prefs: SharedPreferences
    private var voiceReplyOn = true
    private var wakeWordOn = false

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
        val deferWakeFinish: Boolean = false,
    )

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        actions = DeviceActions(this)
        prefs = getSharedPreferences(PREFS, MODE_PRIVATE)
        voiceReplyOn = prefs.getBoolean(KEY_VOICE_REPLY, true)
        wakeWordOn = prefs.getBoolean(KEY_WAKE_WORD, false)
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
            setPadding(dp(20), dp(28), dp(20), dp(12))
            setBackgroundColor(getColor(R.color.background))
        }

        root.addView(buildHeader())

        val model = statusRow()
        modelDot = model.dot
        modelText = model.label
        showModelStatus(ready = false, label = "Needle 3 · Loading…")
        root.addView(model.view)

        val agent = statusRow()
        agentDot = agent.dot
        agentText = agent.label
        showAgentStatus(MaddyAgentManager.AgentState.IDLE, detail = null)
        root.addView(agent.view)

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
            text = "Phase 3 · Needle 3 + 2B agent"
            setTextColor(getColor(R.color.text_secondary))
            textSize = 12f
        })
        row.addView(titles, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))

        voiceChip = TextView(this).apply {
            textSize = 11f
            setTypeface(typeface, Typeface.BOLD)
            setPadding(dp(10), dp(7), dp(10), dp(7))
            setOnClickListener { toggleVoiceReply() }
        }
        styleVoiceChip()

        wakeChip = TextView(this).apply {
            textSize = 11f
            setTypeface(typeface, Typeface.BOLD)
            setPadding(dp(10), dp(7), dp(10), dp(7))
            setOnClickListener { toggleWakeWord() }
        }
        styleWakeChip()

        // The two toggle chips stack at the header's right edge so the title
        // keeps its full width on a narrow phone.
        val chips = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.END
        }
        val chipParams = LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.WRAP_CONTENT,
            ViewGroup.LayoutParams.WRAP_CONTENT,
        ).apply { bottomMargin = dp(4) }
        chips.addView(wakeChip, chipParams)
        chips.addView(voiceChip)
        row.addView(chips)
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
            setPadding(0, dp(6), 0, dp(6))
        }
        inputView = EditText(this).apply {
            hint = "Tell Maddy what to do…"
            setSingleLine()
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

        micButton = Button(this).apply {
            text = MIC_IDLE
            isAllCaps = false
            textSize = 13f
            setOnClickListener { onMicTapped() }
        }
        row.addView(micButton)

        row.addView(Button(this).apply {
            text = "Send"
            isAllCaps = false
            textSize = 13f
            setOnClickListener { sendInput() }
        })
        return row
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
        content.addView(actionButton("Needle 3 Model Status") { reportModelStatus() })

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
            text = "Maddy Chat"
            textSize = 12f
            setTypeface(typeface, Typeface.BOLD)
            setPadding(dp(12), dp(6), dp(12), dp(6))
            setOnClickListener { selectTab(chat = true) }
        }
        stopAgentButton = TextView(this).apply {
            text = "Stop"
            textSize = 11f
            setTypeface(typeface, Typeface.BOLD)
            setTextColor(getColor(R.color.danger))
            setPadding(dp(10), dp(5), dp(10), dp(5))
            visibility = View.GONE
            setOnClickListener { agentManager.stopGeneration() }
        }
        unloadAgentButton = TextView(this).apply {
            text = "Unload"
            textSize = 11f
            setTypeface(typeface, Typeface.BOLD)
            setTextColor(getColor(R.color.text_secondary))
            setPadding(dp(10), dp(5), dp(10), dp(5))
            visibility = View.GONE
            setOnClickListener { agentManager.unloadNow() }
        }

        val tabParams = LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.WRAP_CONTENT,
            ViewGroup.LayoutParams.WRAP_CONTENT,
        ).apply { marginEnd = dp(6) }
        row.addView(tabReflex, tabParams)
        row.addView(tabChat, tabParams)
        row.addView(View(this), LinearLayout.LayoutParams(0, 0, 1f))
        row.addView(stopAgentButton)
        row.addView(unloadAgentButton)
        styleTabs()
        return row
    }

    private fun selectTab(chat: Boolean) {
        onChatTab = chat
        styleTabs()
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
            setPadding(dp(12), dp(9), dp(12), dp(10))
            background = roundedBackground(
                getColor(if (isUser) R.color.bubble_you else R.color.bubble_maddy),
            )
        }

        bubble.addView(TextView(this).apply {
            text = "$who · ${clock()}"
            setTextColor(getColor(R.color.text_secondary))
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
    // Tier 2: Lazy-loaded 2B GGUF Agent lifecycle & streaming callbacks.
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
                    if (::stopAgentButton.isInitialized) stopAgentButton.visibility = View.VISIBLE
                    streamingBubbleText = addBubble(LABEL_MADDY, "…")
                }

                override fun onStreamToken(delta: String, fullText: String) {
                    val target = streamingBubbleText ?: addBubble(LABEL_MADDY, fullText).also {
                        streamingBubbleText = it
                    }
                    target?.text = fullText
                    scrollChatToBottom()
                }

                override fun onStreamComplete(finalText: String) {
                    if (::stopAgentButton.isInitialized) stopAgentButton.visibility = View.GONE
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
                    log(message)
                    addBubble(LABEL_MADDY, message)
                    if (!MaddyLlmEngine.isLoaded() && ::stopAgentButton.isInitialized) {
                        stopAgentButton.visibility = View.GONE
                        finishWakeSession()
                    }
                }

                override fun onDuplicatesFound(scan: NeedleRouter.DuplicateScan) {
                    showDuplicatePreview(scan)
                }
            },
        )
    }

    private fun showAgentStatus(state: MaddyAgentManager.AgentState, detail: String?) {
        if (!::agentDot.isInitialized || !::agentText.isInitialized) return
        val color = when (state) {
            MaddyAgentManager.AgentState.LOADED -> getColor(R.color.accent)
            MaddyAgentManager.AgentState.LOADING -> getColor(R.color.text_primary)
            MaddyAgentManager.AgentState.NO_MODEL -> getColor(R.color.danger)
            MaddyAgentManager.AgentState.IDLE -> getColor(R.color.text_secondary)
        }
        agentDot.setTextColor(color)
        agentText.setTextColor(color)
        agentText.text = "2B Agent · ${state.badge}"
        if (::unloadAgentButton.isInitialized) {
            unloadAgentButton.visibility =
                if (state == MaddyAgentManager.AgentState.LOADED) View.VISIBLE else View.GONE
        }
        if (!detail.isNullOrBlank()) {
            log("2B Agent: $detail")
        }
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
        val text = reply.trim()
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

    private fun styleVoiceChip() = styleChip(voiceChip, voiceReplyOn, "Voice Reply")

    private fun styleWakeChip() = styleChip(wakeChip, wakeWordOn, "Wake Word")

    private fun styleChip(chip: TextView, on: Boolean, label: String) {
        val color = getColor(if (on) R.color.accent else R.color.text_secondary)
        chip.text = "$label: ${if (on) "ON" else "OFF"}"
        chip.setTextColor(color)
        chip.background = GradientDrawable().apply {
            setColor(getColor(R.color.surface))
            cornerRadius = dp(20).toFloat()
            setStroke(dp(1), color)
        }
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

        if (onChatTab) {
            agentManager.submitPrompt(text)
            return
        }

        worker.execute {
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
            "wake_maddy_agent" -> {
                val prompt = call.arguments.optString("prompt").trim()
                main.post {
                    selectTab(chat = true)
                    agentManager.submitPrompt(prompt)
                }
                Outcome(
                    log = "${call.name}($prompt) [$scoreText] -> waking 2B agent",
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
            showDuplicatePreview(scan)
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
        for ((groupIndex, group) in scan.groups.withIndex()) {
            val sizeLabel = formatBytes(group.size)
            for (path in group.paths) {
                val displayPath = path.removePrefix(STORAGE_ROOT_PREFIX)
                val label = "Group ${groupIndex + 1} · $sizeLabel · $displayPath"
                entries += label to path
            }
        }
        if (entries.isEmpty()) return

        val labels = entries.map { it.first }.toTypedArray()
        val paths = entries.map { it.second }
        val checked = BooleanArray(paths.size)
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
            alert.getButton(AlertDialog.BUTTON_POSITIVE)?.isEnabled = false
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
        const val UTTERANCE_ID = "maddy-reply"

        const val REQUEST_AUDIO = 101
        const val REQUEST_WAKE_WORD = 103
        const val REQUEST_STORAGE = 104
        const val REQUEST_BLUETOOTH = 105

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
