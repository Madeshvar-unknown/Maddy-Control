package com.maddy.control

import android.Manifest
import android.annotation.SuppressLint
import android.app.Activity
import android.content.BroadcastReceiver
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.SharedPreferences
import android.content.pm.PackageManager
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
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
import org.json.JSONObject
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.ScheduledFuture
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.roundToInt

/**
 * Phase 3 assistant: scrollable chat history, mic input, spoken replies and
 * any-app launching, all on top of the unchanged Phase 1/2 device proofs.
 * Phase 4 adds the "Hey Maddy" wake-word loop: [WakeWordService] sleeps until
 * the wake phrase, this activity auto-listens for one command, then resumes
 * the service so it sleeps again.
 */
class MainActivity : Activity() {

    private lateinit var actions: DeviceActions
    private lateinit var statusDot: TextView
    private lateinit var statusText: TextView
    private lateinit var serverDot: TextView
    private lateinit var serverText: TextView
    private lateinit var toggleText: TextView
    private lateinit var wakeStatusText: TextView
    private lateinit var wakeDebugText: TextView
    private lateinit var inputView: EditText
    private lateinit var micButton: Button
    private lateinit var chatScroll: ScrollView
    private lateinit var chatContainer: LinearLayout
    private lateinit var logView: TextView
    private lateinit var dumpView: TextView
    private lateinit var debugPanel: LinearLayout
    private lateinit var debugHeader: TextView
    private lateinit var voiceChip: TextView
    private lateinit var wakeChip: TextView

    private lateinit var prefs: SharedPreferences
    private var voiceReplyOn = true
    private var wakeWordOn = false

    /** A wake-word permission request is in flight; start the service if granted. */
    private var pendingWakeWordStart = false

    /** EXTRA_AUTO_LISTEN arrived while paused; consume it in onResume. */
    private var pendingAutoListen = false
    private var resumed = false

    /**
     * A wake-initiated command cycle is in progress (auto-listen → execution →
     * spoken reply). Wake-word sleep resumes only when this cycle finishes, so
     * manual Talk sessions never trigger a spurious resume.
     */
    private var wakeSessionActive = false

    /** Reply speech for [wakeSessionActive] is playing; sleep resumes on its completion. */
    private var awaitingReplySpeech = false
    private var expectedReplyUtteranceId: String? = null
    private var utteranceCounter = 0

    /** Live wake-word status lines from WakeWordService ("Wake: listening", …). */
    private val wakeStatusReceiver = object : BroadcastReceiver() {
        override fun onReceive(context: Context?, intent: Intent?) {
            val status = intent?.getStringExtra(WakeWordService.EXTRA_WAKE_STATUS) ?: return
            showWakeStatus(status, persist = false)
        }
    }

    /** Live Vosk diagnostic lines from WakeWordService ("Heard: …", …), shown on the UI thread. */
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

    private var askedContacts = false

    private val main = Handler(Looper.getMainLooper())
    private val torchOn = AtomicBoolean(false)

    /** Parsing + model calls + blocking UI automation run here, never on the UI thread. */
    private val worker = Executors.newSingleThreadExecutor()
    private val health = Executors.newSingleThreadScheduledExecutor()
    private var healthTick: ScheduledFuture<*>? = null

    private val statusTick = object : Runnable {
        override fun run() {
            refreshStatus()
            main.postDelayed(this, 1_000L)
        }
    }

    private data class StatusRow(val view: LinearLayout, val dot: TextView, val label: TextView)

    private data class Reply(
        val action: String,
        val target: String,
        val value: String,
        val reply: String,
        val actions: List<Reply> = emptyList(),
    )

    /** One dispatcher result: a status line, plus an optional extra chat bubble. */
    private data class Outcome(val log: String, val message: String? = null)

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
        refreshStatus()
        refreshWakeStatusFromPrefs()
        refreshWakeDebugFromPrefs()
        main.removeCallbacks(statusTick)
        main.post(statusTick)
        startHealthPolling()
        if (pendingAutoListen) {
            pendingAutoListen = false
            autoListenFromWake()
        }
    }

    override fun onPause() {
        resumed = false
        val dictationAborted = listening
        main.removeCallbacks(statusTick)
        healthTick?.cancel(false)
        healthTick = null
        stopListening()
        // Dictation was cut short by leaving the app: return to wake sleep
        // instead of leaving the service paused with no cycle to finish it.
        if (dictationAborted) finishWakeSession()
        super.onPause()
    }

    override fun onDestroy() {
        runCatching { unregisterReceiver(wakeStatusReceiver) }
        runCatching { unregisterReceiver(wakeDebugReceiver) }
        main.removeCallbacks(statusTick)
        main.removeCallbacks(listenTimeout)
        stopListening()
        recognizer?.destroy()
        recognizer = null
        stopSpeaking()
        tts?.shutdown()
        tts = null
        worker.shutdownNow()
        health.shutdownNow()
        super.onDestroy()
    }

    private fun buildDashboard(): View {
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(20), dp(28), dp(20), dp(12))
            setBackgroundColor(getColor(R.color.background))
        }

        root.addView(buildHeader())

        val accessibility = statusRow()
        statusDot = accessibility.dot
        statusText = accessibility.label
        root.addView(accessibility.view)

        val server = statusRow()
        serverDot = server.dot
        serverText = server.label
        server.label.text = "llama-server · …"
        root.addView(server.view)

        wakeStatusText = TextView(this).apply {
            text = "Wake: off"
            setTextColor(getColor(R.color.text_secondary))
            typeface = Typeface.MONOSPACE
            textSize = 11f
            setPadding(0, dp(2), 0, dp(6))
        }
        root.addView(wakeStatusText)

        toggleText = TextView(this).apply {
            text = "Last toggle · ${MaddyAccessibilityService.lastToggleReport}"
            setTextColor(getColor(R.color.text_secondary))
            typeface = Typeface.MONOSPACE
            textSize = 11f
            setPadding(0, dp(2), 0, dp(6))
        }
        root.addView(toggleText)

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
            text = "Phase 3 · local agent"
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
            text = "$DEBUG_COLLAPSED  Debug & Phase 1 Tests"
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

        content.addView(actionButton("Open Accessibility Settings") { openAccessibilitySettings() })
        content.addView(actionButton("Test Tap Center") { testTapCenter() })
        content.addView(actionButton("Toggle Flashlight") { toggleTorch() })
        content.addView(actionButton("Toggle Wi-Fi (Settings)") { toggleQuickTile("Wi-Fi") })
        content.addView(actionButton("Toggle Bluetooth (Settings)") { toggleQuickTile("Bluetooth") })
        content.addView(actionButton("Dump Screen JSON") { dumpScreen() })

        content.addView(sectionLabel("SCREEN DUMP"))
        dumpView = TextView(this).apply {
            text = "[]"
            setTextColor(getColor(R.color.text_primary))
            typeface = Typeface.MONOSPACE
            textSize = 9f
            setTextIsSelectable(true)
            setPadding(dp(10), dp(10), dp(10), dp(10))
        }
        val dumpScroll = ScrollView(this).apply {
            setBackgroundColor(getColor(R.color.surface))
            addView(dumpView)
        }
        content.addView(
            dumpScroll,
            LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(140)),
        )

        debugPanel.addView(
            ScrollView(this).apply { addView(content) },
            LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(240)),
        )
        wrapper.addView(debugPanel)
        return wrapper
    }

    private fun setDebugExpanded(expanded: Boolean) {
        debugPanel.visibility = if (expanded) View.VISIBLE else View.GONE
        debugHeader.text = "${if (expanded) DEBUG_EXPANDED else DEBUG_COLLAPSED}  Debug & Phase 1 Tests"
    }

    private fun sectionLabel(label: String): TextView = TextView(this).apply {
        text = label
        setTextColor(getColor(R.color.text_secondary))
        textSize = 10f
        letterSpacing = 0.1f
        setPadding(0, dp(10), 0, dp(6))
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

    /** Appends one labelled bubble ("You · 12:04" / "Maddy · 12:04"). */
    private fun addBubble(who: String, message: String) {
        if (!::chatContainer.isInitialized) return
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

        bubble.addView(TextView(this).apply {
            text = body
            setTextColor(getColor(R.color.text_primary))
            textSize = 15f
            setLineSpacing(0f, 1.15f)
            setTextIsSelectable(true)
            maxWidth = resources.displayMetrics.widthPixels - dp(120)
        })

        row.addView(
            bubble,
            LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ),
        )
        chatContainer.addView(row)
        scrollChatToBottom()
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
    // Phase 3: Text-to-Speech readout.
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

            // Deprecated single-arg form; the (id, code) default delegates here.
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

    /**
     * Speaks [reply] when Voice Reply is ON; returns true only when speech was
     * actually queued, so the wake loop knows whether to wait for onDone.
     * Each utterance gets a fresh ID: QUEUE_FLUSH interruptions of earlier
     * bubbles report under their own IDs and must not end the wake cycle.
     */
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

    /**
     * TTS finished (done or error) for some utterance. Only the reply that a
     * wake cycle is explicitly awaiting ends the cycle: stale IDs from flushed
     * bubbles and unrelated announcements ("Voice reply on.") are ignored.
     */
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
    // Phase 4: "Hey Maddy" wake-word toggle (service lifecycle + return to sleep).
    // -----------------------------------------------------------------------

    /** Shows one wake-word status line; optionally mirrors it into prefs for relaunch. */
    private fun showWakeStatus(status: String, persist: Boolean = true) {
        if (::wakeStatusText.isInitialized) wakeStatusText.text = status
        if (persist && ::prefs.isInitialized) {
            prefs.edit().putString(WakeWordService.KEY_WAKE_STATUS, status).apply()
        }
    }

    /** Re-reads the service's last published status (it outlives this activity). */
    private fun refreshWakeStatusFromPrefs() {
        val saved = prefs.getString(WakeWordService.KEY_WAKE_STATUS, null)
        if (!saved.isNullOrBlank() && ::wakeStatusText.isInitialized) {
            wakeStatusText.text = saved
        }
    }

    /** Shows one live Vosk diagnostic line; callers run on the UI thread. */
    private fun showWakeDebug(text: String) {
        if (::wakeDebugText.isInitialized) wakeDebugText.text = text
    }

    /** Re-reads the last debug line (it outlives this activity). */
    private fun refreshWakeDebugFromPrefs() {
        val saved = prefs.getString(WakeWordService.KEY_WAKE_DEBUG_TEXT, null)
        if (!saved.isNullOrBlank()) showWakeDebug(saved)
    }

    // Flagged overload is API 33+; the legacy branch is API 26–32 (see service).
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

    // Flagged overload is API 33+; the legacy branch is API 26–32 (see service).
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
            // Chip stays OFF until the grants land in onRequestPermissionsResult.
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

    /** Stops the service outright; its onDestroy releases the mic and wake lock. */
    private fun stopWakeWordService() {
        pendingWakeWordStart = false
        wakeSessionActive = false
        awaitingReplySpeech = false
        expectedReplyUtteranceId = null
        runCatching { stopService(Intent(this, WakeWordService::class.java)) }
            .onFailure { Log.w(TAG, "Stop WakeWordService failed: ${it.message}") }
    }

    /**
     * EXTRA_AUTO_LISTEN (from onCreate/onNewIntent): capture one command. When
     * the activity is paused the capture is deferred to onResume so the
     * recognizer never starts in the background.
     */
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
        // A stale TTS completion for the previous cycle must not end this one.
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

    /** Ends a wake cycle and returns the service to sleep, if Wake Word is ON. */
    private fun finishWakeSession() {
        if (!wakeSessionActive) return
        wakeSessionActive = false
        awaitingReplySpeech = false
        expectedReplyUtteranceId = null
        resumeWakeWordIfEnabled()
    }

    private fun resumeWakeWordIfEnabled() {
        if (!wakeWordOn) return
        // Package-scoped broadcast: only the live service's receiver hears it,
        // so a stopped service is never resurrected by a late resume.
        val intent = Intent(WakeWordService.ACTION_RESUME_WAKE_WORD).setPackage(packageName)
        runCatching { applicationContext.sendBroadcast(intent) }
            .onFailure { Log.w(TAG, "Resume wake word failed: ${it.message}") }
        Log.d(TAG, "Wake-word resume sent; returning to sleep.")
    }

    // -----------------------------------------------------------------------
    // Phase 3: SpeechRecognizer mic input.
    // -----------------------------------------------------------------------

    private fun onMicTapped() {
        // Manual takeover: a stale reply completion must not end the cycle;
        // the manual dictation's own outcome finishes it instead. Tapping
        // Talk to cancel an in-progress dictation ends the wake cycle here.
        awaitingReplySpeech = false
        expectedReplyUtteranceId = null
        // Maddy must never hear its own reply.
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
            // Local recognition when the device has the offline model.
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

    /** Cancels and destroys the active recognizer so the next tap starts fresh. */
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

    /** Resets the mic if the recognizer never reports back. */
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
                    // A wake cycle that cannot listen must still return to sleep.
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
                // Only permissions actually asked about can be missing here;
                // anything not asked was already granted before the request.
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
            REQUEST_CONTACTS -> {
                if (granted) {
                    log("Contacts access granted.")
                } else {
                    log("Contacts permission denied.")
                    addBubble(LABEL_MADDY, "Contacts access denied — I'll open WhatsApp instead of the chat.")
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Text -> Rust -> device action -> chat + spoken reply.
    // -----------------------------------------------------------------------

    private fun sendInput() {
        runInput(inputView.text.toString())
    }

    /** Single pipeline for typed and dictated input. */
    private fun runInput(raw: String) {
        val text = raw.trim()
        if (text.isEmpty()) return
        inputView.setText("")
        addBubble(LABEL_YOU, text)

        worker.execute {
            val reply = runCatching { parse(MaddyBridge.processInput(text)) }
                .getOrElse { Reply("chat", "", "", "Native bridge unavailable: ${it.message}") }
            val outcome = runCatching {
                if (reply.actions.isNotEmpty()) dispatchSequence(reply.actions) else dispatch(reply)
            }.getOrElse { Outcome("action failed: ${it.message}") }

            main.post {
                val bubbles = mutableListOf<String>()
                if (reply.action != "open_app") {
                    bubbles.add(reply.reply.ifBlank { "Done." })
                }
                outcome.message?.let { bubbles.add(it) }
                if (bubbles.isEmpty()) {
                    bubbles.add(reply.reply.ifBlank { "Done." })
                }
                var spoke = false
                bubbles.forEach {
                    addBubble(LABEL_MADDY, it)
                    if (speak(it)) spoke = true
                }
                if (outcome.log.isNotEmpty()) log(outcome.log)

                // Return to wake-word sleep: after the spoken reply finishes
                // when Voice Reply queued speech, otherwise right now.
                if (wakeSessionActive) {
                    if (voiceReplyOn && spoke) {
                        awaitingReplySpeech = true
                    } else {
                        finishWakeSession()
                    }
                }
            }
        }
    }

    private fun parse(raw: String): Reply {
        val json = JSONObject(raw.ifBlank { "{}" })
        val base = parseReplyObject(json)
        val array = json.optJSONArray("actions") ?: return base
        val sequence = buildList {
            for (index in 0 until array.length()) {
                array.optJSONObject(index)?.let { add(parseReplyObject(it)) }
            }
        }
        return base.copy(actions = sequence)
    }

    private fun parseReplyObject(json: JSONObject): Reply = Reply(
        action = json.optString("action", "chat"),
        target = json.optString("target"),
        value = json.optString("value"),
        reply = json.optString("reply"),
    )

    /** Runs [reply] on the worker thread; returns a status line for the log. */
    private fun dispatch(reply: Reply): Outcome {
        val service = MaddyAccessibilityService.instance
        return when (reply.action) {
            "chat" -> Outcome("")
            "toggle_wifi" -> Outcome(toggleTile(listOf("Wi-Fi"), service))
            "toggle_bluetooth" -> Outcome(toggleTile(listOf("Bluetooth"), service))
            "toggle_data" -> Outcome(toggleTile(listOf("Mobile data", "Mobile Data", "Data"), service))
            "toggle_torch" -> {
                val next = when (reply.value) {
                    "on" -> true
                    "off" -> false
                    else -> !torchOn.get()
                }
                val ok = actions.setTorch(next)
                if (ok) torchOn.set(next)
                Outcome("torch ${if (next) "ON" else "OFF"} -> $ok")
            }
            "open_app" -> launchAppByName(reply.target)
            "whatsapp_send" -> sendWhatsApp(reply.target, reply.value)
            "whatsapp_open_chat" -> openWhatsAppChat(reply.target)
            "press_back" -> Outcome("back -> ${service?.pressBack() ?: false}")
            "press_home" -> Outcome("home -> ${service?.pressHome() ?: false}")
            "click_text" -> Outcome("click \"${reply.target}\" -> ${service?.clickByText(reply.target) ?: false}")
            "dump_screen" -> {
                if (service == null) {
                    Outcome(SERVICE_DISABLED)
                } else {
                    val json = service.dumpScreen()
                    main.post {
                        dumpView.text = json
                        setDebugExpanded(true)
                    }
                    Outcome("dumped ${json.length} chars")
                }
            }
            else -> Outcome("unknown action ${reply.action}")
        }
    }

    /**
     * Runs a chained multi-toggle sequence on the current worker thread, leaving
     * ColorOS time to finish the first Settings toggle and Back press before the
     * next surface is opened.
     */
    private fun dispatchSequence(actions: List<Reply>): Outcome {
        val logs = mutableListOf<String>()
        actions.forEachIndexed { index, action ->
            if (index > 0) {
                try {
                    Thread.sleep(TOGGLE_SEQUENCE_GAP_MS)
                } catch (_: InterruptedException) {
                    Thread.currentThread().interrupt()
                    logs.add("sequence interrupted")
                    return Outcome(logs.joinToString(" · "))
                }
            }
            val outcome = dispatch(action)
            if (outcome.log.isNotEmpty()) logs.add(outcome.log)
        }
        return Outcome(logs.joinToString(" · "))
    }

    /** Phase 3: any installed app, by package name or spoken label. */
    private fun launchAppByName(target: String): Outcome {
        val result = runCatching { actions.resolveAndLaunch(target) }
            .getOrElse {
                return Outcome(
                    "launch failed: ${it.message}",
                    "I couldn't find an app named \"$target\".",
                )
            }

        return if (result.launched) {
            val label = result.label?.takeIf { it.isNotBlank() } ?: target
            Outcome(
                "launch $label (${result.packageName}) -> true",
                "Opening $label.",
            )
        } else {
            Outcome(
                "launch \"$target\" -> false",
                "I couldn't find an app named \"$target\".",
            )
        }
    }

    /** Incomplete WhatsApp command: open the contact's chat without text. */
    private fun openWhatsAppChat(contact: String): Outcome {
        if (contact.isNotBlank() && !actions.hasContactsPermission()) {
            requestContactsPermissionOnce()
            val opened = actions.openWhatsApp()
            return Outcome("whatsapp: contacts permission needed · opened WhatsApp -> $opened")
        }
        val result = actions.openWhatsAppChat(contact)
        return Outcome("whatsapp open chat for $contact -> ${result.started} · ${result.detail}")
    }

    /** Phase 3: contact lookup, WhatsApp intent, then one Send tap. */
    private fun sendWhatsApp(contact: String, message: String): Outcome {
        if (message.isBlank()) {
            return Outcome("whatsapp: empty message", "Tell me what to say to $contact.")
        }
        if (contact.isNotBlank() && !actions.hasContactsPermission()) {
            requestContactsPermissionOnce()
            val opened = actions.openWhatsApp()
            return Outcome(
                "whatsapp: contacts permission needed · opened WhatsApp -> $opened",
                "I need contacts access to find $contact. Allow it and ask again — WhatsApp is open for now.",
            )
        }

        val send = actions.sendWhatsAppMessage(contact, message)
        if (!send.chatOpened) return Outcome(send.detail)

        val service = MaddyAccessibilityService.instance
        val tapped = service?.autoClickSendButton() ?: false
        return Outcome(
            if (service == null) "${send.detail} · $SERVICE_DISABLED"
            else "${send.detail} · send -> $tapped",
        )
    }

    private fun requestContactsPermissionOnce() {
        if (askedContacts) return
        askedContacts = true
        runOnUiThread {
            requestPermissions(arrayOf(Manifest.permission.READ_CONTACTS), REQUEST_CONTACTS)
        }
    }

    private fun toggleTile(labels: List<String>, service: MaddyAccessibilityService?): String {
        if (service == null) return SERVICE_DISABLED
        val result = labels.firstOrNull { service.toggleQuickSettingTile(it) }
        val report = MaddyAccessibilityService.lastToggleReport
        runOnUiThread { toggleText.text = "Last toggle · $report" }
        return if (result != null) {
            "\"$result\" -> true · $report"
        } else {
            "\"${labels.first()}\" -> false · $report"
        }
    }
    private fun refreshStatus() {
        val enabled = isServiceEnabled()
        val color = getColor(if (enabled) R.color.accent else R.color.danger)
        statusDot.setTextColor(color)
        statusText.setTextColor(color)
        statusText.text = if (enabled) "Accessibility · ENABLED" else "Accessibility · DISABLED"
    }

    private fun isServiceEnabled(): Boolean {
        if (MaddyAccessibilityService.instance != null) return true
        val enabled = Settings.Secure.getString(
            contentResolver,
            Settings.Secure.ENABLED_ACCESSIBILITY_SERVICES,
        ) ?: return false
        val component = ComponentName(this, MaddyAccessibilityService::class.java).flattenToString()
        return enabled.split(':').any { it.equals(component, ignoreCase = true) }
    }

    private fun startHealthPolling() {
        healthTick?.cancel(false)
        healthTick = health.scheduleWithFixedDelay({ refreshServerStatus() }, 0L, 5L, TimeUnit.SECONDS)
    }

    private fun refreshServerStatus() {
        val online = runCatching { MaddyBridge.checkServer() }.getOrDefault(false)
        main.post { showServerOnline(online) }
    }

    private fun showServerOnline(online: Boolean) {
        val color = getColor(if (online) R.color.accent else R.color.danger)
        serverDot.setTextColor(color)
        serverText.setTextColor(color)
        serverText.text = if (online) "llama-server · ONLINE" else "llama-server · OFFLINE"
    }

    // -----------------------------------------------------------------------
    // Phase 1 proofs (unchanged).
    // -----------------------------------------------------------------------

    private fun openAccessibilitySettings() {
        val intent = Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS)
            .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        runCatching { startActivity(intent) }
            .onFailure { log("Could not open accessibility settings.") }
    }

    private fun testTapCenter() {
        val service = MaddyAccessibilityService.instance ?: return log("Service is not enabled.")
        val metrics = resources.displayMetrics
        val x = metrics.widthPixels / 2f
        val y = metrics.heightPixels / 2f
        log("Tap at (${x.toInt()}, ${y.toInt()}) in 2s…")
        main.postDelayed({
            log("tap() -> ${service.tap(x, y)}")
        }, 2_000L)
    }

    private fun toggleTorch() {
        val next = !torchOn.get()
        val ok = actions.setTorch(next)
        if (ok) torchOn.set(next)
        log("Torch ${if (next) "ON" else "OFF"} -> $ok")
    }

    private fun toggleQuickTile(label: String) {
        val service = MaddyAccessibilityService.instance ?: return log("Service is not enabled.")
        log("Toggling '$label' via settings…")
        Thread {
            val ok = service.toggleQuickSettingTile(label)
            runOnUiThread {
                toggleText.text = "Last toggle · ${MaddyAccessibilityService.lastToggleReport}"
                log("'$label' -> $ok · ${MaddyAccessibilityService.lastToggleReport}")
            }
        }.start()
    }

    private fun dumpScreen() {
        val service = MaddyAccessibilityService.instance ?: return log("Service is not enabled.")
        val json = service.dumpScreen()
        dumpView.text = json
        log("Dumped ${json.length} chars.")
    }

    private fun log(message: String) {
        Log.d(TAG, message)
        logView.text = message
    }

    private fun dp(value: Int): Int = (value * resources.displayMetrics.density).roundToInt()

    private companion object {
        const val TAG = "MaddyControl"
        const val SERVICE_DISABLED = "Accessibility service is not enabled."

        const val PREFS = "maddy_prefs"
        const val KEY_VOICE_REPLY = "voice_reply"
        const val KEY_WAKE_WORD = "wake_word"
        const val UTTERANCE_ID = "maddy-reply"

        const val REQUEST_AUDIO = 101
        const val REQUEST_CONTACTS = 102
        const val REQUEST_WAKE_WORD = 103

        const val LABEL_YOU = "You"
        const val LABEL_MADDY = "Maddy"

        const val MIC_IDLE = "🎤 Talk"
        const val MIC_LISTENING = "● Listening…"

        const val DEBUG_COLLAPSED = "▸"
        const val DEBUG_EXPANDED = "▾"

        /** Longest a single dictation may run before the mic resets. */
        const val LISTEN_TIMEOUT_MS = 15_000L

        /** ColorOS settle gap between chained Settings-panel toggles. */
        const val TOGGLE_SEQUENCE_GAP_MS = 900L
    }
}
