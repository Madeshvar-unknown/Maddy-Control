package com.maddy.control

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.Manifest
import android.annotation.SuppressLint
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.PackageManager
import android.content.pm.ServiceInfo
import android.graphics.drawable.Icon
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import android.util.Log
import java.nio.FloatBuffer
import java.util.Collections
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Offline "Hey Maddy" wake word (openWakeWord ONNX pipeline).
 *
 * Runs as a microphone Foreground Service: the openWakeWord backbone models
 * (`assets/melspectrogram.onnx`, `assets/embedding_model.onnx`) and the
 * `assets/hey_maddy.onnx` classifier are run through ONNX Runtime. Audio is
 * captured as 16 kHz mono 16-bit PCM in 1280-sample (80 ms) chunks, converted
 * into 8 mel frames per chunk (10 ms hop), embedded from the rolling 76-frame
 * mel window, and scored by the classifier over the last 16 embeddings
 * (1.28 s). The live score is published on the debug channel ("Wake score:
 * 0.12") so the threshold can be tuned on the OPPO K13.
 *
 * When the score crosses [WAKE_THRESHOLD] the microphone is paused
 * immediately, the phone buzzes once (~60 ms), and [MainActivity] is brought
 * forward with [EXTRA_AUTO_LISTEN]. Listening stays paused until something
 * resumes it: an [ACTION_RESUME_WAKE_WORD] broadcast (or service-intent
 * action).
 */
class WakeWordService : Service() {

    // Typed as java.lang.Object (not Kotlin Any) so wait()/notifyAll() resolve.
    private val stateLock: java.lang.Object = java.lang.Object()

    @Volatile private var stopped = false
    @Volatile private var wantListening = false
    @Volatile private var modelLoadingStarted = false
    @Volatile private var melSession: OrtSession? = null
    @Volatile private var embeddingSession: OrtSession? = null
    @Volatile private var wakeSession: OrtSession? = null
    @Volatile private var audioRecord: AudioRecord? = null
    @Volatile private var audioThread: Thread? = null

    private val cleanedUp = AtomicBoolean(false)
    private val initExecutor = Executors.newSingleThreadExecutor()

    /** Last status sent to the UI; identical consecutive statuses are not re-sent. */
    @Volatile private var lastPublishedStatus: String? = null

    private var wakeLock: PowerManager.WakeLock? = null

    private val resumeReceiver = object : BroadcastReceiver() {
        override fun onReceive(context: Context?, intent: Intent?) {
            if (intent?.action == ACTION_RESUME_WAKE_WORD) {
                Log.d(TAG, "Resume broadcast received; restarting wake-word listener.")
                resumeListening()
            }
        }
    }

    override fun onCreate() {
        super.onCreate()
        createNotificationChannel()
        wakeLock = runCatching {
            val power = getSystemService(Context.POWER_SERVICE) as? PowerManager
            power?.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "MaddyControl:WakeWord")?.apply {
                setReferenceCounted(false)
            }
        }.getOrNull()

        registerResumeReceiver()

        // Enter the foreground synchronously, before the (slow) model unpack,
        // so a startForegroundService() call never misses its deadline.
        if (!startForegroundCompat(buildNotification())) {
            stopped = true
            stopSelf()
        }
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (stopped) return START_NOT_STICKY
        when (intent?.action) {
            ACTION_STOP_WAKE_WORD -> {
                Log.d(TAG, "Stop requested; shutting down wake-word service.")
                stopWakeWord()
                return START_NOT_STICKY
            }
            ACTION_RESUME_WAKE_WORD -> resumeListening()
            else -> ensureListening()
        }
        return START_STICKY
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onDestroy() {
        stopped = true
        synchronized(stateLock) {
            wantListening = false
            stateLock.notifyAll()
        }
        runCatching { audioRecord?.stop() }
        releaseWakeLock()
        runCatching { unregisterReceiver(resumeReceiver) }

        // Let the audio thread leave its loop before the native ONNX sessions
        // are closed underneath it (it was signalled above and its read unblocked).
        val thread = synchronized(stateLock) { audioThread }
        if (thread != null && thread !== Thread.currentThread()) {
            runCatching { thread.join(2_000L) }
        }

        if (cleanedUp.compareAndSet(false, true)) {
            synchronized(stateLock) {
                runCatching { melSession?.close() }
                runCatching { embeddingSession?.close() }
                runCatching { wakeSession?.close() }
                runCatching { audioRecord?.release() }
                melSession = null
                embeddingSession = null
                wakeSession = null
                audioRecord = null
            }
        }
        initExecutor.shutdownNow()
        removeForeground()
        super.onDestroy()
    }

    // -----------------------------------------------------------------------
    // Foreground notification ("Maddy · Sleeping (say 'Hey Maddy')" + Stop).
    // -----------------------------------------------------------------------

    private fun createNotificationChannel() {
        val channel = NotificationChannel(
            CHANNEL_ID,
            "Hey Maddy wake word",
            NotificationManager.IMPORTANCE_LOW,
        ).apply {
            description = "Shows while Maddy listens on-device for \"Hey Maddy\"."
            setShowBadge(false)
        }
        val manager = getSystemService(NotificationManager::class.java)
        manager?.createNotificationChannel(channel)
    }

    private fun buildNotification(): Notification {
        val stopIntent = Intent(this, WakeWordService::class.java).setAction(ACTION_STOP_WAKE_WORD)
        val stopPending = PendingIntent.getService(
            this,
            REQUEST_STOP,
            stopIntent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )
        val stopAction = Notification.Action.Builder(
            Icon.createWithResource(this, android.R.drawable.ic_menu_close_clear_cancel),
            "Stop",
            stopPending,
        ).build()

        val openIntent = Intent(this, MainActivity::class.java).apply {
            flags = Intent.FLAG_ACTIVITY_NEW_TASK or
                Intent.FLAG_ACTIVITY_SINGLE_TOP or
                Intent.FLAG_ACTIVITY_REORDER_TO_FRONT
        }
        val openPending = PendingIntent.getActivity(
            this,
            REQUEST_OPEN,
            openIntent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )

        return Notification.Builder(this, CHANNEL_ID)
            .setSmallIcon(android.R.drawable.ic_btn_speak_now)
            .setContentTitle("Maddy · Sleeping (say 'Hey Maddy')")
            .setContentIntent(openPending)
            .setOngoing(true)
            .setShowWhen(false)
            .addAction(stopAction)
            .build()
    }

    /**
     * Starts the foreground state. A microphone service may only start when
     * RECORD_AUDIO is held, so this fails softly (and the caller stops the
     * service) instead of throwing [SecurityException] on the main thread.
     */
    private fun startForegroundCompat(notification: Notification): Boolean {
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            Log.w(TAG, "RECORD_AUDIO not granted; wake-word service cannot start.")
            publishStatus("Wake: failed — RECORD_AUDIO not granted")
            return false
        }
        return try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                startForeground(
                    NOTIFICATION_ID,
                    notification,
                    ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE,
                )
            } else {
                startForeground(NOTIFICATION_ID, notification)
            }
            true
        } catch (e: Exception) {
            Log.w(TAG, "startForeground failed: ${e.message}")
            publishStatus("Wake: failed — ${e.message ?: e.toString()}")
            false
        }
    }

    @Suppress("DEPRECATION") // Pre-API-31 fallback below the guarded branch.
    private fun removeForeground() {
        runCatching {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                stopForeground(STOP_FOREGROUND_REMOVE)
            } else {
                stopForeground(true)
            }
        }
    }

    private fun stopWakeWord(publishOff: Boolean = true) {
        if (publishOff) publishStatus("Wake: off")
        stopped = true
        synchronized(stateLock) {
            wantListening = false
            stateLock.notifyAll()
        }
        runCatching { audioRecord?.stop() }
        removeForeground()
        stopSelf()
    }

    /**
     * Publishes one human-readable status line ("Wake: listening", the exact
     * failure message, …) to SharedPreferences — read by
     * MainActivity on create/resume — and as a package-scoped broadcast for
     * the live UI. Identical consecutive statuses are sent only once.
     */
    private fun publishStatus(status: String) {
        if (status == lastPublishedStatus) return
        lastPublishedStatus = status
        Log.d(TAG, status)
        runCatching {
            getSharedPreferences(PREFS_NAME, MODE_PRIVATE)
                .edit()
                .putString(KEY_WAKE_STATUS, status)
                .apply()
            val intent = Intent(ACTION_WAKE_STATUS).apply {
                setPackage(packageName)
                putExtra(EXTRA_WAKE_STATUS, status)
            }
            sendBroadcast(intent)
        }.onFailure { Log.w(TAG, "publishStatus failed: ${it.message}") }
    }

    /**
     * Temporary diagnostic readout for debugging the wake word on the OPPO K13:
     * the live confidence ("Wake score: 0.12") and the key status changes
     * ("Model loading...", "Listening (mic active)", "AudioRecord init FAILED",
     * or the exact loading/recording exception message) are saved to
     * SharedPreferences under [KEY_WAKE_DEBUG_TEXT] and sent as an
     * [ACTION_WAKE_DEBUG] broadcast (extra key "text") so MainActivity can
     * show them live. Unlike [publishStatus] identical consecutive lines are
     * re-sent: this channel is meant to mirror every chunk's score.
     */
    private fun publishWakeDebug(message: String) {
        if (message.isBlank()) return
        Log.d(TAG, message)
        runCatching {
            getSharedPreferences(PREFS_NAME, MODE_PRIVATE)
                .edit()
                .putString(KEY_WAKE_DEBUG_TEXT, message)
                .apply()
            val intent = Intent(ACTION_WAKE_DEBUG).apply {
                setPackage(packageName)
                putExtra(EXTRA_WAKE_DEBUG_TEXT, message)
            }
            sendBroadcast(intent)
        }.onFailure { Log.w(TAG, "publishWakeDebug failed: ${it.message}") }
    }

    // -----------------------------------------------------------------------
    // Model setup (ONNX Runtime sessions loaded off the audio thread).
    // -----------------------------------------------------------------------

    private fun ensureListening() {
        if (stopped) return
        synchronized(stateLock) { wantListening = true }
        if (hasSessions()) {
            startAudioLoopThread()
            return
        }
        synchronized(stateLock) {
            if (modelLoadingStarted || hasSessions()) return
            modelLoadingStarted = true
        }
        publishStatus("Wake: model loading")
        publishWakeDebug("Model loading...")
        Log.d(TAG, "Loading openWakeWord models from assets/ ...")
        initExecutor.execute { loadModels() }
    }

    private fun hasSessions(): Boolean =
        melSession != null && embeddingSession != null && wakeSession != null

    private fun loadModels() {
        if (stopped) return
        val created = mutableListOf<OrtSession>()
        val loaded: List<OrtSession> = try {
            val env = OrtEnvironment.getEnvironment()
            val options = OrtSession.SessionOptions()
            try {
                options.setIntraOpNumThreads(1)
                options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                val mel = createSession(env, options, ASSET_MEL_MODEL).also { created += it }
                val embedding = createSession(env, options, ASSET_EMBEDDING_MODEL).also { created += it }
                val wake = createSession(env, options, ASSET_WAKE_MODEL).also { created += it }
                listOf(mel, embedding, wake)
            } finally {
                runCatching { options.close() }
            }
        } catch (e: Exception) {
            created.forEach { runCatching { it.close() } }
            Log.e(TAG, "Wake-word model load failed: ${e.message}")
            failAndStop("model load failed", e)
            return
        }

        val shouldListen: Boolean
        synchronized(stateLock) {
            if (stopped || cleanedUp.get()) {
                loaded.forEach { runCatching { it.close() } }
                return
            }
            melSession = loaded[0]
            embeddingSession = loaded[1]
            wakeSession = loaded[2]
            shouldListen = wantListening
        }
        Log.d(TAG, "Wake-word ONNX models ready")
        publishStatus("Wake: model loaded")
        if (shouldListen) startAudioLoopThread()
    }

    private fun createSession(
        env: OrtEnvironment,
        options: OrtSession.SessionOptions,
        assetName: String,
    ): OrtSession {
        val bytes = assets.open(assetName).use { it.readBytes() }
        return env.createSession(bytes, options)
    }

    /**
     * Terminal failure (no model / no permission): publish the exact failure
     * message for the UI, then leave no microphone FGS running.
     */
    private fun failAndStop(reason: String, cause: Throwable? = null) {
        val detail = cause?.message?.takeIf { it.isNotBlank() }
            ?: cause?.toString()
            ?: reason
        publishStatus("Wake: failed — $detail")
        // Exact exception message (when there is one) on the debug readout too.
        publishWakeDebug(detail)
        Log.e(TAG, "Wake-word service stopping: $reason: $detail")
        stopWakeWord(publishOff = false)
    }

    // -----------------------------------------------------------------------
    // Resume (broadcast / intent action) after a wake pause.
    // -----------------------------------------------------------------------

    fun resumeListening() {
        if (stopped) return
        synchronized(stateLock) {
            wantListening = true
            stateLock.notifyAll()
        }
        ensureListening()
    }

    // The flagged overload exists only on API 33+ (used above); the legacy
    // branch below is for API 26–32 where no such overload exists.
    @SuppressLint("UnspecifiedRegisterReceiverFlag")
    private fun registerResumeReceiver() {
        val filter = IntentFilter(ACTION_RESUME_WAKE_WORD)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            registerReceiver(resumeReceiver, filter, Context.RECEIVER_NOT_EXPORTED)
        } else {
            @Suppress("DEPRECATION")
            registerReceiver(resumeReceiver, filter)
        }
    }

    // -----------------------------------------------------------------------
    // Audio loop: one persistent thread that records while [wantListening],
    // pauses the [AudioRecord] on a wake detection, and waits to be resumed.
    // -----------------------------------------------------------------------

    private fun startAudioLoopThread() {
        synchronized(stateLock) {
            if (stopped || !hasSessions()) return
            if (audioThread?.isAlive == true) return
            val thread = Thread({ audioLoop() }, THREAD_NAME)
            audioThread = thread
            thread.start()
        }
    }

    private fun createAudioRecord(): AudioRecord? {
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            Log.w(TAG, "RECORD_AUDIO not granted; cannot open microphone for wake word.")
            failAndStop("RECORD_AUDIO not granted")
            return null
        }
        // openWakeWord models are trained on 16 kHz mono 16-bit PCM; anything
        // else silently degrades detection, so the format is pinned explicitly.
        val minBuffer = AudioRecord.getMinBufferSize(
            SAMPLE_RATE_HZ,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
        )
        val bufferSize = if (minBuffer > 0) {
            maxOf(minBuffer, CHUNK_SAMPLES * 2 * 2)
        } else {
            CHUNK_SAMPLES * 2 * 2
        }
        val record = try {
            AudioRecord(
                MediaRecorder.AudioSource.MIC,
                SAMPLE_RATE_HZ,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT,
                bufferSize,
            )
        } catch (e: Exception) {
            Log.e(TAG, "AudioRecord init failed: ${e.message}")
            publishWakeDebug("AudioRecord init FAILED")
            failAndStop("AudioRecord init failed", e)
            return null
        }
        if (record.state != AudioRecord.STATE_INITIALIZED) {
            Log.e(TAG, "AudioRecord failed to initialise (state=${record.state}).")
            publishWakeDebug("AudioRecord init FAILED")
            runCatching { record.release() }
            failAndStop("AudioRecord not initialized (state=${record.state})")
            return null
        }
        if (record.sampleRate != SAMPLE_RATE_HZ) {
            publishStatus("Wake: AudioRecord sample rate ${record.sampleRate}Hz (expected ${SAMPLE_RATE_HZ}Hz)")
        }
        audioRecord = record
        return record
    }

    private fun audioLoop() {
        val record = audioRecord ?: createAudioRecord()
        if (record == null) {
            clearAudioThread()
            return
        }

        val chunk = ShortArray(CHUNK_SAMPLES)
        val melInput = FloatArray(MEL_INPUT_SAMPLES)
        val overlap = FloatArray(RAW_OVERLAP_SAMPLES)
        val melBuffer = FloatArray(MEL_BUFFER_FRAMES * MEL_BINS)
        val embeddingBuffer = FloatArray(EMBEDDING_BUFFER_FRAMES * EMBEDDING_SIZE)
        try {
            while (!stopped) {
                synchronized(stateLock) {
                    while (!stopped && !wantListening) {
                        try {
                            stateLock.wait()
                        } catch (_: InterruptedException) {
                            Thread.currentThread().interrupt()
                        }
                    }
                }
                if (stopped) break

                var recording = false
                var sessionFailed = false
                try {
                    // Re-checked every session: a reused AudioRecord may have
                    // left STATE_INITIALIZED since it was created.
                    if (record.state != AudioRecord.STATE_INITIALIZED) {
                        publishStatus("Wake: AudioRecord not initialized (state=${record.state})")
                        publishWakeDebug("AudioRecord init FAILED")
                        failAndStop("AudioRecord not initialized (state=${record.state})")
                        break
                    }
                    record.startRecording()
                    recording = record.recordingState == AudioRecord.RECORDSTATE_RECORDING
                    if (!recording) {
                        Log.w(TAG, "AudioRecord did not start recording.")
                        publishStatus("Wake: AudioRecord did not start recording")
                        synchronized(stateLock) { wantListening = false }
                    } else {
                        publishStatus("Wake: listening")
                        publishWakeDebug("Listening (mic active)")
                        acquireWakeLock()

                        // Fresh session: discard any pre-pause audio / scores.
                        java.util.Arrays.fill(overlap, 0f)
                        java.util.Arrays.fill(melBuffer, 0f)
                        java.util.Arrays.fill(embeddingBuffer, 0f)

                        while (!stopped && wantListening) {
                            var filled = 0
                            var readFailed = false
                            while (filled < CHUNK_SAMPLES && !stopped && wantListening) {
                                val read = try {
                                    record.read(chunk, filled, CHUNK_SAMPLES - filled)
                                } catch (e: Exception) {
                                    Log.w(TAG, "AudioRecord.read failed: ${e.message}")
                                    publishStatus("Wake: audio read failed — ${e.message ?: e.toString()}")
                                    publishWakeDebug(e.message?.takeIf { it.isNotBlank() } ?: e.toString())
                                    sessionFailed = true
                                    readFailed = true
                                    break
                                }
                                if (read < 0) {
                                    publishStatus("Wake: audio read error ($read)")
                                    sessionFailed = true
                                    readFailed = true
                                    break
                                }
                                if (read == 0) continue
                                filled += read
                            }
                            if (readFailed) break
                            if (stopped || !wantListening) break
                            if (filled < CHUNK_SAMPLES) continue

                            // 352 samples of lookback + 1280 new samples (1632)
                            // gives exactly 8 STFT frames at a 160-sample hop.
                            System.arraycopy(overlap, 0, melInput, 0, RAW_OVERLAP_SAMPLES)
                            for (i in 0 until CHUNK_SAMPLES) {
                                melInput[RAW_OVERLAP_SAMPLES + i] = chunk[i].toFloat()
                            }
                            System.arraycopy(
                                melInput,
                                MEL_INPUT_SAMPLES - RAW_OVERLAP_SAMPLES,
                                overlap,
                                0,
                                RAW_OVERLAP_SAMPLES,
                            )

                            val melFrames = try {
                                runMel(melInput)
                            } catch (e: Exception) {
                                Log.e(TAG, "Mel inference failed: ${e.message}")
                                failAndStop("wake inference failed", e)
                                sessionFailed = true
                                break
                            }
                            val melFrameCount = melFrames.size / MEL_BINS
                            if (melFrameCount <= 0) {
                                publishWakeDebug("Unexpected mel output size ${melFrames.size}")
                                sessionFailed = true
                                break
                            }
                            val keepFrames = minOf(melFrameCount, MEL_BUFFER_FRAMES)
                            System.arraycopy(
                                melBuffer,
                                keepFrames * MEL_BINS,
                                melBuffer,
                                0,
                                (MEL_BUFFER_FRAMES - keepFrames) * MEL_BINS,
                            )
                            System.arraycopy(
                                melFrames,
                                (melFrameCount - keepFrames) * MEL_BINS,
                                melBuffer,
                                (MEL_BUFFER_FRAMES - keepFrames) * MEL_BINS,
                                keepFrames * MEL_BINS,
                            )

                            val embedding = try {
                                runEmbedding(melBuffer)
                            } catch (e: Exception) {
                                Log.e(TAG, "Embedding inference failed: ${e.message}")
                                failAndStop("wake inference failed", e)
                                sessionFailed = true
                                break
                            }
                            if (embedding.size != EMBEDDING_SIZE) {
                                publishWakeDebug("Unexpected embedding output size ${embedding.size}")
                                sessionFailed = true
                                break
                            }
                            System.arraycopy(
                                embeddingBuffer,
                                EMBEDDING_SIZE,
                                embeddingBuffer,
                                0,
                                (EMBEDDING_BUFFER_FRAMES - 1) * EMBEDDING_SIZE,
                            )
                            System.arraycopy(
                                embedding,
                                0,
                                embeddingBuffer,
                                (EMBEDDING_BUFFER_FRAMES - 1) * EMBEDDING_SIZE,
                                EMBEDDING_SIZE,
                            )

                            val score = try {
                                runWake(embeddingBuffer)
                            } catch (e: Exception) {
                                Log.e(TAG, "Wake classifier inference failed: ${e.message}")
                                failAndStop("wake inference failed", e)
                                sessionFailed = true
                                break
                            }
                            publishWakeDebug(String.format(Locale.US, "Wake score: %.2f", score))
                            if (score >= WAKE_THRESHOLD) {
                                onWakeDetected(record, score)
                                break
                            }
                        }
                    }
                } catch (e: SecurityException) {
                    Log.w(TAG, "Microphone access denied while recording: ${e.message}")
                    failAndStop("microphone permission missing", e)
                    break
                } catch (e: IllegalStateException) {
                    Log.w(TAG, "AudioRecord state error: ${e.message}")
                    publishStatus("Wake: audio error — ${e.message ?: e.toString()}")
                    publishWakeDebug(e.message?.takeIf { it.isNotBlank() } ?: e.toString())
                    synchronized(stateLock) { wantListening = false }
                } finally {
                    releaseWakeLock()
                    if (recording) {
                        runCatching {
                            if (record.recordingState == AudioRecord.RECORDSTATE_RECORDING) {
                                record.stop()
                            }
                        }
                    }
                }

                if (stopped) break
                if (sessionFailed && wantListening) {
                    // Avoid a hot retry loop on a wedged input device.
                    try {
                        Thread.sleep(500L)
                    } catch (_: InterruptedException) {
                        Thread.currentThread().interrupt()
                    }
                }
            }
        } finally {
            clearAudioThread()
        }
    }

    private fun clearAudioThread() {
        synchronized(stateLock) {
            if (audioThread === Thread.currentThread()) audioThread = null
        }
    }

    // -----------------------------------------------------------------------
    // openWakeWord ONNX inference: mel -> embedding -> wake classifier.
    // -----------------------------------------------------------------------

    private fun runMel(input: FloatArray): FloatArray {
        val session = melSession ?: throw IllegalStateException("melspectrogram model not loaded")
        return runModel(session, input, longArrayOf(1L, input.size.toLong()))
    }

    private fun runEmbedding(melBuffer: FloatArray): FloatArray {
        val session = embeddingSession ?: throw IllegalStateException("embedding model not loaded")
        return runModel(
            session,
            melBuffer,
            longArrayOf(1L, MEL_BUFFER_FRAMES.toLong(), MEL_BINS.toLong(), 1L),
        )
    }

    private fun runWake(embeddingBuffer: FloatArray): Float {
        val session = wakeSession ?: throw IllegalStateException("wake model not loaded")
        val output = runModel(
            session,
            embeddingBuffer,
            longArrayOf(1L, EMBEDDING_BUFFER_FRAMES.toLong(), EMBEDDING_SIZE.toLong()),
        )
        if (output.isEmpty()) throw IllegalStateException("wake model returned no score")
        return output[0]
    }

    private fun runModel(session: OrtSession, input: FloatArray, shape: LongArray): FloatArray {
        val env = OrtEnvironment.getEnvironment()
        val inputName = session.inputNames.firstOrNull()
            ?: throw IllegalStateException("model has no input")
        var tensor: OnnxTensor? = null
        var result: OrtSession.Result? = null
        try {
            tensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(input), shape)
            result = session.run(Collections.singletonMap(inputName, tensor))
            val outputValue = result.get(0) as? OnnxTensor
                ?: throw IllegalStateException("model returned no output tensor")
            val flat = ArrayList<Float>(input.size.coerceAtLeast(1))
            flattenFloats(outputValue.value, flat)
            return flat.toFloatArray()
        } finally {
            runCatching { result?.close() }
            runCatching { tensor?.close() }
        }
    }

    private fun flattenFloats(value: Any?, out: MutableList<Float>) {
        when (value) {
            is Float -> out.add(value)
            is FloatArray -> for (v in value) out.add(v)
            is Array<*> -> for (item in value) flattenFloats(item, out)
            is FloatBuffer -> while (value.hasRemaining()) out.add(value.get())
        }
    }

    /**
     * Wake word detected. Runs on the audio thread, in spec order: pause the
     * [AudioRecord] first (stop listening immediately), buzz ~60 ms, then
     * launch [MainActivity] asking it to auto-start dictation with
     * [EXTRA_AUTO_LISTEN].
     */
    private fun onWakeDetected(record: AudioRecord, score: Float) {
        synchronized(stateLock) {
            if (!wantListening) return
            wantListening = false
        }
        Log.d(TAG, "Wake word detected (score=$score)")
        publishStatus(String.format(Locale.US, "Wake: detected (score=%.2f)", score))

        runCatching { record.stop() }
        vibrateBriefly()
        launchMainActivity()
    }

    private fun vibrateBriefly() {
        val vibrator: Vibrator? = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            runCatching { getSystemService(VibratorManager::class.java)?.defaultVibrator }
                .getOrNull()
        } else {
            @Suppress("DEPRECATION")
            runCatching { getSystemService(Context.VIBRATOR_SERVICE) as? Vibrator }.getOrNull()
        }
        runCatching {
            vibrator?.vibrate(
                VibrationEffect.createOneShot(WAKE_VIBRATION_MS, VibrationEffect.DEFAULT_AMPLITUDE)
            )
        }.onFailure { Log.w(TAG, "Wake vibration failed: ${it.message}") }
    }

    private fun launchMainActivity() {
        val intent = Intent(this, MainActivity::class.java).apply {
            flags = Intent.FLAG_ACTIVITY_NEW_TASK or
                Intent.FLAG_ACTIVITY_SINGLE_TOP or
                Intent.FLAG_ACTIVITY_REORDER_TO_FRONT
            putExtra(EXTRA_AUTO_LISTEN, true)
        }
        runCatching { startActivity(intent) }
            .onFailure { Log.w(TAG, "Failed to launch MainActivity: ${it.message}") }
    }

    private fun acquireWakeLock() {
        runCatching { if (wakeLock?.isHeld != true) wakeLock?.acquire() }
    }

    private fun releaseWakeLock() {
        runCatching { if (wakeLock?.isHeld == true) wakeLock?.release() }
    }

    companion object {
        private const val TAG = "MaddyWakeWord"

        /** Extra set when MainActivity is launched by a wake phrase: auto-start listening. */
        const val EXTRA_AUTO_LISTEN = "com.maddy.control.EXTRA_AUTO_LISTEN"

        /** Broadcast / service-action asking the service to resume listening after a wake. */
        const val ACTION_RESUME_WAKE_WORD = "com.maddy.control.ACTION_RESUME_WAKE_WORD"

        const val ACTION_START_WAKE_WORD = "com.maddy.control.ACTION_START_WAKE_WORD"
        const val ACTION_STOP_WAKE_WORD = "com.maddy.control.ACTION_STOP_WAKE_WORD"

        /** Broadcast carrying the latest one-line wake-word status for the UI. */
        const val ACTION_WAKE_STATUS = "com.maddy.control.ACTION_WAKE_STATUS"
        const val EXTRA_WAKE_STATUS = "com.maddy.control.EXTRA_WAKE_STATUS"

        /** SharedPreferences file/key carrying the same status across activity restarts. */
        const val PREFS_NAME = "maddy_prefs"
        const val KEY_WAKE_STATUS = "wake_status"

        /** Broadcast carrying the latest live wake-word diagnostic line (temporary debug). */
        const val ACTION_WAKE_DEBUG = "com.maddy.control.ACTION_WAKE_DEBUG"

        /** Extra key for the debug line; the literal key is "text". */
        const val EXTRA_WAKE_DEBUG_TEXT = "text"

        /** SharedPreferences key carrying the same debug line across activity restarts. */
        const val KEY_WAKE_DEBUG_TEXT = "wake_debug_text"

        private const val CHANNEL_ID = "maddy_wake_word"
        private const val NOTIFICATION_ID = 1001
        private const val REQUEST_STOP = 2001
        private const val REQUEST_OPEN = 2002

        private const val ASSET_MEL_MODEL = "melspectrogram.onnx"
        private const val ASSET_EMBEDDING_MODEL = "embedding_model.onnx"
        private const val ASSET_WAKE_MODEL = "hey_maddy.onnx"

        private const val SAMPLE_RATE_HZ = 16000
        private const val CHUNK_SAMPLES = 1280 // 80 ms at 16 kHz
        private const val WAKE_VIBRATION_MS = 60L
        private const val THREAD_NAME = "MaddyWakeWord"

        /** Trigger threshold for the hey_maddy classifier; tune on the OPPO K13. */
        private const val WAKE_THRESHOLD = 0.5f

        /**
         * openWakeWord pipeline geometry:
         * - STFT window 512, hop 160 => 352 samples of lookback + 1280 new
         *   samples yields exactly 8 new mel frames per 80 ms chunk.
         * - melspectrogram model outputs 32 mel bins per frame.
         * - embedding model consumes the last 76 mel frames (760 ms) and
         *   outputs a 96-float embedding.
         * - hey_maddy classifier consumes the last 16 embeddings (1.28 s).
         */
        private const val MEL_BINS = 32
        private const val MEL_BUFFER_FRAMES = 76
        private const val RAW_OVERLAP_SAMPLES = 512 - 160 // 352
        private const val MEL_INPUT_SAMPLES = RAW_OVERLAP_SAMPLES + CHUNK_SAMPLES // 1632
        private const val EMBEDDING_SIZE = 96
        private const val EMBEDDING_BUFFER_FRAMES = 16
    }
}
