package com.maddy.control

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
import org.json.JSONObject
import org.vosk.Model
import org.vosk.Recognizer
import org.vosk.android.StorageService
import java.io.IOException
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Offline "Hey Maddy" wake word (Phase 4 backend).
 *
 * Runs as a microphone Foreground Service: the small Vosk model is unpacked from
 * `assets/model-en-us/` and a grammar-restricted recognizer over a 16 kHz
 * [AudioRecord] stream only ever produces the wake phrases or `[unk]`.
 *
 * On a wake phrase the microphone is paused immediately, the phone buzzes once,
 * and [MainActivity] is brought forward with [EXTRA_AUTO_LISTEN]. Listening
 * stays paused until something resumes it: an [ACTION_RESUME_WAKE_WORD]
 * broadcast (or service-intent action), which the next phase wires up after
 * the voice command completes.
 */
class WakeWordService : Service() {

    // Typed as java.lang.Object (not Kotlin Any) so wait()/notifyAll() resolve.
    private val stateLock: java.lang.Object = java.lang.Object()

    @Volatile private var stopped = false
    @Volatile private var wantListening = false
    @Volatile private var modelLoadingStarted = false
    @Volatile private var model: Model? = null
    @Volatile private var recognizer: Recognizer? = null
    @Volatile private var audioRecord: AudioRecord? = null
    @Volatile private var audioThread: Thread? = null

    private val cleanedUp = AtomicBoolean(false)
    private val initExecutor = Executors.newSingleThreadExecutor()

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

        // Let the audio thread leave its loop before the native recognizer is
        // closed underneath it (it was signalled above and its read unblocked).
        val thread = synchronized(stateLock) { audioThread }
        if (thread != null && thread !== Thread.currentThread()) {
            runCatching { thread.join(2_000L) }
        }

        if (cleanedUp.compareAndSet(false, true)) {
            synchronized(stateLock) {
                runCatching { recognizer?.close() }
                runCatching { model?.close() }
                runCatching { audioRecord?.release() }
                recognizer = null
                model = null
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

    private fun stopWakeWord() {
        stopped = true
        synchronized(stateLock) {
            wantListening = false
            stateLock.notifyAll()
        }
        runCatching { audioRecord?.stop() }
        removeForeground()
        stopSelf()
    }

    // -----------------------------------------------------------------------
    // Model + recognizer setup (async unpack, recognizer built off-thread).
    // -----------------------------------------------------------------------

    private fun ensureListening() {
        if (stopped) return
        synchronized(stateLock) { wantListening = true }
        if (recognizer != null) {
            startAudioLoopThread()
            return
        }
        synchronized(stateLock) {
            if (modelLoadingStarted || recognizer != null) return
            modelLoadingStarted = true
        }
        Log.d(TAG, "Unpacking wake-word model from assets/$ASSET_MODEL_PATH ...")
        try {
            StorageService.unpack(
                this,
                ASSET_MODEL_PATH,
                MODEL_TARGET_DIR,
                object : StorageService.Callback<Model> {
                    override fun onComplete(loaded: Model) = onModelLoaded(loaded)
                },
                object : StorageService.Callback<IOException> {
                    override fun onComplete(error: IOException) {
                        Log.e(TAG, "Wake-word model unpack failed: ${error.message}")
                        failAndStop("model unpack failed")
                    }
                },
            )
        } catch (e: Exception) {
            Log.e(TAG, "Wake-word model unpack failed: ${e.message}")
            failAndStop("model unpack failed")
        }
    }

    private fun onModelLoaded(loaded: Model) {
        initExecutor.execute {
            if (stopped) {
                runCatching { loaded.close() }
                return@execute
            }
            val created = try {
                Recognizer(loaded, SAMPLE_RATE_HZ.toFloat(), GRAMMAR)
            } catch (e: Exception) {
                Log.e(TAG, "Wake-word recognizer failed to start: ${e.message}")
                runCatching { loaded.close() }
                failAndStop("recognizer start failed")
                return@execute
            }

            val shouldListen: Boolean
            synchronized(stateLock) {
                if (stopped) {
                    runCatching { created.close() }
                    runCatching { loaded.close() }
                    return@execute
                }
                model = loaded
                recognizer = created
                shouldListen = wantListening
            }
            Log.d(TAG, "Wake-word recognizer ready; grammar=$GRAMMAR")
            if (shouldListen) startAudioLoopThread()
        }
    }

    /** Terminal failure (no model / no permission): leave no microphone FGS running. */
    private fun failAndStop(reason: String) {
        Log.e(TAG, "Wake-word service stopping: $reason")
        stopWakeWord()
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
    // pauses the [AudioRecord] on a wake phrase, and waits to be resumed.
    // -----------------------------------------------------------------------

    private fun startAudioLoopThread() {
        synchronized(stateLock) {
            if (stopped || recognizer == null) return
            if (audioThread?.isAlive == true) return
            val thread = Thread({ audioLoop() }, THREAD_NAME)
            audioThread = thread
            thread.start()
        }
    }

    private fun createAudioRecord(): AudioRecord? {
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            Log.w(TAG, "RECORD_AUDIO not granted; cannot open microphone for wake word.")
            failAndStop("microphone permission missing")
            return null
        }
        val minBuffer = AudioRecord.getMinBufferSize(
            SAMPLE_RATE_HZ,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
        )
        val bufferSize = if (minBuffer > 0) maxOf(minBuffer, SAMPLE_RATE_HZ * 2) else SAMPLE_RATE_HZ * 2
        val record = AudioRecord(
            MediaRecorder.AudioSource.MIC,
            SAMPLE_RATE_HZ,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
            bufferSize,
        )
        if (record.state != AudioRecord.STATE_INITIALIZED) {
            Log.e(TAG, "AudioRecord failed to initialise.")
            runCatching { record.release() }
            failAndStop("AudioRecord init failed")
            return null
        }
        audioRecord = record
        return record
    }

    private fun audioLoop() {
        val rec = recognizer
        if (rec == null) {
            clearAudioThread()
            return
        }
        val record = audioRecord ?: createAudioRecord()
        if (record == null) {
            clearAudioThread()
            return
        }

        val buffer = ByteArray(READ_BUFFER_SIZE)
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

                runCatching { rec.reset() }
                var recording = false
                var sessionFailed = false
                try {
                    record.startRecording()
                    recording = record.recordingState == AudioRecord.RECORDSTATE_RECORDING
                    if (!recording) {
                        Log.w(TAG, "AudioRecord did not start recording.")
                        synchronized(stateLock) { wantListening = false }
                    } else {
                        acquireWakeLock()
                        while (!stopped && wantListening) {
                            val read = try {
                                record.read(buffer, 0, buffer.size)
                            } catch (e: Exception) {
                                Log.w(TAG, "AudioRecord.read failed: ${e.message}")
                                sessionFailed = true
                                break
                            }
                            if (read <= 0) {
                                if (read < 0) {
                                    sessionFailed = true
                                    break
                                }
                                continue
                            }

                            val endOfSpeech = rec.acceptWaveForm(buffer, read)

                            // Partial results make the wake word respond without
                            // waiting for an end-of-speech endpoint.
                            val partial = extractText(rec.partialResult, "partial")
                            if (isWakePhrase(partial)) {
                                onWakePhrase(record, partial)
                                break
                            }

                            if (endOfSpeech) {
                                val finalText = extractText(rec.getResult(), "text")
                                runCatching { rec.reset() }
                                if (isWakePhrase(finalText)) {
                                    onWakePhrase(record, finalText)
                                    break
                                }
                            }
                            // Everything else (including "[unk]") is ignored:
                            // the grammar admits nothing else, and we dispose
                            // of it by simply listening on.
                        }
                    }
                } catch (e: SecurityException) {
                    Log.w(TAG, "Microphone access denied while recording: ${e.message}")
                    failAndStop("microphone permission missing")
                    break
                } catch (e: IllegalStateException) {
                    Log.w(TAG, "AudioRecord state error: ${e.message}")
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

    private fun isWakePhrase(text: String): Boolean = text.trim().lowercase(Locale.ROOT) in WAKE_PHRASES

    private fun extractText(json: String?, field: String): String =
        runCatching {
            if (json.isNullOrBlank()) "" else JSONObject(json).optString(field, "")
        }.getOrDefault("").trim().lowercase(Locale.ROOT)

    /**
     * Wake phrase heard. Runs on the audio thread, in spec order: stop the
     * [AudioRecord] first (pause listening immediately), buzz, then launch
     * [MainActivity] asking it to auto-start dictation.
     */
    private fun onWakePhrase(record: AudioRecord, phrase: String) {
        synchronized(stateLock) {
            if (!wantListening) return
            wantListening = false
        }
        Log.d(TAG, "Wake phrase detected: \"$phrase\"")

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

        private const val CHANNEL_ID = "maddy_wake_word"
        private const val NOTIFICATION_ID = 1001
        private const val REQUEST_STOP = 2001
        private const val REQUEST_OPEN = 2002

        private const val ASSET_MODEL_PATH = "model-en-us"
        private const val MODEL_TARGET_DIR = "model"

        private const val SAMPLE_RATE_HZ = 16000
        private const val READ_BUFFER_SIZE = 8192
        private const val WAKE_VIBRATION_MS = 60L
        private const val THREAD_NAME = "MaddyWakeWord"

        /** Grammar-restricted recognizer: only the wake variants or unknown speech. */
        private const val GRAMMAR =
            "[\"hey maddy\", \"hey maddie\", \"hey madi\", \"hey mary\", \"[unk]\"]"

        private val WAKE_PHRASES = setOf("hey maddy", "hey maddie", "hey madi", "hey mary")
    }
}
