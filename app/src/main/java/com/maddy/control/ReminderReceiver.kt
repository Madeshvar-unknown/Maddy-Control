package com.maddy.control

import android.Manifest
import android.app.AlarmManager
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.media.AudioAttributes
import android.media.RingtoneManager
import android.os.Build
import android.util.Log
import androidx.core.app.NotificationCompat
import androidx.core.app.NotificationManagerCompat

/**
 * Fires offline reminder notifications with sound, vibration, and a **Done**
 * action button. Also schedules/cancels [AlarmManager] triggers with a safe
 * fallback when exact-alarm permission is not granted (e.g. ColorOS defaults).
 */
class ReminderReceiver : BroadcastReceiver() {

    override fun onReceive(context: Context, intent: Intent?) {
        val action = intent?.action ?: return
        val reminderId = intent.getLongExtra(EXTRA_REMINDER_ID, -1L)
        if (reminderId <= 0L) return

        val store = ReminderStore(context)
        when (action) {
            ACTION_DONE -> {
                runCatching { store.markDone(reminderId) }
                    .onFailure { Log.w(TAG, "markDone failed for #$reminderId: ${it.message}") }
                cancel(context, reminderId)
                NotificationManagerCompat.from(context).cancel(notificationId(reminderId))
            }
            ACTION_FIRE -> {
                val reminder = runCatching { store.getById(reminderId) }.getOrNull()
                if (reminder != null && reminder.isDone) return
                val title = reminder?.title
                    ?: intent.getStringExtra(EXTRA_REMINDER_TITLE)?.takeIf { it.isNotBlank() }
                    ?: "Reminder"
                showNotification(context, reminderId, title)
            }
        }
    }

    private fun showNotification(context: Context, reminderId: Long, title: String) {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
            context.checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) !=
            PackageManager.PERMISSION_GRANTED
        ) {
            Log.w(TAG, "POST_NOTIFICATIONS not granted; cannot display reminder #$reminderId")
            return
        }

        ensureChannel(context)

        val openIntent = Intent(context, MainActivity::class.java).apply {
            flags = Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_CLEAR_TOP
        }
        val openPending = PendingIntent.getActivity(
            context,
            notificationId(reminderId),
            openIntent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )

        val doneIntent = Intent(context, ReminderReceiver::class.java).apply {
            action = ACTION_DONE
            putExtra(EXTRA_REMINDER_ID, reminderId)
        }
        val donePending = PendingIntent.getBroadcast(
            context,
            notificationId(reminderId) + DONE_REQUEST_OFFSET,
            doneIntent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )

        val soundUri = RingtoneManager.getDefaultUri(RingtoneManager.TYPE_NOTIFICATION)
        val notification = NotificationCompat.Builder(context, CHANNEL_ID)
            .setSmallIcon(android.R.drawable.ic_lock_idle_alarm)
            .setContentTitle("Maddy Reminder")
            .setContentText(title)
            .setStyle(NotificationCompat.BigTextStyle().bigText(title))
            .setPriority(NotificationCompat.PRIORITY_HIGH)
            .setCategory(NotificationCompat.CATEGORY_REMINDER)
            .setSound(soundUri)
            .setVibrate(VIBRATION_PATTERN)
            .setAutoCancel(true)
            .setContentIntent(openPending)
            .addAction(android.R.drawable.ic_menu_close_clear_cancel, "Done", donePending)
            .build()

        runCatching {
            NotificationManagerCompat.from(context).notify(notificationId(reminderId), notification)
        }.onFailure { error ->
            Log.w(TAG, "Failed to post reminder notification #$reminderId: ${error.message}")
        }
    }

    companion object {
        private const val TAG = "MaddyReminder"
        const val ACTION_FIRE = "com.maddy.control.REMINDER_FIRE"
        const val ACTION_DONE = "com.maddy.control.REMINDER_DONE"
        const val EXTRA_REMINDER_ID = "reminder_id"
        const val EXTRA_REMINDER_TITLE = "reminder_title"
        private const val CHANNEL_ID = "maddy_reminders"
        private const val NOTIFICATION_ID_BASE = 20_000
        private const val DONE_REQUEST_OFFSET = 100_000
        private val VIBRATION_PATTERN = longArrayOf(0L, 250L, 150L, 250L)

        private fun notificationId(reminderId: Long): Int =
            NOTIFICATION_ID_BASE + (reminderId and 0xFFFFL).toInt()

        private fun firePendingIntent(context: Context, id: Long, title: String): PendingIntent {
            val intent = Intent(context, ReminderReceiver::class.java).apply {
                action = ACTION_FIRE
                putExtra(EXTRA_REMINDER_ID, id)
                putExtra(EXTRA_REMINDER_TITLE, title)
            }
            return PendingIntent.getBroadcast(
                context,
                notificationId(id),
                intent,
                PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
            )
        }

        /**
         * Schedules a reminder alarm. Returns `true` when scheduled with
         * `setExactAndAllowWhileIdle`, or `false` when it fell back to
         * `setAndAllowWhileIdle` (e.g., exact alarm permission not granted).
         */
        fun schedule(context: Context, id: Long, title: String, triggerAtMs: Long): Boolean {
            val alarmManager = context.getSystemService(Context.ALARM_SERVICE) as? AlarmManager
                ?: return false
            val pending = firePendingIntent(context, id, title)
            val canExact = Build.VERSION.SDK_INT < Build.VERSION_CODES.S ||
                runCatching { alarmManager.canScheduleExactAlarms() }.getOrDefault(false)

            if (canExact) {
                val exactOk = runCatching {
                    alarmManager.setExactAndAllowWhileIdle(
                        AlarmManager.RTC_WAKEUP,
                        triggerAtMs,
                        pending,
                    )
                }.isSuccess
                if (exactOk) return true
            }

            runCatching {
                alarmManager.setAndAllowWhileIdle(
                    AlarmManager.RTC_WAKEUP,
                    triggerAtMs,
                    pending,
                )
            }.onFailure { error ->
                Log.w(TAG, "Fallback AlarmManager schedule failed: ${error.message}")
            }
            return false
        }

        fun cancel(context: Context, id: Long) {
            val alarmManager = context.getSystemService(Context.ALARM_SERVICE) as? AlarmManager
                ?: return
            val intent = Intent(context, ReminderReceiver::class.java).apply {
                action = ACTION_FIRE
                putExtra(EXTRA_REMINDER_ID, id)
            }
            val pending = PendingIntent.getBroadcast(
                context,
                notificationId(id),
                intent,
                PendingIntent.FLAG_NO_CREATE or PendingIntent.FLAG_IMMUTABLE,
            ) ?: return
            runCatching { alarmManager.cancel(pending) }
            pending.cancel()
        }

        fun ensureChannel(context: Context) {
            val manager = context.getSystemService(Context.NOTIFICATION_SERVICE) as? NotificationManager
                ?: return
            if (manager.getNotificationChannel(CHANNEL_ID) != null) return
            val soundUri = RingtoneManager.getDefaultUri(RingtoneManager.TYPE_NOTIFICATION)
            val audioAttrs = AudioAttributes.Builder()
                .setUsage(AudioAttributes.USAGE_NOTIFICATION_EVENT)
                .setContentType(AudioAttributes.CONTENT_TYPE_SONIFICATION)
                .build()
            val channel = NotificationChannel(
                CHANNEL_ID,
                "Reminders",
                NotificationManager.IMPORTANCE_HIGH,
            ).apply {
                description = "Offline reminders created by MaddyControl"
                enableVibration(true)
                vibrationPattern = VIBRATION_PATTERN
                setSound(soundUri, audioAttrs)
            }
            manager.createNotificationChannel(channel)
        }
    }
}
