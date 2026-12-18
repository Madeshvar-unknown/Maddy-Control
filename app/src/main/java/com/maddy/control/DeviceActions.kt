package com.maddy.control

import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.media.AudioManager
import android.net.Uri
import android.os.Build
import android.provider.ContactsContract
import android.provider.Settings
import android.util.Log
import kotlin.math.roundToInt

/** Thin wrappers around system actions that do not need the accessibility service. */
class DeviceActions(context: Context) {

    private val appContext = context.applicationContext

    /** Result of [resolveAndLaunch]; [label] is the display name of the matched app. */
    data class Launch(val launched: Boolean, val label: String?, val packageName: String?)

    /** Result of [sendWhatsAppMessage]; [chatOpened] means the composer is pre-filled. */
    data class WhatsAppSend(val started: Boolean, val chatOpened: Boolean, val detail: String)

    fun launchApp(packageName: String): Boolean {
        val intent = appContext.packageManager.getLaunchIntentForPackage(packageName) ?: return false
        intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        return runCatching {
            appContext.startActivity(intent)
            true
        }.getOrDefault(false)
    }

    // -----------------------------------------------------------------------
    // Phase 3: launch any installed app by spoken name.
    // -----------------------------------------------------------------------

    /**
     * Launches [query], which is either a package name (`com.whatsapp`, what the
     * Rust aliases return) or a spoken display name (`youtube`, `banking`).
     */
    fun openAppByName(query: String): Boolean = resolveAndLaunch(query).launched

    /**
     * Resolves [query] to an installed launcher activity: aliases first, then an
     * exact label match, then a `contains` match over every launchable app.
     */
    fun resolveAndLaunch(query: String): Launch {
        val wanted = query.trim().trim('"', '\'')
        if (wanted.isEmpty()) return Launch(false, null, null)

        // Package name straight from the Rust alias table.
        if (wanted.contains('.')) {
            val label = appLabel(wanted)
            if (launchApp(wanted)) return Launch(true, label, wanted)
        }

        val apps = launchableApps()
        if (apps.isEmpty()) {
            return Launch(false, null, wanted)
        }

        val alias = QUICK_ALIASES[wanted.lowercase()]
        val terms = listOfNotNull(alias, wanted).distinct()

        val match = terms.asSequence()
            .flatMap { term ->
                sequenceOf(
                    apps.firstOrNull { it.second.equals(term, ignoreCase = true) },
                    apps.firstOrNull { it.second.contains(term, ignoreCase = true) },
                )
            }
            .filterNotNull()
            .firstOrNull()

        if (match == null) return Launch(false, null, wanted)
        return Launch(launchApp(match.first), match.second, match.first)
    }

    /** (packageName, label) for every app that has a launcher icon. */
    private fun launchableApps(): List<Pair<String, String>> {
        val intent = Intent(Intent.ACTION_MAIN).addCategory(Intent.CATEGORY_LAUNCHER)
        val manager = appContext.packageManager
        val resolved = runCatching {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                manager.queryIntentActivities(intent, PackageManager.ResolveInfoFlags.of(0L))
            } else {
                @Suppress("DEPRECATION")
                manager.queryIntentActivities(intent, 0)
            }
        }.getOrDefault(emptyList())

        val seen = HashSet<String>()
        return resolved.mapNotNull { info ->
            val pkg = info.activityInfo?.packageName ?: return@mapNotNull null
            if (pkg == appContext.packageName || !seen.add(pkg)) return@mapNotNull null
            val label = runCatching { info.loadLabel(manager)?.toString().orEmpty() }.getOrDefault("")
            pkg to label.trim()
        }.filter { it.second.isNotEmpty() }
    }

    private fun appLabel(packageName: String): String = runCatching {
        val manager = appContext.packageManager
        manager.getApplicationLabel(manager.getApplicationInfo(packageName, 0)).toString()
    }.getOrDefault(packageName)

    // -----------------------------------------------------------------------
    // Phase 3: hands-free WhatsApp.
    // -----------------------------------------------------------------------

    fun hasContactsPermission(): Boolean =
        appContext.checkSelfPermission(android.Manifest.permission.READ_CONTACTS) ==
            PackageManager.PERMISSION_GRANTED

    /** First phone number whose contact display name matches [name], or null. */
    fun resolveContactNumber(name: String): String? {
        if (!hasContactsPermission()) return null
        val wanted = name.trim()
        if (wanted.isEmpty()) return null

        val projection = arrayOf(
            ContactsContract.CommonDataKinds.Phone.DISPLAY_NAME,
            ContactsContract.CommonDataKinds.Phone.NUMBER,
        )

        var partial: String? = null
        runCatching {
            appContext.contentResolver.query(
                ContactsContract.CommonDataKinds.Phone.CONTENT_URI,
                projection,
                null,
                null,
                ContactsContract.CommonDataKinds.Phone.DISPLAY_NAME + " ASC",
            )?.use { cursor ->
                val nameIndex = cursor.getColumnIndex(projection[0])
                val numberIndex = cursor.getColumnIndex(projection[1])
                if (nameIndex < 0 || numberIndex < 0) return@use
                while (cursor.moveToNext()) {
                    val display = cursor.getString(nameIndex)?.trim().orEmpty()
                    val number = cursor.getString(numberIndex)?.trim().orEmpty()
                    if (display.isEmpty() || digitsOf(number).length < 6) continue

                    if (display.equals(wanted, ignoreCase = true) ||
                        display.substringBefore(' ').equals(wanted, ignoreCase = true)
                    ) {
                        return number
                    }
                    if (partial == null && display.contains(wanted, ignoreCase = true)) {
                        partial = number
                    }
                }
            }
        }.onFailure { Log.w(TAG, "Contact lookup failed: ${it.message}") }

        return partial
    }

    /**
     * Opens the WhatsApp chat for [contact] with [message] pre-filled, or the app
     * itself when the contact cannot be resolved. Needs [hasContactsPermission].
     */
    fun sendWhatsAppMessage(contact: String, message: String): WhatsAppSend {
        val number = resolveContactNumber(contact)
        if (number.isNullOrBlank()) {
            val opened = openWhatsApp()
            return WhatsAppSend(
                started = opened,
                chatOpened = false,
                detail = "no number for \"$contact\" · WhatsApp opened -> $opened",
            )
        }

        val digits = digitsOf(number)
        val uri = Uri.parse("https://api.whatsapp.com/send?phone=$digits&text=${Uri.encode(message)}")

        val direct = runCatching {
            appContext.startActivity(
                Intent(Intent.ACTION_VIEW, uri)
                    .setPackage(WHATSAPP_PACKAGE)
                    .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK),
            )
            true
        }.getOrDefault(false)

        if (direct) {
            return WhatsAppSend(true, true, "chat opened for $contact (+$digits)")
        }

        val generic = runCatching {
            appContext.startActivity(
                Intent(Intent.ACTION_VIEW, uri).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK),
            )
            true
        }.getOrDefault(false)

        if (generic) {
            return WhatsAppSend(true, true, "chat opened via link for $contact (+$digits)")
        }

        val opened = openWhatsApp()
        return WhatsAppSend(opened, false, "link refused · WhatsApp opened -> $opened")
    }

    /** Opens the WhatsApp chat for [contact] without a pre-filled message. */
    fun openWhatsAppChat(contact: String): WhatsAppSend = sendWhatsAppMessage(contact, "")

    /** Fallback: just open WhatsApp so the user can pick the chat. */
    fun openWhatsApp(): Boolean {
        if (launchApp(WHATSAPP_PACKAGE)) return true
        val market = Intent(Intent.ACTION_VIEW, Uri.parse("market://details?id=$WHATSAPP_PACKAGE"))
            .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        return runCatching {
            appContext.startActivity(market)
            true
        }.getOrDefault(false)
    }

    private fun digitsOf(number: String): String = number.filter { it.isDigit() }

    // -----------------------------------------------------------------------
    // Phase 1/2 actions.
    // -----------------------------------------------------------------------

    fun setTorch(enabled: Boolean): Boolean {
        val manager = appContext.getSystemService(Context.CAMERA_SERVICE) as? CameraManager ?: return false
        return runCatching {
            val cameraId = manager.cameraIdList.firstOrNull { id ->
                val characteristics = manager.getCameraCharacteristics(id)
                characteristics.get(CameraCharacteristics.FLASH_INFO_AVAILABLE) == true &&
                    characteristics.get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_BACK
            } ?: return false
            manager.setTorchMode(cameraId, enabled)
            true
        }.getOrDefault(false)
    }

    fun setVolumePercent(streamType: Int, percent: Int) {
        val audio = appContext.getSystemService(Context.AUDIO_SERVICE) as? AudioManager ?: return
        val max = audio.getStreamMaxVolume(streamType)
        val target = (max * percent.coerceIn(0, 100) / 100f).roundToInt().coerceIn(0, max)
        audio.setStreamVolume(streamType, target, 0)
    }

    /**
     * Opens a settings surface for [type]: "wifi", "internet", "bluetooth", "volume"
     * or anything else for the main Settings app.
     */
    fun openSettingsPanel(type: String): Boolean {
        val actions = when (type.lowercase()) {
            "wifi", "wi-fi", "wireless" -> listOf(Settings.ACTION_WIFI_SETTINGS)
            "internet" -> buildList {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) add(Settings.Panel.ACTION_INTERNET_CONNECTIVITY)
                add(Settings.ACTION_WIFI_SETTINGS)
            }
            "bluetooth" -> listOf(Settings.ACTION_BLUETOOTH_SETTINGS)
            "volume", "sound", "audio" -> listOf(Settings.ACTION_SOUND_SETTINGS)
            else -> listOf(Settings.ACTION_SETTINGS)
        }

        for (action in actions) {
            val intent = Intent(action).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            val started = runCatching { appContext.startActivity(intent) }.isSuccess
            if (started) return true
        }
        return false
    }

    private companion object {
        const val TAG = "MaddyControl"
        const val WHATSAPP_PACKAGE = "com.whatsapp"

        /** Common names and STT typos mapped to a display label. */
        val QUICK_ALIASES: Map<String, String> = mapOf(
            "yt" to "YouTube",
            "youtube" to "YouTube",
            "wa" to "WhatsApp",
            "wapp" to "WhatsApp",
            "whats app" to "WhatsApp",
            "cam" to "Camera",
            "camera" to "Camera",
            "calc" to "Calculator",
            "calculator" to "Calculator",
            "fb" to "Facebook",
            "ig" to "Instagram",
            "insta" to "Instagram",
            "tg" to "Telegram",
            "maps" to "Maps",
            "gmail" to "Gmail",
            "chrome" to "Chrome",
            "browser" to "Chrome",
            "settings" to "Settings",
            "setting" to "Settings",
            "msg" to "Messages",
            "messages" to "Messages",
            "phone" to "Phone",
            "dialer" to "Phone",
            "spotify" to "Spotify",
            "netflix" to "Netflix",
            "discord" to "Discord",
            "play store" to "Google Play Store",
            "playstore" to "Google Play Store",
            "photos" to "Photos",
            "gallery" to "Gallery",
            "clock" to "Clock",
            "alarm" to "Clock",
            "files" to "Files",
        )
    }
}
