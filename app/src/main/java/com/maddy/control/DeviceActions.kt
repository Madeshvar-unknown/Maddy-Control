package com.maddy.control

import android.content.ContentUris
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.media.AudioManager
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.ContactsContract
import android.provider.MediaStore
import android.provider.Settings
import android.util.Log
import java.io.File
import java.io.FileInputStream
import java.security.MessageDigest
import java.util.Locale
import kotlin.math.roundToInt

/** Standard Android system and file actions (no Accessibility Service used). */
class DeviceActions(context: Context) {

    private val appContext = context.applicationContext

    /** Result of [resolveAndLaunch]; [label] is the display name of the matched app. */
    data class Launch(val launched: Boolean, val label: String?, val packageName: String?)

    /** Result of [sendWhatsAppMessage]; [chatOpened] means the composer is pre-filled. */
    data class WhatsAppSend(val started: Boolean, val chatOpened: Boolean, val detail: String)

    /** Result of file-tool actions (`find_duplicates`, `organize_files`, `open_pdf`). */
    data class ActionReport(val ok: Boolean, val log: String, val message: String)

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
     * Opens a settings surface for [type]: "developer", "usb_debugging", "wifi",
     * "internet", "bluetooth", "display", "volume", or the main Settings app.
     */
    fun openSettingsPanel(type: String): Boolean {
        val normalized = type.trim().lowercase(Locale.US).replace('-', '_').replace(' ', '_')
        val actions = when (normalized) {
            "developer", "developer_options", "usb_debugging", "usb" ->
                listOf(Settings.ACTION_APPLICATION_DEVELOPMENT_SETTINGS, Settings.ACTION_SETTINGS)
            "wifi", "wi_fi", "wireless" -> listOf(Settings.ACTION_WIFI_SETTINGS)
            "internet" -> buildList {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    add(Settings.Panel.ACTION_INTERNET_CONNECTIVITY)
                }
                add(Settings.ACTION_WIFI_SETTINGS)
            }
            "bluetooth" -> listOf(Settings.ACTION_BLUETOOTH_SETTINGS)
            "display", "screen" -> listOf(Settings.ACTION_DISPLAY_SETTINGS)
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

    // -----------------------------------------------------------------------
    // Needle 3 file tools (safe, non-destructive scoped-storage checks).
    // -----------------------------------------------------------------------

    /** Scans [folder] for duplicate files by size and SHA-256 when readable. */
    fun findDuplicates(folder: String = "Downloads"): ActionReport {
        val targetName = folder.trim().ifEmpty { "Downloads" }
        val dir = resolveFolder(targetName)
        if (!dir.exists() || !dir.isDirectory) {
            return ActionReport(
                ok = false,
                log = "find_duplicates($targetName): folder not found",
                message = "I couldn't find the $targetName folder.",
            )
        }
        val rootEntries = runCatching { dir.listFiles() }.getOrNull()
        if (rootEntries == null) {
            return ActionReport(
                ok = false,
                log = "find_duplicates($targetName): storage permission required",
                message = "Storage access is needed to scan $targetName for duplicates.",
            )
        }

        val bySize = HashMap<Long, MutableList<File>>()
        var scanned = 0
        val stack = ArrayDeque<File>()
        rootEntries.forEach(stack::addLast)
        while (stack.isNotEmpty() && scanned < MAX_SCAN_FILES) {
            val file = stack.removeFirst()
            if (file.isDirectory) {
                runCatching { file.listFiles() }.getOrNull()?.forEach(stack::addLast)
            } else if (file.isFile) {
                scanned += 1
                val size = file.length()
                if (size > 0L) bySize.getOrPut(size) { mutableListOf() }.add(file)
            }
        }

        val byHash = HashMap<String, MutableList<File>>()
        for ((_, candidates) in bySize) {
            if (candidates.size < 2) continue
            for (file in candidates) {
                val hash = sha256Of(file) ?: continue
                byHash.getOrPut(hash) { mutableListOf() }.add(file)
            }
        }

        val dupGroups = byHash.values.filter { it.size >= 2 }
        if (dupGroups.isEmpty()) {
            return ActionReport(
                ok = true,
                log = "find_duplicates($targetName): scanned $scanned files · 0 groups",
                message = "Scanned $scanned files in $targetName — no duplicates found.",
            )
        }

        val extraFiles = dupGroups.sumOf { it.size - 1 }
        val sample = dupGroups.take(3).joinToString(", ") { group -> group.first().name }
        return ActionReport(
            ok = true,
            log = "find_duplicates($targetName): ${dupGroups.size} groups ($extraFiles extras)",
            message = "Found ${dupGroups.size} duplicate group(s) ($extraFiles extra file(s)) in $targetName: $sample.",
        )
    }

    /** Previews how files in [folder] would be grouped by file type without moving them. */
    fun organizeFiles(folder: String = "Downloads"): ActionReport {
        val targetName = folder.trim().ifEmpty { "Downloads" }
        val dir = resolveFolder(targetName)
        if (!dir.exists() || !dir.isDirectory) {
            return ActionReport(
                ok = false,
                log = "organize_files($targetName): folder not found",
                message = "I couldn't find the $targetName folder.",
            )
        }
        val files = runCatching { dir.listFiles()?.filter { it.isFile } }.getOrNull()
        if (files == null) {
            return ActionReport(
                ok = false,
                log = "organize_files($targetName): storage permission required",
                message = "Storage access is needed to organize $targetName.",
            )
        }
        if (files.isEmpty()) {
            return ActionReport(
                ok = true,
                log = "organize_files($targetName): 0 top-level files",
                message = "No loose files to organize in $targetName.",
            )
        }

        val counts = linkedMapOf<String, Int>()
        for (file in files) {
            val bucket = categoryFor(file.extension.lowercase(Locale.US))
            counts[bucket] = (counts[bucket] ?: 0) + 1
        }
        val summary = counts.entries.joinToString(", ") { (bucket, count) -> "$bucket ($count)" }
        return ActionReport(
            ok = true,
            log = "organize_files($targetName): preview ${files.size} files -> $summary",
            message = "Ready to organize ${files.size} file(s) in $targetName into: $summary. No files were moved yet.",
        )
    }

    /** Finds a PDF matching [query] via MediaStore and opens it in the default viewer. */
    fun openPdf(query: String): ActionReport {
        val wanted = query.trim().trim('"', '\'')
        if (wanted.isEmpty()) {
            return ActionReport(
                ok = false,
                log = "open_pdf: empty query",
                message = "Tell me which PDF to open.",
            )
        }

        val collection = MediaStore.Files.getContentUri("external")
        val projection = arrayOf(
            MediaStore.Files.FileColumns._ID,
            MediaStore.Files.FileColumns.DISPLAY_NAME,
        )
        val selection = "${MediaStore.Files.FileColumns.MIME_TYPE} = ?"
        val selectionArgs = arrayOf("application/pdf")
        val sortOrder = "${MediaStore.Files.FileColumns.DATE_MODIFIED} DESC"

        var matchedId: Long? = null
        var matchedName: String? = null
        val terms = wanted.lowercase(Locale.US).split(Regex("\\s+")).filter { it.isNotEmpty() }

        val queryResult = runCatching {
            appContext.contentResolver.query(
                collection,
                projection,
                selection,
                selectionArgs,
                sortOrder,
            )?.use { cursor ->
                val idIndex = cursor.getColumnIndex(MediaStore.Files.FileColumns._ID)
                val nameIndex = cursor.getColumnIndex(MediaStore.Files.FileColumns.DISPLAY_NAME)
                if (idIndex < 0 || nameIndex < 0) return@use
                while (cursor.moveToNext()) {
                    val displayName = cursor.getString(nameIndex).orEmpty()
                    val lower = displayName.lowercase(Locale.US)
                    if (lower.contains(wanted.lowercase(Locale.US)) ||
                        terms.all { lower.contains(it) }
                    ) {
                        matchedId = cursor.getLong(idIndex)
                        matchedName = displayName
                        break
                    }
                }
            }
        }

        if (queryResult.isFailure) {
            return ActionReport(
                ok = false,
                log = "open_pdf($wanted): query failed · ${queryResult.exceptionOrNull()?.message}",
                message = "Couldn't search PDFs — storage permission may be required.",
            )
        }

        val id = matchedId ?: return ActionReport(
            ok = false,
            log = "open_pdf($wanted): no match",
            message = "I couldn't find a PDF matching \"$wanted\".",
        )

        val uri = ContentUris.withAppendedId(collection, id)
        val viewIntent = Intent(Intent.ACTION_VIEW).apply {
            setDataAndType(uri, "application/pdf")
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        val opened = runCatching { appContext.startActivity(viewIntent) }.isSuccess
        val label = matchedName?.ifBlank { "$wanted.pdf" } ?: "$wanted.pdf"
        return if (opened) {
            ActionReport(
                ok = true,
                log = "open_pdf($wanted) -> $label",
                message = "Opening $label.",
            )
        } else {
            ActionReport(
                ok = false,
                log = "open_pdf($wanted): no PDF viewer for $label",
                message = "Found $label, but no PDF viewer could open it.",
            )
        }
    }

    @Suppress("DEPRECATION")
    private fun resolveFolder(name: String): File {
        val dirType = when (name.trim().lowercase(Locale.US)) {
            "download", "downloads" -> Environment.DIRECTORY_DOWNLOADS
            "document", "documents", "docs" -> Environment.DIRECTORY_DOCUMENTS
            "picture", "pictures", "photos" -> Environment.DIRECTORY_PICTURES
            "dcim", "camera" -> Environment.DIRECTORY_DCIM
            "music", "audio" -> Environment.DIRECTORY_MUSIC
            "movie", "movies", "video", "videos" -> Environment.DIRECTORY_MOVIES
            else -> null
        }
        return if (dirType != null) {
            Environment.getExternalStoragePublicDirectory(dirType)
        } else {
            File(Environment.getExternalStorageDirectory(), name.trim())
        }
    }

    private fun sha256Of(file: File): String? = runCatching {
        val digest = MessageDigest.getInstance("SHA-256")
        FileInputStream(file).use { input ->
            val buffer = ByteArray(64 * 1024)
            while (true) {
                val read = input.read(buffer)
                if (read <= 0) break
                digest.update(buffer, 0, read)
            }
        }
        digest.digest().joinToString("") { "%02x".format(it) }
    }.getOrNull()

    private fun categoryFor(ext: String): String = when (ext) {
        "pdf" -> "PDFs"
        "jpg", "jpeg", "png", "webp", "gif", "heic", "bmp" -> "Images"
        "mp4", "mkv", "mov", "avi", "webm" -> "Videos"
        "mp3", "wav", "m4a", "flac", "ogg", "aac" -> "Audio"
        "doc", "docx", "txt", "md", "rtf", "xls", "xlsx", "csv", "ppt", "pptx" -> "Documents"
        "zip", "rar", "7z", "tar", "gz" -> "Archives"
        "apk", "xapk", "apks" -> "APKs"
        else -> "Other"
    }

    private companion object {
        const val TAG = "MaddyControl"
        const val WHATSAPP_PACKAGE = "com.whatsapp"
        const val MAX_SCAN_FILES = 5_000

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
