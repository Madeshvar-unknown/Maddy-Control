package com.maddy.control

import android.Manifest
import android.bluetooth.BluetoothAdapter
import android.bluetooth.BluetoothManager
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.media.AudioManager
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.AlarmClock
import android.provider.ContactsContract
import android.provider.Settings
import android.util.Log
import androidx.core.content.FileProvider
import java.io.File
import java.text.SimpleDateFormat
import java.util.Calendar
import java.util.Date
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

    /** Duplicate scan report plus the native groups when a deletion preview is needed. */
    data class DuplicateSearch(
        val report: ActionReport,
        val scan: NeedleRouter.DuplicateScan?,
    )

    /** Result of `search_pdfs(query)` returning matching PDF entries from FTS5. */
    data class PdfSearch(
        val report: ActionReport,
        val matches: List<NeedleRouter.PdfMatch>,
    )

    /** Result of `read_pdf_text(path)` from the Rust core. */
    data class PdfText(
        val report: ActionReport,
        val text: String?,
        val scannedOrEmpty: Boolean = false,
    )

    /** Result of `open_settings(section, action)`. */
    data class SettingsReport(
        val ok: Boolean,
        val direct: Boolean,
        val method: String,
        val message: String,
    )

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
    fun openSettingsPanel(type: String): Boolean = openSettings(type, "open").ok

    /**
     * Performs `open_settings(section, action)` without any Accessibility Service.
     *
     * `usb_debugging` with action `on`/`off`/`toggle` writes [Settings.Global.ADB_ENABLED]
     * directly when the app holds WRITE_SECURE_SETTINGS; otherwise it opens Developer
     * Options directly for a manual toggle.
     */
    fun openSettings(section: String, action: String = "open"): SettingsReport {
        val normalizedSection = normalizeSettingsSection(section)
        val normalizedAction = normalizeSettingsAction(action)

        if (normalizedSection == "usb_debugging" &&
            normalizedAction in setOf("on", "off", "toggle")
        ) {
            if (hasWriteSecureSettings()) {
                val current = runCatching {
                    Settings.Global.getInt(
                        appContext.contentResolver,
                        Settings.Global.ADB_ENABLED,
                        0,
                    )
                }.getOrDefault(0)
                val target = when (normalizedAction) {
                    "on" -> 1
                    "off" -> 0
                    else -> if (current == 0) 1 else 0
                }
                val written = runCatching {
                    Settings.Global.putInt(
                        appContext.contentResolver,
                        Settings.Global.ADB_ENABLED,
                        target,
                    )
                }.getOrDefault(false)
                if (written) {
                    val state = if (target == 1) "enabled" else "disabled"
                    return SettingsReport(
                        ok = true,
                        direct = true,
                        method = "direct",
                        message = "USB debugging $state.",
                    )
                }
            }

            val opened = openSettingsIntent(normalizedSection)
            val message = if (opened) {
                "Opening Developer options (USB debugging). Grant WRITE_SECURE_SETTINGS via ADB to toggle it directly."
            } else {
                "Couldn't open Developer options."
            }
            return SettingsReport(
                ok = opened,
                direct = false,
                method = if (opened) "intent" else "error",
                message = message,
            )
        }

        val opened = openSettingsIntent(normalizedSection)
        val label = settingsLabel(normalizedSection)
        return SettingsReport(
            ok = opened,
            direct = false,
            method = if (opened) "intent" else "error",
            message = if (opened) "Opening $label." else "Couldn't open $label.",
        )
    }

    /** Performs `set_wifi(state)` via the Wi-Fi panel (Android 10+), falling back to Wi-Fi settings. */
    fun setWifi(state: String): SettingsReport {
        val target = if (normalizeSettingsAction(state) == "off") "off" else "on"
        val intents = buildList {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                add(Intent(Settings.Panel.ACTION_WIFI))
            }
            add(Intent(Settings.ACTION_WIFI_SETTINGS))
        }
        val opened = startFirstIntent(intents)
        return SettingsReport(
            ok = opened,
            direct = false,
            method = if (opened) "intent" else "error",
            message = if (opened) {
                "Opening Wi-Fi settings to turn Wi-Fi $target."
            } else {
                "Couldn't open Wi-Fi settings."
            },
        )
    }

    /**
     * Performs `set_bluetooth(state)`. Turning Bluetooth on requests the system enable
     * dialog (requiring BLUETOOTH_CONNECT on Android 12+); turning it off opens
     * Bluetooth settings because apps cannot disable Bluetooth directly.
     */
    fun setBluetooth(state: String): SettingsReport {
        val target = if (normalizeSettingsAction(state) == "off") "off" else "on"
        if (target == "on") {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S &&
                appContext.checkSelfPermission(Manifest.permission.BLUETOOTH_CONNECT) !=
                PackageManager.PERMISSION_GRANTED
            ) {
                return SettingsReport(
                    ok = false,
                    direct = false,
                    method = "permission",
                    message = "Bluetooth permission is needed to turn Bluetooth on.",
                )
            }
            val adapter = (appContext.getSystemService(Context.BLUETOOTH_SERVICE) as? BluetoothManager)?.adapter
            if (adapter == null) {
                return SettingsReport(
                    ok = false,
                    direct = false,
                    method = "error",
                    message = "This device has no Bluetooth adapter.",
                )
            }
            val opened = startFirstIntent(
                listOf(
                    Intent(BluetoothAdapter.ACTION_REQUEST_ENABLE),
                    Intent(Settings.ACTION_BLUETOOTH_SETTINGS),
                ),
            )
            return SettingsReport(
                ok = opened,
                direct = false,
                method = if (opened) "intent" else "error",
                message = if (opened) {
                    "Opening the Bluetooth enable prompt."
                } else {
                    "Couldn't open Bluetooth settings."
                },
            )
        }

        val opened = startFirstIntent(listOf(Intent(Settings.ACTION_BLUETOOTH_SETTINGS)))
        return SettingsReport(
            ok = opened,
            direct = false,
            method = if (opened) "intent" else "error",
            message = if (opened) {
                "Opening Bluetooth settings to turn Bluetooth off."
            } else {
                "Couldn't open Bluetooth settings."
            },
        )
    }

    private fun startFirstIntent(intents: List<Intent>): Boolean {
        for (intent in intents) {
            intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            val started = runCatching { appContext.startActivity(intent) }.isSuccess
            if (started) return true
        }
        return false
    }

    private fun hasWriteSecureSettings(): Boolean =
        appContext.checkSelfPermission(Manifest.permission.WRITE_SECURE_SETTINGS) ==
            PackageManager.PERMISSION_GRANTED

    private fun normalizeSettingsSection(section: String): String =
        when (val normalized = section.trim().lowercase(Locale.US).replace('-', '_').replace(' ', '_')) {
            "developer", "developer_options" -> "developer"
            "usb_debugging", "usb", "adb" -> "usb_debugging"
            "wifi", "wi_fi", "wireless" -> "wifi"
            "internet" -> "internet"
            "bluetooth", "bt" -> "bluetooth"
            "display", "screen" -> "display"
            "volume", "sound", "audio" -> "volume"
            else -> normalized.ifEmpty { "settings" }
        }

    private fun normalizeSettingsAction(action: String): String =
        when (action.trim().lowercase(Locale.US)) {
            "on", "enable", "enabled", "true", "1" -> "on"
            "off", "disable", "disabled", "false", "0" -> "off"
            "toggle", "switch" -> "toggle"
            else -> "open"
        }

    private fun settingsLabel(section: String): String = when (section) {
        "developer" -> "Developer options"
        "usb_debugging" -> "Developer options (USB debugging)"
        "wifi" -> "Wi-Fi settings"
        "internet" -> "Internet panel"
        "bluetooth" -> "Bluetooth settings"
        "display" -> "Display settings"
        "volume" -> "Sound settings"
        else -> "Settings"
    }

    private fun openSettingsIntent(section: String): Boolean {
        val intents = when (section) {
            "developer", "usb_debugging" -> listOf(
                Intent(Settings.ACTION_APPLICATION_DEVELOPMENT_SETTINGS),
                Intent(Settings.ACTION_SETTINGS),
            )
            "wifi" -> buildList {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    add(Intent(Settings.Panel.ACTION_WIFI))
                }
                add(Intent(Settings.ACTION_WIFI_SETTINGS))
            }
            "internet" -> buildList {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    add(Intent(Settings.Panel.ACTION_INTERNET_CONNECTIVITY))
                    add(Intent(Settings.Panel.ACTION_WIFI))
                }
                add(Intent(Settings.ACTION_WIFI_SETTINGS))
            }
            "bluetooth" -> listOf(Intent(Settings.ACTION_BLUETOOTH_SETTINGS))
            "display" -> listOf(Intent(Settings.ACTION_DISPLAY_SETTINGS))
            "volume" -> listOf(Intent(Settings.ACTION_SOUND_SETTINGS))
            else -> listOf(Intent(Settings.ACTION_SETTINGS))
        }

        return startFirstIntent(intents)
    }

    // -----------------------------------------------------------------------
    // Needle 3 file tools: native Rust scanners + FileProvider PDF viewer.
    // -----------------------------------------------------------------------

    /** True when the app can read/write shared storage for the file tools. */
    fun hasStorageAccess(): Boolean =
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            Environment.isExternalStorageManager()
        } else {
            appContext.checkSelfPermission(Manifest.permission.WRITE_EXTERNAL_STORAGE) ==
                PackageManager.PERMISSION_GRANTED
        }

    /**
     * Scans [folder] with the Rust blake3 duplicate finder. Never deletes files;
     * when duplicates exist the returned [DuplicateSearch.scan] drives a checkbox
     * preview dialog in Kotlin.
     */
    fun findDuplicates(folder: String = "Downloads"): DuplicateSearch {
        val targetName = folder.trim().ifEmpty { "Downloads" }
        if (!hasStorageAccess()) {
            return DuplicateSearch(
                ActionReport(
                    ok = false,
                    log = "find_duplicates($targetName): MANAGE_EXTERNAL_STORAGE not granted",
                    message = "All files access is needed to scan $targetName for duplicates.",
                ),
                scan = null,
            )
        }

        val scan = NeedleRouter.findDuplicates(targetName)
        if (!scan.ok) {
            val error = scan.error ?: "scan failed"
            val message = if (error.contains("not found", ignoreCase = true)) {
                "I couldn't find the $targetName folder."
            } else {
                "Duplicate scan failed: $error"
            }
            return DuplicateSearch(
                ActionReport(
                    ok = false,
                    log = "find_duplicates($targetName): $error",
                    message = message,
                ),
                scan = null,
            )
        }
        if (scan.groups.isEmpty()) {
            return DuplicateSearch(
                ActionReport(
                    ok = true,
                    log = "find_duplicates($targetName): scanned ${scan.scanned} files · 0 groups",
                    message = "Scanned ${scan.scanned} files in $targetName — no duplicates found.",
                ),
                scan = null,
            )
        }

        val extraFiles = scan.groups.sumOf { it.paths.size - 1 }
        val folderLabel = File(scan.folder).name.ifBlank { targetName }
        return DuplicateSearch(
            ActionReport(
                ok = true,
                log = "find_duplicates($targetName): ${scan.groups.size} groups ($extraFiles extras) via blake3",
                message = "Found ${scan.groups.size} duplicate group(s) ($extraFiles extra file(s)) in $folderLabel. Select files to delete.",
            ),
            scan = scan,
        )
    }

    /** Moves loose files in [folder] into Documents/, Images/, Videos/, Archives/, APKs/. */
    fun organizeFiles(folder: String = "Downloads"): ActionReport {
        val targetName = folder.trim().ifEmpty { "Downloads" }
        if (!hasStorageAccess()) {
            return ActionReport(
                ok = false,
                log = "organize_files($targetName): MANAGE_EXTERNAL_STORAGE not granted",
                message = "All files access is needed to organize $targetName.",
            )
        }

        val result = NeedleRouter.organizeFiles(targetName)
        if (!result.ok) {
            val error = result.error ?: "organize failed"
            val message = if (error.contains("not found", ignoreCase = true)) {
                "I couldn't find the $targetName folder."
            } else {
                "Couldn't organize $targetName: $error"
            }
            return ActionReport(
                ok = false,
                log = "organize_files($targetName): $error",
                message = message,
            )
        }

        val folderLabel = File(result.folder).name.ifBlank { targetName }
        if (result.moved == 0) {
            val note = if (result.skipped > 0) " (${result.skipped} could not be moved)" else ""
            return ActionReport(
                ok = true,
                log = "organize_files($targetName): 0 moved · ${result.skipped} skipped",
                message = "No loose files to organize in $folderLabel$note.",
            )
        }

        val summary = result.counts.entries.joinToString(", ") { (bucket, count) -> "$bucket ($count)" }
        val skipNote = if (result.skipped > 0) " ${result.skipped} file(s) could not be moved." else ""
        return ActionReport(
            ok = true,
            log = "organize_files($targetName): moved ${result.moved}, skipped ${result.skipped} -> $summary",
            message = "Organized ${result.moved} file(s) in $folderLabel: $summary.$skipNote",
        )
    }

    /** Deletes only the user-selected duplicate paths returned by the native scan. */
    fun deleteFiles(paths: List<String>): ActionReport {
        if (paths.isEmpty()) {
            return ActionReport(
                ok = false,
                log = "delete_files: nothing selected",
                message = "No files were selected.",
            )
        }
        if (!hasStorageAccess()) {
            return ActionReport(
                ok = false,
                log = "delete_files: MANAGE_EXTERNAL_STORAGE not granted",
                message = "All files access is needed to delete selected files.",
            )
        }

        val root = runCatching { Environment.getExternalStorageDirectory().canonicalFile }.getOrNull()
        var deleted = 0
        var failed = 0
        for (path in paths.distinct()) {
            val file = File(path)
            val canonical = runCatching { file.canonicalFile }.getOrNull()
            if (root == null || canonical == null ||
                !canonical.path.startsWith(root.path + File.separator) ||
                !canonical.isFile
            ) {
                failed += 1
                continue
            }
            if (canonical.delete()) deleted += 1 else failed += 1
        }

        val message = buildString {
            append("Deleted $deleted file(s).")
            if (failed > 0) append(" $failed file(s) could not be deleted.")
        }
        return ActionReport(
            ok = deleted > 0 && failed == 0,
            log = "delete_files: deleted $deleted · failed $failed",
            message = message,
        )
    }

    /**
     * Searches the SQLite FTS5 PDF index for [query] and opens the best match
     * through FileProvider + ACTION_VIEW (`application/pdf`).
     */
    fun openPdf(query: String): ActionReport {
        val wanted = query.trim().trim('"', '\'').trim()
        if (wanted.isEmpty()) {
            return ActionReport(
                ok = false,
                log = "open_pdf: empty query",
                message = "Tell me which PDF to open.",
            )
        }
        if (!hasStorageAccess()) {
            return ActionReport(
                ok = false,
                log = "open_pdf($wanted): MANAGE_EXTERNAL_STORAGE not granted",
                message = "All files access is needed to search your PDFs.",
            )
        }

        val dbFile = NeedleRouter.getPdfIndexFile(appContext)
        if (!dbFile.isFile || dbFile.length() == 0L) {
            val index = NeedleRouter.indexPdfsAt(dbFile.absolutePath)
            if (!index.ok) {
                val error = index.error ?: "index failed"
                return ActionReport(
                    ok = false,
                    log = "open_pdf($wanted): PDF index failed · $error",
                    message = "Couldn't index PDFs: $error",
                )
            }
        }

        val dbPath = dbFile.absolutePath
        var match = NeedleRouter.openPdfAt(dbPath, wanted)
        if (!match.ok) {
            val error = match.error ?: "search failed"
            return ActionReport(
                ok = false,
                log = "open_pdf($wanted): search failed · $error",
                message = "Couldn't search PDFs: $error",
            )
        }
        if (!match.found) {
            // Rebuild once so newly added PDFs are found and deleted ones are dropped.
            val refreshed = NeedleRouter.indexPdfsAt(dbPath)
            if (!refreshed.ok) {
                val error = refreshed.error ?: "index refresh failed"
                return ActionReport(
                    ok = false,
                    log = "open_pdf($wanted): index refresh failed · $error",
                    message = "Couldn't refresh the PDF index: $error",
                )
            }
            match = NeedleRouter.openPdfAt(dbPath, wanted)
        }

        val path = match.path
        if (!match.ok || !match.found || path.isNullOrBlank()) {
            return ActionReport(
                ok = false,
                log = "open_pdf($wanted): no match",
                message = "I couldn't find a PDF matching \"$wanted\".",
            )
        }

        val label = match.filename?.takeIf { it.isNotBlank() }
            ?: File(path).name.ifBlank { "$wanted.pdf" }
        return if (openPdfWithFileProvider(path)) {
            ActionReport(
                ok = true,
                log = "open_pdf($wanted) -> $path",
                message = "Opening $label.",
            )
        } else {
            ActionReport(
                ok = false,
                log = "open_pdf($wanted): no PDF viewer for $path",
                message = "Found $label, but no PDF viewer could open it.",
            )
        }
    }

    /**
     * Searches the SQLite FTS5 PDF index for [query] and returns matching paths
     * (rebuilding the index once when empty or no match is found).
     */
    fun searchPdfs(query: String): PdfSearch {
        val wanted = query.trim().trim('"', '\'').trim()
        if (wanted.isEmpty()) {
            return PdfSearch(
                ActionReport(
                    ok = false,
                    log = "search_pdfs: empty query",
                    message = "Tell me which PDF to search for.",
                ),
                matches = emptyList(),
            )
        }
        if (!hasStorageAccess()) {
            return PdfSearch(
                ActionReport(
                    ok = false,
                    log = "search_pdfs($wanted): MANAGE_EXTERNAL_STORAGE not granted",
                    message = "All files access is needed to search your PDFs.",
                ),
                matches = emptyList(),
            )
        }

        val dbFile = NeedleRouter.getPdfIndexFile(appContext)
        val dbPath = dbFile.absolutePath
        if (!dbFile.isFile || dbFile.length() == 0L) {
            val index = NeedleRouter.indexPdfsAt(dbPath)
            if (!index.ok) {
                val error = index.error ?: "index failed"
                return PdfSearch(
                    ActionReport(
                        ok = false,
                        log = "search_pdfs($wanted): PDF index failed · $error",
                        message = "Couldn't index PDFs: $error",
                    ),
                    matches = emptyList(),
                )
            }
        }

        var result = NeedleRouter.searchPdfsAt(dbPath, wanted)
        if (!result.ok) {
            val error = result.error ?: "search failed"
            return PdfSearch(
                ActionReport(
                    ok = false,
                    log = "search_pdfs($wanted): search failed · $error",
                    message = "Couldn't search PDFs: $error",
                ),
                matches = emptyList(),
            )
        }
        if (result.matches.isEmpty()) {
            val refreshed = NeedleRouter.indexPdfsAt(dbPath)
            if (refreshed.ok) {
                result = NeedleRouter.searchPdfsAt(dbPath, wanted)
            }
        }

        return if (result.matches.isEmpty()) {
            PdfSearch(
                ActionReport(
                    ok = true,
                    log = "search_pdfs($wanted): 0 matches",
                    message = "No PDFs found matching \"$wanted\".",
                ),
                matches = emptyList(),
            )
        } else {
            val names = result.matches.take(3).joinToString(", ") { it.filename }
            PdfSearch(
                ActionReport(
                    ok = true,
                    log = "search_pdfs($wanted): ${result.matches.size} match(es)",
                    message = "Found ${result.matches.size} PDF(s): $names.",
                ),
                matches = result.matches,
            )
        }
    }

    /** Opens a specific PDF [path] inside shared storage through FileProvider + ACTION_VIEW. */
    fun openPdfByPath(path: String): ActionReport {
        val wanted = path.trim().trim('"', '\'').trim()
        if (wanted.isEmpty()) {
            return ActionReport(
                ok = false,
                log = "open_pdf: empty path",
                message = "No PDF path was provided.",
            )
        }
        if (!hasStorageAccess()) {
            return ActionReport(
                ok = false,
                log = "open_pdf($wanted): MANAGE_EXTERNAL_STORAGE not granted",
                message = "All files access is needed to open PDFs.",
            )
        }
        val root = runCatching { Environment.getExternalStorageDirectory().canonicalFile }.getOrNull()
        val file = runCatching { File(wanted).canonicalFile }.getOrNull()
        if (root == null || file == null ||
            !file.path.startsWith(root.path + File.separator) ||
            !file.isFile
        ) {
            return ActionReport(
                ok = false,
                log = "open_pdf($wanted): invalid or missing path",
                message = "I couldn't find that PDF file.",
            )
        }
        return if (openPdfWithFileProvider(file.absolutePath)) {
            ActionReport(
                ok = true,
                log = "open_pdf(${file.absolutePath}) -> opened",
                message = "Opening ${file.name}.",
            )
        } else {
            ActionReport(
                ok = false,
                log = "open_pdf(${file.absolutePath}): no PDF viewer",
                message = "Found ${file.name}, but no PDF viewer could open it.",
            )
        }
    }

    /** Shares a specific PDF [path] through FileProvider + ACTION_SEND chooser. */
    fun sharePdf(path: String): ActionReport {
        val wanted = path.trim().trim('"', '\'').trim()
        if (wanted.isEmpty()) {
            return ActionReport(
                ok = false,
                log = "share_pdf: empty path",
                message = "No PDF path was provided.",
            )
        }
        if (!hasStorageAccess()) {
            return ActionReport(
                ok = false,
                log = "share_pdf($wanted): MANAGE_EXTERNAL_STORAGE not granted",
                message = "All files access is needed to share PDFs.",
            )
        }
        val root = runCatching { Environment.getExternalStorageDirectory().canonicalFile }.getOrNull()
        val file = runCatching { File(wanted).canonicalFile }.getOrNull()
        if (root == null || file == null ||
            !file.path.startsWith(root.path + File.separator) ||
            !file.isFile
        ) {
            return ActionReport(
                ok = false,
                log = "share_pdf($wanted): invalid or missing path",
                message = "I couldn't find that PDF file.",
            )
        }
        val shared = runCatching {
            val uri = FileProvider.getUriForFile(
                appContext,
                "${appContext.packageName}.fileprovider",
                file,
            )
            val sendIntent = Intent(Intent.ACTION_SEND).apply {
                type = "application/pdf"
                putExtra(Intent.EXTRA_STREAM, uri)
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }
            val chooser = Intent.createChooser(sendIntent, "Share ${file.name}").apply {
                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }
            appContext.startActivity(chooser)
            true
        }.getOrElse { error ->
            Log.w(TAG, "PDF share failed: ${error.message}")
            false
        }
        return if (shared) {
            ActionReport(
                ok = true,
                log = "share_pdf(${file.absolutePath}) -> chooser opened",
                message = "Sharing ${file.name}.",
            )
        } else {
            ActionReport(
                ok = false,
                log = "share_pdf(${file.absolutePath}): failed",
                message = "Couldn't open the share sheet for ${file.name}.",
            )
        }
    }

    /**
     * Resolves [path] under shared storage (or via the PDF index when a name/query
     * is supplied) and extracts cleaned plain text through the Rust core.
     */
    fun readPdfText(path: String): PdfText {
        val wanted = path.trim().trim('"', '\'').trim()
        if (wanted.isEmpty()) {
            return PdfText(
                ActionReport(
                    ok = false,
                    log = "read_pdf_text: empty path",
                    message = "No PDF path was provided.",
                ),
                text = null,
            )
        }
        if (!hasStorageAccess()) {
            return PdfText(
                ActionReport(
                    ok = false,
                    log = "read_pdf_text($wanted): MANAGE_EXTERNAL_STORAGE not granted",
                    message = "All files access is needed to read PDFs.",
                ),
                text = null,
            )
        }
        val root = runCatching { Environment.getExternalStorageDirectory().canonicalFile }.getOrNull()
        var file = File(wanted).let { candidate ->
            if (!candidate.isAbsolute) File(root, wanted) else candidate
        }
        if (root == null || !file.isFile) {
            val resolved = searchPdfs(wanted)
            val match = resolved.matches.firstOrNull()
            if (match != null) file = File(match.path)
        }
        val canonical = runCatching { file.canonicalFile }.getOrNull()
        if (root == null || canonical == null ||
            !canonical.path.startsWith(root.path + File.separator) ||
            !canonical.isFile
        ) {
            return PdfText(
                ActionReport(
                    ok = false,
                    log = "read_pdf_text($wanted): invalid or missing path",
                    message = "I couldn't find that PDF file.",
                ),
                text = null,
            )
        }

        val extracted = NeedleRouter.readPdfText(canonical.absolutePath)
        if (extracted == NeedleRouter.SCANNED_OR_EMPTY_PDF) {
            return PdfText(
                ActionReport(
                    ok = false,
                    log = "read_pdf_text(${canonical.absolutePath}): scanned or empty PDF",
                    message = "This PDF appears to be a scanned image-only PDF or has no extractable text.",
                ),
                text = NeedleRouter.SCANNED_OR_EMPTY_PDF,
                scannedOrEmpty = true,
            )
        }
        if (extracted.startsWith(NeedleRouter.PDF_READ_ERROR_PREFIX)) {
            val detail = extracted.removePrefix(NeedleRouter.PDF_READ_ERROR_PREFIX).trim()
            return PdfText(
                ActionReport(
                    ok = false,
                    log = "read_pdf_text(${canonical.absolutePath}): $detail",
                    message = "Couldn't read ${canonical.name}: $detail",
                ),
                text = null,
            )
        }
        return PdfText(
            ActionReport(
                ok = true,
                log = "read_pdf_text(${canonical.absolutePath}): ${extracted.length} chars",
                message = "Read ${extracted.length} characters from ${canonical.name}.",
            ),
            text = extracted,
        )
    }

    private fun openPdfWithFileProvider(path: String): Boolean {
        val file = File(path)
        if (!file.isFile) return false
        return runCatching {
            val uri = FileProvider.getUriForFile(
                appContext,
                "${appContext.packageName}.fileprovider",
                file,
            )
            val intent = Intent(Intent.ACTION_VIEW).apply {
                setDataAndType(uri, "application/pdf")
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION or Intent.FLAG_ACTIVITY_NEW_TASK)
            }
            appContext.startActivity(intent)
            true
        }.getOrElse { error ->
            Log.w(TAG, "PDF open failed: ${error.message}")
            false
        }
    }

    // -----------------------------------------------------------------------
    // Step 3: Offline Alarms, Reminders & Notes.
    // -----------------------------------------------------------------------

    /** Fires the system Clock `ACTION_SET_ALARM` intent without leaving Maddy. */
    fun setAlarm(hour: Int, minute: Int, label: String = ""): ActionReport {
        if (hour !in 0..23 || minute !in 0..59) {
            return ActionReport(
                ok = false,
                log = "set_alarm($hour, $minute): invalid time",
                message = "Invalid alarm time ($hour:$minute). Use a valid hour (0-23) and minute (0-59).",
            )
        }
        val cleanLabel = label.trim()
        val intent = Intent(AlarmClock.ACTION_SET_ALARM).apply {
            putExtra(AlarmClock.EXTRA_HOUR, hour)
            putExtra(AlarmClock.EXTRA_MINUTES, minute)
            putExtra(AlarmClock.EXTRA_SKIP_UI, true)
            if (cleanLabel.isNotEmpty()) putExtra(AlarmClock.EXTRA_MESSAGE, cleanLabel)
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        val displayTime = formatAlarmTime(hour, minute)
        val started = runCatching { appContext.startActivity(intent) }.isSuccess
        return if (started) {
            val suffix = if (cleanLabel.isNotEmpty()) " labeled \"$cleanLabel\"" else ""
            ActionReport(
                ok = true,
                log = "set_alarm($hour:$minute, \"$cleanLabel\") -> ok",
                message = "Alarm set for $displayTime$suffix.",
            )
        } else {
            ActionReport(
                ok = false,
                log = "set_alarm($hour:$minute): no clock handler",
                message = "Couldn't set alarm for $displayTime — no Clock app accepted the request.",
            )
        }
    }

    /** Saves a reminder in SQLite and schedules a notification via AlarmManager. */
    fun addReminder(
        title: String,
        delayMinutes: Int? = null,
        timeHhmm: String? = null,
    ): ActionReport {
        val cleanTitle = title.trim().ifEmpty { "Reminder" }
        val now = System.currentTimeMillis()
        val triggerAtMs = when {
            delayMinutes != null && delayMinutes > 0 -> now + delayMinutes * 60_000L
            !timeHhmm.isNullOrBlank() -> parseNextOccurrenceMs(timeHhmm, now)
                ?: return ActionReport(
                    ok = false,
                    log = "add_reminder($cleanTitle): bad time '$timeHhmm'",
                    message = "Couldn't understand reminder time \"$timeHhmm\". Try \"in 30 minutes\" or \"8:00 PM\".",
                )
            else -> return ActionReport(
                ok = false,
                log = "add_reminder($cleanTitle): missing time",
                message = "Tell me when to remind you (e.g. \"in 30 minutes\" or \"at 8 PM\").",
            )
        }

        val id = runCatching { ReminderStore(appContext).insert(cleanTitle, triggerAtMs) }
            .getOrElse { error ->
                return ActionReport(
                    ok = false,
                    log = "add_reminder($cleanTitle): db error ${error.message}",
                    message = "Couldn't save reminder: ${error.message}",
                )
            }

        val exact = ReminderReceiver.schedule(appContext, id, cleanTitle, triggerAtMs)
        val formattedTime = formatReminderTimestamp(triggerAtMs)
        val notifDenied = Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
            appContext.checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) !=
            PackageManager.PERMISSION_GRANTED
        val notes = buildList {
            if (!exact) add("inexact alarm fallback — grant Alarms & reminders for exact timing")
            if (notifDenied) add("notifications are off")
        }
        val extra = if (notes.isNotEmpty()) " (${notes.joinToString("; ")})" else ""
        return ActionReport(
            ok = true,
            log = "add_reminder(#$id, \"$cleanTitle\", exact=$exact) -> $formattedTime",
            message = "Reminder set: \"$cleanTitle\" for $formattedTime.$extra",
        )
    }

    /** Returns upcoming active reminders formatted for chat/UI. */
    fun listReminders(limit: Int = 20): ActionReport {
        val items = runCatching { ReminderStore(appContext).listUpcoming(limit) }
            .getOrElse { error ->
                return ActionReport(
                    ok = false,
                    log = "list_reminders failed: ${error.message}",
                    message = "Couldn't read reminders: ${error.message}",
                )
            }
        if (items.isEmpty()) {
            return ActionReport(
                ok = true,
                log = "list_reminders: 0 active",
                message = "You have no upcoming reminders.",
            )
        }
        val formatted = items.joinToString("\n") { reminder ->
            "• ${reminder.title} — ${formatReminderTimestamp(reminder.triggerAtMs)}"
        }
        return ActionReport(
            ok = true,
            log = "list_reminders: ${items.size} active",
            message = "Upcoming reminders (${items.size}):\n$formatted",
        )
    }

    /** Saves a note into the Rust SQLite FTS5 notes table. */
    fun saveNote(title: String, body: String): ActionReport {
        val result = NeedleRouter.saveNote(appContext, title, body)
        val saved = result.note
        return if (result.ok && saved != null) {
            ActionReport(
                ok = true,
                log = "save_note(#${saved.id}, \"${saved.title}\") -> ok",
                message = "Saved note: \"${saved.title}\"\n${saved.body}",
            )
        } else {
            val error = result.error ?: "save failed"
            ActionReport(
                ok = false,
                log = "save_note failed: $error",
                message = "Couldn't save note: $error",
            )
        }
    }

    /** Searches offline notes via Rust FTS5 (BM25 + OR fallback for voice typos). */
    fun searchNotes(query: String): ActionReport {
        val result = NeedleRouter.searchNotes(appContext, query)
        if (!result.ok) {
            val error = result.error ?: "search failed"
            return ActionReport(
                ok = false,
                log = "search_notes($query) failed: $error",
                message = "Couldn't search notes: $error",
            )
        }
        if (result.notes.isEmpty()) {
            return ActionReport(
                ok = true,
                log = "search_notes($query): 0 matches",
                message = "No notes found matching \"$query\".",
            )
        }
        val lines = result.notes.joinToString("\n\n") { note ->
            "• ${note.title}\n  ${note.body}"
        }
        return ActionReport(
            ok = true,
            log = "search_notes($query): ${result.notes.size} match(es)",
            message = "Found ${result.notes.size} note(s):\n$lines",
        )
    }

    /** Lists the most recent offline notes. */
    fun listNotes(limit: Int = 10): ActionReport {
        val result = NeedleRouter.listNotes(appContext, limit)
        if (!result.ok) {
            val error = result.error ?: "list failed"
            return ActionReport(
                ok = false,
                log = "list_notes failed: $error",
                message = "Couldn't list notes: $error",
            )
        }
        if (result.notes.isEmpty()) {
            return ActionReport(
                ok = true,
                log = "list_notes: 0 notes",
                message = "You don't have any saved notes yet.",
            )
        }
        val lines = result.notes.joinToString("\n\n") { note ->
            "• ${note.title}\n  ${note.body}"
        }
        return ActionReport(
            ok = true,
            log = "list_notes: ${result.notes.size} note(s)",
            message = "Your notes (${result.notes.size}):\n$lines",
        )
    }

    private fun parseNextOccurrenceMs(timeHhmm: String, nowMs: Long): Long? {
        val match = Regex("^(\\d{1,2}):(\\d{2})$").matchEntire(timeHhmm.trim()) ?: return null
        val hour = match.groupValues[1].toIntOrNull() ?: return null
        val minute = match.groupValues[2].toIntOrNull() ?: return null
        if (hour !in 0..23 || minute !in 0..59) return null
        val cal = Calendar.getInstance().apply {
            timeInMillis = nowMs
            set(Calendar.HOUR_OF_DAY, hour)
            set(Calendar.MINUTE, minute)
            set(Calendar.SECOND, 0)
            set(Calendar.MILLISECOND, 0)
            if (timeInMillis <= nowMs) {
                add(Calendar.DAY_OF_YEAR, 1)
            }
        }
        return cal.timeInMillis
    }

    private fun formatAlarmTime(hour: Int, minute: Int): String {
        val cal = Calendar.getInstance().apply {
            set(Calendar.HOUR_OF_DAY, hour)
            set(Calendar.MINUTE, minute)
        }
        return SimpleDateFormat("h:mm a", Locale.getDefault()).format(cal.time)
    }

    private fun formatReminderTimestamp(timeMs: Long): String {
        val target = Calendar.getInstance().apply { timeInMillis = timeMs }
        val today = Calendar.getInstance()
        val tomorrow = Calendar.getInstance().apply { add(Calendar.DAY_OF_YEAR, 1) }
        val timeText = SimpleDateFormat("h:mm a", Locale.getDefault()).format(Date(timeMs))
        return when {
            sameDay(target, today) -> "Today $timeText"
            sameDay(target, tomorrow) -> "Tomorrow $timeText"
            else -> SimpleDateFormat("MMM d, h:mm a", Locale.getDefault()).format(Date(timeMs))
        }
    }

    private fun sameDay(a: Calendar, b: Calendar): Boolean =
        a.get(Calendar.YEAR) == b.get(Calendar.YEAR) &&
            a.get(Calendar.DAY_OF_YEAR) == b.get(Calendar.DAY_OF_YEAR)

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
