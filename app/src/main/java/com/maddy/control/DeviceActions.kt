package com.maddy.control

import android.content.Context
import android.content.Intent
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.media.AudioManager
import android.os.Build
import android.provider.Settings
import kotlin.math.roundToInt

/** Thin wrappers around system actions that do not need the accessibility service. */
class DeviceActions(context: Context) {

    private val appContext = context.applicationContext

    fun launchApp(packageName: String): Boolean {
        val intent = appContext.packageManager.getLaunchIntentForPackage(packageName) ?: return false
        intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        return runCatching {
            appContext.startActivity(intent)
            true
        }.getOrDefault(false)
    }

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
}
