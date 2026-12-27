package com.maddy.control

import android.app.ActivityManager
import android.app.AppOpsManager
import android.app.usage.StorageStatsManager
import android.app.usage.UsageStatsManager
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.PackageManager
import android.net.Uri
import android.os.BatteryManager
import android.os.Build
import android.os.Process
import android.os.storage.StorageManager
import android.provider.Settings
import org.json.JSONArray
import org.json.JSONObject
import kotlin.math.abs
import kotlin.math.roundToInt

/**
 * Step 4: 100% UPI-safe Phone Health & Drain Scanner (Standard Mode).
 *
 * Uses only standard Android APIs (no Accessibility Service, no Shizuku):
 * - RAM via ActivityManager.MemoryInfo
 * - Battery via BatteryManager + sticky ACTION_BATTERY_CHANGED
 * - Top active apps (24h) via UsageStatsManager when Usage Access is granted
 * - Optional per-app cache/data sizes via StorageStatsManager
 */
object DeviceHealthScanner {

    private const val MB = 1024.0 * 1024.0
    private const val USAGE_WINDOW_MS = 24L * 60L * 60L * 1000L
    private const val MAX_TOP_APPS = 6
    private const val MAX_PLAUSIBLE_CURRENT_UA = 20_000_000L // 20 A, guards bogus OEM values
    const val LIMITS_NOTE =
        "Per-app RAM MB and per-app mAh are OS-restricted in Standard Mode."

    data class RamStats(
        val totalMb: Long,
        val availMb: Long,
        val usedMb: Long,
        val usedPct: Int,
        val thresholdMb: Long,
        val lowMemory: Boolean,
    )

    data class BatteryStats(
        val percent: Int,
        val temperatureC: Float?,
        val voltageMv: Int?,
        val statusLabel: String,
        val healthLabel: String,
        val cycleCount: Int?,
        val currentNowMa: Float?,
        val currentAvgMa: Float?,
    )

    data class AppUsage(
        val packageName: String,
        val label: String,
        val foregroundSeconds: Long,
        val lastUsedMs: Long?,
        val cacheMb: Float?,
        val dataMb: Float?,
    )

    data class HealthReport(
        val timestampMs: Long,
        val hasUsageAccess: Boolean,
        val ram: RamStats,
        val battery: BatteryStats,
        val topApps: List<AppUsage>,
        val json: String,
    )

    /** True when the user has granted Usage Access to MaddyControl. */
    fun hasUsageAccess(context: Context): Boolean {
        val appOps = context.getSystemService(Context.APP_OPS_SERVICE) as? AppOpsManager
            ?: return false
        return runCatching {
            val mode = if (Build.VERSION.SDK_INT >= 36) {
                // API 36 undeprecated overload with explicit attribution tag.
                appOps.checkOpNoThrow(
                    AppOpsManager.OPSTR_GET_USAGE_STATS,
                    Process.myUid(),
                    context.packageName,
                    null,
                )
            } else {
                @Suppress("DEPRECATION")
                val legacy = appOps.checkOpNoThrow(
                    AppOpsManager.OPSTR_GET_USAGE_STATS,
                    Process.myUid(),
                    context.packageName,
                )
                legacy
            }
            mode == AppOpsManager.MODE_ALLOWED
        }.getOrDefault(false)
    }

    /** Opens the system Usage Access screen so the user can grant it in 1 tap. */
    fun openUsageAccessSettings(context: Context): Boolean = runCatching {
        context.startActivity(
            Intent(Settings.ACTION_USAGE_ACCESS_SETTINGS)
                .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK),
        )
        true
    }.getOrDefault(false)

    /** Opens ColorOS/Android App Info for [packageName] (restrict battery / force-stop). */
    fun openAppSettings(context: Context, packageName: String): Boolean {
        if (packageName.isBlank()) return false
        return runCatching {
            context.startActivity(
                Intent(
                    Settings.ACTION_APPLICATION_DETAILS_SETTINGS,
                    Uri.parse("package:$packageName"),
                ).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK),
            )
            true
        }.getOrDefault(false)
    }

    /** Runs a full Standard Mode scan and returns both the typed model and compact JSON. */
    fun scan(context: Context): HealthReport {
        val appContext = context.applicationContext
        val access = hasUsageAccess(appContext)
        val ram = readRam(appContext)
        val battery = readBattery(appContext)
        val apps = if (access) readTopApps(appContext) else emptyList()
        val now = System.currentTimeMillis()
        val json = buildCompactJson(access, ram, battery, apps)
        return HealthReport(
            timestampMs = now,
            hasUsageAccess = access,
            ram = ram,
            battery = battery,
            topApps = apps,
            json = json,
        )
    }

    private fun readRam(context: Context): RamStats {
        val activityManager = context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
        val info = ActivityManager.MemoryInfo()
        if (activityManager != null) {
            runCatching { activityManager.getMemoryInfo(info) }
        }
        val totalBytes = info.totalMem.coerceAtLeast(0L)
        val availBytes = info.availMem.coerceIn(0L, totalBytes)
        val usedBytes = (totalBytes - availBytes).coerceAtLeast(0L)
        val usedPct = if (totalBytes > 0L) {
            ((usedBytes * 100.0) / totalBytes).roundToInt().coerceIn(0, 100)
        } else {
            0
        }
        return RamStats(
            totalMb = (totalBytes / MB).toLong(),
            availMb = (availBytes / MB).toLong(),
            usedMb = (usedBytes / MB).toLong(),
            usedPct = usedPct,
            thresholdMb = (info.threshold.coerceAtLeast(0L) / MB).toLong(),
            lowMemory = info.lowMemory,
        )
    }

    private fun readBattery(context: Context): BatteryStats {
        val batteryIntent = runCatching {
            context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        }.getOrNull()

        val level = batteryIntent?.getIntExtra(BatteryManager.EXTRA_LEVEL, -1) ?: -1
        val scale = batteryIntent?.getIntExtra(BatteryManager.EXTRA_SCALE, -1) ?: -1
        val percent = if (level >= 0 && scale > 0) {
            ((level * 100.0) / scale).roundToInt().coerceIn(0, 100)
        } else {
            0
        }

        val rawTemp = batteryIntent?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, Int.MIN_VALUE)
            ?: Int.MIN_VALUE
        val temperatureC = if (rawTemp != Int.MIN_VALUE) rawTemp / 10.0f else null

        val rawVoltage = batteryIntent?.getIntExtra(BatteryManager.EXTRA_VOLTAGE, -1) ?: -1
        val voltageMv = rawVoltage.takeIf { it > 0 }

        val status = batteryIntent?.getIntExtra(BatteryManager.EXTRA_STATUS, -1) ?: -1
        val health = batteryIntent?.getIntExtra(BatteryManager.EXTRA_HEALTH, -1) ?: -1

        val cycleCount = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
            batteryIntent?.getIntExtra(BatteryManager.EXTRA_CYCLE_COUNT, -1)
                ?.takeIf { it >= 0 }
        } else {
            null
        }

        val batteryManager = context.getSystemService(Context.BATTERY_SERVICE) as? BatteryManager
        val currentNowMa = readCurrentMa(batteryManager, BatteryManager.BATTERY_PROPERTY_CURRENT_NOW)
        val currentAvgMa = readCurrentMa(batteryManager, BatteryManager.BATTERY_PROPERTY_CURRENT_AVERAGE)

        return BatteryStats(
            percent = percent,
            temperatureC = temperatureC,
            voltageMv = voltageMv,
            statusLabel = batteryStatusLabel(status),
            healthLabel = batteryHealthLabel(health),
            cycleCount = cycleCount,
            currentNowMa = currentNowMa,
            currentAvgMa = currentAvgMa,
        )
    }

    /**
     * Reads a BatteryManager current property. Android reports microamperes
     * (positive = charging, negative = discharging); converts to mA and rejects
     * OEM sentinel values (Int.MIN_VALUE, 0, or implausibly large readings).
     */
    private fun readCurrentMa(manager: BatteryManager?, property: Int): Float? {
        if (manager == null) return null
        val microAmps = runCatching { manager.getIntProperty(property) }.getOrNull() ?: return null
        if (microAmps == Int.MIN_VALUE || microAmps == 0) return null
        if (abs(microAmps.toLong()) > MAX_PLAUSIBLE_CURRENT_UA) return null
        return microAmps / 1000.0f
    }

    private fun batteryStatusLabel(status: Int): String = when (status) {
        BatteryManager.BATTERY_STATUS_CHARGING -> "charging"
        BatteryManager.BATTERY_STATUS_DISCHARGING -> "discharging"
        BatteryManager.BATTERY_STATUS_FULL -> "full"
        BatteryManager.BATTERY_STATUS_NOT_CHARGING -> "not_charging"
        else -> "unknown"
    }

    private fun batteryHealthLabel(health: Int): String = when (health) {
        BatteryManager.BATTERY_HEALTH_GOOD -> "good"
        BatteryManager.BATTERY_HEALTH_OVERHEAT -> "overheat"
        BatteryManager.BATTERY_HEALTH_DEAD -> "dead"
        BatteryManager.BATTERY_HEALTH_OVER_VOLTAGE -> "over_voltage"
        BatteryManager.BATTERY_HEALTH_COLD -> "cold"
        BatteryManager.BATTERY_HEALTH_UNSPECIFIED_FAILURE -> "failure"
        else -> "unknown"
    }

    private fun readTopApps(context: Context): List<AppUsage> {
        val usageStatsManager =
            context.getSystemService(Context.USAGE_STATS_SERVICE) as? UsageStatsManager
                ?: return emptyList()
        val now = System.currentTimeMillis()
        val aggregated = runCatching {
            usageStatsManager.queryAndAggregateUsageStats(now - USAGE_WINDOW_MS, now)
        }.getOrNull() ?: return emptyList()

        val packageManager = context.packageManager
        val storageStatsManager =
            context.getSystemService(Context.STORAGE_STATS_SERVICE) as? StorageStatsManager

        return aggregated.values
            .asSequence()
            .filter { it.packageName != context.packageName }
            .filter { it.totalTimeInForeground > 0L }
            .sortedByDescending { it.totalTimeInForeground }
            .take(MAX_TOP_APPS)
            .map { stat ->
                val pkg = stat.packageName
                var cacheMb: Float? = null
                var dataMb: Float? = null
                if (storageStatsManager != null) {
                    runCatching {
                        val stats = storageStatsManager.queryStatsForPackage(
                            StorageManager.UUID_DEFAULT,
                            pkg,
                            Process.myUserHandle(),
                        )
                        cacheMb = (stats.cacheBytes / MB).toFloat()
                        dataMb = (stats.dataBytes / MB).toFloat()
                    }
                }
                AppUsage(
                    packageName = pkg,
                    label = resolveAppLabel(packageManager, pkg),
                    foregroundSeconds = stat.totalTimeInForeground / 1000L,
                    lastUsedMs = stat.lastTimeUsed.takeIf { it > 0L },
                    cacheMb = cacheMb,
                    dataMb = dataMb,
                )
            }
            .toList()
    }

    private fun resolveAppLabel(packageManager: PackageManager, packageName: String): String =
        runCatching {
            val info = packageManager.getApplicationInfo(packageName, 0)
            packageManager.getApplicationLabel(info).toString()
        }.getOrNull()?.takeIf { it.isNotBlank() } ?: packageName

    private fun buildCompactJson(
        hasUsageAccess: Boolean,
        ram: RamStats,
        battery: BatteryStats,
        apps: List<AppUsage>,
    ): String {
        val root = JSONObject()
        root.put("mode", "standard")
        root.put("usage_access", hasUsageAccess)

        root.put(
            "ram",
            JSONObject()
                .put("total_mb", ram.totalMb)
                .put("avail_mb", ram.availMb)
                .put("used_mb", ram.usedMb)
                .put("used_pct", ram.usedPct)
                .put("low", ram.lowMemory)
                .put("threshold_mb", ram.thresholdMb),
        )

        val batteryJson = JSONObject()
            .put("pct", battery.percent)
            .put("status", battery.statusLabel)
            .put("health", battery.healthLabel)
        battery.temperatureC?.let { batteryJson.put("temp_c", round1(it)) }
        battery.voltageMv?.let { batteryJson.put("v_mv", it) }
        battery.cycleCount?.let { batteryJson.put("cycles", it) }
        battery.currentNowMa?.let { batteryJson.put("current_now_ma", round1(it)) }
        battery.currentAvgMa?.let { batteryJson.put("current_avg_ma", round1(it)) }
        root.put("battery", batteryJson)

        val appsJson = JSONArray()
        for (app in apps) {
            val item = JSONObject()
                .put("app", app.label)
                .put("fg_min", app.foregroundSeconds / 60L)
            app.cacheMb?.let { item.put("cache_mb", round1(it)) }
            app.dataMb?.let { item.put("data_mb", round1(it)) }
            appsJson.put(item)
        }
        root.put("top_apps_24h", appsJson)
        root.put("limits", LIMITS_NOTE)
        return root.toString()
    }

    private fun round1(value: Float): Double = round1(value.toDouble())

    private fun round1(value: Double): Double = Math.round(value * 10.0) / 10.0
}
