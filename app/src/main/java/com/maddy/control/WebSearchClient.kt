package com.maddy.control

import android.content.Context
import android.content.SharedPreferences
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import android.net.Uri
import okhttp3.FormBody
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONArray
import org.json.JSONObject
import org.jsoup.Jsoup
import java.util.Locale
import java.util.concurrent.TimeUnit

/**
 * Live web search with a zero-key DuckDuckGo India default and optional
 * Serper.dev / Tavily free-tier API keys.
 */
object WebSearchClient {

    enum class Provider(val prefValue: String, val label: String) {
        AUTO("auto", "Auto (Free API if set -> DuckDuckGo India)"),
        DUCKDUCKGO("duckduckgo", "DuckDuckGo India"),
        SERPER("serper", "Serper.dev"),
        TAVILY("tavily", "Tavily"),
        ;

        companion object {
            fun fromPref(value: String?): Provider =
                entries.firstOrNull { it.prefValue == value } ?: AUTO
        }
    }

    data class WebResult(
        val title: String,
        val snippet: String,
        val url: String,
        val domain: String,
    )

    data class SearchResponse(
        val ok: Boolean,
        val query: String,
        val provider: String,
        val results: List<WebResult> = emptyList(),
        val error: String? = null,
        val offline: Boolean = false,
    ) {
        /** Compact snippet-only JSON for the 1.2B model (no raw URLs to read aloud). */
        fun toLlmJson(maxResults: Int = 5): String {
            val obj = JSONObject()
                .put("query", query)
                .put("provider", provider)
            if (!ok) {
                obj.put("ok", false)
                obj.put("error", error ?: "search_failed")
            }
            val arr = JSONArray()
            results.take(maxResults).forEach { result ->
                arr.put(
                    JSONObject()
                        .put("title", result.title)
                        .put("snippet", result.snippet.take(220))
                        .put("source", result.domain),
                )
            }
            obj.put("results", arr)
            return obj.toString()
        }
    }

    const val OFFLINE_ERROR = "offline"
    private const val PREFS = "maddy_search_prefs"
    private const val KEY_PROVIDER = "search_provider"
    private const val KEY_SERPER = "serper_api_key"
    private const val KEY_TAVILY = "tavily_api_key"

    private const val DDG_HTML_URL = "https://html.duckduckgo.com/html/"
    private const val DDG_LITE_URL = "https://lite.duckduckgo.com/lite/"
    private const val SERPER_URL = "https://google.serper.dev/search"
    private const val TAVILY_URL = "https://api.tavily.com/search"
    private const val MOBILE_UA =
        "Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36 " +
            "(KHTML, like Gecko) Chrome/124.0.0.0 Mobile Safari/537.36"
    private val JSON_MEDIA = "application/json; charset=utf-8".toMediaType()

    private val http: OkHttpClient by lazy {
        OkHttpClient.Builder()
            .connectTimeout(8, TimeUnit.SECONDS)
            .readTimeout(8, TimeUnit.SECONDS)
            .writeTimeout(8, TimeUnit.SECONDS)
            .callTimeout(10, TimeUnit.SECONDS)
            .build()
    }

    private fun prefs(context: Context): SharedPreferences =
        context.applicationContext.getSharedPreferences(PREFS, Context.MODE_PRIVATE)

    fun isOnline(context: Context): Boolean {
        val cm = context.applicationContext
            .getSystemService(Context.CONNECTIVITY_SERVICE) as? ConnectivityManager
            ?: return false
        return runCatching {
            val network = cm.activeNetwork ?: return false
            val caps = cm.getNetworkCapabilities(network) ?: return false
            caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET)
        }.getOrDefault(false)
    }

    fun getProvider(context: Context): Provider =
        Provider.fromPref(prefs(context).getString(KEY_PROVIDER, Provider.AUTO.prefValue))

    fun setProvider(context: Context, provider: Provider) {
        prefs(context).edit().putString(KEY_PROVIDER, provider.prefValue).apply()
    }

    fun getApiKey(context: Context, provider: Provider): String = when (provider) {
        Provider.SERPER -> prefs(context).getString(KEY_SERPER, "").orEmpty()
        Provider.TAVILY -> prefs(context).getString(KEY_TAVILY, "").orEmpty()
        Provider.AUTO -> getApiKey(context, Provider.SERPER).ifBlank {
            getApiKey(context, Provider.TAVILY)
        }
        Provider.DUCKDUCKGO -> ""
    }.trim()

    /** Key shown in the settings field for the currently selected provider. */
    fun getKeyForEditing(context: Context, provider: Provider): String =
        getApiKey(context, provider)

    /** Saves the key field for the selected provider (AUTO detects `tvly-` keys). */
    fun setKeyForEditing(context: Context, provider: Provider, rawKey: String) {
        val key = rawKey.trim()
        val edit = prefs(context).edit()
        when (provider) {
            Provider.SERPER -> edit.putString(KEY_SERPER, key)
            Provider.TAVILY -> edit.putString(KEY_TAVILY, key)
            Provider.DUCKDUCKGO -> Unit
            Provider.AUTO -> {
                if (key.isEmpty()) {
                    edit.remove(KEY_SERPER).remove(KEY_TAVILY)
                } else if (key.startsWith("tvly-", ignoreCase = true)) {
                    edit.putString(KEY_TAVILY, key).remove(KEY_SERPER)
                } else {
                    edit.putString(KEY_SERPER, key).remove(KEY_TAVILY)
                }
            }
        }
        edit.apply()
    }

    fun activeProviderLabel(context: Context): String = when (val provider = getProvider(context)) {
        Provider.AUTO -> when {
            getApiKey(context, Provider.SERPER).isNotBlank() -> Provider.SERPER.label
            getApiKey(context, Provider.TAVILY).isNotBlank() -> Provider.TAVILY.label
            else -> Provider.DUCKDUCKGO.label
        }
        else -> provider.label
    }

    fun search(context: Context, query: String, maxResults: Int = 6): SearchResponse {
        val q = query.trim()
        if (q.isEmpty()) {
            return SearchResponse(ok = false, query = "", provider = "", error = "empty_query")
        }
        if (!isOnline(context)) {
            return SearchResponse(
                ok = false,
                query = q,
                provider = activeProviderLabel(context),
                error = OFFLINE_ERROR,
                offline = true,
            )
        }
        val mode = getProvider(context)
        return when (mode) {
            Provider.AUTO -> {
                if (getApiKey(context, Provider.SERPER).isNotBlank()) {
                    val serper = searchSerper(q, getApiKey(context, Provider.SERPER), maxResults)
                    if (serper.ok && serper.results.isNotEmpty()) serper
                    else searchDuckDuckGo(q, maxResults)
                } else if (getApiKey(context, Provider.TAVILY).isNotBlank()) {
                    val tavily = searchTavily(q, getApiKey(context, Provider.TAVILY), maxResults)
                    if (tavily.ok && tavily.results.isNotEmpty()) tavily
                    else searchDuckDuckGo(q, maxResults)
                } else {
                    searchDuckDuckGo(q, maxResults)
                }
            }
            Provider.DUCKDUCKGO -> searchDuckDuckGo(q, maxResults)
            Provider.SERPER -> {
                val key = getApiKey(context, Provider.SERPER)
                if (key.isBlank()) {
                    SearchResponse(false, q, Provider.SERPER.label, error = "Serper API key not set")
                } else {
                    searchSerper(q, key, maxResults)
                }
            }
            Provider.TAVILY -> {
                val key = getApiKey(context, Provider.TAVILY)
                if (key.isBlank()) {
                    SearchResponse(false, q, Provider.TAVILY.label, error = "Tavily API key not set")
                } else {
                    searchTavily(q, key, maxResults)
                }
            }
        }
    }

    private fun searchDuckDuckGo(query: String, maxResults: Int): SearchResponse {
        val htmlResults = runCatching { fetchDdgHtml(query) }.getOrNull().orEmpty()
        if (htmlResults.isNotEmpty()) {
            return SearchResponse(
                ok = true,
                query = query,
                provider = Provider.DUCKDUCKGO.label,
                results = htmlResults.take(maxResults),
            )
        }
        val liteResults = runCatching { fetchDdgLite(query) }.getOrNull().orEmpty()
        if (liteResults.isNotEmpty()) {
            return SearchResponse(
                ok = true,
                query = query,
                provider = Provider.DUCKDUCKGO.label,
                results = liteResults.take(maxResults),
            )
        }
        return SearchResponse(
            ok = false,
            query = query,
            provider = Provider.DUCKDUCKGO.label,
            error = "DuckDuckGo India returned no results",
        )
    }

    private fun fetchDdgHtml(query: String): List<WebResult> {
        val body = FormBody.Builder()
            .add("q", query)
            .add("kl", "in-en")
            .build()
        val request = Request.Builder()
            .url(DDG_HTML_URL)
            .header("User-Agent", MOBILE_UA)
            .header("Accept-Language", "en-IN,en;q=0.9")
            .post(body)
            .build()
        http.newCall(request).execute().use { response ->
            if (!response.isSuccessful) {
                throw IllegalStateException("DuckDuckGo HTTP ${response.code}")
            }
            val html = response.body?.string().orEmpty()
            if (html.isBlank()) return emptyList()
            val doc = Jsoup.parse(html, DDG_HTML_URL)
            val out = LinkedHashMap<String, WebResult>()
            for (element in doc.select("div.result")) {
                if (element.hasClass("result--ad")) continue
                val anchor = element.selectFirst("a.result__a") ?: continue
                val title = anchor.text().replace(WHITESPACE, " ").trim()
                val url = unwrapDuckDuckGoUrl(anchor.attr("href"))
                if (title.isEmpty() || !isHttpUrl(url)) continue
                val snippet = element.selectFirst(".result__snippet")
                    ?.text()
                    ?.replace(WHITESPACE, " ")
                    ?.trim()
                    .orEmpty()
                val domain = hostOf(url)
                out.putIfAbsent(url, WebResult(title, snippet, url, domain))
            }
            return out.values.toList()
        }
    }

    private fun fetchDdgLite(query: String): List<WebResult> {
        val body = FormBody.Builder()
            .add("q", query)
            .add("kl", "in-en")
            .build()
        val request = Request.Builder()
            .url(DDG_LITE_URL)
            .header("User-Agent", MOBILE_UA)
            .header("Accept-Language", "en-IN,en;q=0.9")
            .post(body)
            .build()
        http.newCall(request).execute().use { response ->
            if (!response.isSuccessful) {
                throw IllegalStateException("DuckDuckGo Lite HTTP ${response.code}")
            }
            val html = response.body?.string().orEmpty()
            if (html.isBlank()) return emptyList()
            val doc = Jsoup.parse(html, DDG_LITE_URL)
            val snippets = doc.select(".result-snippet")
            val out = LinkedHashMap<String, WebResult>()
            doc.select("a.result-link").forEachIndexed { index, anchor ->
                val title = anchor.text().replace(WHITESPACE, " ").trim()
                val url = unwrapDuckDuckGoUrl(anchor.attr("href"))
                if (title.isEmpty() || !isHttpUrl(url)) return@forEachIndexed
                val row = anchor.closest("tr")
                var snippet = row?.selectFirst(".result-snippet")?.text().orEmpty()
                if (snippet.isBlank()) {
                    snippet = row?.nextElementSibling()?.selectFirst(".result-snippet")?.text().orEmpty()
                }
                if (snippet.isBlank()) {
                    snippet = snippets.getOrNull(index)?.text().orEmpty()
                }
                snippet = snippet.replace(WHITESPACE, " ").trim()
                val domain = hostOf(url)
                out.putIfAbsent(url, WebResult(title, snippet, url, domain))
            }
            return out.values.toList()
        }
    }

    private fun searchSerper(query: String, apiKey: String, maxResults: Int): SearchResponse {
        return runCatching {
            val payload = JSONObject()
                .put("q", query)
                .put("gl", "in")
                .put("hl", "en")
                .put("num", maxResults.coerceIn(1, 10))
            val request = Request.Builder()
                .url(SERPER_URL)
                .header("X-API-KEY", apiKey)
                .header("User-Agent", MOBILE_UA)
                .post(payload.toString().toRequestBody(JSON_MEDIA))
                .build()
            http.newCall(request).execute().use { response ->
                if (!response.isSuccessful) {
                    return SearchResponse(
                        ok = false,
                        query = query,
                        provider = Provider.SERPER.label,
                        error = "Serper HTTP ${response.code}",
                    )
                }
                val json = JSONObject(response.body?.string().orEmpty())
                val organic = json.optJSONArray("organic") ?: JSONArray()
                val out = ArrayList<WebResult>()
                for (i in 0 until organic.length()) {
                    val item = organic.optJSONObject(i) ?: continue
                    val url = item.optString("link").trim()
                    val title = item.optString("title").replace(WHITESPACE, " ").trim()
                    if (title.isEmpty() || !isHttpUrl(url)) continue
                    val snippet = item.optString("snippet").replace(WHITESPACE, " ").trim()
                    out += WebResult(title, snippet, url, hostOf(url))
                    if (out.size >= maxResults) break
                }
                SearchResponse(
                    ok = out.isNotEmpty(),
                    query = query,
                    provider = Provider.SERPER.label,
                    results = out,
                    error = if (out.isEmpty()) "Serper returned no results" else null,
                )
            }
        }.getOrElse { error ->
            SearchResponse(
                ok = false,
                query = query,
                provider = Provider.SERPER.label,
                error = "Serper failed: ${error.message ?: error}",
            )
        }
    }

    private fun searchTavily(query: String, apiKey: String, maxResults: Int): SearchResponse {
        return runCatching {
            val payload = JSONObject()
                .put("api_key", apiKey)
                .put("query", query)
                .put("search_depth", "basic")
                .put("max_results", 6)
                .put("include_answer", false)
            val request = Request.Builder()
                .url(TAVILY_URL)
                .header("User-Agent", MOBILE_UA)
                .post(payload.toString().toRequestBody(JSON_MEDIA))
                .build()
            http.newCall(request).execute().use { response ->
                if (!response.isSuccessful) {
                    return SearchResponse(
                        ok = false,
                        query = query,
                        provider = Provider.TAVILY.label,
                        error = "Tavily HTTP ${response.code}",
                    )
                }
                val json = JSONObject(response.body?.string().orEmpty())
                val results = json.optJSONArray("results") ?: JSONArray()
                val out = ArrayList<WebResult>()
                for (i in 0 until results.length()) {
                    val item = results.optJSONObject(i) ?: continue
                    val url = item.optString("url").trim()
                    val title = item.optString("title").replace(WHITESPACE, " ").trim()
                    if (title.isEmpty() || !isHttpUrl(url)) continue
                    val snippet = item.optString("content").replace(WHITESPACE, " ").trim()
                    out += WebResult(title, snippet, url, hostOf(url))
                    if (out.size >= maxResults.coerceAtMost(6)) break
                }
                SearchResponse(
                    ok = out.isNotEmpty(),
                    query = query,
                    provider = Provider.TAVILY.label,
                    results = out,
                    error = if (out.isEmpty()) "Tavily returned no results" else null,
                )
            }
        }.getOrElse { error ->
            SearchResponse(
                ok = false,
                query = query,
                provider = Provider.TAVILY.label,
                error = "Tavily failed: ${error.message ?: error}",
            )
        }
    }

    internal fun unwrapDuckDuckGoUrl(raw: String): String {
        var url = raw.trim()
        if (url.isEmpty()) return url
        if (url.startsWith("//")) url = "https:$url"
        if (url.startsWith("/")) url = "https://duckduckgo.com$url"
        if (url.contains("uddg=", ignoreCase = true)) {
            val decoded = runCatching { Uri.parse(url).getQueryParameter("uddg") }.getOrNull()
            if (!decoded.isNullOrBlank()) return decoded
            val regex = Regex("[?&]uddg=([^&]+)")
            val match = regex.find(url)
            if (match != null) {
                val value = runCatching {
                    java.net.URLDecoder.decode(match.groupValues[1], "UTF-8")
                }.getOrNull()
                if (!value.isNullOrBlank()) return value
            }
        }
        return url
    }

    internal fun hostOf(url: String): String {
        val host = runCatching { Uri.parse(url).host }.getOrNull()?.lowercase(Locale.US).orEmpty()
        return host.removePrefix("www.")
    }

    private fun isHttpUrl(url: String): Boolean =
        url.startsWith("http://", ignoreCase = true) || url.startsWith("https://", ignoreCase = true)

    private val WHITESPACE = Regex("\\s+")
}
