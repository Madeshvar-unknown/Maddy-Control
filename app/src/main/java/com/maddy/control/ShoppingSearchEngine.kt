package com.maddy.control

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject
import java.util.Locale
import java.util.concurrent.Executors
import kotlin.math.roundToInt

/**
 * Deterministic Indian shopping comparator: runs two focused DuckDuckGo/API
 * queries in parallel, extracts INR prices and ratings, deduplicates listings
 * per store, and ranks the top 3 within an optional budget.
 */
object ShoppingSearchEngine {

    data class ShoppingItem(
        val title: String,
        val store: String,
        val priceInr: Int?,
        val rating: Double?,
        val snippet: String,
        val url: String,
        val rank: Int = 0,
    )

    data class ShoppingResult(
        val ok: Boolean,
        val query: String,
        val budgetInr: Int?,
        val items: List<ShoppingItem> = emptyList(),
        val provider: String = "",
        val error: String? = null,
        val offline: Boolean = false,
    ) {
        /** Compact Top-3 JSON (<400 tokens) for LFM2.5-1.2B-Instruct. */
        fun toLlmJson(): String {
            val obj = JSONObject()
                .put("query", query)
                .put("budget_inr", budgetInr ?: JSONObject.NULL)
            if (!ok) {
                obj.put("ok", false)
                obj.put("error", error ?: "search_failed")
            }
            val arr = JSONArray()
            items.take(3).forEachIndexed { index, item ->
                arr.put(
                    JSONObject()
                        .put("rank", if (item.rank > 0) item.rank else index + 1)
                        .put("title", item.title)
                        .put("store", item.store)
                        .put("price_inr", item.priceInr ?: JSONObject.NULL)
                        .put("rating", item.rating ?: JSONObject.NULL)
                        .put("highlight", item.snippet.take(140)),
                )
            }
            obj.put("top_3", arr)
            return obj.toString()
        }
    }

    private val queryPool = Executors.newFixedThreadPool(2) { runnable ->
        Thread(runnable, "MaddyShoppingSearch").apply { isDaemon = true }
    }

    private val PRICE_REGEX = Regex(
        "(?:₹|Rs\\.?|INR)\\s*([0-9,]+(?:\\.[0-9]{1,2})?)",
        RegexOption.IGNORE_CASE,
    )
    private val RATING_REGEX = Regex(
        "(?<![0-9])([0-5](?:\\.[0-9]{1,2})?)\\s*(?:/\\s*5\\b|out\\s+of\\s+5\\b|★|stars?\\b)",
        RegexOption.IGNORE_CASE,
    )
    private val TITLE_STORE_SUFFIX = Regex(
        "\\s*[-|–—:]\\s*(?:Amazon\\.in|Amazon|Flipkart\\.com|Flipkart|Croma|Reliance\\s+Digital)\\b.*$",
        RegexOption.IGNORE_CASE,
    )
    private val WHITESPACE = Regex("\\s+")
    private val NON_ALNUM = Regex("[^a-z0-9\\s]")

    private val SMALL_ACCESSORY_WORDS = setOf(
        "cover", "case", "cable", "tempered", "guard", "screen", "otg", "pouch",
        "stand", "holder", "sticker", "cap", "strap", "band", "adapter", "keychain",
    )

    private val QUERY_STOPWORDS = setOf(
        "buy", "price", "india", "best", "review", "reviews", "online", "for", "the",
        "and", "with", "under", "below", "cheap", "cheapest", "amazon", "flipkart",
        "site", "in", "of", "to", "a", "an", "is", "at", "on", "from", "rs", "inr",
    )

    fun offlineResult(query: String, maxPriceInr: Int? = null): ShoppingResult =
        ShoppingResult(
            ok = false,
            query = query,
            budgetInr = maxPriceInr,
            error = WebSearchClient.OFFLINE_ERROR,
            offline = true,
        )

    fun search(
        context: Context,
        query: String,
        maxPriceInr: Int? = null,
    ): ShoppingResult {
        val q = query.trim()
        if (q.isEmpty()) {
            return ShoppingResult(ok = false, query = "", budgetInr = maxPriceInr, error = "empty_query")
        }
        if (!WebSearchClient.isOnline(context)) {
            return offlineResult(q, maxPriceInr)
        }
        val appContext = context.applicationContext
        val focused = listOf(
            "$q buy price India (site:amazon.in OR site:flipkart.com)",
            "$q best price review India",
        )
        val futures = focused.map { focusedQuery ->
            queryPool.submit<WebSearchClient.SearchResponse> {
                WebSearchClient.search(appContext, focusedQuery, 8)
            }
        }
        val responses = futures.mapNotNull { future ->
            runCatching { future.get() }.getOrNull()
        }
        val allResults = responses.flatMap { it.results }
        val provider = responses.firstOrNull { it.ok }?.provider
            ?: responses.firstOrNull()?.provider
            ?: WebSearchClient.activeProviderLabel(appContext)
        if (allResults.isEmpty()) {
            val error = responses.firstOrNull { !it.offline && !it.error.isNullOrBlank() }?.error
                ?: responses.firstOrNull()?.error
                ?: "No shopping results found"
            return ShoppingResult(
                ok = false,
                query = q,
                budgetInr = maxPriceInr,
                provider = provider,
                error = error,
            )
        }

        val smallAccessory = q.lowercase(Locale.US)
            .split(WHITESPACE)
            .any { it in SMALL_ACCESSORY_WORDS }
        val seenUrls = HashSet<String>()
        val candidates = allResults.mapNotNull { result ->
            if (!seenUrls.add(result.url)) return@mapNotNull null
            parseCandidate(result, smallAccessory)
        }

        val eligible = applyBudget(candidates, maxPriceInr)
        val sorted = eligible.sortedWith(
            compareByDescending<ShoppingItem> { score(it, q, maxPriceInr) }
                .thenByDescending { storeTrust(it.store) }
                .thenBy { it.priceInr ?: Int.MAX_VALUE }
                .thenBy { it.title.lowercase(Locale.US) }
                .thenBy { it.url },
        )
        val deduped = ArrayList<ShoppingItem>()
        for (item in sorted) {
            if (deduped.none { duplicates(it, item) }) {
                deduped += item
                if (deduped.size == 3) break
            }
        }
        val top3 = deduped.mapIndexed { index, item -> item.copy(rank = index + 1) }
        return ShoppingResult(
            ok = top3.isNotEmpty(),
            query = q,
            budgetInr = maxPriceInr,
            items = top3,
            provider = provider,
            error = if (top3.isEmpty()) "No matching products found" else null,
        )
    }

    private fun applyBudget(items: List<ShoppingItem>, budget: Int?): List<ShoppingItem> {
        if (budget == null || budget <= 0) return items
        val inBudget = items.filter { it.priceInr != null && it.priceInr <= budget }
        if (inBudget.size >= 3) return inBudget
        val ceiling = (budget * 1.1).roundToInt()
        val fallback = items.filter { item ->
            val price = item.priceInr
            !(price != null && price <= budget) && (price == null || price <= ceiling)
        }
        return inBudget + fallback
    }

    private fun parseCandidate(
        result: WebSearchClient.WebResult,
        smallAccessory: Boolean,
    ): ShoppingItem? {
        val url = result.url.trim()
        if (!url.startsWith("http://", true) && !url.startsWith("https://", true)) return null
        val combined = "${result.title} ${result.snippet}"
        val store = detectStore(combined, WebSearchClient.hostOf(url))
        val title = cleanTitle(result.title).ifBlank { result.title.trim() }
        val price = extractPrice(combined, smallAccessory)
        val rating = extractRating(combined)
        val highlight = concise(result.snippet.ifBlank { title }, 140)
        return ShoppingItem(
            title = title,
            store = store,
            priceInr = price,
            rating = rating,
            snippet = highlight,
            url = url,
        )
    }

    private fun detectStore(combined: String, host: String): String {
        val lower = combined.lowercase(Locale.US)
        return when {
            host.contains("amazon.") || lower.contains("amazon.in") -> "Amazon.in"
            host.contains("flipkart.") || lower.contains("flipkart") -> "Flipkart"
            host.contains("croma.") || lower.contains("croma") -> "Croma"
            host.contains("reliancedigital.") || lower.contains("reliance digital") -> "Reliance Digital"
            host.isNotBlank() -> host
            else -> "Web"
        }
    }

    private fun cleanTitle(raw: String): String =
        raw.replace(WHITESPACE, " ")
            .replace(TITLE_STORE_SUFFIX, "")
            .trim(' ', '-', '|', ':', '–', '—', ',')

    private fun extractPrice(text: String, smallAccessory: Boolean): Int? {
        val match = PRICE_REGEX.find(text) ?: return null
        val normalized = match.groupValues[1].replace(",", "")
        val value = normalized.toDoubleOrNull() ?: return null
        val price = value.roundToInt()
        if (price < 50 && !smallAccessory) return null
        return price
    }

    private fun extractRating(text: String): Double? {
        val match = RATING_REGEX.find(text) ?: return null
        val value = match.groupValues[1].toDoubleOrNull() ?: return null
        if (value !in 0.0..5.0) return null
        return value
    }

    private fun concise(text: String, maxChars: Int): String {
        val clean = text.replace(WHITESPACE, " ").trim()
        if (clean.length <= maxChars) return clean
        return clean.take(maxChars - 1).trimEnd() + "…"
    }

    private fun score(item: ShoppingItem, query: String, budget: Int?): Double {
        var score = keywordScore(item, query)
        score += storeTrust(item.store)
        score += (item.rating ?: 0.0) * 1.5
        val price = item.priceInr
        if (price != null) {
            score += 0.5
            if (budget != null && budget > 0) {
                score += 4.0 * (1.0 - price.toDouble() / budget).coerceIn(0.0, 1.0)
            } else {
                score += 2.0 * (1.0 - price.coerceAtMost(200_000).toDouble() / 200_000.0)
            }
        }
        return score
    }

    private fun keywordScore(item: ShoppingItem, query: String): Double {
        val tokens = query.lowercase(Locale.US)
            .replace(NON_ALNUM, " ")
            .split(WHITESPACE)
            .filter { it.length > 1 && it !in QUERY_STOPWORDS }
        if (tokens.isEmpty()) return 0.0
        val haystack = "${item.title} ${item.snippet}".lowercase(Locale.US)
        val matched = tokens.count { haystack.contains(it) }
        var score = 10.0 * matched / tokens.size
        val phrase = query.lowercase(Locale.US).trim()
        if (phrase.length > 2 && haystack.contains(phrase)) score += 2.0
        return score
    }

    private fun storeTrust(store: String): Double = when (store) {
        "Amazon.in" -> 5.0
        "Flipkart" -> 4.8
        "Croma" -> 3.0
        "Reliance Digital" -> 3.0
        else -> 1.0
    }

    private fun duplicates(existing: ShoppingItem, candidate: ShoppingItem): Boolean {
        if (!existing.store.equals(candidate.store, ignoreCase = true)) return false
        val a = titleTokens(existing.title)
        val b = titleTokens(candidate.title)
        val similarity = if (a.isEmpty() || b.isEmpty()) {
            0.0
        } else {
            val intersection = a.intersect(b).size.toDouble()
            val union = a.union(b).size.toDouble()
            intersection / union
        }
        if (similarity >= 0.8) return true
        return existing.priceInr != null &&
            existing.priceInr == candidate.priceInr &&
            similarity >= 0.55
    }

    private fun titleTokens(title: String): Set<String> =
        title.lowercase(Locale.US)
            .replace(NON_ALNUM, " ")
            .split(WHITESPACE)
            .filter { it.length > 1 && it !in QUERY_STOPWORDS }
            .toSet()
}
