package com.maddy.control

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.pdf.PdfRenderer
import android.os.ParcelFileDescriptor
import android.util.Log
import com.google.android.gms.tasks.Tasks
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.text.TextRecognition
import com.google.mlkit.vision.text.latin.TextRecognizerOptions
import java.io.File
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.roundToInt

/**
 * Offline background OCR pass for scanned/image-only PDFs flagged with
 * `needs_ocr = 1` in the Rust SQLite FTS5 index.
 *
 * Renders page 1 via [PdfRenderer] to a bounded Bitmap (recycled immediately),
 * runs bundled ML Kit Latin OCR completely offline, and writes the text back
 * through [NeedleRouter.upsertPdfOcrText].
 */
object PdfOcrIndexer {

    private const val TAG = "MaddyPdfOcr"
    private const val MAX_RENDER_SIDE_PX = 1600
    private const val DEFAULT_BATCH_LIMIT = 20

    private val running = AtomicBoolean(false)
    private val executor = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "MaddyPdfOcr").apply {
            isDaemon = true
            priority = Thread.MIN_PRIORITY
        }
    }

    /**
     * Runs incremental Rust PDF indexing followed by offline ML Kit OCR for any
     * flagged scanned PDFs. Non-blocking; safe to trigger after startup or
     * whenever storage access is granted.
     */
    fun scheduleIndexAndOcr(
        context: Context,
        onSummary: ((indexed: Int, ocrProcessed: Int) -> Unit)? = null,
    ) {
        if (!running.compareAndSet(false, true)) return
        val appContext = context.applicationContext
        executor.execute {
            try {
                val indexResult = NeedleRouter.indexPdfs(appContext)
                if (!indexResult.ok) {
                    Log.w(TAG, "PDF index skipped/failed: ${indexResult.error}")
                    return@execute
                }
                val pending = NeedleRouter.listPdfsNeedingOcr(appContext, DEFAULT_BATCH_LIMIT)
                var processed = 0
                if (pending.isNotEmpty()) {
                    val recognizer = TextRecognition.getClient(TextRecognizerOptions.DEFAULT_OPTIONS)
                    try {
                        for (path in pending) {
                            val ocrText = runCatching { extractPageOneOcr(recognizer, path) }
                                .getOrElse { error ->
                                    Log.w(TAG, "OCR failed for $path: ${error.message}")
                                    ""
                                }
                            val saved = NeedleRouter.upsertPdfOcrText(appContext, path, ocrText)
                            if (saved) processed += 1
                        }
                    } finally {
                        runCatching { recognizer.close() }
                    }
                }
                Log.i(TAG, "PDF index ok (indexed=${indexResult.indexed}, ocr=$processed)")
                onSummary?.invoke(indexResult.indexed, processed)
            } catch (error: Throwable) {
                Log.w(TAG, "Background PDF OCR pass failed: ${error.message}")
            } finally {
                running.set(false)
            }
        }
    }

    private fun extractPageOneOcr(
        recognizer: com.google.mlkit.vision.text.TextRecognizer,
        path: String,
    ): String {
        val file = File(path)
        if (!file.isFile) return ""

        var descriptor: ParcelFileDescriptor? = null
        var renderer: PdfRenderer? = null
        var page: PdfRenderer.Page? = null
        var bitmap: Bitmap? = null

        try {
            descriptor = ParcelFileDescriptor.open(file, ParcelFileDescriptor.MODE_READ_ONLY)
            renderer = PdfRenderer(descriptor)
            if (renderer.pageCount <= 0) return ""

            page = renderer.openPage(0)
            val srcW = page.width.coerceAtLeast(1)
            val srcH = page.height.coerceAtLeast(1)
            val scale = (MAX_RENDER_SIDE_PX.toFloat() / maxOf(srcW, srcH).toFloat()).coerceAtMost(2.0f)
            val dstW = (srcW * scale).roundToInt().coerceAtLeast(1)
            val dstH = (srcH * scale).roundToInt().coerceAtLeast(1)

            bitmap = Bitmap.createBitmap(dstW, dstH, Bitmap.Config.ARGB_8888)
            // White backdrop ensures transparent PDF pages remain legible for OCR.
            bitmap.eraseColor(Color.WHITE)
            page.render(bitmap, null, null, PdfRenderer.Page.RENDER_MODE_FOR_DISPLAY)

            val image = InputImage.fromBitmap(bitmap, 0)
            val result = Tasks.await(recognizer.process(image))
            return result.text.trim()
        } finally {
            runCatching { page?.close() }
            runCatching { renderer?.close() }
            runCatching { descriptor?.close() }
            if (bitmap != null && !bitmap.isRecycled) {
                bitmap.recycle()
            }
        }
    }
}
