package com.scholarscribe.tarazu

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.RectF
import java.nio.FloatBuffer

/**
 * The scale display reader on the phone: a small seven-segment digit detector (YOLO11n, trained on real shop displays), one ONNX file
 * in assets. It reads the box the vendor drew around the scale's display: the crop is turned upright and fitted into FIT of the
 * 320 x 320 board, grey all round (its shape kept), RGB in 0..1. A read is the digits of the largest number, left to right; its
 * confidence is the lowest digit score in it. The weight is those digits with the scale's own number of decimals (3 on most shop
 * scales: 1915 -> 1.915 kg).
 */
class ScaleReader(ctx: Context) : AutoCloseable {
    data class Read(val digits: String, val conf: Float, val ms: Long)

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    private val inputName: String
    private val names: List<String> = ctx.assets.open(LABELS).bufferedReader().readLines().map { it.trim() }.filter { it.isNotEmpty() }
    private val px = IntArray(SIZE * SIZE)
    private val buf: FloatBuffer = FloatBuffer.allocate(3 * SIZE * SIZE)
    private val board: Bitmap = Bitmap.createBitmap(SIZE, SIZE, Bitmap.Config.ARGB_8888)
    private val canvas = Canvas(board)
    private val paint = Paint(Paint.FILTER_BITMAP_FLAG)
    private val place = RectF()

    init {
        val opts = OrtSession.SessionOptions()
        opts.setIntraOpNumThreads(4)
        session = env.createSession(ctx.assets.open(MODEL).readBytes(), opts)
        inputName = session.inputNames.first()
    }

    fun read(frame: Bitmap, rotation: Int, roi: RectF): Read {
        val t0 = System.nanoTime()
        val crop = uprightCrop(frame, rotation, roi)
        val s = minOf(FIT * SIZE / crop.width, FIT * SIZE / crop.height)
        val w = crop.width * s
        val h = crop.height * s
        place.set((SIZE - w) / 2f, (SIZE - h) / 2f, (SIZE + w) / 2f, (SIZE + h) / 2f)
        canvas.drawColor(Color.rgb(114, 114, 114))
        canvas.drawBitmap(crop, null, place, paint)
        board.getPixels(px, 0, SIZE, 0, 0, SIZE, SIZE)
        val plane = SIZE * SIZE
        val a = buf.array()
        for (i in 0 until plane) {
            val c = px[i]
            a[i] = ((c shr 16) and 0xFF) / 255f
            a[plane + i] = ((c shr 8) and 0xFF) / 255f
            a[2 * plane + i] = (c and 0xFF) / 255f
        }
        buf.rewind()
        val y: Array<FloatArray> = OnnxTensor.createTensor(env, buf, longArrayOf(1, 3, SIZE.toLong(), SIZE.toLong())).use { t ->
            session.run(mapOf(inputName to t)).use { out ->
                @Suppress("UNCHECKED_CAST")
                (out[0].value as Array<Array<FloatArray>>)[0]
            }
        }
        val (digits, conf) = decode(y)
        return Read(digits, conf, (System.nanoTime() - t0) / 1_000_000)
    }

    /** y: [4 + classes][anchors]: centre x, centre y, width, height in input pixels, then one score per class. */
    private fun decode(y: Array<FloatArray>): Pair<String, Float> {
        val nc = y.size - 4
        val boxes = ArrayList<FloatArray>()
        for (j in y[0].indices) {
            var best = 0
            var sc = y[4][j]
            for (c in 1 until nc) {
                val v = y[4 + c][j]
                if (v > sc) {
                    sc = v; best = c
                }
            }
            if (sc >= CONF) boxes.add(floatArrayOf(best.toFloat(), sc, y[0][j], y[1][j], y[2][j], y[3][j]))
        }
        boxes.sortByDescending { it[1] }
        val keep = ArrayList<FloatArray>()
        for (b in boxes) {
            if (keep.size >= 60) break
            if (keep.none { iou(it, b) >= IOU }) keep.add(b)
        }
        if (keep.isEmpty()) return "" to 0f
        val tallest = keep.maxOf { it[5] }
        val big = keep.filter { it[5] >= BIG * tallest }.sortedBy { it[2] }
        val digits = big.joinToString("") { val n = names[it[0].toInt()]; if (n == "66") "6" else n }
        return digits to big.minOf { it[1] }
    }

    private fun iou(p: FloatArray, q: FloatArray): Float {
        val iw = minOf(p[2] + p[4] / 2, q[2] + q[4] / 2) - maxOf(p[2] - p[4] / 2, q[2] - q[4] / 2)
        val ih = minOf(p[3] + p[5] / 2, q[3] + q[5] / 2) - maxOf(p[3] - p[5] / 2, q[3] - q[5] / 2)
        if (iw <= 0f || ih <= 0f) return 0f
        val inter = iw * ih
        return inter / (p[4] * p[5] + q[4] * q[5] - inter)
    }

    override fun close() {
        session.close()
    }

    companion object {
        const val SIZE = 320

        /**
         * The share of the board the crop is fitted into. Chosen on the 135 valid displays alone, in this crop geometry: 130 of 135
         * exact at 0.65 against 125 when the crop filled the board (box widened by 0.10; 131 against 127 at 0.25). The 69 test
         * displays, kept out of the choice: 61 and 58 of 69 exact at 0.65, against 56 and 56 at 1.0.
         */
        const val FIT = 0.65f
        const val MODEL = "sevenseg_reader.onnx"
        const val LABELS = "sevenseg_labels.txt"
        const val CONF = 0.25f
        const val IOU = 0.5f
        const val BIG = 0.6f

        /** The weight in kg from the digits and the scale's decimals; null when the read cannot be a weight. */
        fun kg(digits: String, decimals: Int): Double? {
            if (digits.isEmpty() || digits.length > 7) return null
            val v = digits.toLongOrNull() ?: return null
            var d = 1.0
            repeat(decimals) { d *= 10.0 }
            return v / d
        }

        /** The box (in the upright picture, 0..1) cut from the camera buffer and turned upright. */
        fun uprightCrop(frame: Bitmap, rotation: Int, roi: RectF): Bitmap {
            val x0: Float
            val x1: Float
            val y0: Float
            val y1: Float
            when (rotation) {
                90 -> { x0 = roi.top; x1 = roi.bottom; y0 = 1f - roi.right; y1 = 1f - roi.left }
                180 -> { x0 = 1f - roi.right; x1 = 1f - roi.left; y0 = 1f - roi.bottom; y1 = 1f - roi.top }
                270 -> { x0 = 1f - roi.bottom; x1 = 1f - roi.top; y0 = roi.left; y1 = roi.right }
                else -> { x0 = roi.left; x1 = roi.right; y0 = roi.top; y1 = roi.bottom }
            }
            val l = (x0 * frame.width).toInt().coerceIn(0, frame.width - 2)
            val t = (y0 * frame.height).toInt().coerceIn(0, frame.height - 2)
            val w = ((x1 - x0) * frame.width).toInt().coerceIn(2, frame.width - l)
            val h = ((y1 - y0) * frame.height).toInt().coerceIn(2, frame.height - t)
            val m = Matrix()
            if (rotation != 0) m.postRotate(rotation.toFloat())
            return Bitmap.createBitmap(frame, l, t, w, h, m, true)
        }
    }
}

/** A weight counts once the same digits have come, each read sure enough, in frames in a row: no guess is ever billed. */
class StableRead(private val need: Int, private val minConf: Float) {
    private var last = ""
    private var n = 0
    /** When the current run of the same sure digits began, on the caller's clock (the frame time passed in); 0 with no run. */
    var since = 0L
        private set

    fun push(digits: String, conf: Float, t: Long = 0L): String? {
        if (digits.isEmpty() || conf < minConf) {
            last = ""; n = 0; since = 0L; return null
        }
        if (digits == last) n++ else {
            last = digits; n = 1; since = t
        }
        return if (n >= need) digits else null
    }
}
