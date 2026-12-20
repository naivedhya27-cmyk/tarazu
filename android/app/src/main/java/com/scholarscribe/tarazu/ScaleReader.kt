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
import android.graphics.Rect
import android.graphics.RectF
import java.nio.FloatBuffer
import kotlin.math.abs

/**
 * The scale display reader on the phone: a small seven-segment digit detector (YOLO11n, trained on real shop displays), one ONNX file
 * in assets. It reads a box around the scale's display: the crop is turned upright and fitted into FIT of the 320 x 320 board, grey
 * all round (its shape kept), RGB in 0..1. A read is the digits of the largest number, left to right; its confidence is the lowest
 * digit score in it. The weight is those digits with the scale's own number of decimals (3 on most shop scales: 1915 -> 1.915 kg).
 * The box is the one the reader found itself (find), unless the vendor drew one.
 */
class ScaleReader(ctx: Context) : AutoCloseable {
    data class Read(val digits: String, val conf: Float, val ms: Long)

    /** A search frame's answer: the box round the largest number seen (upright picture, 0..1; null when none), and its time. */
    data class Found(val box: RectF?, val ms: Long)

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
    private val whole = RectF(0f, 0f, SIZE.toFloat(), SIZE.toFloat())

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
        val (digits, conf) = number(boxes(infer()))
        return Read(digits, conf, (System.nanoTime() - t0) / 1_000_000)
    }

    /**
     * One search frame: win (a share of the upright picture) stretched into the whole board, the way the reader learned from whole
     * photos. The box goes round the largest number it sees: its digits at least BIG of the tallest (the read's own rule, so a price
     * scale's rate and total are left out), the surest group of them (like heights, one row, close together), widened by MARGIN of
     * its size each side, in the upright picture's own 0..1. Null when that number does not pass the gate (MIN_DIGITS, MIN_LOW).
     */
    fun find(frame: Bitmap, rotation: Int, win: RectF): Found {
        val t0 = System.nanoTime()
        val crop = stretchedCrop(frame, rotation, win, SIZE)
        canvas.drawBitmap(crop, null, whole, paint)
        if (crop !== frame) crop.recycle()
        val keep = boxes(infer())
        var box: RectF? = null
        if (keep.isNotEmpty()) {
            val side = rotation == 90 || rotation == 270
            val upW = (if (side) frame.height else frame.width).toFloat()
            val upH = (if (side) frame.width else frame.height).toFloat()
            val sx = win.width() * upW / SIZE
            val sy = win.height() * upH / SIZE
            val ox = win.left * upW
            val oy = win.top * upH
            val tallest = keep.maxOf { it[5] }
            val big = keep.filter { it[5] >= BIG * tallest }.map { b ->
                floatArrayOf(
                    b[1], ox + (b[2] - b[4] / 2) * sx, oy + (b[3] - b[5] / 2) * sy,
                    ox + (b[2] + b[4] / 2) * sx, oy + (b[3] + b[5] / 2) * sy
                )
            }
            val g = groups(big).maxByOrNull { grp -> grp.sumOf { it[0].toDouble() } }
            if (g != null && g.size >= MIN_DIGITS && g.minOf { it[0] } >= MIN_LOW) {
                val x1 = g.minOf { it[1] }
                val y1 = g.minOf { it[2] }
                val x2 = g.maxOf { it[3] }
                val y2 = g.maxOf { it[4] }
                val mw = MARGIN * (x2 - x1)
                val mh = MARGIN * (y2 - y1)
                box = RectF(maxOf(0f, x1 - mw) / upW, maxOf(0f, y1 - mh) / upH, minOf(upW, x2 + mw) / upW, minOf(upH, y2 + mh) / upH)
            }
        }
        return Found(box, (System.nanoTime() - t0) / 1_000_000)
    }

    /** The board as drawn, through the detector: y[4 + classes][anchors], centre x, centre y, width, height, then a score per class. */
    private fun infer(): Array<FloatArray> {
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
        return OnnxTensor.createTensor(env, buf, longArrayOf(1, 3, SIZE.toLong(), SIZE.toLong())).use { t ->
            session.run(mapOf(inputName to t)).use { out ->
                @Suppress("UNCHECKED_CAST")
                (out[0].value as Array<Array<FloatArray>>)[0]
            }
        }
    }

    /** Every digit box kept: best class per anchor, score >= CONF, greedy NMS at IOU, at most 60; each [class, score, cx, cy, w, h]. */
    private fun boxes(y: Array<FloatArray>): List<FloatArray> {
        val nc = y.size - 4
        val all = ArrayList<FloatArray>()
        for (j in y[0].indices) {
            var best = 0
            var sc = y[4][j]
            for (c in 1 until nc) {
                val v = y[4 + c][j]
                if (v > sc) {
                    sc = v; best = c
                }
            }
            if (sc >= CONF) all.add(floatArrayOf(best.toFloat(), sc, y[0][j], y[1][j], y[2][j], y[3][j]))
        }
        all.sortByDescending { it[1] }
        val keep = ArrayList<FloatArray>()
        for (b in all) {
            if (keep.size >= 60) break
            if (keep.none { iou(it, b) >= IOU }) keep.add(b)
        }
        return keep
    }

    /** The read: the digits of the largest number (each at least BIG of the tallest), left to right, and the lowest score in it. */
    private fun number(keep: List<FloatArray>): Pair<String, Float> {
        if (keep.isEmpty()) return "" to 0f
        val tallest = keep.maxOf { it[5] }
        val big = keep.filter { it[5] >= BIG * tallest }.sortedBy { it[2] }
        val digits = big.joinToString("") { val n = names[it[0].toInt()]; if (n == "66") "6" else n }
        return digits to big.minOf { it[1] }
    }

    /** The numbers among digits given as [score, x1, y1, x2, y2]: like heights (GROUP_H), one row (GROUP_DY), close (GROUP_GAP). */
    private fun groups(d: List<FloatArray>): Collection<List<FloatArray>> {
        val p = IntArray(d.size) { it }
        fun root(i0: Int): Int {
            var i = i0
            while (p[i] != i) {
                p[i] = p[p[i]]; i = p[i]
            }
            return i
        }
        for (i in d.indices) for (j in i + 1 until d.size) {
            val hi = d[i][4] - d[i][2]
            val hj = d[j][4] - d[j][2]
            val h = maxOf(hi, hj)
            if (minOf(hi, hj) < GROUP_H * h) continue
            if (abs((d[i][2] + d[i][4]) - (d[j][2] + d[j][4])) / 2f > GROUP_DY * h) continue
            if (maxOf(d[j][1] - d[i][3], d[i][1] - d[j][3]) > GROUP_GAP * h) continue
            p[root(i)] = root(j)
        }
        return d.indices.groupBy { root(it) }.values.map { ids -> ids.map { d[it] } }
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

        /** The found box: the number's digits widened by MARGIN of its size each side, the geometry the drawn box was scored in. */
        const val MARGIN = 0.25f

        /** One number's digits: heights within GROUP_H of each other, centres within GROUP_DY of a height, gaps under GROUP_GAP of one. */
        const val GROUP_H = 0.6f
        const val GROUP_DY = 0.5f
        const val GROUP_GAP = 0.8f

        /**
         * When a search frame may call its number a display: at least MIN_DIGITS digits, each scored at least MIN_LOW (gate G3 of six
         * fixed before any photo was read, results/find_gate.json). Picked on the 135 valid displays and 300 produce photos with no
         * display: exact 124 against 125 with no gate, produce photos boxed 6 against 191. The 69 test displays and 300 other produce
         * photos, kept out of the pick: exact 61 against 61, produce photos boxed 12 against 197.
         */
        const val MIN_DIGITS = 2
        const val MIN_LOW = 0.4f

        /** The search windows, one a frame (shares of the upright picture): the whole, its top and bottom halves, its four corners. */
        val WINDOWS = arrayOf(
            RectF(0f, 0f, 1f, 1f), RectF(0f, 0f, 1f, 0.55f), RectF(0f, 0.45f, 1f, 1f),
            RectF(0f, 0f, 0.6f, 0.6f), RectF(0.4f, 0f, 1f, 0.6f), RectF(0f, 0.4f, 0.6f, 1f), RectF(0.4f, 0.4f, 1f, 1f)
        )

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
            val r = bufferRect(frame, rotation, roi)
            val m = Matrix()
            if (rotation != 0) m.postRotate(rotation.toFloat())
            return Bitmap.createBitmap(frame, r.left, r.top, r.width(), r.height(), m, true)
        }

        /**
         * win (upright picture, 0..1) cut from the camera buffer, turned upright, then halved while its short side stays at least
         * size: a bilinear halving averages 2 x 2 pixels, so thin segments are not lost before the board stretches it.
         */
        fun stretchedCrop(frame: Bitmap, rotation: Int, win: RectF, size: Int): Bitmap {
            var b = uprightCrop(frame, rotation, win)
            while (minOf(b.width, b.height) / 2 >= size) {
                val half = Bitmap.createScaledBitmap(b, b.width / 2, b.height / 2, true)
                if (b !== frame) b.recycle()
                b = half
            }
            return b
        }

        /** The camera buffer's own rectangle under a box in the upright picture (0..1), for the camera's rotation. */
        private fun bufferRect(frame: Bitmap, rotation: Int, roi: RectF): Rect {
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
            return Rect(l, t, l + w, t + h)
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
