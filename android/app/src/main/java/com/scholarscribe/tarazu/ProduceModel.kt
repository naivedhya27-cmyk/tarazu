package com.scholarscribe.tarazu

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Matrix
import java.nio.FloatBuffer

/**
 * The produce model on the phone: MobileNetV3-Large with the 15-class head fitted on real market photos, one ONNX file in assets.
 * It takes the centre square of the camera frame (0.875 of the shorter side, the geometry it was checked on), scaled to 224 x 224,
 * RGB in 0..1; the input scaling and the softmax are inside the model.
 */
class ProduceModel(ctx: Context) : AutoCloseable {
    /**
     * label and prob: the head's top class and its probability. cos: how like any of the 15 vegetables the picture is at all, the
     * largest cosine of its features to the 15 class centres (everyday pictures with no produce sit near 0, market photos near 0.7);
     * NaN with a model that has no "cos" output, and then every frame passes as before.
     */
    data class Result(val label: String, val prob: Float, val cos: Float, val ms: Long)

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    private val hasCos: Boolean
    val labels: List<String> = ctx.assets.open("labels.txt").bufferedReader().readLines().map { it.trim() }.filter { it.isNotEmpty() }
    private val px = IntArray(SIZE * SIZE)
    private val buf: FloatBuffer = FloatBuffer.allocate(3 * SIZE * SIZE)

    init {
        val opts = OrtSession.SessionOptions()
        opts.setIntraOpNumThreads(4)
        session = env.createSession(ctx.assets.open(MODEL).readBytes(), opts)
        hasCos = COS in session.outputNames
    }

    fun classify(frame: Bitmap, rotation: Int): Result {
        val t0 = System.nanoTime()
        val side = (0.875f * minOf(frame.width, frame.height)).toInt()
        val left = (frame.width - side) / 2
        val top = (frame.height - side) / 2
        val turn = Matrix()
        if (rotation != 0) turn.postRotate(rotation.toFloat())
        val square = Bitmap.createBitmap(frame, left, top, side, side, turn, false)
        val half = if (square.width > 2 * SIZE) Bitmap.createScaledBitmap(square, 2 * SIZE, 2 * SIZE, true) else square
        val small = Bitmap.createScaledBitmap(half, SIZE, SIZE, true)
        small.getPixels(px, 0, SIZE, 0, 0, SIZE, SIZE)
        val plane = SIZE * SIZE
        val a = buf.array()
        for (i in 0 until plane) {
            val c = px[i]
            a[i] = ((c shr 16) and 0xFF) / 255f
            a[plane + i] = ((c shr 8) and 0xFF) / 255f
            a[2 * plane + i] = (c and 0xFF) / 255f
        }
        buf.rewind()
        var cos = Float.NaN
        val p: FloatArray = OnnxTensor.createTensor(env, buf, longArrayOf(1, 3, SIZE.toLong(), SIZE.toLong())).use { t ->
            session.run(mapOf(INPUT to t)).use { out ->
                if (hasCos) {
                    @Suppress("UNCHECKED_CAST")
                    val c = (out.get(COS).get().value as Array<FloatArray>)[0]
                    var best = c[0]
                    for (v in c) if (v > best) best = v
                    cos = best
                }
                @Suppress("UNCHECKED_CAST")
                (out[0].value as Array<FloatArray>)[0].clone()
            }
        }
        var k = 0
        for (j in p.indices) if (p[j] > p[k]) k = j
        return Result(labels[k], p[k], cos, (System.nanoTime() - t0) / 1_000_000)
    }

    override fun close() {
        session.close()
    }

    companion object {
        const val SIZE = 224
        const val MODEL = "produce_mnv3.onnx"
        const val INPUT = "image"
        const val COS = "cos"
    }
}

/**
 * A label counts once the same one has come with high confidence in a row, so a hand passing the camera changes nothing. A frame that
 * looks like no vegetable at all (cos under minCos: a gate, a wall, a face) breaks the run as an unsure frame does, so the class the
 * head leans to when nothing fits (potato) is not named for it.
 */
class StableLabel(private val need: Int, private val minProb: Float, private val minCos: Float = 0f) {
    private var last: String? = null
    private var n = 0
    /** When the current run of the same sure label began, on the caller's clock (the frame time passed in); 0 with no run. */
    var since = 0L
        private set

    fun push(label: String, prob: Float, t: Long = 0L, cos: Float = Float.NaN): String? {
        if (prob < minProb || cos < minCos) {
            last = null; n = 0; since = 0L; return null
        }
        if (label == last) n++ else {
            last = label; n = 1; since = t
        }
        return if (n >= need) label else null
    }
}
