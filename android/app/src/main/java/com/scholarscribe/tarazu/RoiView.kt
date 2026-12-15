package com.scholarscribe.tarazu

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.util.AttributeSet
import android.view.MotionEvent
import android.view.View

/**
 * The box around the scale's display, drawn once by the vendor with one finger over the camera picture (corner to corner) and kept.
 * The picture sits in the view the way PreviewView FIT_CENTER shows a 4:3 frame held upright (3 wide, 4 high), so the box maps
 * straight onto the frame the reader sees.
 */
class RoiView @JvmOverloads constructor(ctx: Context, attrs: AttributeSet? = null) : View(ctx, attrs) {
    var roi = RectF(0.15f, 0.06f, 0.85f, 0.30f)
        set(v) {
            field = RectF(v); invalidate()
        }
    var label = ""
        set(v) {
            field = v; invalidate()
        }
    var onRoi: ((RectF) -> Unit)? = null

    private val frameAspect = 3f / 4f
    private val line = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE; strokeWidth = 5f; color = Color.rgb(242, 183, 5) }
    private val text = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.rgb(242, 183, 5); textSize = 34f }
    private val drawn = RectF()
    private var x0 = 0f
    private var y0 = 0f

    private fun picture(): RectF {
        val w = width.toFloat()
        val h = height.toFloat()
        val ph = minOf(h, w / frameAspect)
        val pw = ph * frameAspect
        val l = (w - pw) / 2f
        val t = (h - ph) / 2f
        return RectF(l, t, l + pw, t + ph)
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val p = picture()
        drawn.set(p.left + roi.left * p.width(), p.top + roi.top * p.height(), p.left + roi.right * p.width(), p.top + roi.bottom * p.height())
        canvas.drawRect(drawn, line)
        if (label.isNotEmpty()) canvas.drawText(label, drawn.left + 6f, maxOf(text.textSize, drawn.top - 10f), text)
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        val p = picture()
        val x = ((event.x - p.left) / p.width()).coerceIn(0f, 1f)
        val y = ((event.y - p.top) / p.height()).coerceIn(0f, 1f)
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                x0 = x; y0 = y
            }
            MotionEvent.ACTION_MOVE, MotionEvent.ACTION_UP -> {
                val r = RectF(minOf(x0, x), minOf(y0, y), maxOf(x0, x), maxOf(y0, y))
                if (r.width() >= 0.08f && r.height() >= 0.03f) {
                    roi = r
                    if (event.actionMasked == MotionEvent.ACTION_UP) onRoi?.invoke(RectF(r))
                }
                if (event.actionMasked == MotionEvent.ACTION_UP) performClick()
            }
        }
        return true
    }

    override fun performClick(): Boolean {
        super.performClick()
        return true
    }
}
