package com.scholarscribe.tarazu

import android.graphics.Bitmap
import android.graphics.Color
import android.net.Uri
import com.google.zxing.BarcodeFormat
import com.google.zxing.EncodeHintType
import com.google.zxing.qrcode.QRCodeWriter
import com.google.zxing.qrcode.decoder.ErrorCorrectionLevel
import java.util.Locale

/** The exact-amount UPI QR: the customer scans it and the amount is already there, so nothing is typed. */
object Upi {
    private val VPA = Regex("^[A-Za-z0-9._-]{2,256}@[A-Za-z][A-Za-z0-9.]{1,63}$")

    fun validVpa(v: String): Boolean = VPA.matches(v.trim())

    fun link(vpa: String, name: String, amount: Double, note: String): String =
        "upi://pay?pa=" + Uri.encode(vpa.trim(), "@.") +
            "&pn=" + Uri.encode(name.trim()) +
            "&am=" + String.format(Locale.US, "%.2f", amount) +
            "&cu=INR" +
            "&tn=" + Uri.encode(note)

    fun qr(text: String, size: Int = 640): Bitmap {
        val hints = mapOf(EncodeHintType.ERROR_CORRECTION to ErrorCorrectionLevel.M, EncodeHintType.MARGIN to 2)
        val m = QRCodeWriter().encode(text, BarcodeFormat.QR_CODE, size, size, hints)
        val px = IntArray(size * size)
        for (y in 0 until size) for (x in 0 until size) px[y * size + x] = if (m[x, y]) Color.BLACK else Color.WHITE
        return Bitmap.createBitmap(px, size, size, Bitmap.Config.ARGB_8888)
    }
}
