package com.scholarscribe.tarazu

import android.content.Context
import android.graphics.RectF
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/** Every sale, UPI or cash, one line in the phone's own file: the record the vendor shows the bank for the next loan. */
class Ledger(ctx: Context) {
    private val f = File(ctx.filesDir, "ledger.csv")

    data class Sums(val daySales: Int, val dayRs: Double, val monthSales: Int, val monthRs: Double, val monthUpiRs: Double, val month: String)

    fun add(item: String, kg: Double, rate: Double, total: Double, mode: String, msToQr: Long) {
        val head = if (!f.exists()) "time,item,weight_kg,rate_rs_per_kg,total_rs,mode,ms_to_qr\n" else ""
        f.appendText(head + String.format(Locale.US, "%s,%s,%.3f,%.2f,%.2f,%s,%d\n", now("yyyy-MM-dd HH:mm:ss"), item.replace(",", " "), kg, rate, total, mode, msToQr))
    }

    fun sums(): Sums {
        val day = now("yyyy-MM-dd")
        val month = now("yyyy-MM")
        var ds = 0; var dr = 0.0; var ms = 0; var mr = 0.0; var mu = 0.0
        if (f.exists()) f.readLines().drop(1).forEach { line ->
            val c = line.split(",")
            if (c.size < 6) return@forEach
            val rs = c[4].toDoubleOrNull() ?: 0.0
            if (c[0].startsWith(month)) {
                ms++; mr += rs
                if (c[5] == "upi") mu += rs
            }
            if (c[0].startsWith(day)) {
                ds++; dr += rs
            }
        }
        return Sums(ds, dr, ms, mr, mu, month)
    }

    private fun now(fmt: String) = SimpleDateFormat(fmt, Locale.US).format(Date())
}

/** The vendor's own UPI ID, name and selling rates, kept on the phone. */
object Prefs {
    private fun sp(c: Context) = c.getSharedPreferences("tarazu", Context.MODE_PRIVATE)
    fun vpa(c: Context): String = sp(c).getString("vpa", "") ?: ""
    fun name(c: Context): String = sp(c).getString("name", "") ?: ""
    fun setVendor(c: Context, vpa: String, name: String) = sp(c).edit().putString("vpa", vpa.trim()).putString("name", name.trim()).apply()
    fun rate(c: Context, item: String): Double = sp(c).getFloat("rate_$item", 0f).toDouble()
    fun setRate(c: Context, item: String, r: Double) = sp(c).edit().putFloat("rate_$item", r.toFloat()).apply()
    fun roi(c: Context): RectF = sp(c).let { RectF(it.getFloat("roi_l", 0.15f), it.getFloat("roi_t", 0.06f), it.getFloat("roi_r", 0.85f), it.getFloat("roi_b", 0.30f)) }
    fun setRoi(c: Context, r: RectF) = sp(c).edit().putFloat("roi_l", r.left).putFloat("roi_t", r.top).putFloat("roi_r", r.right).putFloat("roi_b", r.bottom).apply()
    fun decimals(c: Context): Int = sp(c).getInt("decimals", 3)
    fun setDecimals(c: Context, d: Int) = sp(c).edit().putInt("decimals", d.coerceIn(0, 4)).apply()
}

/** The day's official mandi modal prices (Agmarknet), saved once and read offline at every sale as a guide; the vendor sets the selling rate. */
class MandiRates(private val items: Map<String, Pair<Double, String>>) {
    fun guide(item: String): Pair<Double, String>? = items[item]

    companion object {
        const val FILE = "mandi_rajasthan_20261211.json"

        fun load(c: Context): MandiRates = try {
            val js = JSONObject(c.assets.open(FILE).bufferedReader().readText()).getJSONObject("items")
            val m = HashMap<String, Pair<Double, String>>()
            for (k in js.keys()) {
                val o = js.getJSONObject(k)
                m[k] = o.getDouble("modal_rs_per_kg") to (o.getString("market") + ", " + o.getString("date"))
            }
            MandiRates(m)
        } catch (e: Exception) {
            MandiRates(emptyMap())
        }
    }
}
