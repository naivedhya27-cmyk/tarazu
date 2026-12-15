package com.scholarscribe.tarazu

import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.graphics.RectF
import android.os.BatteryManager
import android.os.Build
import android.os.PowerManager
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/** Every sale, UPI or cash, one line in the phone's own file: the record the vendor shows the bank for the next loan. */
class Ledger(ctx: Context) {
    private val f = File(ctx.filesDir, "ledger.csv")

    data class Sums(val daySales: Int, val dayRs: Double, val monthSales: Int, val monthRs: Double, val monthUpiRs: Double, val month: String)

    /**
     * One sale. source: "read" when the weight in the box is the one read off the scale's display, "typed" when the vendor typed
     * or changed it; readKg is what the display reader put in the box (empty if it put nothing). produceMs and displayMs are the
     * median model times of the last 20 frames; h is the phone's battery and heat at the moment of the sale.
     */
    fun add(item: String, kg: Double, rate: Double, total: Double, mode: String, msToQr: Long, source: String, readKg: String,
            produceMs: Long, displayMs: Long, h: Health) {
        val head = if (!f.exists()) HEAD + "\n" else ""
        f.appendText(head + String.format(Locale.US, "%s,%s,%.3f,%.2f,%.2f,%s,%d,%s,%s,%d,%d,%d,%.1f,%d\n", now("yyyy-MM-dd HH:mm:ss"),
            item.replace(",", " "), kg, rate, total, mode, msToQr, source, readKg, produceMs, displayMs, h.pct, h.tempC, h.thermal))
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

    fun text(): String = if (f.exists()) f.readText() else HEAD + "\n"

    /** The phone check's summary line: sales so far, the median time from produce named to QR shown, and how many weights were read. */
    fun check(): String {
        val rows = if (f.exists()) f.readLines().drop(1).map { it.split(",") }.filter { it.size >= 8 } else emptyList()
        val ms = rows.mapNotNull { it[6].toLongOrNull() }.filter { it > 0 }.sorted()
        val med = when {
            ms.isEmpty() -> 0L
            ms.size % 2 == 1 -> ms[ms.size / 2]
            else -> (ms[ms.size / 2 - 1] + ms[ms.size / 2]) / 2
        }
        val read = rows.count { it[7] == "read" }
        return String.format(Locale.US, "sales %d; median ms_to_qr %d over %d timed (target 3000); weights read off the display %d of %d",
            rows.size, med, ms.size, read, rows.size)
    }

    private fun now(fmt: String) = SimpleDateFormat(fmt, Locale.US).format(Date())

    companion object {
        const val HEAD = "time,item,weight_kg,rate_rs_per_kg,total_rs,mode,ms_to_qr,weight_source,read_kg,produce_ms,display_ms,battery_pct,battery_c,thermal"
    }
}

/** The phone's battery and heat at one moment: per cent, battery temperature in °C, and Android's thermal status (0 none to 6 shutdown; -1 before Android 10). */
data class Health(val pct: Int, val tempC: Double, val thermal: Int) {
    companion object {
        fun now(c: Context): Health {
            val b = c.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
            val level = b?.getIntExtra(BatteryManager.EXTRA_LEVEL, -1) ?: -1
            val scale = b?.getIntExtra(BatteryManager.EXTRA_SCALE, 100) ?: 100
            val pct = if (level >= 0 && scale > 0) Math.round(100f * level / scale) else -1
            val temp = (b?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, -10000) ?: -10000) / 10.0
            val thermal = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) (c.getSystemService(Context.POWER_SERVICE) as PowerManager).currentThermalStatus else -1
            return Health(pct, temp, thermal)
        }
    }
}

/** Battery and heat once a minute while Tarazu is open, with the median model times, for the phone check. */
class HealthLog(ctx: Context) {
    private val f = File(ctx.filesDir, "health.csv")

    fun add(h: Health, produceMs: Long, displayMs: Long) {
        val head = if (!f.exists()) "time,battery_pct,battery_c,thermal,produce_ms,display_ms\n" else ""
        f.appendText(head + String.format(Locale.US, "%s,%d,%.1f,%d,%d,%d\n", SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US).format(Date()),
            h.pct, h.tempC, h.thermal, produceMs, displayMs))
    }

    fun text(): String = if (f.exists()) f.readText() else ""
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
