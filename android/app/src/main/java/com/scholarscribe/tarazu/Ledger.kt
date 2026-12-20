package com.scholarscribe.tarazu

import android.app.ActivityManager
import android.app.ApplicationStartInfo
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.graphics.RectF
import android.os.BatteryManager
import android.os.Build
import android.os.Debug
import android.os.PowerManager
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.asin
import kotlin.math.cos
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt

/** Every sale, UPI or cash, one line in the phone's own file: the record the vendor shows the bank for the next loan. */
class Ledger(ctx: Context) {
    private val f = File(ctx.filesDir, "ledger.csv")

    init {
        migrate()
    }

    /** A record written before the sale stages were logged gets the new head, each old row padded with empty stage fields. */
    private fun migrate() {
        if (!f.exists()) return
        val lines = f.readLines()
        if (lines.isEmpty() || lines[0] != OLD_HEAD) return
        val pad = ",".repeat(HEAD.count { it == ',' } - OLD_HEAD.count { it == ',' })
        f.writeText(HEAD + "\n" + lines.drop(1).filter { it.isNotBlank() }.joinToString("") { it + pad + "\n" })
    }

    data class Sums(val daySales: Int, val dayRs: Double, val monthSales: Int, val monthRs: Double, val monthUpiRs: Double, val month: String)

    /**
     * One sale. source: "read" when the weight in the box is the one read off the scale's display, "typed" when the vendor typed
     * or changed it; readKg is what the display reader put in the box (empty if it put nothing). produceMs and displayMs are the
     * median model times of the last 20 frames; h is the phone's battery and heat at the moment of the sale; mandi is the guide shown
     * (market, its price date, and the km from the phone when the phone knew where it was). msToQr runs from the sale's start to
     * the QR on screen, -1 when the sale was never timed; st says where that time went (Stages).
     */
    fun add(item: String, kg: Double, rate: Double, total: Double, mode: String, msToQr: Long, source: String, readKg: String,
            produceMs: Long, displayMs: Long, h: Health, mandi: String, st: Stages) {
        val head = if (!f.exists()) HEAD + "\n" else ""
        fun o(v: Long?) = v?.toString() ?: ""
        f.appendText(head + String.format(Locale.US, "%s,%s,%.3f,%.2f,%.2f,%s,%d,%s,%s,%d,%d,%d,%.1f,%d,%s,", now("yyyy-MM-dd HH:mm:ss"),
            item.replace(",", " "), kg, rate, total, mode, msToQr, source, readKg, produceMs, displayMs, h.pct, h.tempC, h.thermal,
            mandi.replace(",", " ")) + listOf(st.start, o(st.labelMs), o(st.weightMs), o(st.firstReadMs), o(st.rateMs), o(st.qrMs),
            st.frameMs.toString(), st.workMs.toString()).joinToString(",") + "\n")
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
                if (c[5].startsWith("upi")) mu += rs   // "upi_heard" matched from the payment app's notification, "upi_unheard" saved by a long press (not confirmed), "upi" pressed (0.2.0)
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
        val ms = rows.mapNotNull { timedMs(it) }.sorted()
        val med = when {
            ms.isEmpty() -> 0L
            ms.size % 2 == 1 -> ms[ms.size / 2]
            else -> (ms[ms.size / 2 - 1] + ms[ms.size / 2]) / 2
        }
        val read = rows.count { it[7] == "read" }
        val heard = rows.count { it[5] == "upi_heard" }
        return String.format(Locale.US, "sales %d; median ms_to_qr %d over %d timed (target 3000); weights read off the display %d of %d; " +
            "UPI credits heard and matched to the total %d", rows.size, med, ms.size, read, rows.size, heard)
    }

    /**
     * A sale's ms_to_qr when it was timed: a row with a sale_start counts from 0 (the QR up the moment the sale began); a row written
     * before the stages were logged (no sale_start) counts only above 0, as that build wrote 0 for a sale it did not time.
     */
    private fun timedMs(c: List<String>): Long? {
        val v = c[6].toLongOrNull() ?: return null
        val start = c.getOrNull(START_COL) ?: ""
        return if (start.isNotEmpty()) v.takeIf { it >= 0 } else v.takeIf { it > 0 }
    }

    private fun now(fmt: String) = SimpleDateFormat(fmt, Locale.US).format(Date())

    companion object {
        const val OLD_HEAD = "time,item,weight_kg,rate_rs_per_kg,total_rs,mode,ms_to_qr,weight_source,read_kg,produce_ms,display_ms,battery_pct,battery_c,thermal,mandi_guide"
        const val HEAD = OLD_HEAD + ",sale_start,ms_label,ms_weight,ms_first_read,ms_rate,qr_ms,frame_ms,work_ms"
        /** The sale_start column: empty on a row written before the stages were logged, or on a sale that was never timed. */
        const val START_COL = 15
    }
}

/**
 * Where one sale's time went, each in ms from the sale's start (signed: a box filled before the start is negative), null when it
 * does not apply. start: "named" (the produce named), "placed" (the same produce as the sale before: the first frame the scale showed
 * new produce), "typed" (the vendor's first keystroke while that waited), empty when the sale was never timed. labelMs: the naming's
 * own wait, from the first frame of the label's run to the name on screen (before the start). weightMs and rateMs: when each box last
 * changed. firstReadMs: the frame that began the steady run whose weight was billed (so weightMs - firstReadMs is the steady-read
 * wait). qrMs: drawing the QR. frameMs: the median time between analysed frames; workMs: the median work of one frame (the picture,
 * the produce model and the display reader), both over the last 20 frames.
 */
data class Stages(val start: String, val labelMs: Long?, val weightMs: Long?, val firstReadMs: Long?, val rateMs: Long?, val qrMs: Long?,
                  val frameMs: Long, val workMs: Long)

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

/**
 * Battery and heat once a minute and at every sale while Tarazu is open, with the median model times and the app's own memory (total
 * PSS, as Android's meminfo counts it), for the phone check. note: "minute", "sale", or "cold_start_ttid_ms=<n>", the time from launch
 * to the first frame from Android's own launch record (Android 15 and later), one row per cold start.
 */
class HealthLog(ctx: Context) {
    private val f = File(ctx.filesDir, "health.csv")
    private val am = ctx.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager

    init {
        // 0.2.0 wrote six columns: its rows get the two new ones empty
        if (f.exists()) {
            val lines = f.readLines()
            if (lines.isNotEmpty() && lines[0] == OLD_HEAD) {
                f.writeText(HEAD + "\n" + lines.drop(1).filter { it.isNotBlank() }.joinToString("") { "$it,,\n" })
            }
        }
    }

    fun add(h: Health, produceMs: Long, displayMs: Long, note: String = "minute") {
        val head = if (!f.exists()) HEAD + "\n" else ""
        f.appendText(head + String.format(Locale.US, "%s,%d,%.1f,%d,%d,%d,%.1f,%s\n", SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US).format(Date()),
            h.pct, h.tempC, h.thermal, produceMs, displayMs, pssMb(), note))
    }

    private fun pssMb(): Double {
        val mi = Debug.MemoryInfo()
        Debug.getMemoryInfo(mi)
        return mi.totalPss / 1024.0
    }

    /** Each cold start Android recorded since the last one written: launch to first frame (TTID), from the system's own timestamps. */
    fun starts(c: Context) {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.VANILLA_ICE_CREAM) return
        val list = try {
            am.getHistoricalProcessStartReasons(10)
        } catch (e: Exception) {
            return
        }
        var last = Prefs.lastStart(c)
        list.filter { it.startType == ApplicationStartInfo.START_TYPE_COLD }
            .mapNotNull { s ->
                val ts = s.startupTimestamps
                val launch = ts[ApplicationStartInfo.START_TIMESTAMP_LAUNCH]
                val first = ts[ApplicationStartInfo.START_TIMESTAMP_FIRST_FRAME]
                if (launch != null && first != null && first > launch) launch to (first - launch) / 1_000_000 else null
            }
            .sortedBy { it.first }
            .forEach { (launch, ms) ->
                if (launch > last) {
                    add(Health.now(c), -1, -1, "cold_start_ttid_ms=$ms")
                    last = launch
                }
            }
        Prefs.setLastStart(c, last)
    }

    companion object {
        const val OLD_HEAD = "time,battery_pct,battery_c,thermal,produce_ms,display_ms"
        const val HEAD = "$OLD_HEAD,pss_mb,note"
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
    fun lastStart(c: Context): Long = sp(c).getLong("last_start_ns", 0L)
    fun setLastStart(c: Context, ns: Long) = sp(c).edit().putLong("last_start_ns", ns).apply()
    fun setRate(c: Context, item: String, r: Double) = sp(c).edit().putFloat("rate_$item", r.toFloat()).apply()
    fun roi(c: Context): RectF = sp(c).let { RectF(it.getFloat("roi_l", 0.15f), it.getFloat("roi_t", 0.06f), it.getFloat("roi_r", 0.85f), it.getFloat("roi_b", 0.30f)) }
    fun setRoi(c: Context, r: RectF) = sp(c).edit().putFloat("roi_l", r.left).putFloat("roi_t", r.top).putFloat("roi_r", r.right).putFloat("roi_b", r.bottom).apply()
    fun pinned(c: Context): Boolean = sp(c).getBoolean("roi_pinned", false)
    fun setPinned(c: Context, v: Boolean) = sp(c).edit().putBoolean("roi_pinned", v).apply()
    fun decimals(c: Context): Int = sp(c).getInt("decimals", 3)
    fun setDecimals(c: Context, d: Int) = sp(c).edit().putInt("decimals", d.coerceIn(0, 4)).apply()
}

/**
 * The official mandi modal prices (Agmarknet) of every market that reported Tarazu's vegetables, each market placed on the map
 * (GeoNames), saved once and read offline. A vegetable's guide comes from the reporting market nearest the phone; while the phone
 * has no location it comes from Round 1's Rajasthan cache. The guide is only a guide: the vendor sets the selling rate.
 */
class MandiRates(private val markets: List<Market>, private val fallback: Map<String, Guide>) {
    data class Market(val name: String, val lat: Double, val lon: Double, val prices: Map<String, Pair<Double, String>>)
    data class Guide(val rsPerKg: Double, val market: String, val date: String, val km: Double?)

    val size: Int get() = markets.size

    fun guide(item: String, lat: Double?, lon: Double?): Guide? {
        if (lat != null && lon != null) {
            var best: Market? = null
            var bestKm = Double.MAX_VALUE
            for (m in markets) {
                if (!m.prices.containsKey(item)) continue
                val d = km(lat, lon, m.lat, m.lon)
                if (d < bestKm) {
                    bestKm = d; best = m
                }
            }
            val b = best
            if (b != null) {
                val p = b.prices.getValue(item)
                return Guide(p.first, b.name, p.second, bestKm)
            }
        }
        return fallback[item]
    }

    companion object {
        const val FILE = "mandi_india.json"
        const val FALLBACK = "mandi_rajasthan_20261211.json"

        fun load(c: Context): MandiRates {
            val list = ArrayList<Market>()
            try {
                val arr = JSONObject(c.assets.open(FILE).bufferedReader().readText()).getJSONArray("markets")
                for (i in 0 until arr.length()) {
                    val o = arr.getJSONObject(i)
                    val p = o.getJSONObject("p")
                    val prices = HashMap<String, Pair<Double, String>>()
                    for (k in p.keys()) {
                        val a = p.getJSONArray(k)
                        prices[k] = a.getDouble(0) to a.getString(1)
                    }
                    list.add(Market(o.getString("m"), o.getDouble("lat"), o.getDouble("lon"), prices))
                }
            } catch (e: Exception) {
                list.clear()
            }
            val fb = HashMap<String, Guide>()
            try {
                val js = JSONObject(c.assets.open(FALLBACK).bufferedReader().readText()).getJSONObject("items")
                for (k in js.keys()) {
                    val o = js.getJSONObject(k)
                    fb[k] = Guide(o.getDouble("modal_rs_per_kg"), o.getString("market"), o.getString("date"), null)
                }
            } catch (e: Exception) {
                fb.clear()
            }
            return MandiRates(list, fb)
        }

        /** Great-circle distance in km. */
        fun km(lat1: Double, lon1: Double, lat2: Double, lon2: Double): Double {
            val dLat = Math.toRadians(lat2 - lat1)
            val dLon = Math.toRadians(lon2 - lon1)
            val a = sin(dLat / 2).pow(2) + cos(Math.toRadians(lat1)) * cos(Math.toRadians(lat2)) * sin(dLon / 2).pow(2)
            return 2 * 6371.0 * asin(sqrt(a.coerceIn(0.0, 1.0)))
        }
    }
}
