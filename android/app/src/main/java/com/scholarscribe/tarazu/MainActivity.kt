package com.scholarscribe.tarazu

import android.Manifest
import android.annotation.SuppressLint
import android.app.ActivityManager
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.RectF
import android.location.Location
import android.location.LocationManager
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.provider.Settings
import android.text.Editable
import android.text.InputType
import android.text.TextWatcher
import android.util.Size
import android.view.View
import android.widget.Button
import android.widget.EditText
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.TimeUnit
import kotlin.math.abs

/**
 * One sale at the cart: the camera names the produce and reads the weight off the scale's display, the rate gives the total, the
 * screen shows the exact-amount UPI QR, the phone says the total, hears the payment land, and writes the sale to the month's record.
 */
class MainActivity : AppCompatActivity() {
    private lateinit var preview: PreviewView
    private lateinit var itemText: TextView
    private lateinit var speedText: TextView
    private lateinit var weightIn: EditText
    private lateinit var rateIn: EditText
    private lateinit var rateNote: TextView
    private lateinit var totalText: TextView
    private lateinit var qrView: ImageView
    private lateinit var statusText: TextView
    private lateinit var dayText: TextView

    private lateinit var roiView: RoiView

    /** Read by the camera thread at each frame; set to null on the main thread when the screen goes, before the two close. */
    @Volatile private var model: ProduceModel? = null
    @Volatile private var reader: ScaleReader? = null
    private val steadyWeight = StableRead(need = 3, minConf = READ_CUTOFF)
    @Volatile private var roiNow = RectF(0.15f, 0.06f, 0.85f, 0.30f)
    /** True when the vendor drew the box: the read stays in it. Otherwise the reader finds the display itself (autoRead). */
    @Volatile private var pinned = false
    /** Set on the main thread when the vendor lets the reader find the display again: the camera thread drops its box. */
    @Volatile private var refind = false
    /**
     * The camera thread's own: the box the reader found (upright picture, 0..1; null while it is looking), the next search window,
     * the reads since the last search, and the reads in a row with no digits.
     */
    private var found: RectF? = null
    private var searchWin = 0
    private var sinceSearch = 0
    private var misses = 0
    @Volatile private var decimals = 3
    private val readerMs = ArrayDeque<Long>()
    private lateinit var voice: Voice
    private lateinit var ledger: Ledger
    private lateinit var health: HealthLog
    private lateinit var mandi: MandiRates
    private val camExec: ExecutorService = Executors.newSingleThreadExecutor()
    private val stable = StableLabel(need = 3, minProb = 0.80f, minCos = MIN_COS)
    private val main = Handler(Looper.getMainLooper())
    private val recentMs = ArrayDeque<Long>()

    private var item: String? = null
    private var lastFrameMs = 0L
    private var shownTotal = 0.0
    /**
     * A sale's clock, all on SystemClock.elapsedRealtime() (monotonic; the wall clock can be moved by the user or the network).
     * saleT0 is when the sale began: the produce named; or, for the same produce as the sale just recorded (no new name can come),
     * the first frame the scale showed new produce; or the vendor's first keystroke while it waited. 0 while it has not begun.
     * startedBy says which: "named", "placed" or "typed".
     */
    private var saleT0 = 0L
    private var startedBy = ""
    /** The produce just recorded was named again while its weight was still on the scale: the clock waits for the scale. */
    private var pending = false
    /** True while the app itself writes a box (put), so that change is never taken for the vendor's keystroke. */
    private var quiet = false
    /** The naming's own wait: from the first frame of the winning label's run to the name on screen; -1 when not named. */
    private var labelWaitMs = -1L
    /** When the weight box and the rate box last changed, the QR was last drawn (and how long drawing it took). */
    private var weightAt = 0L
    private var rateAt = 0L
    private var qrAt = 0L
    private var qrBuildMs = -1L
    /** The frame that began the steady run whose weight is in the box. */
    private var firstReadAt = 0L
    /** The first frame, since the scale was last read empty (or holding the sale just recorded), with other produce on it. */
    private var firstBusyAt = 0L
    /** The weight just recorded (< 0: none) and its produce: a steady read of the same load is never billed twice. */
    private var holdKg = -1.0
    private var lastItem: String? = null
    /** When the display reader last gave a steady weight (3 frames the same, each sure enough). */
    private var lastSteadyMs = 0L
    /** The time between analysed frames, and each frame's own work (picture, produce model, display reader), the last 20. */
    private val frameGaps = ArrayDeque<Long>()
    private val workMs = ArrayDeque<Long>()
    /** The weight text the display reader last put in the box; a sale whose box still holds it was weighed by the reader. */
    private var autoWeight: String? = null
    /** Where the phone is, approximately (it never leaves the phone: the app has no internet permission). */
    private var hereLat: Double? = null
    private var hereLon: Double? = null
    private var lastGuide: MandiRates.Guide? = null
    private val speakTotal = Runnable { if (shownTotal > 0) voice.total(shownTotal) }
    private val healthTick = object : Runnable {
        override fun run() {
            health.starts(this@MainActivity)
            health.add(Health.now(this@MainActivity), median(recentMs), median(readerMs))
            main.postDelayed(this, HEALTH_EVERY_MS)
        }
    }

    private val askPerms = registerForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) { res ->
        if (res.containsKey(Manifest.permission.CAMERA)) {
            if (res[Manifest.permission.CAMERA] == true) startCamera() else statusText.setText(R.string.need_camera)
        }
        if (res[Manifest.permission.ACCESS_COARSE_LOCATION] == true) findHere()
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        ViewCompat.setOnApplyWindowInsetsListener(findViewById(R.id.root)) { v, insets ->
            val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.ime())
            v.setPadding(bars.left, bars.top, bars.right, bars.bottom)
            insets
        }
        preview = findViewById(R.id.preview)
        itemText = findViewById(R.id.itemText)
        speedText = findViewById(R.id.speedText)
        weightIn = findViewById(R.id.weightIn)
        rateIn = findViewById(R.id.rateIn)
        rateNote = findViewById(R.id.rateNote)
        totalText = findViewById(R.id.totalText)
        qrView = findViewById(R.id.qrView)
        statusText = findViewById(R.id.statusText)
        dayText = findViewById(R.id.dayText)

        voice = Voice(this)
        ledger = Ledger(this)
        health = HealthLog(this)
        mandi = MandiRates.load(this)
        model = try {
            ProduceModel(this)
        } catch (e: Exception) {
            statusText.text = getString(R.string.model_failed, e.javaClass.simpleName); null
        }
        preview.scaleType = PreviewView.ScaleType.FIT_CENTER
        roiView = findViewById(R.id.roiView)
        roiNow = Prefs.roi(this)
        pinned = Prefs.pinned(this)
        decimals = Prefs.decimals(this)
        roiView.roi = roiNow
        roiView.show = pinned
        roiView.label = getString(if (pinned) R.string.display_yours else R.string.display_looking)
        roiView.onRoi = { r ->
            roiNow = RectF(r); pinned = true
            Prefs.setRoi(this, r); Prefs.setPinned(this, true)
            roiView.label = getString(R.string.display_yours)
        }
        roiView.onTap = {
            if (pinned) {
                pinned = false; refind = true
                Prefs.setPinned(this, false)
                roiView.show = false
                roiView.label = getString(R.string.display_looking)
            }
        }
        reader = try {
            ScaleReader(this)
        } catch (e: Exception) {
            null
        }
        if (reader == null) {
            roiView.visibility = View.GONE
            weightIn.hint = getString(R.string.reader_off)
        }

        weightIn.addTextChangedListener(stamp(weightIn) { weightAt = it })
        rateIn.addTextChangedListener(stamp(rateIn) { rateAt = it })
        findViewById<Button>(R.id.btnCash).setOnClickListener { record("cash") }
        val upi = findViewById<Button>(R.id.btnUpi)
        upi.setOnClickListener { upiPressed() }
        upi.setOnLongClickListener { record("upi_unheard"); true }
        findViewById<Button>(R.id.btnSetup).setOnClickListener { setupDialog() }
        findViewById<Button>(R.id.btnAlerts).setOnClickListener { startActivity(Intent(Settings.ACTION_NOTIFICATION_LISTENER_SETTINGS)) }
        val share = findViewById<Button>(R.id.btnShare)
        share.setOnClickListener { shareMonth() }
        share.setOnLongClickListener { shareCheck(); true }
        PaymentListener.onPayment = { amount -> runOnUiThread { paymentSeen(amount) } }

        if (has(Manifest.permission.CAMERA)) startCamera()
        if (has(Manifest.permission.ACCESS_COARSE_LOCATION)) findHere()
        val need = listOf(Manifest.permission.CAMERA, Manifest.permission.ACCESS_COARSE_LOCATION).filter { !has(it) }
        if (need.isNotEmpty()) askPerms.launch(need.toTypedArray())
        if (Prefs.vpa(this).isEmpty()) setupDialog()
        showDay()
    }

    override fun onResume() {
        super.onResume()
        main.removeCallbacks(healthTick)
        main.post(healthTick)
    }

    override fun onPause() {
        main.removeCallbacks(healthTick)
        super.onPause()
    }

    private fun has(p: String) = ContextCompat.checkSelfPermission(this, p) == PackageManager.PERMISSION_GRANTED

    /** A box's watcher: notes when the box last changed, starts a waiting sale's clock at the vendor's own keystroke, and recomputes. */
    private fun stamp(box: EditText, at: (Long) -> Unit) = object : TextWatcher {
        override fun beforeTextChanged(s: CharSequence?, start: Int, count: Int, after: Int) {}
        override fun onTextChanged(s: CharSequence?, start: Int, before: Int, count: Int) {}
        override fun afterTextChanged(s: Editable?) {
            val now = SystemClock.elapsedRealtime()
            at(now)
            if (pending && !quiet && box.hasFocus()) {
                saleT0 = now; startedBy = "typed"; pending = false
            }
            recompute()
        }
    }

    /** The app's own change to a box: stamped like any change, never taken for the vendor's keystroke. */
    private fun put(box: EditText, text: String) {
        quiet = true
        try {
            box.setText(text)
        } finally {
            quiet = false
        }
    }

    /** The phone's last known place at once, then a fresh fix when Android 11 or later can give one; either is enough for the nearest mandi. */
    @SuppressLint("MissingPermission")
    private fun findHere() {
        if (!has(Manifest.permission.ACCESS_COARSE_LOCATION)) return
        val lm = getSystemService(LOCATION_SERVICE) as LocationManager
        val last = lm.getProviders(true).mapNotNull { p ->
            try {
                lm.getLastKnownLocation(p)
            } catch (e: SecurityException) {
                null
            }
        }.maxByOrNull { it.time }
        if (last != null) setHere(last)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            val p = listOf(LocationManager.NETWORK_PROVIDER, LocationManager.GPS_PROVIDER).firstOrNull { lm.isProviderEnabled(it) } ?: return
            try {
                lm.getCurrentLocation(p, null, mainExecutor) { loc -> if (loc != null) setHere(loc) }
            } catch (e: SecurityException) {
                // approximate location refused for this provider: the last known place, or the Rajasthan cache, stands
            }
        }
    }

    private fun setHere(l: Location) {
        hereLat = l.latitude
        hereLon = l.longitude
        item?.let { showGuide(it) }
    }

    private fun showGuide(label: String) {
        val g = mandi.guide(label, hereLat, hereLon)
        lastGuide = g
        rateNote.text = when {
            g == null -> ""
            g.km != null -> getString(R.string.mandi_near_fmt, g.rsPerKg, g.market, g.date, g.km)
            else -> getString(R.string.mandi_fmt, g.rsPerKg, g.market + ", " + g.date)
        }
    }

    private fun startCamera() {
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            val provider = future.get()
            val four3 = AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY
            val pv = Preview.Builder().setResolutionSelector(ResolutionSelector.Builder().setAspectRatioStrategy(four3).build()).build()
            pv.setSurfaceProvider(preview.surfaceProvider)
            val analysis = ImageAnalysis.Builder()
                .setResolutionSelector(
                    ResolutionSelector.Builder().setAspectRatioStrategy(four3)
                        .setResolutionStrategy(ResolutionStrategy(Size(1280, 960), ResolutionStrategy.FALLBACK_RULE_CLOSEST_LOWER_THEN_HIGHER))
                        .build()
                )
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build()
            analysis.setAnalyzer(camExec) { img -> analyze(img) }
            provider.unbindAll()
            provider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, pv, analysis)
        }, ContextCompat.getMainExecutor(this))
    }

    private fun analyze(img: ImageProxy) {
        try {
            val m = model
            val rd = reader
            if (m == null && rd == null) return
            val now = SystemClock.elapsedRealtime()
            if (now - lastFrameMs < FRAME_GAP_MS) return
            val gap = if (lastFrameMs > 0) now - lastFrameMs else -1L
            lastFrameMs = now
            val bmp = img.toBitmap()
            val rot = img.imageInfo.rotationDegrees
            val r = m?.classify(bmp, rot)
            val label = r?.let { stable.push(it.label, it.prob, now, it.cos) }
            val labelSince = stable.since
            val w = when {
                rd == null -> null
                pinned -> rd.read(bmp, rot, roiNow)
                else -> autoRead(rd, bmp, rot)
            }
            val digits = w?.let { steadyWeight.push(it.digits, it.conf, now) }
            val readSince = steadyWeight.since
            val work = SystemClock.elapsedRealtime() - now
            runOnUiThread {
                if (gap in 1L until GAP_KEEP_MS) keep(frameGaps, gap)
                keep(workMs, work)
                if (r != null) showProduce(r, label, labelSince)
                if (w != null) showRead(w, digits, readSince, now)
            }
        } catch (e: Exception) {
            runOnUiThread { statusText.text = e.toString() }
        } finally {
            img.close()
        }
    }

    /**
     * No box drawn: the reader finds the display itself, anywhere in the picture. With no box yet, each frame searches one window
     * (the whole picture, then its halves, then its corners) and reads nothing; the first window with a number gives the box, the
     * largest number's digits widened by 0.25 each side (the drawn box's own geometry). That box is read every frame after, the whole
     * picture searched again every RESEARCH_EVERY reads (so the box follows the phone), and after LOST_AFTER reads in a row with no
     * digits the box is dropped. On the 204 held-out shelf displays, no box drawn: 186 exact (a drawn box 191); past the cut-off 177
     * taken, 9 wrong (a drawn box 186 taken, 8 wrong).
     */
    private fun autoRead(rd: ScaleReader, bmp: Bitmap, rot: Int): ScaleReader.Read? {
        if (refind) {
            refind = false; found = null; searchWin = 0; misses = 0
        }
        val box = found
        if (box == null || misses >= LOST_AFTER || sinceSearch >= RESEARCH_EVERY) {
            val lost = box == null || misses >= LOST_AFTER
            val f = rd.find(bmp, rot, ScaleReader.WINDOWS[if (lost) searchWin else 0])
            sinceSearch = 0
            val nb = f.box
            if (nb != null) {
                found = nb; searchWin = 0; misses = 0
                runOnUiThread { showFound(nb) }
            } else if (lost) {
                if (box != null) runOnUiThread { showFound(null) }
                found = null
                searchWin = (searchWin + 1) % ScaleReader.WINDOWS.size
            }
            return null
        }
        val w = rd.read(bmp, rot, box)
        sinceSearch++
        misses = if (w.digits.isEmpty()) misses + 1 else 0
        return w
    }

    /** The box the reader found, shown over the picture (none while it is looking); a box the vendor drew stays as it is. */
    private fun showFound(box: RectF?) {
        if (pinned) return
        if (box != null) roiView.roi = box
        roiView.show = box != null
        roiView.label = getString(if (box != null) R.string.display_found else R.string.display_looking)
    }

    /**
     * A new name starts the sale's clock (labelWaitMs is the naming's own wait, from the first frame of the label's run). The produce
     * just recorded, named again while its weight is still on the scale, does not: that sale begins when the scale shows new produce.
     */
    private fun showProduce(r: ProduceModel.Result, label: String?, since: Long) {
        recentMs.addLast(r.ms)
        while (recentMs.size > 20) recentMs.removeFirst()
        showSpeed()
        if (label == null) {
            if (item == null) itemText.text = getString(R.string.looking)
            return
        }
        if (label == item) return
        item = label
        val now = SystemClock.elapsedRealtime()
        if (holdKg >= 0 && label == lastItem) {
            saleT0 = 0L; startedBy = ""; pending = true; labelWaitMs = -1L
        } else {
            saleT0 = now; startedBy = "named"; pending = false
            labelWaitMs = if (since > 0) now - since else -1L
            holdKg = -1.0
        }
        itemText.text = getString(R.string.item_fmt, label, 100f * r.prob)
        val own = Prefs.rate(this, label)
        showGuide(label)
        put(rateIn, if (own > 0) String.format(Locale.US, "%.2f", own) else "")
        recompute()
    }

    /**
     * A weight read the same, sure enough, in 3 frames in a row goes into the weight box, unless the vendor is typing there. Glare is
     * what hides segments most (Low et al. 2024: 81.82% exact under glare against 93.18% in good light), so when the produce is named,
     * the box is empty and no steady read has come for NO_READ_HINT_MS, the vendor is asked to tilt the phone off the shine.
     */
    private fun showRead(w: ScaleReader.Read, digits: String?, since: Long, frameT: Long) {
        readerMs.addLast(w.ms)
        while (readerMs.size > 20) readerMs.removeFirst()
        showSpeed()
        val now = SystemClock.elapsedRealtime()
        // frame by frame, sure reads only: the scale empty (or still holding the sale just recorded), or other produce on it since when
        if (w.digits.isNotEmpty() && w.conf >= READ_CUTOFF) {
            val k = ScaleReader.kg(w.digits, decimals)
            if (k != null) {
                if (k <= 0.0 || (holdKg >= 0 && sameLoad(k, holdKg))) firstBusyAt = 0L
                else if (firstBusyAt == 0L) firstBusyAt = frameT
            }
        }
        if (digits == null) {
            if (item != null && saleT0 > 0 && weightIn.text.isNullOrEmpty() && !weightIn.hasFocus() &&
                now - maxOf(lastSteadyMs, saleT0) > NO_READ_HINT_MS
            ) statusText.setText(R.string.tilt_hint)
            return
        }
        lastSteadyMs = now
        if (weightIn.hasFocus()) return
        val kg = ScaleReader.kg(digits, decimals) ?: return
        if (holdKg >= 0) {
            if (kg > 0.0 && sameLoad(kg, holdKg)) return   // the produce just recorded, still on the scale: never billed twice
            holdKg = -1.0                                  // the scale was emptied, or other produce went on
        }
        if (kg <= 0.0 || kg > MAX_KG) return
        val s = String.format(Locale.US, "%." + decimals + "f", kg)
        if (weightIn.text.toString() != s) {
            if (pending) {
                saleT0 = if (firstBusyAt > 0) firstBusyAt else since
                startedBy = "placed"; pending = false
            }
            autoWeight = s
            firstReadAt = since
            put(weightIn, s)
        }
    }

    /** The same load within the scale's own wobble: 25 g, or 3% of a big load. */
    private fun sameLoad(kg: Double, held: Double) = abs(kg - held) <= maxOf(HOLD_TOL_KG, HOLD_TOL_FRAC * held)

    private fun median(q: ArrayDeque<Long>): Long {
        if (q.isEmpty()) return 0L
        val s = q.sorted()
        return if (s.size % 2 == 1) s[s.size / 2] else (s[s.size / 2 - 1] + s[s.size / 2]) / 2
    }

    private fun keep(q: ArrayDeque<Long>, v: Long) {
        q.addLast(v)
        while (q.size > 20) q.removeFirst()
    }

    private fun showSpeed() {
        speedText.text = getString(R.string.speed2_fmt, median(recentMs), median(readerMs))
    }

    private fun recompute() {
        val kg = weightIn.text.toString().toDoubleOrNull() ?: 0.0
        val rate = rateIn.text.toString().toDoubleOrNull() ?: 0.0
        val total = Math.round(kg * rate * 100.0) / 100.0
        main.removeCallbacks(speakTotal)
        if (total <= 0.0) {
            shownTotal = 0.0
            qrAt = 0L
            qrView.setImageDrawable(null)
            totalText.text = getString(R.string.total_none)
            return
        }
        val vpa = Prefs.vpa(this)
        totalText.text = getString(R.string.total_fmt, total)
        if (vpa.isEmpty()) {
            qrView.setImageDrawable(null)
            statusText.setText(R.string.need_vpa)
            shownTotal = total
            qrAt = 0L
            return
        }
        if (total != shownTotal) {
            val t0 = SystemClock.elapsedRealtime()
            val note = String.format(Locale.US, "Tarazu %s %.3f kg", item ?: "sale", kg)
            qrView.setImageBitmap(Upi.qr(Upi.link(vpa, Prefs.name(this).ifEmpty { "Vendor" }, total, note)))
            shownTotal = total
            qrAt = SystemClock.elapsedRealtime()
            qrBuildMs = qrAt - t0
            statusText.text = getString(R.string.qr_ready)
        }
        main.postDelayed(speakTotal, SPEAK_AFTER_MS)
    }

    /**
     * A UPI sale is marked paid only when the payment app's own credit notice is heard (paymentSeen). A press of UPI before that saves
     * nothing: the vendor is told the money has not come, so a customer's fake "paid" screen cannot close the sale. A long press saves
     * it as "upi_unheard" (UPI, not confirmed), kept apart from the heard credits in the day book.
     */
    private fun upiPressed() {
        if (shownTotal <= 0) {
            Toast.makeText(this, R.string.nothing_to_record, Toast.LENGTH_SHORT).show(); return
        }
        main.removeCallbacks(speakTotal)
        voice.notYet()
        statusText.text = getString(R.string.upi_not_heard, shownTotal)
    }

    private fun paymentSeen(amount: Double) {
        if (shownTotal > 0 && abs(amount - shownTotal) < 0.005) {
            voice.paid(amount)
            record("upi_heard")
        } else {
            statusText.text = getString(R.string.other_payment, amount)
        }
    }

    private fun record(mode: String) {
        if (shownTotal <= 0) {
            Toast.makeText(this, R.string.nothing_to_record, Toast.LENGTH_SHORT).show(); return
        }
        val typed = weightIn.text.toString()
        val kg = typed.toDoubleOrNull() ?: 0.0
        val rate = rateIn.text.toString().toDoubleOrNull() ?: 0.0
        val auto = autoWeight
        val source = if (auto != null && typed == auto) "read" else "typed"
        val g = lastGuide
        val guide = if (g == null) "" else g.market + " " + g.date + (g.km?.let { String.format(Locale.US, " %.0f km", it) } ?: "")
        // ms_to_qr from the sale's start to the QR now on screen; 0 when the QR was up the moment the sale began, -1 when never timed
        val t0 = saleT0
        val timed = t0 > 0 && qrAt > 0
        val msToQr = if (timed) maxOf(0L, qrAt - t0) else -1L
        fun rel(t: Long): Long? = if (timed && t > 0) t - t0 else null
        val st = Stages(
            if (timed) startedBy else "",
            if (timed && startedBy == "named" && labelWaitMs >= 0) labelWaitMs else null,
            if (typed.isNotEmpty()) rel(weightAt) else null,
            if (source == "read") rel(firstReadAt) else null,
            if (rateIn.text.isNotEmpty()) rel(rateAt) else null,
            if (qrAt > 0 && qrBuildMs >= 0) qrBuildMs else null,
            median(frameGaps), median(workMs)
        )
        ledger.add(item ?: "", kg, rate, shownTotal, mode, msToQr, source, auto ?: "", median(recentMs), median(readerMs), Health.now(this), guide, st)
        health.add(Health.now(this), median(recentMs), median(readerMs), "sale")
        item?.let { if (rate > 0) Prefs.setRate(this, it, rate) }
        statusText.text = getString(when (mode) {
            "cash" -> R.string.saved_cash
            "upi_unheard" -> R.string.saved_upi_unheard
            else -> R.string.saved_upi
        }, shownTotal)
        main.removeCallbacks(speakTotal)
        // the produce stays on the scale a moment after the sale: its weight is held, and the next sale starts clean (no old rate)
        lastItem = item
        holdKg = if (kg > 0) kg else -1.0
        firstBusyAt = 0L
        shownTotal = 0.0
        saleT0 = 0L; startedBy = ""; pending = false; labelWaitMs = -1L
        item = null
        autoWeight = null
        firstReadAt = 0L
        put(weightIn, "")
        put(rateIn, "")
        qrAt = 0L
        qrView.setImageDrawable(null)
        showDay()
    }

    private fun showDay() {
        val s = ledger.sums()
        dayText.text = getString(R.string.day_fmt, s.daySales, s.dayRs, s.monthRs, s.monthUpiRs)
    }

    private fun shareMonth() {
        val s = ledger.sums()
        val text = getString(R.string.month_share, Prefs.name(this).ifEmpty { "Vendor" }, s.month, s.monthSales, s.monthRs, s.monthUpiRs, s.monthRs - s.monthUpiRs)
        startActivity(Intent.createChooser(Intent(Intent.ACTION_SEND).setType("text/plain").putExtra(Intent.EXTRA_TEXT, text), getString(R.string.share)))
    }

    /** The phone check (a long press on the month's record): the phone, the summary, every sale row and the battery and heat log, as one text. */
    private fun shareCheck() {
        val mem = ActivityManager.MemoryInfo().also { (getSystemService(ACTIVITY_SERVICE) as ActivityManager).getMemoryInfo(it) }
        val soc = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) Build.SOC_MANUFACTURER + " " + Build.SOC_MODEL else Build.HARDWARE
        val head = String.format(
            Locale.US, "Tarazu phone check %s\nphone %s %s, Android %s (SDK %d), %s, %d cores, %.1f GB RAM\n" +
                "produce model %s, display reader %s, location %s, %d mandis on the map\nvoice %s, %d totals spoken\napp %s\n%s\n",
            SimpleDateFormat("yyyy-MM-dd HH:mm", Locale.US).format(Date()), Build.MANUFACTURER, Build.MODEL, Build.VERSION.RELEASE,
            Build.VERSION.SDK_INT, soc, Runtime.getRuntime().availableProcessors(), mem.totalMem / 1e9,
            if (model != null) "on" else "off", if (reader != null) "on" else "off", if (hereLat != null) "known" else "unknown",
            mandi.size, voice.lang(), voice.said, appVersion(), ledger.check()
        )
        val text = head + "\nledger.csv\n" + ledger.text() + "\nhealth.csv\n" + health.text()
        val send = Intent(Intent.ACTION_SEND).setType("text/plain").putExtra(Intent.EXTRA_SUBJECT, "Tarazu phone check").putExtra(Intent.EXTRA_TEXT, text)
        startActivity(Intent.createChooser(send, getString(R.string.check_share)))
    }

    /** This build's version name and code, so a phone check says which APK made its numbers. */
    @Suppress("DEPRECATION")
    private fun appVersion(): String = try {
        val p = packageManager.getPackageInfo(packageName, 0)
        val code = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) p.longVersionCode else p.versionCode.toLong()
        "${p.versionName} ($code)"
    } catch (e: Exception) {
        "unknown (0)"
    }

    private fun setupDialog() {
        val box = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setPadding(48, 24, 48, 0) }
        val vpa = EditText(this).apply { hint = getString(R.string.vpa_hint); setText(Prefs.vpa(this@MainActivity)); inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_EMAIL_ADDRESS }
        val name = EditText(this).apply { hint = getString(R.string.name_hint); setText(Prefs.name(this@MainActivity)); inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_CAP_WORDS }
        val dec = EditText(this).apply { hint = getString(R.string.decimals_hint); setText(Prefs.decimals(this@MainActivity).toString()); inputType = InputType.TYPE_CLASS_NUMBER }
        box.addView(vpa); box.addView(name); box.addView(dec)
        AlertDialog.Builder(this)
            .setTitle(R.string.setup_title)
            .setView(box)
            .setPositiveButton(R.string.save) { _, _ ->
                dec.text.toString().toIntOrNull()?.let { Prefs.setDecimals(this, it); decimals = Prefs.decimals(this) }
                val v = vpa.text.toString().trim()
                if (Upi.validVpa(v)) {
                    Prefs.setVendor(this, v, name.text.toString()); shownTotal = 0.0; recompute()
                } else Toast.makeText(this, R.string.bad_vpa, Toast.LENGTH_LONG).show()
            }
            .setNegativeButton(R.string.later, null)
            .show()
    }

    override fun onDestroy() {
        PaymentListener.onPayment = null
        main.removeCallbacks(speakTotal)
        main.removeCallbacks(healthTick)
        // The two models close on the camera thread itself, after the frame it may still be reading. Closed from here while a frame
        // was inside one, ONNX Runtime locked a freed mutex and the process died (SIGABRT "pthread_mutex_lock called on a destroyed
        // mutex", or SIGSEGV, in OrtSession.run) whenever Android rebuilt the screen, as it does on a dark-mode or font-size change.
        // A frame that comes after finds no model and returns at once.
        val m = model
        val rd = reader
        model = null
        reader = null
        try {
            camExec.execute { m?.close(); rd?.close() }
        } catch (e: RejectedExecutionException) {
            camExec.awaitTermination(2, TimeUnit.SECONDS)
            m?.close()
            rd?.close()
        }
        camExec.shutdown()
        voice.close()
        super.onDestroy()
    }

    companion object {
        /**
         * A frame is named only when its picture looks like a vegetable at all: the cosine of its features to the nearest of the 15
         * class centres at least this. With it, 4 of 176 everyday photos with no produce are named, none as potato (19 at 0.80 alone,
         * 9 as potato), and the 3,000 test photos keep 2,992 named right, as without it. A first bar of 0.305, the value that keeps
         * 99.5% of validation, named none of the 176 but also stopped a test phone naming tomatoes it saw on a laptop screen (cosines
         * 0.17 to 0.25), so this bar was set after seeing those frames.
         */
        private const val MIN_COS = 0.15f
        private const val FRAME_GAP_MS = 250L
        private const val SPEAK_AFTER_MS = 900L
        private const val HEALTH_EVERY_MS = 60_000L
        /**
         * The lowest digit score a weight read may have, set from the 135 valid displays alone in the app's own crop (fitted into 0.65
         * of the board, the box widened by 0.25): the 10% least sure valid reads refused. 0.2.3's reader: 0.7867 (0.2.2's: 0.7470).
         */
        private const val READ_CUTOFF = 0.78f
        /** A found box is searched for again every RESEARCH_EVERY reads (about 2 s) and dropped after LOST_AFTER reads with no digits. */
        private const val RESEARCH_EVERY = 8
        private const val LOST_AFTER = 4
        private const val MAX_KG = 60.0
        private const val NO_READ_HINT_MS = 2500L
        private const val HOLD_TOL_KG = 0.025
        private const val HOLD_TOL_FRAC = 0.03
        /** A gap between analysed frames longer than this is the app paused, not a frame. */
        private const val GAP_KEEP_MS = 5_000L
    }
}
