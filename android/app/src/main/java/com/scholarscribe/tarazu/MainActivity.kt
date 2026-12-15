package com.scholarscribe.tarazu

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.provider.Settings
import android.text.Editable
import android.text.InputType
import android.text.TextWatcher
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
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import kotlin.math.abs

/**
 * One sale at the cart: the camera names the produce, the weight and rate give the total, the screen shows the exact-amount UPI QR,
 * the phone says the total, hears the payment land, and writes the sale to the month's record.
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

    private var model: ProduceModel? = null
    private lateinit var voice: Voice
    private lateinit var ledger: Ledger
    private lateinit var mandi: MandiRates
    private val camExec: ExecutorService = Executors.newSingleThreadExecutor()
    private val stable = StableLabel(need = 3, minProb = 0.80f)
    private val main = Handler(Looper.getMainLooper())
    private val recentMs = ArrayDeque<Long>()

    private var item: String? = null
    private var lastFrameMs = 0L
    private var shownTotal = 0.0
    private var saleStartMs = 0L
    private var msToQr = 0L
    private val speakTotal = Runnable { if (shownTotal > 0) voice.total(shownTotal) }

    private val askCamera = registerForActivityResult(ActivityResultContracts.RequestPermission()) { ok ->
        if (ok) startCamera() else statusText.setText(R.string.need_camera)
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
        mandi = MandiRates.load(this)
        model = try {
            ProduceModel(this)
        } catch (e: Exception) {
            statusText.text = getString(R.string.model_failed, e.javaClass.simpleName); null
        }

        val watcher = object : TextWatcher {
            override fun beforeTextChanged(s: CharSequence?, start: Int, count: Int, after: Int) {}
            override fun onTextChanged(s: CharSequence?, start: Int, before: Int, count: Int) {}
            override fun afterTextChanged(s: Editable?) = recompute()
        }
        weightIn.addTextChangedListener(watcher)
        rateIn.addTextChangedListener(watcher)
        findViewById<Button>(R.id.btnCash).setOnClickListener { record("cash") }
        findViewById<Button>(R.id.btnUpi).setOnClickListener { record("upi") }
        findViewById<Button>(R.id.btnSetup).setOnClickListener { setupDialog() }
        findViewById<Button>(R.id.btnAlerts).setOnClickListener { startActivity(Intent(Settings.ACTION_NOTIFICATION_LISTENER_SETTINGS)) }
        findViewById<Button>(R.id.btnShare).setOnClickListener { shareMonth() }
        PaymentListener.onPayment = { amount -> runOnUiThread { paymentSeen(amount) } }

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) startCamera()
        else askCamera.launch(Manifest.permission.CAMERA)
        if (Prefs.vpa(this).isEmpty()) setupDialog()
        showDay()
    }

    private fun startCamera() {
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            val provider = future.get()
            val pv = Preview.Builder().build()
            pv.setSurfaceProvider(preview.surfaceProvider)
            val analysis = ImageAnalysis.Builder()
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
            val m = model ?: return
            val now = System.currentTimeMillis()
            if (now - lastFrameMs < FRAME_GAP_MS) return
            lastFrameMs = now
            val r = m.classify(img.toBitmap(), img.imageInfo.rotationDegrees)
            val label = stable.push(r.label, r.prob)
            runOnUiThread { showProduce(r, label) }
        } catch (e: Exception) {
            runOnUiThread { statusText.text = e.toString() }
        } finally {
            img.close()
        }
    }

    private fun showProduce(r: ProduceModel.Result, label: String?) {
        recentMs.addLast(r.ms)
        while (recentMs.size > 20) recentMs.removeFirst()
        val med = recentMs.sorted()[recentMs.size / 2]
        speedText.text = getString(R.string.speed_fmt, med)
        if (label == null) {
            if (item == null) itemText.text = getString(R.string.looking)
            return
        }
        if (label == item) return
        item = label
        saleStartMs = System.currentTimeMillis()
        itemText.text = getString(R.string.item_fmt, label, 100f * r.prob)
        val own = Prefs.rate(this, label)
        val guide = mandi.guide(label)
        rateNote.text = if (guide != null) getString(R.string.mandi_fmt, guide.first, guide.second) else ""
        rateIn.setText(if (own > 0) String.format(Locale.US, "%.2f", own) else "")
        recompute()
    }

    private fun recompute() {
        val kg = weightIn.text.toString().toDoubleOrNull() ?: 0.0
        val rate = rateIn.text.toString().toDoubleOrNull() ?: 0.0
        val total = Math.round(kg * rate * 100.0) / 100.0
        main.removeCallbacks(speakTotal)
        if (total <= 0.0) {
            shownTotal = 0.0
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
            return
        }
        if (total != shownTotal) {
            val note = String.format(Locale.US, "Tarazu %s %.3f kg", item ?: "sale", kg)
            qrView.setImageBitmap(Upi.qr(Upi.link(vpa, Prefs.name(this).ifEmpty { "Vendor" }, total, note)))
            shownTotal = total
            msToQr = if (saleStartMs > 0) System.currentTimeMillis() - saleStartMs else 0
            statusText.text = getString(R.string.qr_ready)
        }
        main.postDelayed(speakTotal, SPEAK_AFTER_MS)
    }

    private fun paymentSeen(amount: Double) {
        if (shownTotal > 0 && abs(amount - shownTotal) < 0.005) {
            voice.paid(amount)
            record("upi")
        } else {
            statusText.text = getString(R.string.other_payment, amount)
        }
    }

    private fun record(mode: String) {
        if (shownTotal <= 0) {
            Toast.makeText(this, R.string.nothing_to_record, Toast.LENGTH_SHORT).show(); return
        }
        val kg = weightIn.text.toString().toDoubleOrNull() ?: 0.0
        val rate = rateIn.text.toString().toDoubleOrNull() ?: 0.0
        ledger.add(item ?: "", kg, rate, shownTotal, mode, msToQr)
        item?.let { if (rate > 0) Prefs.setRate(this, it, rate) }
        statusText.text = getString(if (mode == "upi") R.string.saved_upi else R.string.saved_cash, shownTotal)
        main.removeCallbacks(speakTotal)
        shownTotal = 0.0
        saleStartMs = 0
        item = null
        weightIn.setText("")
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

    private fun setupDialog() {
        val box = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setPadding(48, 24, 48, 0) }
        val vpa = EditText(this).apply { hint = getString(R.string.vpa_hint); setText(Prefs.vpa(this@MainActivity)); inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_EMAIL_ADDRESS }
        val name = EditText(this).apply { hint = getString(R.string.name_hint); setText(Prefs.name(this@MainActivity)); inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_CAP_WORDS }
        box.addView(vpa); box.addView(name)
        AlertDialog.Builder(this)
            .setTitle(R.string.setup_title)
            .setView(box)
            .setPositiveButton(R.string.save) { _, _ ->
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
        camExec.shutdown()
        model?.close()
        voice.close()
        super.onDestroy()
    }

    companion object {
        private const val FRAME_GAP_MS = 250L
        private const val SPEAK_AFTER_MS = 900L
    }
}
