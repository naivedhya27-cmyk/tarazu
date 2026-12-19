package com.scholarscribe.tarazu

import android.content.Context
import android.speech.tts.TextToSpeech
import java.util.Locale

/** The phone says the total and "payment received": Hindi when the phone has the Hindi voice, else Indian English. */
class Voice(ctx: Context) : TextToSpeech.OnInitListener {
    private val tts = TextToSpeech(ctx.applicationContext, this)
    private var ready = false
    var hindi = false
        private set
    /** Totals the phone's speech engine took to speak (for the phone check). */
    var said = 0
        private set

    override fun onInit(status: Int) {
        if (status != TextToSpeech.SUCCESS) return
        val hi = tts.setLanguage(Locale.forLanguageTag("hi-IN"))
        hindi = hi != TextToSpeech.LANG_MISSING_DATA && hi != TextToSpeech.LANG_NOT_SUPPORTED
        if (!hindi) tts.setLanguage(Locale.forLanguageTag("en-IN"))
        ready = true
    }

    fun total(rupees: Double) {
        val r = rupees.toLong()
        val p = Math.round((rupees - r) * 100)
        val ok = say(
            if (hindi) "कुल $r रुपये" + (if (p > 0) " $p पैसे" else "")
            else "Total $r rupees" + (if (p > 0) " $p paise" else "")
        )
        if (ok) said++
    }

    fun paid(rupees: Double) {
        val r = rupees.toLong()
        say(if (hindi) "$r रुपये का पेमेंट मिल गया" else "Payment of $r rupees received")
    }

    /** UPI pressed before the payment app's credit was heard. */
    fun notYet() {
        say(if (hindi) "पैसा अभी नहीं आया" else "Payment not received yet")
    }

    fun say(s: String): Boolean = ready && tts.speak(s, TextToSpeech.QUEUE_FLUSH, null, "tarazu") == TextToSpeech.SUCCESS

    /** The voice in use, for the phone check. */
    fun lang(): String = when {
        !ready -> "not ready"
        hindi -> "Hindi (hi-IN)"
        else -> "Indian English (en-IN): the phone has no Hindi voice"
    }

    fun close() {
        tts.stop()
        tts.shutdown()
    }
}
