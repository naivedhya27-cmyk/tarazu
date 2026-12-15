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
        say(
            if (hindi) "कुल $r रुपये" + (if (p > 0) " $p पैसे" else "")
            else "Total $r rupees" + (if (p > 0) " $p paise" else "")
        )
    }

    fun paid(rupees: Double) {
        val r = rupees.toLong()
        say(if (hindi) "$r रुपये का पेमेंट मिल गया" else "Payment of $r rupees received")
    }

    fun say(s: String) {
        if (ready) tts.speak(s, TextToSpeech.QUEUE_FLUSH, null, "tarazu")
    }

    fun close() {
        tts.stop()
        tts.shutdown()
    }
}
