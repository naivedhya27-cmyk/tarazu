package com.scholarscribe.tarazu

import android.app.Notification
import android.service.notification.NotificationListenerService
import android.service.notification.StatusBarNotification

/**
 * Hears the UPI credit land: a payment or bank app's own notification that says an amount was received. The sale on screen is marked
 * paid only when the amount is the exact total shown, so no speaker box is needed. A text message, chat or mail that says "Rs 120
 * credited" is not a credit, and neither is a payment request or collect request for the total.
 */
class PaymentListener : NotificationListenerService() {
    override fun onNotificationPosted(sbn: StatusBarNotification) {
        if (!fromPaymentApp(sbn.packageName)) return
        val ex = sbn.notification?.extras ?: return
        val text = listOfNotNull(
            ex.getCharSequence(Notification.EXTRA_TITLE),
            ex.getCharSequence(Notification.EXTRA_TEXT),
            ex.getCharSequence(Notification.EXTRA_BIG_TEXT)
        ).joinToString(" ")
        val amount = parse(text) ?: return
        onPayment?.invoke(amount)
    }

    companion object {
        @Volatile
        var onPayment: ((Double) -> Unit)? = null
        private val AMOUNT = Regex("(?i)(?:₹|rs\\.?|inr)\\s*([0-9][0-9,]*(?:\\.[0-9]{1,2})?)")
        private val CREDIT = Regex("(?i)received|credited|paid you|जमा|प्राप्त|मिल")
        private val NOT_A_CREDIT = Regex("(?i)request|collect|अनुरोध")

        /** The payment and bank apps whose own notices count, each package checked on its Play Store page on 19 Dec 2026. */
        private val PAYMENT_APPS = setOf(
            "com.google.android.apps.nbu.paisa.user",      // Google Pay
            "com.google.android.apps.nbu.paisa.merchant",  // Google Pay for Business
            "com.phonepe.app",                             // PhonePe
            "com.phonepe.app.business",                    // PhonePe Business
            "net.one97.paytm",                             // Paytm
            "com.paytm.business",                          // Paytm for Business
            "in.org.npci.upiapp",                          // BHIM
            "com.bharatpe.app",                            // BharatPe for Business
            "com.dreamplug.androidapp",                    // CRED
            "com.mobikwik_new",                            // MobiKwik
            "in.amazon.mShop.android.shopping",            // Amazon Pay, inside the Amazon app
            "com.sbi.lotusintouch",                        // YONO SBI
            "com.csam.icici.bank.imobile",                 // ICICI iMobile
            "com.axis.mobile",                             // Axis Mobile
            "com.msf.kbank.mobile",                        // Kotak
            "com.canarabank.mobility",                     // Canara ai1
            "com.idfcfirstbank.optimus"                    // IDFC FIRST Bank
        )

        fun fromPaymentApp(pkg: String?): Boolean = pkg != null && pkg in PAYMENT_APPS

        fun parse(t: String): Double? {
            if (!CREDIT.containsMatchIn(t) || NOT_A_CREDIT.containsMatchIn(t)) return null
            val m = AMOUNT.find(t) ?: return null
            return m.groupValues[1].replace(",", "").toDoubleOrNull()
        }
    }
}
