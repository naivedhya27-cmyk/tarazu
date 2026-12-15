package com.scholarscribe.tarazu

import android.app.Notification
import android.service.notification.NotificationListenerService
import android.service.notification.StatusBarNotification

/**
 * Hears the UPI credit land: a payment app's notification that says an amount was received. The sale on screen is marked paid only
 * when the amount is the exact total shown, so no speaker box is needed.
 */
class PaymentListener : NotificationListenerService() {
    override fun onNotificationPosted(sbn: StatusBarNotification) {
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

        fun parse(t: String): Double? {
            if (!CREDIT.containsMatchIn(t)) return null
            val m = AMOUNT.find(t) ?: return null
            return m.groupValues[1].replace(",", "").toDoubleOrNull()
        }
    }
}
