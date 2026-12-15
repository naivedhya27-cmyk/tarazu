# ONNX Runtime's Java classes are reached from its native code by name: keep them whole.
-keep class ai.onnxruntime.** { *; }
-keepclasseswithmembernames class * {
    native <methods>;
}
# The payment listener is started by the system from the manifest.
-keep class com.scholarscribe.tarazu.PaymentListener { *; }
