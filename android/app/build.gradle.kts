import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "com.scholarscribe.tarazu"
    compileSdk = 36

    defaultConfig {
        applicationId = "com.scholarscribe.tarazu"
        minSdk = 26
        targetSdk = 36
        versionCode = 5
        versionName = "0.2.3"
        ndk {
            // phones only: every current Android phone is arm64
            abiFilters += listOf("arm64-v8a")
        }
    }

    signingConfigs {
        // the one release key: the build reads it from the repository's Actions secrets (never in this public repo), so every release
        // is signed alike and installs over the last; a build without it (a fork, a desk build) is signed with the debug key
        val ks = System.getenv("TARAZU_KEYSTORE")?.let { file(it) }?.takeIf { it.exists() }
        if (ks != null) {
            create("release") {
                storeFile = ks
                storePassword = System.getenv("TARAZU_KEYSTORE_PASSWORD")
                keyAlias = "tarazu"
                keyPassword = System.getenv("TARAZU_KEYSTORE_PASSWORD")
                storeType = "pkcs12"
            }
        }
    }

    buildTypes {
        release {
            // shrunk with R8; signed with the release key so it installs straight from a link (no store upload in this round)
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
            signingConfig = signingConfigs.findByName("release") ?: signingConfigs.getByName("debug")
        }
    }

    packaging {
        jniLibs {
            // ONNX Runtime's native library is 36 MB stored; deflated in the APK it downloads at about a third of that
            useLegacyPackaging = true
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    androidResources {
        // the model is read whole from assets at start; keep it stored, not deflated
        noCompress += "onnx"
    }
}

kotlin {
    compilerOptions {
        jvmTarget.set(JvmTarget.JVM_17)
    }
}

dependencies {
    val camerax = "1.5.3"
    implementation("androidx.core:core-ktx:1.16.0")
    implementation("androidx.appcompat:appcompat:1.7.1")
    implementation("androidx.camera:camera-core:$camerax")
    implementation("androidx.camera:camera-camera2:$camerax")
    implementation("androidx.camera:camera-lifecycle:$camerax")
    implementation("androidx.camera:camera-view:$camerax")
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.32.0")
    implementation("com.google.zxing:core:3.5.4")
}
