plugins {
    id("com.android.application")
}

android {
    namespace = "com.maddy.control"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.maddy.control"
        minSdk = 26
        targetSdk = 35
        versionCode = 1
        versionName = "0.1"

        // The target device is an arm64-only phone. This has no effect on a pure-Kotlin
        // APK today, but guarantees any future native dependency stays arm64-v8a only.
        ndk {
            abiFilters += "arm64-v8a"
        }
    }

    buildTypes {
        debug {
            // Phase 1 is sideloaded on the OPPO K13; debug keeps builds reproducible in CI.
        }
        release {
            isMinifyEnabled = false
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    androidResources {
        // Keep Needle 3 weights uncompressed so first-launch copy to filesDir is fast
        // and AssetFileDescriptor.length reports the exact file size.
        noCompress += "cact"
    }
}

dependencies {
    // FileProvider for opening indexed PDFs through content:// URIs.
    implementation("androidx.core:core:1.15.0")

    // Offline "Hey Maddy" wake word (openWakeWord ONNX models, arm64-v8a native runtime).
    // Models live in app/src/main/assets/ (melspectrogram.onnx, embedding_model.onnx, and
    // needle3.cact are fetched at build time by CI; hey_maddy.onnx is provided locally).
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.20.0")
}
