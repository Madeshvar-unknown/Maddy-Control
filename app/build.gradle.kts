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
}

dependencies {
    // Offline "Hey Maddy" wake word (arm64-v8a native recognizer). The model itself is
    // fetched at build time by CI into app/src/main/assets/model-en-us/ (see .gitignore).
    implementation("com.alphacephei:vosk-android:0.3.47")
}
