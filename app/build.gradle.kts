plugins {
    id("com.android.application")
}

android {
    namespace = "com.maddy.control"
    compileSdk = 36

    defaultConfig {
        applicationId = "com.maddy.control"
        minSdk = 26
        targetSdk = 35
        versionCode = 1
        versionName = "0.1"

        // The target device is an arm64-only phone. Guarantees native libs stay arm64-v8a only.
        ndk {
            abiFilters += "arm64-v8a"
        }

        externalNativeBuild {
            cmake {
                abiFilters += "arm64-v8a"
                cppFlags += "-std=c++17"
                arguments += listOf(
                    "-DCMAKE_BUILD_TYPE=Release",
                    "-DMADDY_USE_KLEIDIAI=OFF",
                    "-DGGML_CPU_KLEIDIAI=OFF",
                    "-DGGML_CPU_ARM_ARCH=armv8.6-a+dotprod+i8mm+fp16",
                    "-DGGML_CPU_ALL_VARIANTS=OFF",
                    "-DGGML_NATIVE=OFF",
                    "-DGGML_OPENMP=OFF",
                    "-DGGML_LLAMAFILE=OFF",
                    "-DLLAMA_OPENSSL=OFF",
                    "-DLLAMA_BUILD_TESTS=OFF",
                    "-DLLAMA_BUILD_EXAMPLES=OFF",
                    "-DLLAMA_BUILD_TOOLS=OFF",
                    "-DLLAMA_BUILD_SERVER=OFF",
                    "-DLLAMA_BUILD_COMMON=OFF",
                    "-DBUILD_SHARED_LIBS=OFF",
                )
            }
        }
    }

    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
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

    testOptions {
        unitTests.isReturnDefaultValues = true
    }
}

dependencies {
    // FileProvider for opening and sharing indexed PDFs through content:// URIs.
    implementation("androidx.core:core:1.15.0")

    // Bundled offline Latin OCR for scanned / image-only PDF certificates.
    implementation("com.google.mlkit:text-recognition:16.0.1")

    // Step 5: lightweight live web search, HTML parsing and shopping comparison.
    implementation("com.squareup.okhttp3:okhttp:4.12.0")
    implementation("org.jsoup:jsoup:1.18.3")

    // Offline "Hey Maddy" wake word (openWakeWord ONNX models, arm64-v8a native runtime).
    // Models live in app/src/main/assets/ (melspectrogram.onnx, embedding_model.onnx, and
    // needle3.cact are fetched at build time by CI; hey_maddy.onnx is provided locally).
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.20.0")

    testImplementation("junit:junit:4.13.2")
    testImplementation("org.json:json:20240303")
}
