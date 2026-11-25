plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.compose.compiler)
    alias(libs.plugins.kotlin.serialization)
}

android {
    namespace = "com.example.grainnetscanner"
    compileSdk = 36

    defaultConfig {
        applicationId = "io.github.kaiser.grainloop"
        minSdk = 24
        targetSdk = 36
        versionCode = 2
        versionName = "1.0.0-grainloop-edge"
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    buildFeatures {
        compose = true
        aidl = false
        buildConfig = false
        shaders = false
    }

    androidResources {
        noCompress += listOf("tflite", "msgpack")
    }

    packaging {
        resources {
            excludes += "/META-INF/{AL2.0,LGPL2.1}"
        }
    }

    @Suppress("UnstableApiUsage")
    experimentalProperties["android.experimental.properties.allowNamespaceCollisions"] = true
}

kotlin {
    jvmToolchain(17)
}

dependencies {
    val composeBom = platform(libs.androidx.compose.bom)
    implementation(composeBom)
    androidTestImplementation(composeBom)

    implementation(libs.androidx.core.ktx)
    implementation(libs.androidx.lifecycle.runtime.ktx)
    implementation(libs.androidx.activity.compose)
    implementation(libs.androidx.lifecycle.runtime.compose)
    implementation(libs.androidx.lifecycle.viewmodel.compose)

    implementation(libs.androidx.compose.ui)
    implementation(libs.androidx.compose.ui.tooling.preview)
    implementation(libs.androidx.compose.material3)
    implementation("androidx.compose.material:material-icons-extended")
    debugImplementation(libs.androidx.compose.ui.tooling)

    testImplementation(libs.junit)
    testImplementation(libs.kotlinx.coroutines.test)

    // CameraX for Redmi 13C 5G Live Gravel Bed Scanning
    implementation("androidx.camera:camera-core:1.3.1")
    implementation("androidx.camera:camera-camera2:1.3.1")
    implementation("androidx.camera:camera-lifecycle:1.3.1")
    implementation("androidx.camera:camera-view:1.3.1")

    // Self-contained LiteRT / TensorFlow Lite 2.14.0 (XNNPACK CPU + GPU Delegate)
    implementation(files("libs/tensorflow-lite-2.14.0.jar"))
    implementation(files("libs/tensorflow-lite-api-2.14.0.jar"))
    implementation(files("libs/tensorflow-lite-gpu-2.14.0.jar"))
    implementation(files("libs/tensorflow-lite-gpu-api-2.14.0.jar"))
}
