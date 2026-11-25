package com.example.grainnetscanner.ui

import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas as AndroidCanvas
import android.graphics.Color as AndroidColor
import android.graphics.Paint as AndroidPaint
import android.os.Environment
import android.provider.MediaStore
import android.util.Log
import android.widget.Toast
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalLifecycleOwner
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.abs
import kotlin.math.roundToInt

data class DemoTileInfo(
    val slot: Int,
    val fileName: String,
    val tileName: String,
    val gtDmCm: Float,
    val gtD50Cm: Float,
    val gtUscs: String,
    val gtPdf21: FloatArray,
    val gtCdf22: FloatArray
)

@Composable
fun MainScreen() {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val scope = rememberCoroutineScope()

    val interpreter = remember { GrainetInterpreter(context) }
    val bundledModels = remember { interpreter.availableBundledModels() }
    var selectedModel by remember { mutableStateOf(bundledModels.first()) }
    var loopBudgetMode by remember { mutableStateOf(LoopBudgetMode.AUTO_EARLY_EXIT) }
    var acceleratorMode by remember { mutableStateOf(AcceleratorMode.XNNPACK_CPU) }

    var isDemoMode by remember { mutableStateOf(true) }
    var liveContinuousScan by remember { mutableStateOf(true) }
    var compareAllMode by remember { mutableStateOf(true) }
    var showMeshOverlay by remember { mutableStateOf(true) }

    // Camera2 optical calibration + Redmi 13C 5G gyro-less attitude fusion
    val camIntrinsics = remember { OpticalGsdCalculator.probeBackCameraIntrinsics(context) }
    var useReferenceWidthMode by remember { mutableStateOf(false) }
    var cameraHeightMeters by remember { mutableFloatStateOf(1.25f) }
    var referenceWidthCm by remember { mutableFloatStateOf(50.0f) } // HESS 2021 nominal 0.50 m width
    var deviceTiltDeg by remember { mutableFloatStateOf(0f) }
    var sensorSourceLabel by remember { mutableStateOf("Redmi 13C GeoRotVec") }

    val effectiveGsdCmPerPx = remember(
        isDemoMode,
        useReferenceWidthMode,
        cameraHeightMeters,
        referenceWidthCm,
        deviceTiltDeg,
        camIntrinsics
    ) {
        if (isDemoMode) {
            GradationAnalytics.REFERENCE_GSD_CM_PER_PX
        } else if (useReferenceWidthMode) {
            OpticalGsdCalculator.computeGsdFromReferenceWidthCm(referenceWidthCm)
        } else {
            OpticalGsdCalculator.computeGsdCmPerPx(
                cameraHeightMeters = cameraHeightMeters,
                nadirTiltDeg = deviceTiltDeg,
                sensorWidthMm = camIntrinsics.sensorWidthMm,
                focalLengthMm = camIntrinsics.focalLengthMm
            )
        }
    }
    val gsdScaleFactor = effectiveGsdCmPerPx / GradationAnalytics.REFERENCE_GSD_CM_PER_PX

    val demoTiles = remember { loadDemoTilesMetadata(context) }
    var activeDemoSlot by remember { mutableIntStateOf(0) }
    var activeBitmap by remember { mutableStateOf<Bitmap?>(null) }

    var primaryMetrics by remember { mutableStateOf<GradationMetrics?>(null) }
    var comparisonMetrics by remember { mutableStateOf<List<GradationMetrics>>(emptyList()) }

    DisposableEffect(context) {
        val fusion = RedmiTiltSensorFusion(context) { tilt, label, _ ->
            deviceTiltDeg = tilt
            sensorSourceLabel = label
        }
        fusion.start()
        onDispose {
            fusion.stop()
            interpreter.close()
        }
    }

    LaunchedEffect(
        isDemoMode,
        activeDemoSlot,
        selectedModel,
        loopBudgetMode,
        acceleratorMode,
        compareAllMode,
        gsdScaleFactor
    ) {
        if (isDemoMode) {
            withContext(Dispatchers.Default) {
                interpreter.setAcceleratorMode(acceleratorMode)
                val tileInfo = demoTiles.getOrNull(activeDemoSlot)
                val bmp = loadDemoBitmap(context, tileInfo?.fileName ?: "sample_tile_0.png", activeDemoSlot)
                activeBitmap = bmp
                interpreter.selectModel(selectedModel)
                val single = interpreter.runInference(bmp, selectedModel, gsdScaleFactor, loopBudgetMode)
                val all = if (compareAllMode) {
                    interpreter.compareAllBundledModels(bmp, gsdScaleFactor, loopBudgetMode)
                } else {
                    listOfNotNull(single)
                }
                withContext(Dispatchers.Main) {
                    primaryMetrics = single ?: all.firstOrNull()
                    comparisonMetrics = all
                }
            }
        }
    }

    val scrollState = rememberScrollState()
    val modelRowScroll = rememberScrollState()
    val currentDemoInfo = if (isDemoMode) demoTiles.getOrNull(activeDemoSlot) else null

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(Color(0xFF0F172A))
            .verticalScroll(scrollState)
            .padding(horizontal = 12.dp, vertical = 24.dp)
    ) {
        // --- Header Banner ---
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .background(Color(0xFF1E293B), RoundedCornerShape(12.dp))
                .border(1.dp, Color(0xFF8B5CF6), RoundedCornerShape(12.dp))
                .padding(horizontal = 12.dp, vertical = 10.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            Column(modifier = Modifier.weight(1f)) {
                Text(
                    text = "GrainLoop Edge • LoopGrainViT + LiteRT",
                    color = Color(0xFFA78BFA),
                    fontSize = 15.5.sp,
                    fontWeight = FontWeight.ExtraBold
                )
                Text(
                    text = "Redmi 13C 5G • $sensorSourceLabel • ${interpreter.activeAccelerator}",
                    color = Color(0xFF94A3B8),
                    fontSize = 10.sp
                )
            }
            Column(horizontalAlignment = Alignment.End) {
                Box(
                    modifier = Modifier
                        .background(Color(0xFF2E1065), RoundedCornerShape(8.dp))
                        .border(1.dp, Color(0xFF8B5CF6), RoundedCornerShape(8.dp))
                        .clickable {
                            acceleratorMode = if (acceleratorMode == AcceleratorMode.XNNPACK_CPU) {
                                AcceleratorMode.GPU_WITH_FALLBACK
                            } else {
                                AcceleratorMode.XNNPACK_CPU
                            }
                        }
                        .padding(horizontal = 8.dp, vertical = 4.dp)
                ) {
                    Text(
                        text = primaryMetrics?.let {
                            val stepTag = it.exitStep?.let { ex -> " • T=$ex" } ?: ""
                            "${it.inferenceTimeMs} ms$stepTag"
                        } ?: "Ready",
                        color = Color(0xFFC4B5FD),
                        fontSize = 11.5.sp,
                        fontWeight = FontWeight.Bold,
                        fontFamily = FontFamily.Monospace
                    )
                }
                Text(
                    text = if (acceleratorMode == AcceleratorMode.XNNPACK_CPU) "Tap: XNNPACK" else "Tap: GPU->CPU",
                    color = Color(0xFF64748B),
                    fontSize = 8.5.sp
                )
            }
        }

        Spacer(modifier = Modifier.height(8.dp))

        // --- Mode Switcher ---
        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Button(
                onClick = { isDemoMode = true },
                colors = ButtonDefaults.buttonColors(containerColor = if (isDemoMode) Color(0xFF10B981) else Color(0xFF1E293B)),
                modifier = Modifier.weight(1f),
                shape = RoundedCornerShape(8.dp)
            ) {
                Text("Kleine Emme Tiles", color = if (isDemoMode) Color.Black else Color.White, fontSize = 12.sp, fontWeight = FontWeight.Bold)
            }
            Button(
                onClick = { isDemoMode = false },
                colors = ButtonDefaults.buttonColors(containerColor = if (!isDemoMode) Color(0xFF3B82F6) else Color(0xFF1E293B)),
                modifier = Modifier.weight(1f),
                shape = RoundedCornerShape(8.dp)
            ) {
                Text("Live CameraX", color = Color.White, fontSize = 12.sp, fontWeight = FontWeight.Bold)
            }
        }

        Spacer(modifier = Modifier.height(8.dp))

        // --- Multi-Architecture Switcher (7 Models + Adaptive Loop) ---
        Text(
            text = "SELECT LITERT ARCHITECTURE (${bundledModels.size} BUNDLED):",
            color = Color(0xFF94A3B8),
            fontSize = 10.sp,
            fontWeight = FontWeight.Bold
        )
        Spacer(modifier = Modifier.height(4.dp))
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .horizontalScroll(modelRowScroll),
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            for (model in bundledModels) {
                val isSelected = model.id == selectedModel.id
                val accent = modelAccentColor(model.id)
                Column(
                    modifier = Modifier
                        .width(172.dp)
                        .clip(RoundedCornerShape(10.dp))
                        .background(if (isSelected) accent.copy(alpha = 0.22f) else Color(0xFF1E293B))
                        .border(if (isSelected) 2.dp else 1.dp, if (isSelected) accent else Color(0xFF334155), RoundedCornerShape(10.dp))
                        .clickable { selectedModel = model }
                        .padding(horizontal = 10.dp, vertical = 7.dp)
                ) {
                    Text(model.shortTitle, color = Color.White, fontSize = 11.5.sp, fontWeight = FontWeight.ExtraBold, maxLines = 1)
                    Text(model.badgeTag, color = if (isSelected) Color(0xFFE2E8F0) else Color(0xFF94A3B8), fontSize = 9.sp, maxLines = 1)
                }
            }
        }

        // --- LoopGrainViT Dynamic Exit Budget Selector ---
        if (selectedModel.isAdaptiveLoop) {
            Spacer(modifier = Modifier.height(6.dp))
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(5.dp)
            ) {
                for (mode in LoopBudgetMode.entries) {
                    val active = mode == loopBudgetMode
                    Box(
                        modifier = Modifier
                            .weight(1f)
                            .clip(RoundedCornerShape(7.dp))
                            .background(if (active) Color(0xFF5B21B6) else Color(0xFF1E293B))
                            .border(1.dp, if (active) Color(0xFFA78BFA) else Color(0xFF334155), RoundedCornerShape(7.dp))
                            .clickable { loopBudgetMode = mode }
                            .padding(vertical = 5.dp),
                        contentAlignment = Alignment.Center
                    ) {
                        Text(mode.label, color = Color.White, fontSize = 9.5.sp, fontWeight = FontWeight.Bold)
                    }
                }
            }
        }

        Spacer(modifier = Modifier.height(8.dp))

        // --- Viewport: Demo Tile or Live CameraX + 1.25m x 0.50m Mesh Overlay ---
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .height(232.dp)
                .clip(RoundedCornerShape(12.dp))
                .background(Color(0xFF090D16))
                .border(1.5.dp, Color(0xFF334155), RoundedCornerShape(12.dp))
        ) {
            if (isDemoMode) {
                activeBitmap?.let { bmp ->
                    Image(
                        bitmap = bmp.asImageBitmap(),
                        contentDescription = "Gravel Bed Tile",
                        contentScale = ContentScale.Fit,
                        modifier = Modifier.fillMaxSize()
                    )
                }
                if (showMeshOverlay) {
                    GeodesicSurfaceMeshOverlay(
                        accentColor = modelAccentColor(selectedModel.id),
                        modifier = Modifier.fillMaxSize()
                    )
                }
                Box(
                    modifier = Modifier
                        .align(Alignment.TopEnd)
                        .padding(8.dp)
                        .clip(RoundedCornerShape(8.dp))
                        .background(if (showMeshOverlay) Color(0xCC4C1D95) else Color(0xCC1E293B))
                        .border(1.dp, Color(0xFF8B5CF6), RoundedCornerShape(8.dp))
                        .clickable { showMeshOverlay = !showMeshOverlay }
                        .padding(horizontal = 8.dp, vertical = 4.dp)
                ) {
                    Text(if (showMeshOverlay) "32x13 Mesh: ON" else "Mesh: OFF", color = Color.White, fontSize = 10.sp, fontWeight = FontWeight.Bold)
                }
                Row(
                    modifier = Modifier
                        .align(Alignment.BottomCenter)
                        .fillMaxWidth()
                        .background(Color(0xD90F172A))
                        .padding(horizontal = 8.dp, vertical = 6.dp),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text(
                        text = currentDemoInfo?.let {
                            "Tile #${it.slot + 1}: ${it.tileName} (GT dm=${String.format("%.2f", it.gtDmCm)}cm)"
                        } ?: "UAV Tile (500x200, 0.25 cm/px)",
                        color = Color(0xFFE2E8F0),
                        fontSize = 10.5.sp,
                        fontWeight = FontWeight.SemiBold,
                        modifier = Modifier.weight(1f)
                    )
                    Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                        for (idx in 0 until demoTiles.size.coerceAtLeast(4)) {
                            val active = idx == activeDemoSlot
                            Box(
                                modifier = Modifier
                                    .clip(RoundedCornerShape(6.dp))
                                    .background(if (active) Color(0xFF8B5CF6) else Color(0xFF334155))
                                    .clickable { activeDemoSlot = idx }
                                    .padding(horizontal = 8.dp, vertical = 4.dp)
                            ) {
                                Text("#${idx + 1}", color = Color.White, fontSize = 11.sp, fontWeight = FontWeight.Bold)
                            }
                        }
                    }
                }
            } else {
                val isProcessingFrame = remember { AtomicBoolean(false) }
                val cameraExecutor = remember { Executors.newSingleThreadExecutor() }

                AndroidView(
                    modifier = Modifier.fillMaxSize(),
                    factory = { ctx ->
                        val previewView = PreviewView(ctx)
                        val cameraProviderFuture = ProcessCameraProvider.getInstance(ctx)
                        cameraProviderFuture.addListener({
                            val cameraProvider = cameraProviderFuture.get()
                            val preview = Preview.Builder().build().also {
                                it.setSurfaceProvider(previewView.surfaceProvider)
                            }
                            val imageAnalysis = ImageAnalysis.Builder()
                                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                                .build()

                            imageAnalysis.setAnalyzer(cameraExecutor) { imageProxy ->
                                if (liveContinuousScan && isProcessingFrame.compareAndSet(false, true)) {
                                    try {
                                        interpreter.setAcceleratorMode(acceleratorMode)
                                        val bmp = imageProxy.toBitmap()
                                        val tile = interpreter.extractTileBitmap(bmp)
                                        interpreter.selectModel(selectedModel)
                                        val single = interpreter.runInference(tile, selectedModel, gsdScaleFactor, loopBudgetMode)
                                        val all = if (compareAllMode) {
                                            interpreter.compareAllBundledModels(tile, gsdScaleFactor, loopBudgetMode)
                                        } else {
                                            listOfNotNull(single)
                                        }
                                        activeBitmap = tile
                                        primaryMetrics = single ?: all.firstOrNull()
                                        comparisonMetrics = all
                                    } catch (e: Exception) {
                                        Log.e("GrainLoopEdge", "Analyzer error", e)
                                    } finally {
                                        isProcessingFrame.set(false)
                                    }
                                }
                                imageProxy.close()
                            }

                            try {
                                cameraProvider.unbindAll()
                                cameraProvider.bindToLifecycle(
                                    lifecycleOwner,
                                    CameraSelector.DEFAULT_BACK_CAMERA,
                                    preview,
                                    imageAnalysis
                                )
                            } catch (e: Exception) {
                                Log.e("GrainLoopEdge", "Camera bind failed", e)
                            }
                        }, ContextCompat.getMainExecutor(ctx))
                        previewView
                    }
                )
                if (showMeshOverlay) {
                    GeodesicSurfaceMeshOverlay(accentColor = modelAccentColor(selectedModel.id), modifier = Modifier.fillMaxSize())
                }
                Column(
                    modifier = Modifier
                        .align(Alignment.TopStart)
                        .padding(8.dp)
                        .background(Color(0xCC0F172A), RoundedCornerShape(8.dp))
                        .padding(horizontal = 8.dp, vertical = 5.dp)
                ) {
                    val calStr = if (useReferenceWidthMode) {
                        "RefW=${String.format("%.0f", referenceWidthCm)}cm"
                    } else {
                        "H=${String.format("%.2f", cameraHeightMeters)}m • f=${String.format("%.1f", camIntrinsics.focalLengthMm)}mm • Tilt=${String.format("%.1f", deviceTiltDeg)}°"
                    }
                    Text(calStr, color = Color(0xFF38BDF8), fontSize = 10.sp, fontWeight = FontWeight.Bold)
                    Text("GSD=${String.format("%.2f", effectiveGsdCmPerPx)} cm/px (${String.format("%.2f", gsdScaleFactor)}x)", color = Color(0xFFA7F3D0), fontSize = 10.5.sp)
                }
            }
        }

        if (!isDemoMode) {
            Spacer(modifier = Modifier.height(6.dp))
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .background(Color(0xFF1E293B), RoundedCornerShape(8.dp))
                    .padding(horizontal = 8.dp, vertical = 4.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Box(
                    modifier = Modifier
                        .clip(RoundedCornerShape(6.dp))
                        .background(Color(0xFF0F172A))
                        .clickable { useReferenceWidthMode = !useReferenceWidthMode }
                        .padding(horizontal = 7.dp, vertical = 4.dp)
                ) {
                    Text(
                        text = if (useReferenceWidthMode) "RefW:${referenceWidthCm.roundToInt()}cm" else "H:${String.format("%.2f", cameraHeightMeters)}m",
                        color = Color(0xFF38BDF8),
                        fontSize = 10.5.sp,
                        fontWeight = FontWeight.Bold
                    )
                }
                if (useReferenceWidthMode) {
                    Slider(
                        value = referenceWidthCm,
                        onValueChange = { referenceWidthCm = it },
                        valueRange = 20f..150f,
                        colors = SliderDefaults.colors(thumbColor = Color(0xFF38BDF8), activeTrackColor = Color(0xFF38BDF8)),
                        modifier = Modifier.weight(1f)
                    )
                } else {
                    Slider(
                        value = cameraHeightMeters,
                        onValueChange = { cameraHeightMeters = it },
                        valueRange = 0.40f..3.50f,
                        colors = SliderDefaults.colors(thumbColor = Color(0xFF8B5CF6), activeTrackColor = Color(0xFF8B5CF6)),
                        modifier = Modifier.weight(1f)
                    )
                }
                Box(
                    modifier = Modifier
                        .clip(RoundedCornerShape(6.dp))
                        .background(if (liveContinuousScan) Color(0xFF10B981) else Color(0xFFF59E0B))
                        .clickable { liveContinuousScan = !liveContinuousScan }
                        .padding(horizontal = 8.dp, vertical = 5.dp)
                ) {
                    Text(if (liveContinuousScan) "Pause" else "Live", color = Color.Black, fontSize = 11.sp, fontWeight = FontWeight.Bold)
                }
            }
        }

        Spacer(modifier = Modifier.height(10.dp))

        // --- Expanded Dual-Head Hydraulic & Geotechnical Dashboard ---
        primaryMetrics?.let { m ->
            Card(
                colors = CardDefaults.cardColors(containerColor = Color(0xFF1E293B)),
                shape = RoundedCornerShape(12.dp),
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(modifier = Modifier.padding(12.dp)) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Column(modifier = Modifier.weight(1f)) {
                            Text("${m.modelTitle} — ${m.uscsDescription}", color = Color(0xFFC4B5FD), fontSize = 12.5.sp, fontWeight = FontWeight.Bold)
                            Text(selectedModel.citationWarrant, color = Color(0xFF94A3B8), fontSize = 9.5.sp)
                        }
                        if (currentDemoInfo != null) {
                            val err = abs(m.primaryDmCm - currentDemoInfo.gtDmCm)
                            Box(
                                modifier = Modifier
                                    .background(Color(0xFF0F172A), RoundedCornerShape(6.dp))
                                    .border(1.dp, Color(0xFF34D399), RoundedCornerShape(6.dp))
                                    .padding(horizontal = 7.dp, vertical = 3.dp)
                            ) {
                                Text("|ΔGT| = ${String.format("%.2f", err)} cm", color = Color(0xFF34D399), fontSize = 10.5.sp, fontWeight = FontWeight.Bold)
                            }
                        }
                    }

                    Spacer(modifier = Modifier.height(8.dp))

                    Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                        MetricPill(
                            label = "Direct dm (Head)",
                            value = m.dmDirectCm?.let { "${String.format("%.2f", it)} cm" } ?: "${String.format("%.2f", m.dmFehrCm)} cm",
                            sub = "Fehr: ${String.format("%.2f", m.dmFehrCm)} cm",
                            accent = Color(0xFF8B5CF6),
                            modifier = Modifier.weight(1f)
                        )
                        MetricPill(
                            label = "Median D50 / D65",
                            value = "${String.format("%.2f", m.d50Cm)} / ${String.format("%.1f", m.d65Cm)}",
                            sub = "D84: ${String.format("%.1f", m.d84Cm)} cm",
                            accent = Color(0xFF10B981),
                            modifier = Modifier.weight(1f)
                        )
                        MetricPill(
                            label = "D10 / D30 / D60",
                            value = "${String.format("%.1f", m.d10Cm)}/${String.format("%.1f", m.d30Cm)}/${String.format("%.1f", m.d60Cm)}",
                            sub = "Sieve (cm)",
                            accent = Color(0xFF38BDF8),
                            modifier = Modifier.weight(1.1f)
                        )
                    }

                    Spacer(modifier = Modifier.height(6.dp))

                    Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                        MetricPill(
                            label = "USCS & Cu / Cc",
                            value = "${m.uscsCode} (${String.format("%.1f", m.cu)})",
                            sub = "Cc = ${String.format("%.2f", m.cc)}",
                            accent = Color(0xFFFBBF24),
                            modifier = Modifier.weight(1f)
                        )
                        MetricPill(
                            label = "Strickler Manning n",
                            value = "n = ${String.format("%.3f", m.manningStricklerN)}",
                            sub = "D90: ${String.format("%.1f", m.d90Cm)} cm",
                            accent = Color(0xFFEC4899),
                            modifier = Modifier.weight(1f)
                        )
                        MetricPill(
                            label = if (m.exitStep != null) "Loop Step & σg" else "Sorting σg",
                            value = m.exitStep?.let { "T=$it/${m.maxSteps ?: it} • σg=${String.format("%.2f", m.geometricSortingSigmaG)}" }
                                ?: "σg = ${String.format("%.2f", m.geometricSortingSigmaG)}",
                            sub = currentDemoInfo?.let { "GT dm: ${String.format("%.2f", it.gtDmCm)}cm" } ?: "√(D84/D16)",
                            accent = Color(0xFF34D399),
                            modifier = Modifier.weight(1.1f)
                        )
                    }
                }
            }

            m.stepEntropies?.let { ents ->
                if (ents.isNotEmpty()) {
                    Spacer(modifier = Modifier.height(8.dp))
                    LoopCrystallizationChart(
                        entropies = ents,
                        stepDmsCm = m.stepDmDirectCm,
                        exitStep = m.exitStep ?: ents.size
                    )
                }
            }

            Spacer(modifier = Modifier.height(10.dp))

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text("CUMULATIVE SIEVE GRADATION CURVE (% PASSING)", color = Color(0xFFCBD5E1), fontSize = 10.5.sp, fontWeight = FontWeight.Bold)
                Text(
                    text = if (compareAllMode) "[All Models Overlay]" else "[Single Model]",
                    color = Color(0xFFA78BFA),
                    fontSize = 10.5.sp,
                    fontWeight = FontWeight.Bold,
                    modifier = Modifier.clickable { compareAllMode = !compareAllMode }
                )
            }
            Spacer(modifier = Modifier.height(4.dp))
            SieveGradationCurveChart(
                primaryMetrics = m,
                comparisonList = if (compareAllMode) comparisonMetrics else emptyList(),
                groundTruthCdf22 = currentDemoInfo?.gtCdf22,
                groundTruthDmCm = currentDemoInfo?.gtDmCm
            )
            Spacer(modifier = Modifier.height(8.dp))
            GrainPdfHistogramChart(
                metrics = m,
                comparisonList = if (compareAllMode) comparisonMetrics else emptyList(),
                groundTruthPdf21 = currentDemoInfo?.gtPdf21
            )
        }

        Spacer(modifier = Modifier.height(10.dp))

        if (comparisonMetrics.isNotEmpty()) {
            Card(
                colors = CardDefaults.cardColors(containerColor = Color(0xFF1E293B)),
                shape = RoundedCornerShape(12.dp),
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(modifier = Modifier.padding(10.dp)) {
                    Text("MULTI-ARCHITECTURE EDGE BENCHMARK ON ACTIVE TILE", color = Color(0xFFF8FAFC), fontSize = 11.sp, fontWeight = FontWeight.ExtraBold)
                    Spacer(modifier = Modifier.height(6.dp))
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .background(Color(0xFF0F172A), RoundedCornerShape(6.dp))
                            .padding(horizontal = 8.dp, vertical = 5.dp)
                    ) {
                        Text("Architecture", color = Color(0xFF94A3B8), fontSize = 9.5.sp, fontWeight = FontWeight.Bold, modifier = Modifier.weight(1.5f))
                        Text("Dir dm", color = Color(0xFF94A3B8), fontSize = 9.5.sp, fontWeight = FontWeight.Bold, modifier = Modifier.weight(0.8f))
                        Text("Fehr dm", color = Color(0xFF94A3B8), fontSize = 9.5.sp, fontWeight = FontWeight.Bold, modifier = Modifier.weight(0.8f))
                        Text("D50", color = Color(0xFF94A3B8), fontSize = 9.5.sp, fontWeight = FontWeight.Bold, modifier = Modifier.weight(0.7f))
                        Text("ms", color = Color(0xFF94A3B8), fontSize = 9.5.sp, fontWeight = FontWeight.Bold, modifier = Modifier.weight(0.6f))
                    }
                    for (cm in comparisonMetrics) {
                        val isSel = cm.modelId == selectedModel.id
                        val accent = modelAccentColor(cm.modelId)
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(vertical = 2.dp)
                                .background(if (isSel) accent.copy(alpha = 0.20f) else Color.Transparent, RoundedCornerShape(6.dp))
                                .clickable { bundledModels.find { it.id == cm.modelId }?.let { selectedModel = it } }
                                .padding(horizontal = 8.dp, vertical = 5.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Text(cm.modelTitle, color = accent, fontSize = 10.5.sp, fontWeight = FontWeight.Bold, modifier = Modifier.weight(1.5f))
                            Text("${String.format("%.2f", cm.primaryDmCm)}", color = Color(0xFF34D399), fontSize = 10.5.sp, fontWeight = FontWeight.Bold, modifier = Modifier.weight(0.8f))
                            Text("${String.format("%.2f", cm.dmFehrCm)}", color = Color(0xFF38BDF8), fontSize = 10.5.sp, modifier = Modifier.weight(0.8f))
                            Text("${String.format("%.1f", cm.d50Cm)}", color = Color(0xFFFBBF24), fontSize = 10.5.sp, modifier = Modifier.weight(0.7f))
                            Text("${cm.inferenceTimeMs}", color = Color(0xFFE2E8F0), fontSize = 10.5.sp, fontFamily = FontFamily.Monospace, modifier = Modifier.weight(0.6f))
                        }
                    }
                }
            }
        }

        Spacer(modifier = Modifier.height(10.dp))

        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Button(
                onClick = {
                    activeBitmap?.let { bmp ->
                        scope.launch(Dispatchers.Default) {
                            val all = interpreter.compareAllBundledModels(bmp, gsdScaleFactor, loopBudgetMode)
                            withContext(Dispatchers.Main) {
                                comparisonMetrics = all
                                primaryMetrics = all.find { it.modelId == selectedModel.id } ?: all.firstOrNull()
                                compareAllMode = true
                            }
                        }
                    }
                },
                colors = ButtonDefaults.buttonColors(containerColor = Color(0xFF8B5CF6)),
                shape = RoundedCornerShape(8.dp),
                modifier = Modifier.weight(1f)
            ) {
                Text("Compare All", color = Color.White, fontSize = 12.sp, fontWeight = FontWeight.Bold)
            }
            Button(
                onClick = {
                    val m = primaryMetrics
                    val bmp = activeBitmap
                    if (m != null && bmp != null) {
                        val savedName = exportGradationReport(
                            context = context,
                            tileBitmap = bmp,
                            primary = m,
                            allModels = comparisonMetrics,
                            gsdCmPerPx = effectiveGsdCmPerPx,
                            tiltDeg = deviceTiltDeg,
                            sensorLabel = sensorSourceLabel
                        )
                        Toast.makeText(context, "Saved PNG+CSV+JSON to Downloads/GrainLoopEdge/$savedName", Toast.LENGTH_LONG).show()
                    }
                },
                colors = ButtonDefaults.buttonColors(containerColor = Color(0xFF10B981)),
                shape = RoundedCornerShape(8.dp),
                modifier = Modifier.weight(1f)
            ) {
                Text("Save Field Capture", color = Color.Black, fontSize = 12.sp, fontWeight = FontWeight.Bold)
            }
        }
    }
}

@Composable
private fun GeodesicSurfaceMeshOverlay(accentColor: Color, modifier: Modifier = Modifier) {
    Canvas(modifier = modifier) {
        val boxH = size.height * 0.80f
        val boxW = boxH * (200f / 500f)
        val left = (size.width - boxW) / 2f
        val top = (size.height - boxH) / 2f - 8.dp.toPx()

        drawRect(accentColor, topLeft = Offset(left, top), size = Size(boxW, boxH), style = Stroke(2.dp.toPx()))
        val rows = 12
        val cols = 6
        val dx = boxW / (cols - 1)
        val dy = boxH / (rows - 1)
        for (r in 0 until rows) {
            val y = top + r * dy
            drawLine(accentColor.copy(alpha = 0.25f), Offset(left, y), Offset(left + boxW, y), 1.dp.toPx())
        }
        for (c in 0 until cols) {
            val x = left + c * dx
            drawLine(accentColor.copy(alpha = 0.25f), Offset(x, top), Offset(x, top + boxH), 1.dp.toPx())
        }
        for (r in 0 until rows) {
            for (c in 0 until cols) {
                drawCircle(accentColor.copy(alpha = 0.70f), 2.0.dp.toPx(), Offset(left + c * dx, top + r * dy))
            }
        }
    }
}

@Composable
private fun MetricPill(label: String, value: String, sub: String, accent: Color, modifier: Modifier = Modifier) {
    Column(
        modifier = modifier
            .background(Color(0xFF0F172A), RoundedCornerShape(8.dp))
            .border(1.dp, accent.copy(alpha = 0.55f), RoundedCornerShape(8.dp))
            .padding(horizontal = 7.dp, vertical = 6.dp)
    ) {
        Text(label, color = Color(0xFF94A3B8), fontSize = 9.sp, fontWeight = FontWeight.SemiBold)
        Text(value, color = Color.White, fontSize = 11.5.sp, fontWeight = FontWeight.ExtraBold)
        Text(sub, color = accent, fontSize = 9.sp, fontWeight = FontWeight.Medium)
    }
}

private fun loadDemoTilesMetadata(context: Context): List<DemoTileInfo> {
    return try {
        val text = context.assets.open("demo_tiles_metadata.json").bufferedReader().use { it.readText() }
        val root = JSONObject(text)
        val arr = root.getJSONArray("tiles")
        List(arr.length()) { i ->
            val obj = arr.getJSONObject(i)
            val pdfJson = obj.getJSONArray("pdf21")
            val cdfJson = obj.getJSONArray("cdf22")
            DemoTileInfo(
                slot = obj.optInt("slot", i),
                fileName = obj.optString("file_name", "sample_tile_$i.png"),
                tileName = obj.optString("tile_name", "KLEmme_Tile_$i"),
                gtDmCm = obj.optDouble("gt_dm_cm", 6.5).toFloat(),
                gtD50Cm = obj.optDouble("d50_cm", 3.2).toFloat(),
                gtUscs = obj.optString("uscs", "GP"),
                gtPdf21 = FloatArray(pdfJson.length()) { pdfJson.getDouble(it).toFloat() },
                gtCdf22 = FloatArray(cdfJson.length()) { cdfJson.getDouble(it).toFloat() }
            )
        }
    } catch (_: Exception) {
        emptyList()
    }
}

private fun loadDemoBitmap(context: Context, assetFileName: String, slot: Int): Bitmap {
    return try {
        context.assets.open(assetFileName).use { BitmapFactory.decodeStream(it) } ?: createSyntheticGravelBitmap(slot)
    } catch (_: Exception) {
        createSyntheticGravelBitmap(slot)
    }
}

private fun createSyntheticGravelBitmap(slot: Int): Bitmap {
    val w = GrainetInterpreter.INPUT_WIDTH
    val h = GrainetInterpreter.INPUT_HEIGHT
    val bmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
    val canvas = AndroidCanvas(bmp)
    canvas.drawColor(AndroidColor.rgb(95, 98, 102))
    val paint = AndroidPaint(AndroidPaint.ANTI_ALIAS_FLAG)
    val rng = java.util.Random((slot + 1) * 2026L)
    val baseRadius = 3 + slot * 4
    for (i in 0 until 220) {
        val cx = rng.nextInt(w).toFloat()
        val cy = rng.nextInt(h).toFloat()
        val r = (baseRadius + rng.nextInt(baseRadius + 6)).toFloat()
        val shade = (120 + rng.nextInt(115)).coerceIn(40, 245)
        paint.color = AndroidColor.rgb(shade, (shade * 0.96f).roundToInt(), (shade * 0.90f).roundToInt())
        canvas.drawCircle(cx, cy, r, paint)
    }
    return bmp
}

private fun exportGradationReport(
    context: Context,
    tileBitmap: Bitmap,
    primary: GradationMetrics,
    allModels: List<GradationMetrics>,
    gsdCmPerPx: Float,
    tiltDeg: Float,
    sensorLabel: String
): String {
    val ts = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
    val baseName = "grainloop_scan_$ts"
    val resolver = context.contentResolver
    val relPath = "${Environment.DIRECTORY_DOWNLOADS}/GrainLoopEdge"

    try {
        val imgValues = ContentValues().apply {
            put(MediaStore.MediaColumns.DISPLAY_NAME, "${baseName}_tile.png")
            put(MediaStore.MediaColumns.MIME_TYPE, "image/png")
            put(MediaStore.MediaColumns.RELATIVE_PATH, relPath)
        }
        resolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, imgValues)?.let { uri ->
            resolver.openOutputStream(uri)?.use { tileBitmap.compress(Bitmap.CompressFormat.PNG, 100, it) }
        }

        val csvBuilder = StringBuilder()
        csvBuilder.append("Model,Direct_dm_cm,Fehr_dm_cm,Simple_dm_cm,D10_cm,D16_cm,D30_cm,D50_cm,D60_cm,D65_cm,D84_cm,D90_cm,Cu,Cc,SigmaG,Manning_n,USCS,ExitStep,GSD_cm_px,Tilt_deg,Latency_ms\n")
        val rows = if (allModels.isNotEmpty()) allModels else listOf(primary)
        for (m in rows) {
            csvBuilder.append(
                "${m.modelTitle},${m.dmDirectCm ?: m.dmFehrCm},${m.dmFehrCm},${m.dmSimpleCm},${m.d10Cm},${m.d16Cm},${m.d30Cm},${m.d50Cm},${m.d60Cm},${m.d65Cm},${m.d84Cm},${m.d90Cm},${m.cu},${m.cc},${m.geometricSortingSigmaG},${m.manningStricklerN},${m.uscsCode},${m.exitStep ?: ""},$gsdCmPerPx,$tiltDeg,${m.inferenceTimeMs}\n"
            )
        }
        val csvValues = ContentValues().apply {
            put(MediaStore.MediaColumns.DISPLAY_NAME, "${baseName}_gradation.csv")
            put(MediaStore.MediaColumns.MIME_TYPE, "text/csv")
            put(MediaStore.MediaColumns.RELATIVE_PATH, relPath)
        }
        resolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, csvValues)?.let { uri ->
            resolver.openOutputStream(uri)?.use { it.write(csvBuilder.toString().toByteArray(Charsets.UTF_8)) }
        }

        val jsonRoot = JSONObject().apply {
            put("timestamp", ts)
            put("gsd_cm_per_px", gsdCmPerPx)
            put("nadir_tilt_deg", tiltDeg)
            put("sensor_source", sensorLabel)
            put("primary_model", primary.modelId)
            put("direct_dm_cm", primary.primaryDmCm)
            put("fehr_dm_cm", primary.dmFehrCm)
            put("d50_cm", primary.d50Cm)
            put("d65_cm", primary.d65Cm)
            put("uscs", primary.uscsCode)
            put("manning_n", primary.manningStricklerN)
            put("exit_step", primary.exitStep ?: JSONObject.NULL)
            put("pdf21", JSONArray(primary.pdf21.toList()))
            primary.stepEntropies?.let { put("step_entropies", JSONArray(it.toList())) }
            primary.stepDmDirectCm?.let { put("step_dm_direct_cm", JSONArray(it.toList())) }
        }
        val jsonValues = ContentValues().apply {
            put(MediaStore.MediaColumns.DISPLAY_NAME, "${baseName}_report.json")
            put(MediaStore.MediaColumns.MIME_TYPE, "application/json")
            put(MediaStore.MediaColumns.RELATIVE_PATH, relPath)
        }
        resolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, jsonValues)?.let { uri ->
            resolver.openOutputStream(uri)?.use { it.write(jsonRoot.toString(2).toByteArray(Charsets.UTF_8)) }
        }
    } catch (e: Exception) {
        Log.e("GrainLoopEdge", "Failed to export field capture", e)
    }
    return "${baseName}_report.json"
}
