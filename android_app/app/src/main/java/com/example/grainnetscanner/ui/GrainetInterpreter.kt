package com.example.grainnetscanner.ui

import android.content.Context
import android.graphics.Bitmap
import android.os.SystemClock
import android.util.Log
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.GpuDelegate
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import kotlin.math.max

enum class AcceleratorMode(val label: String) {
    XNNPACK_CPU("CPU (XNNPACK 4T)"),
    GPU_WITH_FALLBACK("GPU Delegate -> CPU Fallback")
}

data class BundledGrainModel(
    val id: String,
    val assetFileName: String,
    val shortTitle: String,
    val badgeTag: String,
    val citationWarrant: String,
    val architectureSummary: String,
    val isAdaptiveLoop: Boolean = false
)

class GrainetInterpreter(private val context: Context) {

    companion object {
        private const val TAG = "GrainetInterpreter"
        const val INPUT_HEIGHT = 500
        const val INPUT_WIDTH = 200
        const val INPUT_CHANNELS = 3
        const val MESH_H = 32
        const val MESH_W = 13
        const val LOOP_DIM = 96
        const val FINE_DIM = 64
        const val MAX_LOOP_STEPS = 6

        const val PRELUDE_ASSET = "grainet_loopvit_prelude_dynamic_int8.tflite"
        const val STEP_ASSET = "grainet_loopvit_step_dynamic_int8.tflite"
        const val CODA_ASSET = "grainet_loopvit_coda_dynamic_int8.tflite"

        val BUNDLED_MODELS = listOf(
            BundledGrainModel(
                id = "loop_grain_vit_adaptive",
                assetFileName = PRELUDE_ASSET,
                shortTitle = "LoopGrainViT-Adaptive",
                badgeTag = "Weight-Tied Loop • Early Exit T=1..6",
                citationWarrant = "Huginn + LoopViT + LoopSight + Ouro • Pure JAX Flax NNX",
                architectureSummary = "Multi-scale Conv Prelude -> Weight-Tied Recurrent Hybrid Core (multi-dilation edge diff + 4-head Mesh Attn + gated memory) -> JSD Predictive-Crystallization Early Exit.",
                isAdaptiveLoop = true
            ),
            BundledGrainModel(
                id = "loop_grain_vit_static",
                assetFileName = "grainet_loopvit_static_t4_dynamic_int8.tflite",
                shortTitle = "LoopGrainViT-Static (T=4)",
                badgeTag = "Single-File FlatBuffer Dedup • T=4",
                citationWarrant = "Unrolled 4-Tick Weight-Shared Looped ViT • Pure JAX",
                architectureSummary = "Single FlatBuffer T=4 unrolled LoopGrainViT storing shared recurrent core weights once with dual PDF + Direct dm outputs."
            ),
            BundledGrainModel(
                id = "mesh_graphormer",
                assetFileName = "grainet_mesh_graphormer_dynamic_int8.tflite",
                shortTitle = "MeshGraphormer (1.25x0.5m)",
                badgeTag = "Multi-Hop MPNN + Geodesic GraphAttn",
                citationWarrant = "Lin et al. (2021) + Pfaff et al. (2021) • Pure JAX",
                architectureSummary = "Multi-hop surface mesh edge-difference MPNN (r=1,2,4) + Geodesic Graph Transformer over 32x13 (1.25 m x 0.50 m) vertices."
            ),
            BundledGrainModel(
                id = "graphgps_vig",
                assetFileName = "grainet_graphgps_vig_dynamic_int8.tflite",
                shortTitle = "GraphGPS-ViG",
                badgeTag = "MRConv + Global Feature Affinity",
                citationWarrant = "Han et al. (2022) + Rampasek et al. (2022) • Pure JAX",
                architectureSummary = "Max-Relative Graph Convolution (r=1,3,6) paired with Global Feature-Affinity Self-Attention."
            ),
            BundledGrainModel(
                id = "mobilenetv3_aspp",
                assetFileName = "grainet_mobilenetv3_aspp_dynamic_int8.tflite",
                shortTitle = "MobileNetV3-ASPP",
                badgeTag = "Inverted SE + 4-Branch ASPP",
                citationWarrant = "Howard et al. (2019) + Chen et al. (2017) • Pure JAX",
                architectureSummary = "Inverted residual Squeeze-and-Excitation backbone + 4-branch Atrous Spatial Pyramid Pooling (r=1,2,4,8)."
            ),
            BundledGrainModel(
                id = "convnext_nano",
                assetFileName = "grainet_convnext_nano_dynamic_int8.tflite",
                shortTitle = "ConvNeXt-Nano",
                badgeTag = "7x7 Depthwise Separable CNN",
                citationWarrant = "Liu et al. (2022, CVPR) • Pure JAX",
                architectureSummary = "4-stage 7x7 depthwise separable ConvNeXt with inverted bottlenecks and dual head."
            ),
            BundledGrainModel(
                id = "fcn_resnet",
                assetFileName = "grainet_fcn_resnet_dynamic_int8.tflite",
                shortTitle = "FCN-ResNet (HESS'21)",
                badgeTag = "Lang et al. 2021 Baseline + Dual Head",
                citationWarrant = "Lang et al. (2021, HESS) • Pure JAX",
                architectureSummary = "Original GRAINet 4-stage ResNet-FCN modernized with z-score norm and dual PDF + Direct dm outputs."
            )
        )
    }

    private val interpreters = mutableMapOf<String, Interpreter>()
    private val gpuDelegates = mutableMapOf<String, GpuDelegate>()

    private var preludeInterp: Interpreter? = null
    private var stepInterp: Interpreter? = null
    private var codaInterp: Interpreter? = null

    var activeModel: BundledGrainModel = BUNDLED_MODELS.first()
        private set

    var acceleratorMode: AcceleratorMode = AcceleratorMode.XNNPACK_CPU
        private set

    var activeAccelerator: String = "CPU (XNNPACK 4T)"
        private set

    // Input buffer: [1, 500, 200, 3] float32 in [0.0, 1.0] (model performs fold z-score internally)
    private val inputBuffer: ByteBuffer =
        ByteBuffer.allocateDirect(1 * INPUT_HEIGHT * INPUT_WIDTH * INPUT_CHANNELS * 4)
            .order(ByteOrder.nativeOrder())

    private val pixelCache = IntArray(INPUT_WIDTH * INPUT_HEIGHT)

    fun availableBundledModels(): List<BundledGrainModel> {
        val assetList = try {
            context.assets.list("")?.toSet() ?: emptySet()
        } catch (_: Exception) {
            emptySet()
        }
        val present = BUNDLED_MODELS.filter { m ->
            if (m.isAdaptiveLoop) {
                assetList.contains(PRELUDE_ASSET) && assetList.contains(STEP_ASSET) && assetList.contains(CODA_ASSET)
            } else {
                assetList.contains(m.assetFileName)
            }
        }
        return if (present.isNotEmpty()) present else BUNDLED_MODELS
    }

    @Synchronized
    fun setAcceleratorMode(mode: AcceleratorMode) {
        if (acceleratorMode == mode) return
        close()
        acceleratorMode = mode
    }

    @Synchronized
    fun selectModel(model: BundledGrainModel): Boolean {
        activeModel = model
        return if (model.isAdaptiveLoop) {
            ensureAdaptiveInterpreters()
        } else {
            getOrCreateInterpreter(model.id, model.assetFileName) != null
        }
    }

    @Synchronized
    private fun createInterpreterForAsset(cacheKey: String, assetName: String): Interpreter? {
        interpreters[cacheKey]?.let { return it }
        val mapped: MappedByteBuffer = try {
            loadMappedAsset(assetName)
        } catch (e: Exception) {
            Log.e(TAG, "Missing asset $assetName: ${e.message}")
            return null
        }

        if (acceleratorMode == AcceleratorMode.GPU_WITH_FALLBACK) {
            try {
                val delegate = GpuDelegate()
                val opts = Interpreter.Options().apply { addDelegate(delegate) }
                val interp = Interpreter(mapped, opts)
                interpreters[cacheKey] = interp
                gpuDelegates[cacheKey] = delegate
                activeAccelerator = "GPU Delegate (Mali)"
                Log.i(TAG, "Loaded $assetName on GPU Delegate")
                return interp
            } catch (gpuEx: Throwable) {
                Log.w(TAG, "GPU Delegate unsupported for $assetName, falling back to XNNPACK CPU: ${gpuEx.message}")
            }
        }

        return try {
            val opts = Interpreter.Options().apply {
                setNumThreads(4)
                setUseXNNPACK(true)
            }
            val interp = Interpreter(mapped, opts)
            interpreters[cacheKey] = interp
            activeAccelerator = "CPU (XNNPACK 4T)"
            Log.i(TAG, "Loaded $assetName on CPU XNNPACK 4T")
            interp
        } catch (e: Exception) {
            Log.e(TAG, "Failed to init $assetName: ${e.message}", e)
            null
        }
    }

    private fun getOrCreateInterpreter(id: String, assetName: String): Interpreter? =
        createInterpreterForAsset(id, assetName)

    private fun ensureAdaptiveInterpreters(): Boolean {
        if (preludeInterp == null) preludeInterp = createInterpreterForAsset("__loop_prelude", PRELUDE_ASSET)
        if (stepInterp == null) stepInterp = createInterpreterForAsset("__loop_step", STEP_ASSET)
        if (codaInterp == null) codaInterp = createInterpreterForAsset("__loop_coda", CODA_ASSET)
        return preludeInterp != null && stepInterp != null && codaInterp != null
    }

    private fun loadMappedAsset(assetName: String): MappedByteBuffer {
        val afd = context.assets.openFd(assetName)
        val inputStream = FileInputStream(afd.fileDescriptor)
        return inputStream.channel.map(FileChannel.MapMode.READ_ONLY, afd.startOffset, afd.declaredLength)
    }

    fun extractTileBitmap(source: Bitmap): Bitmap {
        val srcW = source.width
        val srcH = source.height
        val targetAspect = INPUT_WIDTH.toFloat() / INPUT_HEIGHT.toFloat()
        val currentAspect = srcW.toFloat() / srcH.toFloat()

        val cropW: Int
        val cropH: Int
        if (currentAspect > targetAspect) {
            cropH = srcH
            cropW = (srcH * targetAspect).toInt().coerceAtLeast(1)
        } else {
            cropW = srcW
            cropH = (srcW / targetAspect).toInt().coerceAtLeast(1)
        }
        val x0 = ((srcW - cropW) / 2).coerceAtLeast(0)
        val y0 = ((srcH - cropH) / 2).coerceAtLeast(0)
        val cropped = Bitmap.createBitmap(source, x0, y0, cropW, cropH)
        return Bitmap.createScaledBitmap(cropped, INPUT_WIDTH, INPUT_HEIGHT, true)
    }

    private fun fillInputBuffer(tile200x500: Bitmap) {
        val scaled = if (tile200x500.width == INPUT_WIDTH && tile200x500.height == INPUT_HEIGHT) {
            tile200x500
        } else {
            Bitmap.createScaledBitmap(tile200x500, INPUT_WIDTH, INPUT_HEIGHT, true)
        }
        scaled.getPixels(pixelCache, 0, INPUT_WIDTH, 0, 0, INPUT_WIDTH, INPUT_HEIGHT)
        inputBuffer.rewind()
        val floatBuf = inputBuffer.asFloatBuffer()
        for (i in pixelCache.indices) {
            val px = pixelCache[i]
            floatBuf.put(((px shr 16) and 0xFF) / 255.0f)
            floatBuf.put(((px shr 8) and 0xFF) / 255.0f)
            floatBuf.put((px and 0xFF) / 255.0f)
        }
        inputBuffer.rewind()
    }

    private fun allocateOutputMap(interp: Interpreter): MutableMap<Int, Any> {
        val outputs = mutableMapOf<Int, Any>()
        for (i in 0 until interp.outputTensorCount) {
            val shape = interp.getOutputTensor(i).shape()
            outputs[i] = when {
                shape.contentEquals(intArrayOf(1, 21)) -> Array(1) { FloatArray(21) }
                shape.contentEquals(intArrayOf(1, 1)) -> Array(1) { FloatArray(1) }
                shape.size == 3 -> Array(shape[0]) { Array(shape[1]) { FloatArray(shape[2]) } }
                shape.size == 4 -> Array(shape[0]) { Array(shape[1]) { Array(shape[2]) { FloatArray(shape[3]) } } }
                else -> FloatArray(shape.fold(1) { a, b -> a * b })
            }
        }
        return outputs
    }

    @Suppress("UNCHECKED_CAST")
    private fun extractPdfAndDm(interp: Interpreter, outputs: Map<Int, Any>): Pair<FloatArray, Float?> {
        var pdf: FloatArray? = null
        var dm: Float? = null
        for (i in 0 until interp.outputTensorCount) {
            val shape = interp.getOutputTensor(i).shape()
            val obj = outputs[i] ?: continue
            if (shape.contentEquals(intArrayOf(1, 21))) {
                pdf = (obj as Array<FloatArray>)[0]
            } else if (shape.contentEquals(intArrayOf(1, 1))) {
                dm = (obj as Array<FloatArray>)[0][0]
            }
        }
        return (pdf ?: FloatArray(21) { 1f / 21f }) to dm
    }

    @Synchronized
    fun runInference(
        bitmap: Bitmap,
        model: BundledGrainModel = activeModel,
        gsdScaleFactor: Float = 1.0f,
        loopBudgetMode: LoopBudgetMode = LoopBudgetMode.AUTO_EARLY_EXIT
    ): GradationMetrics? {
        if (model.isAdaptiveLoop) {
            return runAdaptiveLoopInference(bitmap, model, gsdScaleFactor, loopBudgetMode)
        }
        val interp = getOrCreateInterpreter(model.id, model.assetFileName) ?: return null
        val tile = if (bitmap.width == INPUT_WIDTH && bitmap.height == INPUT_HEIGHT) bitmap else extractTileBitmap(bitmap)
        fillInputBuffer(tile)

        val outputs = allocateOutputMap(interp)
        val t0 = SystemClock.elapsedRealtime()
        interp.runForMultipleInputsOutputs(arrayOf<Any>(inputBuffer), outputs)
        val dt = SystemClock.elapsedRealtime() - t0

        val (pdf21, dmDirect) = extractPdfAndDm(interp, outputs)
        // Extract per-step progression if static T=4 model also emitted [1, 4, 21] & [1, 4, 1]
        var stepEnts: FloatArray? = null
        var stepDms: FloatArray? = null
        for (i in 0 until interp.outputTensorCount) {
            val sh = interp.getOutputTensor(i).shape()
            if (sh.contentEquals(intArrayOf(1, 4, 21))) {
                @Suppress("UNCHECKED_CAST")
                val arr = (outputs[i] as Array<Array<FloatArray>>)[0]
                stepEnts = FloatArray(arr.size) { t -> GradationAnalytics.computeShannonEntropy(arr[t]) }
            } else if (sh.contentEquals(intArrayOf(1, 4, 1))) {
                @Suppress("UNCHECKED_CAST")
                val arr = (outputs[i] as Array<Array<FloatArray>>)[0]
                stepDms = FloatArray(arr.size) { t -> arr[t][0] * gsdScaleFactor }
            }
        }

        return GradationAnalytics.analyzeFromPdf21(
            modelId = model.id,
            modelTitle = model.shortTitle,
            rawPdf21 = pdf21,
            gsdScaleFactor = gsdScaleFactor,
            inferenceTimeMs = dt,
            isFullDistribution = true,
            rawDirectDmCm = dmDirect,
            exitStep = if (stepEnts != null) stepEnts.size else null,
            maxSteps = if (stepEnts != null) stepEnts.size else null,
            stepEntropies = stepEnts,
            stepDmDirectCm = stepDms
        )
    }

    @Synchronized
    fun runAdaptiveLoopInference(
        bitmap: Bitmap,
        model: BundledGrainModel,
        gsdScaleFactor: Float = 1.0f,
        budgetMode: LoopBudgetMode = LoopBudgetMode.AUTO_EARLY_EXIT
    ): GradationMetrics? {
        if (!ensureAdaptiveInterpreters()) return null
        val pInt = preludeInterp!!
        val sInt = stepInterp!!
        val cInt = codaInterp!!

        val tile = if (bitmap.width == INPUT_WIDTH && bitmap.height == INPUT_HEIGHT) bitmap else extractTileBitmap(bitmap)
        fillInputBuffer(tile)

        val tStart = SystemClock.elapsedRealtime()

        // 1. Prelude pass
        val preludeOuts = allocateOutputMap(pInt)
        pInt.runForMultipleInputsOutputs(arrayOf<Any>(inputBuffer), preludeOuts)
        var ePrelude: Array<Array<Array<FloatArray>>>? = null
        var finePool: Array<Array<Array<FloatArray>>>? = null
        for (i in 0 until pInt.outputTensorCount) {
            val sh = pInt.getOutputTensor(i).shape()
            @Suppress("UNCHECKED_CAST")
            if (sh.contentEquals(intArrayOf(1, MESH_H, MESH_W, LOOP_DIM))) {
                ePrelude = preludeOuts[i] as Array<Array<Array<FloatArray>>>
            } else if (sh.contentEquals(intArrayOf(1, 1, 1, FINE_DIM))) {
                finePool = preludeOuts[i] as Array<Array<Array<FloatArray>>>
            }
        }
        val eP = ePrelude ?: return null
        val fP = finePool ?: return null

        // 2. Recurrent loop h_0 = e_prelude -> T_max with Predictive-Crystallization early exit
        var hCurr = deepCopy4D(eP)
        val stepEntList = mutableListOf<Float>()
        val stepDmList = mutableListOf<Float>()
        val stepJsdList = mutableListOf<Float>()
        var prevPdf: FloatArray? = null
        var finalPdf = FloatArray(21) { 1f / 21f }
        var finalDm: Float? = null
        var executedSteps = 0

        val maxSteps = budgetMode.maxSteps.coerceIn(1, MAX_LOOP_STEPS)
        for (t in 0 until maxSteps) {
            val stepOh = Array(1) { FloatArray(MAX_LOOP_STEPS).apply { this[t] = 1.0f } }
            val stepInputs = Array<Any>(sInt.inputTensorCount) { idx ->
                val tDet = sInt.getInputTensor(idx)
                val sh = tDet.shape()
                val tName = tDet.name()
                when {
                    sh.last() == MAX_LOOP_STEPS -> stepOh
                    tName.contains("e_prelude") -> eP
                    else -> hCurr
                }
            }
            val stepOutBuf = allocateOutputMap(sInt)
            sInt.runForMultipleInputsOutputs(stepInputs, stepOutBuf)
            @Suppress("UNCHECKED_CAST")
            hCurr = stepOutBuf[0] as Array<Array<Array<FloatArray>>>

            // Coda evaluation at tick t
            val codaInputs = Array<Any>(cInt.inputTensorCount) { idx ->
                val sh = cInt.getInputTensor(idx).shape()
                if (sh.last() == FINE_DIM) fP else hCurr
            }
            val codaOuts = allocateOutputMap(cInt)
            cInt.runForMultipleInputsOutputs(codaInputs, codaOuts)
            val (pdfT, dmT) = extractPdfAndDm(cInt, codaOuts)
            executedSteps = t + 1
            finalPdf = pdfT
            finalDm = dmT

            stepEntList.add(GradationAnalytics.computeShannonEntropy(pdfT))
            dmT?.let { stepDmList.add(max(0.05f, it * gsdScaleFactor)) }

            val jsdDelta = prevPdf?.let { GradationAnalytics.computeJsd(pdfT, it) } ?: Float.NaN
            if (!jsdDelta.isNaN()) {
                stepJsdList.add(jsdDelta)
            }
            prevPdf = pdfT

            val thr = budgetMode.jsdThreshold
            if (thr != null && t >= 1 && jsdDelta < thr) {
                break
            }
        }

        val dt = SystemClock.elapsedRealtime() - tStart
        return GradationAnalytics.analyzeFromPdf21(
            modelId = model.id,
            modelTitle = "${model.shortTitle} (T=$executedSteps)",
            rawPdf21 = finalPdf,
            gsdScaleFactor = gsdScaleFactor,
            inferenceTimeMs = dt,
            isFullDistribution = true,
            rawDirectDmCm = finalDm,
            exitStep = executedSteps,
            maxSteps = maxSteps,
            stepEntropies = stepEntList.toFloatArray(),
            stepDmDirectCm = if (stepDmList.isNotEmpty()) stepDmList.toFloatArray() else null,
            stepJsdDeltas = if (stepJsdList.isNotEmpty()) stepJsdList.toFloatArray() else null
        )
    }

    private fun deepCopy4D(src: Array<Array<Array<FloatArray>>>): Array<Array<Array<FloatArray>>> =
        Array(src.size) { b ->
            Array(src[b].size) { y ->
                Array(src[b][y].size) { x ->
                    src[b][y][x].clone()
                }
            }
        }

    @Synchronized
    fun compareAllBundledModels(
        bitmap: Bitmap,
        gsdScaleFactor: Float = 1.0f,
        loopBudgetMode: LoopBudgetMode = LoopBudgetMode.AUTO_EARLY_EXIT
    ): List<GradationMetrics> {
        val results = mutableListOf<GradationMetrics>()
        val tile = if (bitmap.width == INPUT_WIDTH && bitmap.height == INPUT_HEIGHT) bitmap else extractTileBitmap(bitmap)
        for (m in availableBundledModels()) {
            runInference(tile, m, gsdScaleFactor, loopBudgetMode)?.let { results.add(it) }
        }
        return results
    }

    @Synchronized
    fun close() {
        interpreters.values.forEach {
            try {
                it.close()
            } catch (_: Exception) {
            }
        }
        gpuDelegates.values.forEach {
            try {
                it.close()
            } catch (_: Throwable) {
            }
        }
        interpreters.clear()
        gpuDelegates.clear()
        preludeInterp = null
        stepInterp = null
        codaInterp = null
    }
}
