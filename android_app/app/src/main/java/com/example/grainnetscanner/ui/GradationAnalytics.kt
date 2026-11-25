package com.example.grainnetscanner.ui

import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sqrt

enum class LoopBudgetMode(val label: String, val maxSteps: Int, val jsdThreshold: Float?) {
    FAST_T1("Fast (T=1)", 1, null),
    BALANCED_T2("Balanced (T=2)", 2, null),
    AUTO_EARLY_EXIT("Auto Exit (T<=6)", 6, 0.002f),
    MAX_T6("Max Depth (T=6)", 6, null),
}

/**
 * Complete soil & fluvial gravel-bed gradation result for a 500x200 tile (1.25 m x 0.50 m at 0.25 cm/px).
 */
data class GradationMetrics(
    val modelId: String,
    val modelTitle: String,
    val isFullDistribution: Boolean,
    val pdf21: FloatArray,               // 21-bin probability density (sums to 1.0)
    val cdf22: FloatArray,               // 22-point cumulative fraction passing [0.0 .. 1.0]
    val dmDirectCm: Float?,              // End-to-end neural regression dm (cm, scaled by GSD)
    val dmFehrCm: Float,                 // Fehr (1987) mean grain diameter (cm)
    val dmSimpleCm: Float,               // Volume-weighted mean diameter without Fuller blend (cm)
    val d10Cm: Float,                    // 10% finer sieve diameter (cm)
    val d16Cm: Float,                    // 16% finer sieve diameter (cm)
    val d30Cm: Float,                    // 30% finer sieve diameter (cm)
    val d50Cm: Float,                    // Median sieve diameter D50 (cm)
    val d60Cm: Float,                    // 60% finer sieve diameter (cm)
    val d65Cm: Float,                    // 65% finer sieve diameter (cm)
    val d84Cm: Float,                    // 84% finer sieve diameter (cm)
    val d90Cm: Float,                    // 90% finer sieve diameter (cm)
    val cu: Float,                       // Uniformity coefficient Cu = D60 / D10
    val cc: Float,                       // Curvature coefficient Cc = D30^2 / (D10 * D60)
    val geometricSortingSigmaG: Float,   // Geometric sorting sqrt(D84 / D16)
    val manningStricklerN: Float,        // Strickler (1923) bed roughness n = 0.0417 * (D50_m)^(1/6)
    val uscsCode: String,                // e.g., "GW", "GP", "GW-CB"
    val uscsDescription: String,         // e.g., "Well-Graded Fluvial Gravel (GW)"
    val gsdScaleFactor: Float,           // Physical GSD / Reference GSD (0.25 cm/px)
    val inferenceTimeMs: Long,
    val exitStep: Int? = null,           // LoopGrainViT executed steps (1..6)
    val maxSteps: Int? = null,           // LoopGrainViT configured step budget
    val stepEntropies: FloatArray? = null,
    val stepDmDirectCm: FloatArray? = null,
    val stepJsdDeltas: FloatArray? = null
) {
    val primaryDmCm: Float get() = dmDirectCm ?: dmFehrCm
}

/**
 * Exact Kotlin port of langnico/GRAINet's `helper.py::get_dm` (Fehr 1987 algorithm),
 * `get_dm_simple`, ASTM D2487 / USCS soil gradation percentiles (D10..D90 including D65),
 * open-channel hydraulic roughness (Strickler n & sorting sigma_g), and LoopGrainViT
 * information-theoretic early-exit metrics (Shannon entropy & Jensen-Shannon divergence).
 */
object GradationAnalytics {

    val EDGES_M = doubleArrayOf(
        0.00, 0.01, 0.02, 0.03, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15,
        0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.80, 1.00, 1.20, 1.50, 2.00
    )

    val EDGES_CM = FloatArray(EDGES_M.size) { (EDGES_M[it] * 100.0).toFloat() }

    val BIN_CENTERS_CM = FloatArray(21) { i ->
        ((EDGES_M[i] + EDGES_M[i + 1]) * 50.0).toFloat()
    }

    const val REFERENCE_GSD_CM_PER_PX = 0.25f
    private const val EPS = 1e-7

    fun normalizePdf21(rawPdf21: FloatArray): FloatArray {
        val pdf = FloatArray(21)
        var sum = 0f
        for (i in 0 until 21) {
            val v = max(0f, rawPdf21.getOrElse(i) { 0f })
            pdf[i] = v
            sum += v
        }
        if (sum > 1e-7f) {
            for (i in 0 until 21) pdf[i] /= sum
        } else {
            for (i in 0 until 21) pdf[i] = 1f / 21f
        }
        return pdf
    }

    fun computeShannonEntropy(rawPdf21: FloatArray): Float {
        val p = normalizePdf21(rawPdf21)
        var h = 0.0
        for (v in p) {
            val pv = max(v.toDouble(), EPS)
            h -= pv * ln(pv)
        }
        return h.toFloat()
    }

    fun computeJsd(pRaw: FloatArray, qRaw: FloatArray): Float {
        val p = normalizePdf21(pRaw)
        val q = normalizePdf21(qRaw)
        var jsd = 0.0
        for (i in 0 until 21) {
            val pi = max(p[i].toDouble(), EPS)
            val qi = max(q[i].toDouble(), EPS)
            val m = 0.5 * (pi + qi)
            jsd += 0.5 * pi * ln(pi / m) + 0.5 * qi * ln(qi / m)
        }
        return max(0.0, jsd).toFloat()
    }

    /**
     * Exact port of `helper.py::get_dm` — Fehr (1987) mean grain diameter (in cm).
     */
    fun computeFehrDmCm(pdf21: FloatArray, volumeWeighted: Boolean = false): Float {
        val anz = EDGES_M.size
        val deltaQi = DoubleArray(anz)
        if (pdf21.size == 21) {
            deltaQi[0] = 0.0
            for (i in 0 until 21) deltaQi[i + 1] = max(0.0, pdf21[i].toDouble())
        } else {
            for (i in 0 until min(anz, pdf21.size)) deltaQi[i] = max(0.0, pdf21[i].toDouble())
        }

        val dmi = DoubleArray(anz)
        for (d in 0 until anz) {
            dmi[d] = if (d == 0) EDGES_M[0] / 2.0 else (EDGES_M[d] + EDGES_M[d - 1]) / 2.0
        }

        val deltaPi = DoubleArray(anz)
        if (!volumeWeighted) {
            var sumSq = 0.0
            for (d in 0 until anz) {
                deltaPi[d] = deltaQi[d] * dmi[d] * dmi[d]
                sumSq += deltaPi[d]
            }
            val denom = max(sumSq, 1e-12)
            for (d in 0 until anz) deltaPi[d] /= denom
        } else {
            var sum = 0.0
            for (d in 0 until anz) sum += deltaQi[d]
            val denom = max(sum, 1e-12)
            for (d in 0 until anz) deltaPi[d] = deltaQi[d] / denom
        }

        val pi = DoubleArray(anz)
        for (d in 1 until anz) pi[d] = pi[d - 1] + deltaPi[d]

        val piC = DoubleArray(anz)
        for (d in 1 until anz) piC[d] = 0.25 + 0.75 * pi[d]

        var diffVg = 100.0
        var relInd = 0
        for (d in 1 until anz - 1) {
            val denom = EDGES_M[d] / max(piC[d] * piC[d], 1e-12)
            val pFu1 = sqrt(EDGES_M[d + 1] / max(denom, 1e-12))
            val diffP = abs(piC[d] - pFu1)
            if (piC[d] > 0.0 && piC[d] < 0.99999999999999 && diffP < diffVg) {
                relInd = d
                diffVg = diffP
            }
        }
        relInd = relInd.coerceIn(2, 7)

        val piFu = DoubleArray(anz)
        val denomRel = EDGES_M[relInd - 1] / max(piC[relInd - 1] * piC[relInd - 1], 1e-12)
        for (d in 0 until anz) piFu[d] = sqrt(EDGES_M[d] / max(denomRel, 1e-12))

        val piRel = DoubleArray(anz) { d -> if (d < relInd) piFu[d] else piC[d] }

        var dmMeters = 0.0
        for (d in 0 until anz - 1) {
            val deltaPiRel = if (d == 0) piRel[0] else (piRel[d] - piRel[d - 1])
            dmMeters += deltaPiRel * dmi[d]
        }
        return (dmMeters * 100.0).toFloat()
    }

    fun computeSimpleDmCm(pdf21: FloatArray): Float {
        val anz = EDGES_M.size
        val deltaQi = DoubleArray(anz)
        for (i in 0 until min(21, pdf21.size)) deltaQi[i + 1] = max(0.0, pdf21[i].toDouble())
        var sumWeighted = 0.0
        val weighted = DoubleArray(anz)
        val dmi = DoubleArray(anz)
        for (d in 1 until anz) {
            dmi[d] = (EDGES_M[d] + EDGES_M[d - 1]) / 2.0
            weighted[d] = deltaQi[d] * dmi[d] * dmi[d]
            sumWeighted += weighted[d]
        }
        val denom = max(sumWeighted, 1e-12)
        var dmM = 0.0
        for (d in 1 until anz) dmM += (weighted[d] / denom) * dmi[d]
        return (dmM * 100.0).toFloat()
    }

    fun interpolatePercentileCm(cdf22: FloatArray, fractionPassing: Float, scaleFactor: Float = 1.0f): Float {
        val p = fractionPassing.coerceIn(0.001f, 0.999f)
        var idx = 0
        for (i in 0 until cdf22.size - 1) {
            if (cdf22[i + 1] >= p) {
                idx = i
                break
            }
            idx = i
        }
        val c0 = cdf22[idx]
        val c1 = cdf22[idx + 1]
        val e0 = EDGES_CM[idx] * scaleFactor
        val e1 = EDGES_CM[idx + 1] * scaleFactor
        if (c1 - c0 < 1e-7f) return max(e0, 0.05f)
        val t = ((p - c0) / (c1 - c0)).coerceIn(0f, 1f)
        val d = if (e0 > 0.05f && e1 > e0) {
            exp(ln(e0.toDouble()) + t.toDouble() * (ln(e1.toDouble()) - ln(e0.toDouble()))).toFloat()
        } else {
            e0 + t * (e1 - e0)
        }
        return max(d, 0.05f)
    }

    fun analyzeFromPdf21(
        modelId: String,
        modelTitle: String,
        rawPdf21: FloatArray,
        gsdScaleFactor: Float = 1.0f,
        inferenceTimeMs: Long = 0L,
        isFullDistribution: Boolean = true,
        rawDirectDmCm: Float? = null,
        exitStep: Int? = null,
        maxSteps: Int? = null,
        stepEntropies: FloatArray? = null,
        stepDmDirectCm: FloatArray? = null,
        stepJsdDeltas: FloatArray? = null
    ): GradationMetrics {
        val scale = gsdScaleFactor.coerceIn(0.1f, 10.0f)
        val pdf = normalizePdf21(rawPdf21)

        val cdf22 = FloatArray(22)
        var acc = 0f
        cdf22[0] = 0f
        for (i in 0 until 21) {
            acc += pdf[i]
            cdf22[i + 1] = min(1.0f, acc)
        }
        cdf22[21] = 1.0f

        val dmDirectScaled = rawDirectDmCm?.let { max(0.05f, it * scale) }
        val dmFehr = computeFehrDmCm(pdf) * scale
        val dmSimple = computeSimpleDmCm(pdf) * scale

        val d10 = interpolatePercentileCm(cdf22, 0.10f, scale)
        val d16 = max(d10, interpolatePercentileCm(cdf22, 0.16f, scale))
        val d30 = max(d16, interpolatePercentileCm(cdf22, 0.30f, scale))
        val d50 = max(d30, interpolatePercentileCm(cdf22, 0.50f, scale))
        val d60 = max(d50, interpolatePercentileCm(cdf22, 0.60f, scale))
        val d65 = max(d60, interpolatePercentileCm(cdf22, 0.65f, scale))
        val d84 = max(d65, interpolatePercentileCm(cdf22, 0.84f, scale))
        val d90 = max(d84, interpolatePercentileCm(cdf22, 0.90f, scale))

        val cu = d60 / max(d10, 0.05f)
        val cc = (d30 * d30) / max(d10 * d60, 0.0025f)
        val sigmaG = sqrt((d84 / max(d16, 0.05f)).toDouble()).toFloat()
        val d50Meters = max(d50 / 100.0, 0.0005)
        val manningN = (0.0417 * d50Meters.pow(1.0 / 6.0)).toFloat()

        val (uscsCode, uscsDesc) = classifyUscs(d50, cu, cc)

        return GradationMetrics(
            modelId = modelId,
            modelTitle = modelTitle,
            isFullDistribution = isFullDistribution,
            pdf21 = pdf,
            cdf22 = cdf22,
            dmDirectCm = dmDirectScaled,
            dmFehrCm = dmFehr,
            dmSimpleCm = dmSimple,
            d10Cm = d10,
            d16Cm = d16,
            d30Cm = d30,
            d50Cm = d50,
            d60Cm = d60,
            d65Cm = d65,
            d84Cm = d84,
            d90Cm = d90,
            cu = cu,
            cc = cc,
            geometricSortingSigmaG = sigmaG,
            manningStricklerN = manningN,
            uscsCode = uscsCode,
            uscsDescription = uscsDesc,
            gsdScaleFactor = scale,
            inferenceTimeMs = inferenceTimeMs,
            exitStep = exitStep,
            maxSteps = maxSteps,
            stepEntropies = stepEntropies,
            stepDmDirectCm = stepDmDirectCm,
            stepJsdDeltas = stepJsdDeltas
        )
    }

    private fun classifyUscs(d50Cm: Float, cu: Float, cc: Float): Pair<String, String> {
        val wellGradedGravel = cu >= 4.0f && cc in 1.0f..3.0f
        val wellGradedSand = cu >= 6.0f && cc in 1.0f..3.0f
        return when {
            d50Cm >= 25.6f -> "CB" to "Boulder / Coarse Cobble Bed (D50 >= 25.6 cm)"
            d50Cm >= 6.4f -> if (wellGradedGravel) {
                "GW-CB" to "Well-Graded Cobble-Gravel Bar (GW)"
            } else {
                "GP-CB" to "Poorly-Graded Cobble-Gravel Bar (GP)"
            }
            d50Cm >= 0.475f -> if (wellGradedGravel) {
                "GW" to "Well-Graded Fluvial Gravel (GW)"
            } else {
                "GP" to "Poorly-Graded Fluvial Gravel (GP)"
            }
            else -> if (wellGradedSand) {
                "SW" to "Well-Graded Sand / Fine Gravel (SW)"
            } else {
                "SP" to "Poorly-Graded Sand / Fine Gravel (SP)"
            }
        }
    }
}
