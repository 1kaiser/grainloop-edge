package com.example.grainnetscanner.ui

import android.graphics.Paint
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.unit.dp
import kotlin.math.abs
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min

fun modelAccentColor(modelId: String): Color = when (modelId) {
    "loop_grain_vit_adaptive" -> Color(0xFF8B5CF6)
    "loop_grain_vit_static" -> Color(0xFFA855F7)
    "mesh_graphormer" -> Color(0xFF3B82F6)
    "graphgps_vig" -> Color(0xFFEC4899)
    "mobilenetv3_aspp" -> Color(0xFF10B981)
    "convnext_nano" -> Color(0xFF06B6D4)
    "fcn_resnet" -> Color(0xFFF59E0B)
    else -> Color(0xFF94A3B8)
}

@Composable
fun SieveGradationCurveChart(
    primaryMetrics: GradationMetrics,
    comparisonList: List<GradationMetrics> = emptyList(),
    groundTruthCdf22: FloatArray? = null,
    groundTruthDmCm: Float? = null,
    modifier: Modifier = Modifier
) {
    val edgesCm = GradationAnalytics.EDGES_CM
    val scale = primaryMetrics.gsdScaleFactor
    var inspectedSieveIdx by remember { mutableIntStateOf(-1) }

    Box(
        modifier = modifier
            .fillMaxWidth()
            .height(228.dp)
            .background(Color(0xFF0B1120), RoundedCornerShape(12.dp))
            .border(1.dp, Color(0xFF334155), RoundedCornerShape(12.dp))
            .padding(6.dp)
    ) {
        Canvas(
            modifier = Modifier
                .fillMaxWidth()
                .height(216.dp)
                .pointerInput(scale) {
                    detectTapGestures { tapOffset ->
                        val leftPad = 42.dp.toPx()
                        val rightPad = 14.dp.toPx()
                        val plotW = (size.width - leftPad - rightPad).coerceAtLeast(10f)
                        val minD = 0.8f * scale
                        val maxD = 200.0f * scale
                        val lnMin = ln(minD.toDouble()).toFloat()
                        val lnMax = ln(maxD.toDouble()).toFloat()

                        var bestIdx = -1
                        var bestDist = Float.MAX_VALUE
                        for (i in 1 until 22) {
                            val dCm = (edgesCm[i] * scale).coerceIn(minD, maxD)
                            val t = (ln(dCm.toDouble()).toFloat() - lnMin) / max(lnMax - lnMin, 1e-5f)
                            val px = leftPad + t * plotW
                            val dist = abs(tapOffset.x - px)
                            if (dist < bestDist) {
                                bestDist = dist
                                bestIdx = i
                            }
                        }
                        inspectedSieveIdx = if (inspectedSieveIdx == bestIdx) -1 else bestIdx
                    }
                }
        ) {
            val leftPad = 42.dp.toPx()
            val rightPad = 14.dp.toPx()
            val topPad = 22.dp.toPx()
            val bottomPad = 26.dp.toPx()

            val plotW = (size.width - leftPad - rightPad).coerceAtLeast(10f)
            val plotH = (size.height - topPad - bottomPad).coerceAtLeast(10f)

            val minD = 0.8f * scale
            val maxD = 200.0f * scale
            val lnMin = ln(minD.toDouble()).toFloat()
            val lnMax = ln(maxD.toDouble()).toFloat()

            fun xForDiam(dCm: Float): Float {
                val clamped = dCm.coerceIn(minD, maxD)
                val t = (ln(clamped.toDouble()).toFloat() - lnMin) / max(lnMax - lnMin, 1e-5f)
                return leftPad + t * plotW
            }

            fun yForPct(pct0to1: Float): Float = topPad + (1f - pct0to1.coerceIn(0f, 1f)) * plotH

            val labelPaint = Paint().apply {
                color = android.graphics.Color.parseColor("#94A3B8")
                textSize = 9.5.dp.toPx()
                isAntiAlias = true
            }
            val badgePaint = Paint().apply {
                color = android.graphics.Color.parseColor("#F8FAFC")
                textSize = 9.5.dp.toPx()
                isFakeBoldText = true
                isAntiAlias = true
            }

            for (ht in floatArrayOf(0.0f, 0.10f, 0.30f, 0.50f, 0.65f, 0.84f, 1.0f)) {
                val y = yForPct(ht)
                drawLine(Color(0xFF1E293B), Offset(leftPad, y), Offset(leftPad + plotW, y), 1.dp.toPx())
                drawContext.canvas.nativeCanvas.drawText("${(ht * 100).toInt()}%", 4.dp.toPx(), y + 3.dp.toPx(), labelPaint)
            }

            for (vt in floatArrayOf(1f, 2f, 5f, 10f, 20f, 50f, 100f, 200f)) {
                val scaledVt = vt * scale
                val x = xForDiam(scaledVt)
                drawLine(Color(0xFF1E293B), Offset(x, topPad), Offset(x, topPad + plotH), 1.dp.toPx())
                val lbl = if (scaledVt < 10f) String.format("%.1f", scaledVt) else "${scaledVt.toInt()}"
                drawContext.canvas.nativeCanvas.drawText(lbl, x - 8.dp.toPx(), topPad + plotH + 15.dp.toPx(), labelPaint)
            }

            if (groundTruthCdf22 != null && groundTruthCdf22.size >= 22) {
                val gtPath = Path()
                for (i in 1 until 22) {
                    val px = xForDiam(edgesCm[i] * scale)
                    val py = yForPct(groundTruthCdf22[i])
                    if (i == 1) gtPath.moveTo(px, py) else gtPath.lineTo(px, py)
                }
                drawPath(
                    path = gtPath,
                    color = Color(0xFFFBBF24),
                    style = Stroke(2.5.dp.toPx(), cap = StrokeCap.Round, pathEffect = PathEffect.dashPathEffect(floatArrayOf(10f, 6f), 0f))
                )
            }

            val curvesToDraw = if (comparisonList.size > 1) comparisonList else listOf(primaryMetrics)
            for (m in curvesToDraw) {
                val path = Path()
                for (i in 1 until min(22, m.cdf22.size)) {
                    val px = xForDiam(edgesCm[i] * m.gsdScaleFactor)
                    val py = yForPct(m.cdf22[i])
                    if (i == 1) path.moveTo(px, py) else path.lineTo(px, py)
                }
                val isPrimary = m.modelId == primaryMetrics.modelId
                val col = modelAccentColor(m.modelId)
                drawPath(
                    path = path,
                    color = if (isPrimary) col else col.copy(alpha = 0.55f),
                    style = Stroke(width = if (isPrimary) 3.0.dp.toPx() else 1.7.dp.toPx(), cap = StrokeCap.Round)
                )
            }

            val markers = listOf(
                Triple("D10", primaryMetrics.d10Cm, 0.10f to Color(0xFF38BDF8)),
                Triple("D50", primaryMetrics.d50Cm, 0.50f to Color(0xFF10B981)),
                Triple("D65", primaryMetrics.d65Cm, 0.65f to Color(0xFFA78BFA)),
                Triple("D84", primaryMetrics.d84Cm, 0.84f to Color(0xFFFBBF24))
            )
            for ((tag, dVal, pair) in markers) {
                val (pct, mCol) = pair
                val mx = xForDiam(dVal)
                val my = yForPct(pct)
                drawCircle(color = mCol, radius = 3.8.dp.toPx(), center = Offset(mx, my))
                drawContext.canvas.nativeCanvas.drawText(
                    "$tag=${String.format("%.1f", dVal)}",
                    (mx + 4.dp.toPx()).coerceAtMost(leftPad + plotW - 46.dp.toPx()),
                    (my - 4.dp.toPx()).coerceAtLeast(topPad + 10.dp.toPx()),
                    badgePaint
                )
            }

            val dmX = xForDiam(primaryMetrics.primaryDmCm)
            drawLine(
                color = Color(0xFF34D399),
                start = Offset(dmX, topPad),
                end = Offset(dmX, topPad + plotH),
                strokeWidth = 1.6.dp.toPx(),
                pathEffect = PathEffect.dashPathEffect(floatArrayOf(6f, 6f), 0f)
            )

            if (inspectedSieveIdx in 1..21) {
                val sieveCm = edgesCm[inspectedSieveIdx] * scale
                val cx = xForDiam(sieveCm)
                drawLine(Color(0xFF38BDF8), Offset(cx, topPad), Offset(cx, topPad + plotH), 1.8.dp.toPx())
                drawCircle(Color(0xFF38BDF8), 4.5.dp.toPx(), Offset(cx, yForPct(primaryMetrics.cdf22[inspectedSieveIdx])))
                val summaryText = buildString {
                    append("Sieve ${String.format("%.1f", sieveCm)}cm: ")
                    append("${String.format("%.1f", primaryMetrics.cdf22[inspectedSieveIdx] * 100f)}%")
                    if (groundTruthCdf22 != null) {
                        append(" | GT=${String.format("%.1f", groundTruthCdf22[inspectedSieveIdx] * 100f)}%")
                    }
                }
                drawContext.canvas.nativeCanvas.drawText(summaryText, leftPad + 4.dp.toPx(), topPad - 6.dp.toPx(), badgePaint)
            } else {
                val dmStr = "Direct dm=${String.format("%.2f", primaryMetrics.primaryDmCm)}cm (Fehr ${String.format("%.2f", primaryMetrics.dmFehrCm)}cm)"
                val fullLbl = if (groundTruthDmCm != null) "$dmStr | GT=${String.format("%.2f", groundTruthDmCm)}cm" else "$dmStr • Tap sieve"
                drawContext.canvas.nativeCanvas.drawText(fullLbl, leftPad + 4.dp.toPx(), topPad - 6.dp.toPx(), badgePaint)
            }
        }
    }
}

@Composable
fun GrainPdfHistogramChart(
    metrics: GradationMetrics,
    comparisonList: List<GradationMetrics> = emptyList(),
    groundTruthPdf21: FloatArray? = null,
    modifier: Modifier = Modifier
) {
    Box(
        modifier = modifier
            .fillMaxWidth()
            .height(118.dp)
            .background(Color(0xFF0B1120), RoundedCornerShape(12.dp))
            .border(1.dp, Color(0xFF334155), RoundedCornerShape(12.dp))
            .padding(6.dp)
    ) {
        Canvas(modifier = Modifier.fillMaxWidth().height(106.dp)) {
            val leftPad = 28.dp.toPx()
            val rightPad = 8.dp.toPx()
            val topPad = 16.dp.toPx()
            val bottomPad = 18.dp.toPx()
            val plotW = (size.width - leftPad - rightPad).coerceAtLeast(10f)
            val plotH = (size.height - topPad - bottomPad).coerceAtLeast(10f)

            var maxVal = 0.15f
            for (v in metrics.pdf21) if (v > maxVal) maxVal = v
            if (groundTruthPdf21 != null) for (v in groundTruthPdf21) if (v > maxVal) maxVal = v
            maxVal *= 1.12f

            val nBins = 21
            val slotW = plotW / nBins
            val labelPaint = Paint().apply {
                color = android.graphics.Color.parseColor("#94A3B8")
                textSize = 8.5.dp.toPx()
                isAntiAlias = true
            }
            val secondaryMetrics = comparisonList.firstOrNull { it.modelId != metrics.modelId }
            val c1 = modelAccentColor(metrics.modelId)

            for (i in 0 until nBins) {
                val x0 = leftPad + i * slotW
                if (groundTruthPdf21 != null && i < groundTruthPdf21.size) {
                    val gtH = (groundTruthPdf21[i] / maxVal).coerceIn(0f, 1f) * plotH
                    drawRect(Color(0xFFFBBF24).copy(alpha = 0.25f), Offset(x0 + 1f, topPad + plotH - gtH), Size((slotW - 2f).coerceAtLeast(2f), gtH))
                }
                if (secondaryMetrics != null) {
                    val halfW = ((slotW - 3f) / 2f).coerceAtLeast(1.2f)
                    val h1 = (metrics.pdf21.getOrElse(i) { 0f } / maxVal).coerceIn(0f, 1f) * plotH
                    val h2 = (secondaryMetrics.pdf21.getOrElse(i) { 0f } / maxVal).coerceIn(0f, 1f) * plotH
                    drawRect(c1, Offset(x0 + 1.5f, topPad + plotH - h1), Size(halfW, h1))
                    drawRect(modelAccentColor(secondaryMetrics.modelId).copy(alpha = 0.78f), Offset(x0 + 1.5f + halfW, topPad + plotH - h2), Size(halfW, h2))
                } else {
                    val h = (metrics.pdf21.getOrElse(i) { 0f } / maxVal).coerceIn(0f, 1f) * plotH
                    drawRect(c1, Offset(x0 + 2f, topPad + plotH - h), Size((slotW - 4f).coerceAtLeast(1.5f), h))
                }
                if (i % 4 == 0 || i == 20) {
                    val edgeCm = GradationAnalytics.EDGES_CM[i + 1] * metrics.gsdScaleFactor
                    val lbl = if (edgeCm < 10f) String.format("%.0f", edgeCm) else "${edgeCm.toInt()}"
                    drawContext.canvas.nativeCanvas.drawText(lbl, x0, topPad + plotH + 12.dp.toPx(), labelPaint)
                }
            }
            drawContext.canvas.nativeCanvas.drawText(
                "21-Bin Sieve PDF (${metrics.modelTitle}, Gold = GT)",
                leftPad + 4.dp.toPx(),
                topPad - 4.dp.toPx(),
                labelPaint
            )
        }
    }
}

/**
 * Renders LoopGrainViT's per-tick predictive crystallization (Shannon entropy & Direct dm trajectory).
 */
@Composable
fun LoopCrystallizationChart(
    entropies: FloatArray,
    stepDmsCm: FloatArray?,
    exitStep: Int,
    modifier: Modifier = Modifier
) {
    if (entropies.isEmpty()) return
    Box(
        modifier = modifier
            .fillMaxWidth()
            .height(92.dp)
            .background(Color(0xFF0B1120), RoundedCornerShape(10.dp))
            .border(1.dp, Color(0xFF4C1D95), RoundedCornerShape(10.dp))
            .padding(6.dp)
    ) {
        Canvas(modifier = Modifier.fillMaxWidth().height(80.dp)) {
            val leftPad = 30.dp.toPx()
            val rightPad = 14.dp.toPx()
            val topPad = 16.dp.toPx()
            val bottomPad = 16.dp.toPx()
            val plotW = (size.width - leftPad - rightPad).coerceAtLeast(10f)
            val plotH = (size.height - topPad - bottomPad).coerceAtLeast(10f)

            val minE = (entropies.minOrNull() ?: 1.0f) * 0.95f
            val maxE = max(minE + 0.1f, (entropies.maxOrNull() ?: 3.0f) * 1.05f)
            val labelPaint = Paint().apply {
                color = android.graphics.Color.parseColor("#CBD5E1")
                textSize = 8.5.dp.toPx()
                isAntiAlias = true
            }

            val path = Path()
            val n = entropies.size
            for (i in 0 until n) {
                val tx = if (n > 1) leftPad + (i.toFloat() / (n - 1).toFloat()) * plotW else leftPad + plotW * 0.5f
                val ty = topPad + (1f - ((entropies[i] - minE) / (maxE - minE)).coerceIn(0f, 1f)) * plotH
                if (i == 0) path.moveTo(tx, ty) else path.lineTo(tx, ty)
            }
            drawPath(path, Color(0xFFEC4899), style = Stroke(2.2.dp.toPx(), cap = StrokeCap.Round))

            for (i in 0 until n) {
                val tx = if (n > 1) leftPad + (i.toFloat() / (n - 1).toFloat()) * plotW else leftPad + plotW * 0.5f
                val ty = topPad + (1f - ((entropies[i] - minE) / (maxE - minE)).coerceIn(0f, 1f)) * plotH
                val isHalted = (i + 1) == exitStep
                drawCircle(
                    color = if (isHalted) Color(0xFF34D399) else Color(0xFFEC4899),
                    radius = if (isHalted) 4.8.dp.toPx() else 3.2.dp.toPx(),
                    center = Offset(tx, ty)
                )
                val dmTxt = stepDmsCm?.getOrNull(i)?.let { " (${String.format("%.1f", it)}cm)" } ?: ""
                drawContext.canvas.nativeCanvas.drawText("t${i + 1}$dmTxt", tx - 10.dp.toPx(), topPad + plotH + 12.dp.toPx(), labelPaint)
            }

            drawContext.canvas.nativeCanvas.drawText(
                "LoopGrainViT Crystallization: Entropy H(t) drops as prediction converges (halted at t=$exitStep)",
                leftPad,
                topPad - 4.dp.toPx(),
                labelPaint
            )
        }
    }
}
