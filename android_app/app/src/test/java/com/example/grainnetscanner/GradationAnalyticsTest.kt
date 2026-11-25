package com.example.grainnetscanner

import com.example.grainnetscanner.ui.GradationAnalytics
import com.example.grainnetscanner.ui.OpticalGsdCalculator
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

class GradationAnalyticsTest {

    @Test
    fun testFehrDmPercentilesAndD65Consistency() {
        val pdf21 = floatArrayOf(
            0.02f, 0.04f, 0.06f, 0.08f, 0.12f, 0.14f, 0.14f, 0.12f, 0.10f, 0.08f,
            0.05f, 0.03f, 0.01f, 0.01f, 0.00f, 0.00f, 0.00f, 0.00f, 0.00f, 0.00f, 0.00f
        )
        val metrics = GradationAnalytics.analyzeFromPdf21(
            modelId = "loop_grain_vit_adaptive",
            modelTitle = "LoopGrainViT-Adaptive",
            rawPdf21 = pdf21,
            gsdScaleFactor = 1.0f,
            inferenceTimeMs = 9L,
            rawDirectDmCm = 6.4f,
            exitStep = 3,
            maxSteps = 6
        )

        assertEquals(1.0f, metrics.pdf21.sum(), 1e-4f)
        assertEquals(0.0f, metrics.cdf22.first(), 1e-5f)
        assertEquals(1.0f, metrics.cdf22.last(), 1e-5f)

        // Strictly non-decreasing sieve percentiles including D65
        assertTrue(metrics.d10Cm <= metrics.d16Cm)
        assertTrue(metrics.d16Cm <= metrics.d30Cm)
        assertTrue(metrics.d30Cm <= metrics.d50Cm)
        assertTrue(metrics.d50Cm <= metrics.d60Cm)
        assertTrue(metrics.d60Cm <= metrics.d65Cm)
        assertTrue(metrics.d65Cm <= metrics.d84Cm)
        assertTrue(metrics.d84Cm <= metrics.d90Cm)
        assertEquals(6.4f, metrics.dmDirectCm!!, 1e-4f)

        // GSD linear scaling check across both Fehr and Direct dm
        val scaledMetrics = GradationAnalytics.analyzeFromPdf21(
            modelId = "loop_grain_vit_adaptive",
            modelTitle = "LoopGrainViT-Adaptive",
            rawPdf21 = pdf21,
            gsdScaleFactor = 2.0f,
            inferenceTimeMs = 9L,
            rawDirectDmCm = 6.4f
        )
        assertTrue(abs(scaledMetrics.dmFehrCm - 2.0f * metrics.dmFehrCm) < 1e-3f)
        assertTrue(abs(scaledMetrics.dmDirectCm!! - 12.8f) < 1e-3f)
        assertTrue(abs(scaledMetrics.d65Cm - 2.0f * metrics.d65Cm) < 1e-3f)
    }

    @Test
    fun testInformationTheoreticEarlyExitAndOpticalGsd() {
        val uniform = FloatArray(21) { 1.0f / 21.0f }
        val peaked = FloatArray(21) { if (it == 5) 0.70f else 0.015f }
        val hUniform = GradationAnalytics.computeShannonEntropy(uniform)
        val hPeaked = GradationAnalytics.computeShannonEntropy(peaked)
        assertTrue("Peaked entropy ($hPeaked) should be lower than uniform ($hUniform)", hPeaked < hUniform)

        // Identical distributions have JSD == 0; distinct distributions have JSD > 0
        assertEquals(0.0f, GradationAnalytics.computeJsd(peaked, peaked), 1e-5f)
        assertTrue(GradationAnalytics.computeJsd(uniform, peaked) > 0.05f)

        // Optical GSD doubles when camera height doubles at 0 deg nadir tilt
        val gsd1m = OpticalGsdCalculator.computeGsdCmPerPx(1.0f, 0f, 6.4f, 4.5f)
        val gsd2m = OpticalGsdCalculator.computeGsdCmPerPx(2.0f, 0f, 6.4f, 4.5f)
        assertEquals(gsd1m * 2.0f, gsd2m, 1e-3f)
    }
}
