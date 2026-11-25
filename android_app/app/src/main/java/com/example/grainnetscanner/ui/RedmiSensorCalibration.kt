package com.example.grainnetscanner.ui

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.sqrt

/**
 * Physical camera & Redmi 13C 5G sensor telemetry snapshot for GSD calibration.
 */
data class RedmiCalibrationState(
    val sensorSourceLabel: String = "Redmi 13C Hybrid (GeoRotVec / Accel)",
    val hasHardwareGyro: Boolean = false,
    val nadirTiltDeg: Float = 0f,
    val focalLengthMm: Float = 4.5f,
    val sensorWidthMm: Float = 6.4f,
    val sensorHeightMm: Float = 4.8f,
    val fovHorizontalDeg: Float = 70.8f,
    val isEstimatedCamera2: Boolean = false
)

/**
 * Ports Redmi 13C 5G gyro-less sensor attitude fusion from `visloc-moge-3dscanner`:
 * prefers `TYPE_GEOMAGNETIC_ROTATION_VECTOR` (`BMI2xy` accel + `MMC5603` mag) or `TYPE_GRAVITY`,
 * falling back cleanly to low-pass `TYPE_ACCELEROMETER`.
 */
class RedmiTiltSensorFusion(
    context: Context,
    private val onTiltUpdated: (nadirTiltDeg: Float, sourceLabel: String, hasGyro: Boolean) -> Unit
) : SensorEventListener {

    private val sensorManager = context.getSystemService(Context.SENSOR_SERVICE) as SensorManager
    private val geoRotSensor: Sensor? = sensorManager.getDefaultSensor(Sensor.TYPE_GEOMAGNETIC_ROTATION_VECTOR)
    private val rotVecSensor: Sensor? = sensorManager.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR)
    private val gravitySensor: Sensor? = sensorManager.getDefaultSensor(Sensor.TYPE_GRAVITY)
    private val accelSensor: Sensor? = sensorManager.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)
    val hasHardwareGyro: Boolean = sensorManager.getDefaultSensor(Sensor.TYPE_GYROSCOPE) != null

    private var smoothedTiltDeg = 0f
    private val lowPassAcc = FloatArray(3)
    private var hasAccInit = false

    val activeSourceLabel: String = when {
        hasHardwareGyro && rotVecSensor != null -> "6-Axis Hardware IMU (RotVec)"
        geoRotSensor != null -> "Redmi 13C GeoRotVec (BMI2xy + MMC5603)"
        gravitySensor != null -> "MTK Virtual Gravity Sensor"
        else -> "Accelerometer Low-Pass Gravity"
    }

    fun start() {
        val active = geoRotSensor ?: rotVecSensor ?: gravitySensor ?: accelSensor
        if (active != null) {
            sensorManager.registerListener(this, active, SensorManager.SENSOR_DELAY_UI)
        }
    }

    fun stop() {
        sensorManager.unregisterListener(this)
    }

    override fun onSensorChanged(event: SensorEvent) {
        val rawTiltDeg = when (event.sensor.type) {
            Sensor.TYPE_GEOMAGNETIC_ROTATION_VECTOR,
            Sensor.TYPE_ROTATION_VECTOR -> {
                val rMat = FloatArray(9)
                SensorManager.getRotationMatrixFromVector(rMat, event.values)
                // Device Z-axis dot World Up is rMat[8]
                val cosTilt = abs(rMat[8]).coerceIn(0f, 1f)
                Math.toDegrees(acos(cosTilt.toDouble())).toFloat()
            }
            Sensor.TYPE_GRAVITY -> {
                val gx = event.values[0]
                val gy = event.values[1]
                val gz = event.values[2]
                val norm = sqrt(gx * gx + gy * gy + gz * gz).coerceAtLeast(1e-3f)
                val cosTilt = (abs(gz) / norm).coerceIn(0f, 1f)
                Math.toDegrees(acos(cosTilt.toDouble())).toFloat()
            }
            else -> {
                val alpha = 0.85f
                if (!hasAccInit) {
                    lowPassAcc[0] = event.values[0]
                    lowPassAcc[1] = event.values[1]
                    lowPassAcc[2] = event.values[2]
                    hasAccInit = true
                } else {
                    lowPassAcc[0] = alpha * lowPassAcc[0] + (1f - alpha) * event.values[0]
                    lowPassAcc[1] = alpha * lowPassAcc[1] + (1f - alpha) * event.values[1]
                    lowPassAcc[2] = alpha * lowPassAcc[2] + (1f - alpha) * event.values[2]
                }
                val norm = sqrt(
                    lowPassAcc[0] * lowPassAcc[0] +
                        lowPassAcc[1] * lowPassAcc[1] +
                        lowPassAcc[2] * lowPassAcc[2]
                ).coerceAtLeast(1e-3f)
                val cosTilt = (abs(lowPassAcc[2]) / norm).coerceIn(0f, 1f)
                Math.toDegrees(acos(cosTilt.toDouble())).toFloat()
            }
        }
        smoothedTiltDeg = 0.80f * smoothedTiltDeg + 0.20f * rawTiltDeg
        onTiltUpdated(smoothedTiltDeg, activeSourceLabel, hasHardwareGyro)
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {}
}

/**
 * Computes exact physical Ground Sampling Distance (GSD in cm/px) from Camera2 intrinsics,
 * camera height above gravel bed (m), and nadir tilt (deg), or optional manual reticle width (cm).
 */
object OpticalGsdCalculator {

    fun probeBackCameraIntrinsics(context: Context): RedmiCalibrationState {
        return try {
            val camMgr = context.getSystemService(Context.CAMERA_SERVICE) as CameraManager
            for (cid in camMgr.cameraIdList) {
                val chars = camMgr.getCameraCharacteristics(cid)
                val facing = chars.get(CameraCharacteristics.LENS_FACING)
                if (facing == CameraCharacteristics.LENS_FACING_BACK) {
                    val phys = chars.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)
                    val focals = chars.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)
                    if (phys != null && focals != null && focals.isNotEmpty() && focals[0] > 0.5f) {
                        val fMm = focals[0]
                        val wMm = phys.width.coerceAtLeast(2.0f)
                        val hMm = phys.height.coerceAtLeast(1.5f)
                        val fovDeg = (2.0 * Math.toDegrees(atan2(wMm.toDouble() / 2.0, fMm.toDouble()))).toFloat()
                        return RedmiCalibrationState(
                            focalLengthMm = fMm,
                            sensorWidthMm = wMm,
                            sensorHeightMm = hMm,
                            fovHorizontalDeg = fovDeg,
                            isEstimatedCamera2 = true
                        )
                    }
                }
            }
            RedmiCalibrationState()
        } catch (_: Exception) {
            RedmiCalibrationState()
        }
    }

    /**
     * Given the 2:5 reticle covering 80% of camera frame height (which corresponds to the longer or shorter
     * sensor edge depending on portrait capture), computes cm/px across the 500 px height of the tile.
     */
    fun computeGsdCmPerPx(
        cameraHeightMeters: Float,
        nadirTiltDeg: Float,
        sensorWidthMm: Float,
        focalLengthMm: Float,
        reticleFractionOfFrameHeight: Float = 0.80f,
        tilePixelHeight: Int = 500
    ): Float {
        val tiltRad = Math.toRadians(nadirTiltDeg.coerceIn(0f, 60f).toDouble())
        val slantMeters = (cameraHeightMeters / cos(tiltRad).toFloat()).coerceIn(0.25f, 12.0f)
        // Portrait frame height corresponds to sensor longer dimension (`max(w, h)`, i.e. sensorWidthMm in landscape spec)
        val fullFrameHeightMeters = slantMeters * (sensorWidthMm / focalLengthMm.coerceAtLeast(1.0f))
        val reticlePhysicalCm = fullFrameHeightMeters * reticleFractionOfFrameHeight * 100.0f
        return (reticlePhysicalCm / tilePixelHeight.toFloat()).coerceIn(0.02f, 2.50f)
    }

    fun computeGsdFromReferenceWidthCm(referenceTileWidthCm: Float, tilePixelWidth: Int = 200): Float {
        return (referenceTileWidthCm / tilePixelWidth.toFloat()).coerceIn(0.02f, 2.50f)
    }
}
