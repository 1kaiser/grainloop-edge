/**
 * Exact JavaScript port of GrainLoop Edge's GradationAnalytics.kt, Fehr (1987) get_dm,
 * USCS classification, OpticalGsdCalculator, and array parity metrics.
 */

export const EDGES_M = [
  0.00, 0.01, 0.02, 0.03, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15,
  0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.80, 1.00, 1.20, 1.50, 2.00,
];

export const EDGES_CM = EDGES_M.map((e) => e * 100.0);

export const BIN_CENTERS_CM = Array.from({ length: 21 }, (_, i) => (EDGES_M[i] + EDGES_M[i + 1]) * 50.0);

export const REFERENCE_GSD_CM_PER_PX = 0.25;
export const INPUT_HEIGHT = 500;
export const INPUT_WIDTH = 200;
export const MAX_LOOP_STEPS = 6;
const EPS = 1e-7;

export const LOOP_BUDGET_MODES = {
  FAST_T1: { id: "FAST_T1", label: "Fast (T=1)", shortLabel: "Fast T=1", maxSteps: 1, jsdThreshold: null },
  BALANCED_T2: { id: "BALANCED_T2", label: "Balanced (T=2)", shortLabel: "Bal T=2", maxSteps: 2, jsdThreshold: null },
  AUTO_EARLY_EXIT: { id: "AUTO_EARLY_EXIT", label: "Auto Exit (T<=6)", shortLabel: "Auto T<=6", maxSteps: 6, jsdThreshold: 0.002 },
  MAX_T6: { id: "MAX_T6", label: "Max Depth (T=6)", shortLabel: "Max T=6", maxSteps: 6, jsdThreshold: null },
};

export function normalizePdf21(rawPdf21) {
  const pdf = new Float32Array(21);
  let sum = 0;
  for (let i = 0; i < 21; i++) {
    const raw = rawPdf21 && i < rawPdf21.length ? Number(rawPdf21[i]) : 0;
    const v = Number.isFinite(raw) ? Math.max(0, raw) : 0;
    pdf[i] = v;
    sum += v;
  }
  if (sum > EPS) {
    for (let i = 0; i < 21; i++) pdf[i] /= sum;
  } else {
    for (let i = 0; i < 21; i++) pdf[i] = 1.0 / 21.0;
  }
  return pdf;
}

export function computeShannonEntropy(rawPdf21) {
  const p = normalizePdf21(rawPdf21);
  let h = 0.0;
  for (let i = 0; i < 21; i++) {
    const pv = Math.max(p[i], EPS);
    h -= pv * Math.log(pv);
  }
  return h;
}

export function computeJsd(pRaw, qRaw) {
  const p = normalizePdf21(pRaw);
  const q = normalizePdf21(qRaw);
  let jsd = 0.0;
  for (let i = 0; i < 21; i++) {
    const pi = Math.max(p[i], EPS);
    const qi = Math.max(q[i], EPS);
    const m = 0.5 * (pi + qi);
    jsd += 0.5 * pi * Math.log(pi / m) + 0.5 * qi * Math.log(qi / m);
  }
  return Math.max(0.0, jsd);
}

/**
 * Exact JS port of `helper.py::get_dm` / `GradationAnalytics.kt::computeFehrDmCm`.
 */
export function computeFehrDmCm(pdf21, volumeWeighted = false) {
  const anz = EDGES_M.length;
  const deltaQi = new Float64Array(anz);
  if (pdf21.length === 21) {
    deltaQi[0] = 0.0;
    for (let i = 0; i < 21; i++) deltaQi[i + 1] = Math.max(0.0, Number(pdf21[i]) || 0.0);
  } else {
    for (let i = 0; i < Math.min(anz, pdf21.length); i++) deltaQi[i] = Math.max(0.0, Number(pdf21[i]) || 0.0);
  }

  const dmi = new Float64Array(anz);
  for (let d = 0; d < anz; d++) {
    dmi[d] = d === 0 ? EDGES_M[0] / 2.0 : (EDGES_M[d] + EDGES_M[d - 1]) / 2.0;
  }

  const deltaPi = new Float64Array(anz);
  if (!volumeWeighted) {
    let sumSq = 0.0;
    for (let d = 0; d < anz; d++) {
      deltaPi[d] = deltaQi[d] * dmi[d] * dmi[d];
      sumSq += deltaPi[d];
    }
    const denom = Math.max(sumSq, 1e-12);
    for (let d = 0; d < anz; d++) deltaPi[d] /= denom;
  } else {
    let sum = 0.0;
    for (let d = 0; d < anz; d++) sum += deltaQi[d];
    const denom = Math.max(sum, 1e-12);
    for (let d = 0; d < anz; d++) deltaPi[d] = deltaQi[d] / denom;
  }

  const pi = new Float64Array(anz);
  for (let d = 1; d < anz; d++) pi[d] = pi[d - 1] + deltaPi[d];

  const piC = new Float64Array(anz);
  for (let d = 1; d < anz; d++) piC[d] = 0.25 + 0.75 * pi[d];

  let diffVg = 100.0;
  let relInd = 0;
  for (let d = 1; d < anz - 1; d++) {
    const denom = EDGES_M[d] / Math.max(piC[d] * piC[d], 1e-12);
    const pFu1 = Math.sqrt(EDGES_M[d + 1] / Math.max(denom, 1e-12));
    const diffP = Math.abs(piC[d] - pFu1);
    if (piC[d] > 0.0 && piC[d] < 0.99999999999999 && diffP < diffVg) {
      relInd = d;
      diffVg = diffP;
    }
  }
  relInd = Math.min(7, Math.max(2, relInd));

  const piFu = new Float64Array(anz);
  const denomRel = EDGES_M[relInd - 1] / Math.max(piC[relInd - 1] * piC[relInd - 1], 1e-12);
  for (let d = 0; d < anz; d++) piFu[d] = Math.sqrt(EDGES_M[d] / Math.max(denomRel, 1e-12));

  const piRel = new Float64Array(anz);
  for (let d = 0; d < anz; d++) piRel[d] = d < relInd ? piFu[d] : piC[d];

  let dmMeters = 0.0;
  for (let d = 0; d < anz - 1; d++) {
    const deltaPiRel = d === 0 ? piRel[0] : piRel[d] - piRel[d - 1];
    dmMeters += deltaPiRel * dmi[d];
  }
  return dmMeters * 100.0;
}

export function computeSimpleDmCm(pdf21) {
  const anz = EDGES_M.length;
  const deltaQi = new Float64Array(anz);
  for (let i = 0; i < Math.min(21, pdf21.length); i++) deltaQi[i + 1] = Math.max(0.0, Number(pdf21[i]) || 0.0);
  let sumWeighted = 0.0;
  const weighted = new Float64Array(anz);
  const dmi = new Float64Array(anz);
  for (let d = 1; d < anz; d++) {
    dmi[d] = (EDGES_M[d] + EDGES_M[d - 1]) / 2.0;
    weighted[d] = deltaQi[d] * dmi[d] * dmi[d];
    sumWeighted += weighted[d];
  }
  const denom = Math.max(sumWeighted, 1e-12);
  let dmM = 0.0;
  for (let d = 1; d < anz; d++) dmM += (weighted[d] / denom) * dmi[d];
  return dmM * 100.0;
}

export function interpolatePercentileCm(cdf22, fractionPassing, scaleFactor = 1.0) {
  const p = Math.min(0.999, Math.max(0.001, fractionPassing));
  let idx = 0;
  for (let i = 0; i < cdf22.length - 1; i++) {
    if (cdf22[i + 1] >= p) {
      idx = i;
      break;
    }
    idx = i;
  }
  const c0 = cdf22[idx];
  const c1 = cdf22[idx + 1];
  const e0 = EDGES_CM[idx] * scaleFactor;
  const e1 = EDGES_CM[idx + 1] * scaleFactor;
  if (c1 - c0 < 1e-7) return Math.max(e0, 0.05);
  const t = Math.min(1.0, Math.max(0.0, (p - c0) / (c1 - c0)));
  const d = e0 > 0.05 && e1 > e0 ? Math.exp(Math.log(e0) + t * (Math.log(e1) - Math.log(e0))) : e0 + t * (e1 - e0);
  return Math.max(d, 0.05);
}

export function classifyUscs(d50Cm, cu, cc) {
  const wellGradedGravel = cu >= 4.0 && cc >= 1.0 && cc <= 3.0;
  const wellGradedSand = cu >= 6.0 && cc >= 1.0 && cc <= 3.0;
  if (d50Cm >= 25.6) return { uscsCode: "CB", uscsDescription: "Boulder / Coarse Cobble Bed (D50 >= 25.6 cm)" };
  if (d50Cm >= 6.4) {
    return wellGradedGravel
      ? { uscsCode: "GW-CB", uscsDescription: "Well-Graded Cobble-Gravel Bar (GW)" }
      : { uscsCode: "GP-CB", uscsDescription: "Poorly-Graded Cobble-Gravel Bar (GP)" };
  }
  if (d50Cm >= 0.475) {
    return wellGradedGravel
      ? { uscsCode: "GW", uscsDescription: "Well-Graded Fluvial Gravel (GW)" }
      : { uscsCode: "GP", uscsDescription: "Poorly-Graded Fluvial Gravel (GP)" };
  }
  return wellGradedSand
    ? { uscsCode: "SW", uscsDescription: "Well-Graded Sand / Fine Gravel (SW)" }
    : { uscsCode: "SP", uscsDescription: "Poorly-Graded Sand / Fine Gravel (SP)" };
}

export function analyzeFromPdf21({
  modelId,
  modelTitle,
  rawPdf21,
  gsdScaleFactor = 1.0,
  inferenceTimeMs = 0,
  compileMs = 0,
  actualAccelerator = "webgpu",
  fallbackFromWebgpu = false,
  isFullDistribution = true,
  rawDirectDmCm = null,
  exitStep = null,
  maxSteps = null,
  stepEntropies = null,
  stepDmDirectCm = null,
  stepJsdDeltas = null,
}) {
  const scale = Math.min(10.0, Math.max(0.1, Number(gsdScaleFactor) || 1.0));
  const pdf = normalizePdf21(rawPdf21);

  const cdf22 = new Float32Array(22);
  let acc = 0;
  cdf22[0] = 0;
  for (let i = 0; i < 21; i++) {
    acc += pdf[i];
    cdf22[i + 1] = Math.min(1.0, acc);
  }
  cdf22[21] = 1.0;

  const dmDirectScaled = rawDirectDmCm !== null && rawDirectDmCm !== undefined ? Math.max(0.05, Number(rawDirectDmCm) * scale) : null;
  const dmFehr = computeFehrDmCm(pdf) * scale;
  const dmSimple = computeSimpleDmCm(pdf) * scale;

  const d10 = interpolatePercentileCm(cdf22, 0.10, scale);
  const d16 = Math.max(d10, interpolatePercentileCm(cdf22, 0.16, scale));
  const d30 = Math.max(d16, interpolatePercentileCm(cdf22, 0.30, scale));
  const d50 = Math.max(d30, interpolatePercentileCm(cdf22, 0.50, scale));
  const d60 = Math.max(d50, interpolatePercentileCm(cdf22, 0.60, scale));
  const d65 = Math.max(d60, interpolatePercentileCm(cdf22, 0.65, scale));
  const d84 = Math.max(d65, interpolatePercentileCm(cdf22, 0.84, scale));
  const d90 = Math.max(d84, interpolatePercentileCm(cdf22, 0.90, scale));

  const cu = d60 / Math.max(d10, 0.05);
  const cc = (d30 * d30) / Math.max(d10 * d60, 0.0025);
  const sigmaG = Math.sqrt(d84 / Math.max(d16, 0.05));
  const d50Meters = Math.max(d50 / 100.0, 0.0005);
  const manningN = 0.0417 * Math.pow(d50Meters, 1.0 / 6.0);
  const { uscsCode, uscsDescription } = classifyUscs(d50, cu, cc);

  const scaledStepDms = Array.isArray(stepDmDirectCm) ? stepDmDirectCm.map((v) => Math.max(0.05, Number(v) * scale)) : null;

  return {
    modelId,
    modelTitle,
    isFullDistribution,
    pdf21: Array.from(pdf),
    cdf22: Array.from(cdf22),
    dmDirectCm: dmDirectScaled,
    dmFehrCm: dmFehr,
    primaryDmCm: dmDirectScaled !== null ? dmDirectScaled : dmFehr,
    dmSimpleCm: dmSimple,
    d10Cm: d10,
    d16Cm: d16,
    d30Cm: d30,
    d50Cm: d50,
    d60Cm: d60,
    d65Cm: d65,
    d84Cm: d84,
    d90Cm: d90,
    cu,
    cc,
    geometricSortingSigmaG: sigmaG,
    manningStricklerN: manningN,
    uscsCode,
    uscsDescription,
    gsdScaleFactor: scale,
    inferenceTimeMs: Number(inferenceTimeMs) || 0,
    compileMs: Number(compileMs) || 0,
    actualAccelerator,
    fallbackFromWebgpu,
    exitStep,
    maxSteps,
    stepEntropies: Array.isArray(stepEntropies) ? stepEntropies.map(Number) : null,
    stepDmDirectCm: scaledStepDms,
    stepJsdDeltas: Array.isArray(stepJsdDeltas) ? stepJsdDeltas.map(Number) : null,
  };
}

export function computeGsdCmPerPx({
  cameraHeightMeters = 1.25,
  nadirTiltDeg = 0.0,
  sensorWidthMm = 6.4,
  focalLengthMm = 4.5,
  reticleFractionOfFrameHeight = 0.80,
  tilePixelHeight = 500,
} = {}) {
  const tiltRad = (Math.min(60, Math.max(0, nadirTiltDeg)) * Math.PI) / 180.0;
  const slantMeters = Math.min(12.0, Math.max(0.25, cameraHeightMeters / Math.cos(tiltRad)));
  const fullFrameHeightMeters = slantMeters * (sensorWidthMm / Math.max(1.0, focalLengthMm));
  const reticlePhysicalCm = fullFrameHeightMeters * reticleFractionOfFrameHeight * 100.0;
  return Math.min(2.50, Math.max(0.02, reticlePhysicalCm / tilePixelHeight));
}

export function computeGsdFromReferenceWidthCm(referenceTileWidthCm = 50.0, tilePixelWidth = 200) {
  return Math.min(2.50, Math.max(0.02, referenceTileWidthCm / tilePixelWidth));
}

export function compareArrays(a, b) {
  if (!a || !b || a.length !== b.length || a.length === 0) {
    return { all_finite: false, mae: null, max_abs_err: null, cos_sim: null };
  }
  let maxAbs = 0;
  let maeSum = 0;
  let dot = 0;
  let aSq = 0;
  let bSq = 0;
  let allFinite = true;
  for (let i = 0; i < a.length; i++) {
    const va = Number(a[i]);
    const vb = Number(b[i]);
    if (!Number.isFinite(va) || !Number.isFinite(vb)) {
      allFinite = false;
      continue;
    }
    const d = Math.abs(va - vb);
    if (d > maxAbs) maxAbs = d;
    maeSum += d;
    dot += va * vb;
    aSq += va * va;
    bSq += vb * vb;
  }
  return {
    all_finite: allFinite,
    mae: Number((maeSum / a.length).toFixed(6)),
    max_abs_err: Number(maxAbs.toFixed(6)),
    cos_sim: allFinite ? Number((dot / (Math.sqrt(aSq) * Math.sqrt(bSq) + 1e-12)).toFixed(6)) : null,
  };
}

/**
 * Center-crop arbitrary RGBA image to 2:5 aspect ratio and bilinear-resize to 200x500.
 * Returns normalized Float32Array [1, 500, 200, 3] in [0, 1] and RGBA8 preview bytes.
 */
export function preprocessRgbaToTile(rgba, srcW, srcH, dstW = INPUT_WIDTH, dstH = INPUT_HEIGHT) {
  const targetAspect = dstW / dstH;
  const currentAspect = srcW / srcH;
  let cropW, cropH;
  if (currentAspect > targetAspect) {
    cropH = srcH;
    cropW = Math.max(1, Math.round(srcH * targetAspect));
  } else {
    cropW = srcW;
    cropH = Math.max(1, Math.round(srcW / targetAspect));
  }
  const x0 = Math.max(0, Math.floor((srcW - cropW) / 2));
  const y0 = Math.max(0, Math.floor((srcH - cropH) / 2));

  const floatNhwc = new Float32Array(dstH * dstW * 3);
  const tileRgba = new Uint8ClampedArray(dstH * dstW * 4);

  const exactMatch = x0 === 0 && y0 === 0 && cropW === dstW && cropH === dstH && srcW === dstW && srcH === dstH;
  if (exactMatch) {
    for (let i = 0; i < dstW * dstH; i++) {
      const sOff = i * 4;
      const dOff = i * 3;
      const r = rgba[sOff];
      const g = rgba[sOff + 1];
      const b = rgba[sOff + 2];
      floatNhwc[dOff] = r / 255.0;
      floatNhwc[dOff + 1] = g / 255.0;
      floatNhwc[dOff + 2] = b / 255.0;
      tileRgba[sOff] = r;
      tileRgba[sOff + 1] = g;
      tileRgba[sOff + 2] = b;
      tileRgba[sOff + 3] = 255;
    }
    return { floatNhwc, tileRgba, width: dstW, height: dstH };
  }

  for (let y = 0; y < dstH; y++) {
    const sy = y0 + ((y + 0.5) * cropH) / dstH - 0.5;
    const iy0 = Math.max(0, Math.min(srcH - 1, Math.floor(sy)));
    const iy1 = Math.min(srcH - 1, iy0 + 1);
    const fy = Math.max(0, sy - iy0);
    for (let x = 0; x < dstW; x++) {
      const sx = x0 + ((x + 0.5) * cropW) / dstW - 0.5;
      const ix0 = Math.max(0, Math.min(srcW - 1, Math.floor(sx)));
      const ix1 = Math.min(srcW - 1, ix0 + 1);
      const fx = Math.max(0, sx - ix0);

      const p00 = (iy0 * srcW + ix0) * 4;
      const p10 = (iy0 * srcW + ix1) * 4;
      const p01 = (iy1 * srcW + ix0) * 4;
      const p11 = (iy1 * srcW + ix1) * 4;

      const w00 = (1 - fx) * (1 - fy);
      const w10 = fx * (1 - fy);
      const w01 = (1 - fx) * fy;
      const w11 = fx * fy;

      const r = w00 * rgba[p00] + w10 * rgba[p10] + w01 * rgba[p01] + w11 * rgba[p11];
      const g = w00 * rgba[p00 + 1] + w10 * rgba[p10 + 1] + w01 * rgba[p01 + 1] + w11 * rgba[p11 + 1];
      const b = w00 * rgba[p00 + 2] + w10 * rgba[p10 + 2] + w01 * rgba[p01 + 2] + w11 * rgba[p11 + 2];

      const idx = y * dstW + x;
      const fOff = idx * 3;
      const oOff = idx * 4;
      floatNhwc[fOff] = r / 255.0;
      floatNhwc[fOff + 1] = g / 255.0;
      floatNhwc[fOff + 2] = b / 255.0;
      tileRgba[oOff] = Math.round(r);
      tileRgba[oOff + 1] = Math.round(g);
      tileRgba[oOff + 2] = Math.round(b);
      tileRgba[oOff + 3] = 255;
    }
  }
  return { floatNhwc, tileRgba, width: dstW, height: dstH };
}

export function buildGradationCsv(rows, { gsdCmPerPx = 0.25, tiltDeg = 0 } = {}) {
  const header =
    "Model,Accelerator,Direct_dm_cm,Fehr_dm_cm,Simple_dm_cm,D10_cm,D16_cm,D30_cm,D50_cm,D60_cm,D65_cm,D84_cm,D90_cm,Cu,Cc,SigmaG,Manning_n,USCS,ExitStep,GSD_cm_px,Tilt_deg,Latency_ms\n";
  const lines = rows.map((m) =>
    [
      `"${String(m.modelTitle).replace(/"/g, '""')}"`,
      m.actualAccelerator || "web",
      m.primaryDmCm.toFixed(4),
      m.dmFehrCm.toFixed(4),
      m.dmSimpleCm.toFixed(4),
      m.d10Cm.toFixed(4),
      m.d16Cm.toFixed(4),
      m.d30Cm.toFixed(4),
      m.d50Cm.toFixed(4),
      m.d60Cm.toFixed(4),
      m.d65Cm.toFixed(4),
      m.d84Cm.toFixed(4),
      m.d90Cm.toFixed(4),
      m.cu.toFixed(4),
      m.cc.toFixed(4),
      m.geometricSortingSigmaG.toFixed(4),
      m.manningStricklerN.toFixed(5),
      m.uscsCode,
      m.exitStep ?? "",
      gsdCmPerPx.toFixed(4),
      tiltDeg.toFixed(2),
      m.inferenceTimeMs.toFixed(2),
    ].join(",")
  );
  return header + lines.join("\n") + "\n";
}

export function buildGradationJson(primary, allRows, meta = {}) {
  return JSON.stringify(
    {
      timestamp: new Date().toISOString(),
      ...meta,
      primary,
      models: allRows,
    },
    null,
    2
  );
}
