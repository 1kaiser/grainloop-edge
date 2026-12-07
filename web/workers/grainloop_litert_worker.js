import * as litert from "../vendor/litertjs/litert_bundle.mjs";
import { BUNDLED_MODELS, MODEL_CACHE_NAME, MODEL_FILES, fetchCachedModelBytes, resolveModelUrl } from "../model_registry.js";
import { computeJsd, computeShannonEntropy, normalizePdf21 } from "../gradation_analytics.js";

const { loadLiteRt, loadAndCompile, Tensor, isWebGPUSupported } = litert;
const CDN_LITERT_WASM_DIR = "https://cdn.jsdelivr.net/npm/@litertjs/core@2.6.0/wasm/";
const IS_LOCAL_HOST = /^(localhost|127\.0\.0\.1|\[::1\])$/.test(self.location?.hostname || "");

let cachedWasmDirUrl = null;
let runtimeLoaded = false;
const compiledCache = new Map(); // `${modelKey}:${accel}` -> { compiled, compileMs, bytesLength }
let denseCodaPromise = null;

function geluExact(x) {
  return 0.5 * x * (1.0 + Math.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)));
}

async function loadDenseCodaWeights() {
  if (!denseCodaPromise) {
    denseCodaPromise = (async () => {
      try {
        const metaUrl = new URL("../models/litert/loopvit_coda_dense.json", import.meta.url).href;
        const binUrl = new URL("../models/litert/loopvit_coda_dense.bin", import.meta.url).href;
        const [metaResp, binResp] = await Promise.all([fetch(metaUrl), fetch(binUrl)]);
        if (!metaResp.ok || !binResp.ok) return null;
        const meta = await metaResp.json();
        const buf = await binResp.arrayBuffer();
        const f32 = new Float32Array(buf);
        const views = { meshH: meta.mesh_h || 32, meshW: meta.mesh_w || 13 };
        for (const [k, info] of Object.entries(meta.tensors || {})) {
          views[k] = f32.subarray(info.offset, info.offset + info.length);
        }
        return views;
      } catch (_) {
        return null;
      }
    })();
  }
  return await denseCodaPromise;
}

function computeDenseCodaDmMap(hArr, finePoolArr, w) {
  if (!w || !w.rmsnorm_scale || !w.coda_w || !w.fuse_w || !w.dm_w) return null;
  const nNodes = (w.meshH || 32) * (w.meshW || 13);
  const dim = 96;
  const fineDim = 64;
  const fuseDim = 128;
  const outMap = new Float32Array(nNodes);
  const hNorm = new Float32Array(dim);
  const cTok = new Float32Array(dim);
  const finePart = new Float32Array(fuseDim);

  const { rmsnorm_scale: scale, coda_w: codaW, coda_b: codaB, fuse_w: fuseW, fuse_b: fuseB, dm_w: dmW, dm_b: dmB } = w;
  for (let i = 0; i < fuseDim; i++) {
    let acc = fuseB[i];
    const rowOff = i * (fineDim + dim);
    for (let j = 0; j < fineDim; j++) {
      acc += fuseW[rowOff + j] * finePoolArr[j];
    }
    finePart[i] = acc;
  }

  const dmBias = dmB[0];
  for (let n = 0; n < nNodes; n++) {
    const base = n * dim;
    let sqSum = 0.0;
    for (let k = 0; k < dim; k++) {
      const v = hArr[base + k];
      sqSum += v * v;
    }
    const invRms = 1.0 / Math.sqrt(sqSum / dim + 1e-6);
    for (let k = 0; k < dim; k++) {
      hNorm[k] = hArr[base + k] * invRms * scale[k];
    }
    for (let j = 0; j < dim; j++) {
      let acc = codaB[j];
      const rowOff = j * dim;
      for (let k = 0; k < dim; k++) {
        acc += codaW[rowOff + k] * hNorm[k];
      }
      cTok[j] = geluExact(acc);
    }
    let logit = dmBias;
    for (let i = 0; i < fuseDim; i++) {
      let acc = finePart[i];
      const rowOff = i * (fineDim + dim) + fineDim;
      for (let j = 0; j < dim; j++) {
        acc += fuseW[rowOff + j] * cTok[j];
      }
      logit += dmW[i] * geluExact(acc);
    }
    outMap[n] = logit > 20.0 ? logit : Math.log1p(Math.exp(Math.max(-20.0, logit)));
  }
  return outMap;
}

function computeTickDynamics(prevH, currH, meshNodes = 416, dim = 96) {
  const deltaMap = new Float32Array(meshNodes);
  const cosMap = new Float32Array(meshNodes);
  for (let n = 0; n < meshNodes; n++) {
    const base = n * dim;
    let diffSq = 0.0;
    let dot = 0.0;
    let normPrev = 0.0;
    let normCurr = 0.0;
    for (let k = 0; k < dim; k++) {
      const p = prevH[base + k];
      const c = currH[base + k];
      const d = c - p;
      diffSq += d * d;
      dot += p * c;
      normPrev += p * p;
      normCurr += c * c;
    }
    deltaMap[n] = Math.sqrt(diffSq);
    cosMap[n] = dot / (Math.sqrt(normPrev * normCurr) + 1e-8);
  }
  return { deltaMap, cosMap };
}

async function resolveLiteRtWasmDir() {
  if (cachedWasmDirUrl) return cachedWasmDirUrl;
  if (!IS_LOCAL_HOST) {
    cachedWasmDirUrl = CDN_LITERT_WASM_DIR;
    return cachedWasmDirUrl;
  }
  try {
    const localWasmDir = new URL("../vendor/litertjs/wasm/", import.meta.url).href;
    const probe = await fetch(new URL("litert_wasm_internal.js", localWasmDir).href, { method: "HEAD" });
    if (probe.ok) {
      cachedWasmDirUrl = localWasmDir;
      return cachedWasmDirUrl;
    }
  } catch (_) {}
  cachedWasmDirUrl = CDN_LITERT_WASM_DIR;
  return cachedWasmDirUrl;
}

function postProgress(stage, detail, loaded = 0, total = 0, cached = false) {
  self.postMessage({ type: "progress", stage, detail, loaded, total, cached });
}

function safeDel(t) {
  try {
    if (t && !t.deleted && typeof t.delete === "function") t.delete();
  } catch (_) {}
}

function safeDelModel(m) {
  try {
    if (m && typeof m.delete === "function") m.delete();
  } catch (_) {}
}

function clearCompiledCache() {
  for (const entry of compiledCache.values()) {
    safeDelModel(entry?.compiled);
  }
  compiledCache.clear();
}

function toTensorArray(outs) {
  if (Array.isArray(outs)) return outs;
  if (outs && typeof outs.moveTo === "function") return [outs];
  return Object.values(outs || {});
}

async function readTensorToFloat32(t, trackSet) {
  const mt = typeof t.moveTo === "function" ? await t.moveTo("wasm") : t;
  trackSet.add(mt);
  return mt.toTypedArray().slice();
}

function resolveInputArg(compiledModel, namedInputs) {
  const keys = Object.keys(namedInputs);
  if (keys.length === 1) {
    return namedInputs[keys[0]];
  }
  const details = typeof compiledModel.getInputDetails === "function" ? compiledModel.getInputDetails() : null;
  if (!Array.isArray(details) || details.length !== keys.length) {
    throw new Error(
      `Cannot bind ${keys.length} named inputs [${keys.join(",")}]: getInputDetails returned ${details ? details.length : 0}`
    );
  }
  const ordered = [];
  const seen = new Set();
  for (const d of details) {
    const clean = String(d?.name || "").split(":")[0].replace(/^serving_default_/, "");
    if (!clean || !(clean in namedInputs) || seen.has(clean)) {
      throw new Error(`Input binding mismatch for '${d?.name || ""}' (clean='${clean}') vs [${keys.join(",")}]`);
    }
    seen.add(clean);
    ordered.push(namedInputs[clean]);
  }
  return ordered;
}

async function ensureRuntime() {
  if (runtimeLoaded) return;
  postProgress("litert_wasm", "Initializing LiteRT.js WASM runtime in Web Worker...");
  const wasmDir = await resolveLiteRtWasmDir();
  await loadLiteRt(wasmDir);
  runtimeLoaded = true;
}

async function probeCapabilities() {
  await ensureRuntime();
  let adapterInfo = null;
  let adapterLimits = null;
  if (typeof navigator !== "undefined" && navigator.gpu) {
    for (let attempt = 0; attempt < 5; attempt++) {
      try {
        const ad = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
        if (ad) {
          adapterInfo = ad.info
            ? {
                vendor: ad.info.vendor || null,
                architecture: ad.info.architecture || null,
                device: ad.info.device || null,
                description: ad.info.description || null,
              }
            : { vendor: "webgpu", architecture: "unknown" };
          adapterLimits = ad.limits
            ? {
                maxBufferSize: ad.limits.maxBufferSize,
                maxStorageBufferBindingSize: ad.limits.maxStorageBufferBindingSize,
                maxComputeInvocationsPerWorkgroup: ad.limits.maxComputeInvocationsPerWorkgroup,
              }
            : null;
          break;
        }
      } catch (_) {}
      await new Promise((r) => setTimeout(r, 250));
    }
  }
  let webgpuSupported = Boolean(adapterInfo);
  if (typeof isWebGPUSupported === "function") {
    try {
      webgpuSupported = Boolean(await isWebGPUSupported()) && Boolean(adapterInfo);
    } catch (_) {}
  }
  return {
    webgpuSupported,
    adapterInfo,
    adapterLimits,
    crossOriginIsolated: Boolean(self.crossOriginIsolated),
    wasmDir: cachedWasmDirUrl,
  };
}

async function getCompiledModel(modelKey, accelerator, baseUrl, cacheName = MODEL_CACHE_NAME) {
  const cacheKey = `${modelKey}:${accelerator}`;
  if (compiledCache.has(cacheKey)) {
    return { ...compiledCache.get(cacheKey), cacheHit: true };
  }
  const url = resolveModelUrl(modelKey, { baseUrl });
  const bytes = await fetchCachedModelBytes(url, {
    cacheName,
    onProgress: ({ loaded, total, cached }) => postProgress("download", modelKey, loaded, total, cached),
  });
  postProgress("compile", `Compiling ${modelKey} (${(bytes.byteLength / 1024).toFixed(0)} KB) on ${accelerator.toUpperCase()}...`);
  const t0 = performance.now();
  const compiled = await loadAndCompile(bytes, { accelerator });
  const compileMs = Number((performance.now() - t0).toFixed(2));
  const entry = { compiled, compileMs, bytesLength: bytes.byteLength };
  compiledCache.set(cacheKey, entry);
  return { ...entry, cacheHit: false };
}

function evictCompiledModel(modelKey, accelerator) {
  const cacheKey = `${modelKey}:${accelerator}`;
  const entry = compiledCache.get(cacheKey);
  if (entry) {
    safeDelModel(entry.compiled);
    compiledCache.delete(cacheKey);
  }
}

function extractPdfAndDmFromArrays(arrays) {
  let pdf21 = null;
  let dmDirectCm = null;
  let stepPdfs4 = null;
  let stepDms4 = null;
  for (const arr of arrays) {
    if (!arr) continue;
    if (arr.length === 21) pdf21 = arr;
    else if (arr.length === 1) dmDirectCm = Number(arr[0]);
    else if (arr.length === 84) stepPdfs4 = arr;
    else if (arr.length === 4) stepDms4 = arr;
  }
  return { pdf21, dmDirectCm, stepPdfs4, stepDms4 };
}

function isPredictionValid(pdf21, dmDirectCm) {
  if (!pdf21 || pdf21.length !== 21) return false;
  let sum = 0;
  for (let i = 0; i < 21; i++) {
    const v = pdf21[i];
    if (!Number.isFinite(v) || v < -1e-4) return false;
    sum += v;
  }
  if (sum <= 0.01) return false;
  if (!Number.isFinite(dmDirectCm) || dmDirectCm <= 0 || dmDirectCm > 500) return false;
  return true;
}

async function createInputTensor(data, shape, accelerator, trackSet) {
  const cpuT = new Tensor(data, shape);
  trackSet.add(cpuT);
  if (accelerator !== "webgpu") {
    return cpuT;
  }
  const gpuT = await cpuT.moveTo("webgpu");
  trackSet.add(gpuT);
  trackSet.delete(cpuT);
  safeDel(cpuT);
  return gpuT;
}

async function runSingleGraphOnce({ modelDef, accelerator, imageNhwc, baseUrl, cacheName }) {
  const { compiled, compileMs } = await getCompiledModel(modelDef.modelKey, accelerator, baseUrl, cacheName);
  const td = new Set();
  try {
    const imgT = await createInputTensor(imageNhwc, [1, 500, 200, 3], accelerator, td);
    const t0 = performance.now();
    const rawOuts = toTensorArray(await compiled.run(resolveInputArg(compiled, { image: imgT })));
    rawOuts.forEach((t) => td.add(t));
    const arrs = [];
    for (const ot of rawOuts) {
      arrs.push(await readTensorToFloat32(ot, td));
    }
    const inferenceTimeMs = Number((performance.now() - t0).toFixed(2));

    const { pdf21, dmDirectCm, stepPdfs4, stepDms4 } = extractPdfAndDmFromArrays(arrs);
    if (!isPredictionValid(pdf21, dmDirectCm)) {
      throw new Error(
        `Invalid or zeroed LiteRT prediction on ${accelerator} for ${modelDef.id} (dm=${dmDirectCm})`
      );
    }

    let stepEntropies = null;
    let stepDmDirectCm = null;
    if (stepPdfs4 && stepDms4) {
      stepEntropies = [];
      stepDmDirectCm = [];
      for (let t = 0; t < 4; t++) {
        const subPdf = stepPdfs4.subarray(t * 21, (t + 1) * 21);
        stepEntropies.push(computeShannonEntropy(subPdf));
        stepDmDirectCm.push(Number(stepDms4[t]));
      }
    }

    return {
      modelId: modelDef.id,
      modelTitle: modelDef.shortTitle,
      pdf21: Array.from(normalizePdf21(pdf21)),
      dmDirectCm,
      inferenceTimeMs,
      compileMs,
      actualAccelerator: accelerator,
      fallbackFromWebgpu: false,
      exitStep: stepEntropies ? stepEntropies.length : null,
      maxSteps: stepEntropies ? stepEntropies.length : null,
      stepEntropies,
      stepDmDirectCm,
      stepJsdDeltas: null,
    };
  } finally {
    for (const t of td) safeDel(t);
  }
}

async function runAdaptiveLoopOnce({ modelDef, accelerator, imageNhwc, maxSteps, jsdThreshold, baseUrl, cacheName }) {
  const { prelude, step, coda } = modelDef.splitKeys;
  const [pEntry, sEntry, cEntry, denseW] = await Promise.all([
    getCompiledModel(prelude, accelerator, baseUrl, cacheName),
    getCompiledModel(step, accelerator, baseUrl, cacheName),
    getCompiledModel(coda, accelerator, baseUrl, cacheName),
    loadDenseCodaWeights(),
  ]);
  const compileMs = Number((pEntry.compileMs + sEntry.compileMs + cEntry.compileMs).toFixed(2));

  const td = new Set();
  try {
    const t0 = performance.now();

    // 1. Prelude
    const imgT = await createInputTensor(imageNhwc, [1, 500, 200, 3], accelerator, td);
    const pOuts = toTensorArray(await pEntry.compiled.run(resolveInputArg(pEntry.compiled, { image: imgT })));
    pOuts.forEach((t) => td.add(t));

    // Read prelude tensors cleanly to determine which index is e_prelude [1,32,13,96] vs fine_pool [1,1,1,64]
    // Keep CPU Float32Array copies so recurrent inputs are always clean, independent buffers per step.
    const pArrs = [];
    for (const ot of pOuts) {
      pArrs.push(await readTensorToFloat32(ot, td));
    }
    const ePreludeArr = pArrs.find((a) => a.length === 32 * 13 * 96);
    const finePoolArr = pArrs.find((a) => a.length === 64);
    if (!ePreludeArr || !finePoolArr) {
      throw new Error(`Unexpected LoopGrainViT prelude output shapes: ${pArrs.map((a) => a.length).join(",")}`);
    }

    // 2. Recurrent Loop h_0 = e_prelude -> maxSteps with JSD early exit
    const ePreludeT = await createInputTensor(ePreludeArr, [1, 32, 13, 96], accelerator, td);
    const finePoolT = await createInputTensor(finePoolArr, [1, 1, 1, 64], accelerator, td);
    let hArr = ePreludeArr.slice();
    let prevHArr = ePreludeArr.slice();

    const stepEntropies = [];
    const stepDmDirectCm = [];
    const stepJsdDeltas = [];
    const stepDeltaMaps = [];
    const stepDenseDmMaps = [];
    const syncAcc = new Float32Array(32 * 13);
    let prevPdf = null;
    let finalPdf = null;
    let finalDm = null;
    let executedSteps = 0;

    const clampedMax = Math.min(6, Math.max(1, Number(maxSteps) || 6));
    for (let t = 0; t < clampedMax; t++) {
      const stepTd = new Set();
      try {
        const oh = new Float32Array(6);
        oh[t] = 1.0;
        const ohT = await createInputTensor(oh, [1, 6], accelerator, stepTd);
        const hPrevT = await createInputTensor(hArr, [1, 32, 13, 96], accelerator, stepTd);

        const sArg = resolveInputArg(sEntry.compiled, {
          step_onehot: ohT,
          h_prev: hPrevT,
          e_prelude: ePreludeT,
        });
        const sOuts = toTensorArray(await sEntry.compiled.run(sArg));
        sOuts.forEach((ot) => stepTd.add(ot));
        hArr = await readTensorToFloat32(sOuts[0], stepTd);

        const { deltaMap, cosMap } = computeTickDynamics(prevHArr, hArr, 32 * 13, 96);
        prevHArr.set(hArr);
        for (let n = 0; n < syncAcc.length; n++) syncAcc[n] += cosMap[n];
        stepDeltaMaps.push(Array.from(deltaMap));
        const denseDm = denseW ? computeDenseCodaDmMap(hArr, finePoolArr, denseW) : null;
        if (denseDm) stepDenseDmMaps.push(Array.from(denseDm));

        const hCurrT = await createInputTensor(hArr, [1, 32, 13, 96], accelerator, stepTd);
        const cArg = resolveInputArg(cEntry.compiled, {
          fine_pool: finePoolT,
          h_curr: hCurrT,
        });
        const cOuts = toTensorArray(await cEntry.compiled.run(cArg));
        cOuts.forEach((ot) => stepTd.add(ot));
        const cArrs = [];
        for (const ot of cOuts) {
          cArrs.push(await readTensorToFloat32(ot, stepTd));
        }

        const { pdf21, dmDirectCm } = extractPdfAndDmFromArrays(cArrs);
        if (!isPredictionValid(pdf21, dmDirectCm)) {
          throw new Error(`Invalid LoopGrainViT Coda output on ${accelerator} at step ${t + 1} (dm=${dmDirectCm})`);
        }
        const normPdf = normalizePdf21(pdf21);
        executedSteps = t + 1;
        finalPdf = Array.from(normPdf);
        finalDm = dmDirectCm;

        stepEntropies.push(computeShannonEntropy(normPdf));
        stepDmDirectCm.push(dmDirectCm);
        if (prevPdf !== null) {
          const j = computeJsd(normPdf, prevPdf);
          stepJsdDeltas.push(j);
          if (jsdThreshold !== null && jsdThreshold !== undefined && t >= 1 && j < jsdThreshold) {
            break;
          }
        }
        prevPdf = normPdf;
      } finally {
        for (const st of stepTd) safeDel(st);
      }
    }

    if (executedSteps > 0) {
      for (let n = 0; n < syncAcc.length; n++) syncAcc[n] /= executedSteps;
    }

    const inferenceTimeMs = Number((performance.now() - t0).toFixed(2));
    return {
      modelId: modelDef.id,
      modelTitle: `${modelDef.shortTitle} (T=${executedSteps})`,
      pdf21: finalPdf,
      dmDirectCm: finalDm,
      inferenceTimeMs,
      compileMs,
      actualAccelerator: accelerator,
      fallbackFromWebgpu: false,
      exitStep: executedSteps,
      maxSteps: clampedMax,
      stepEntropies,
      stepDmDirectCm,
      stepJsdDeltas,
      spatialFeatures: {
        meshH: 32,
        meshW: 13,
        stepDeltaMaps,
        stepDenseDmMaps,
        syncMap: Array.from(syncAcc),
      },
    };
  } finally {
    for (const t of td) safeDel(t);
  }
}

async function runModelWithFallback({ modelDef, imageNhwc, requestedAccelerator, maxSteps, jsdThreshold, baseUrl, cacheName, caps }) {
  await ensureRuntime();
  let targetAccel = requestedAccelerator === "wasm" ? "wasm" : "webgpu";
  if (requestedAccelerator === "auto") {
    const modelPreferred = modelDef.isAdaptiveLoop
      ? MODEL_FILES[modelDef.splitKeys.prelude].preferredAccelerator
      : MODEL_FILES[modelDef.modelKey].preferredAccelerator;
    if (modelPreferred === "wasm" || !caps.webgpuSupported) {
      targetAccel = "wasm";
    } else {
      targetAccel = "webgpu";
    }
  } else if (requestedAccelerator === "webgpu" && !caps.webgpuSupported) {
    throw new Error("WebGPU requested explicitly but WebGPU adapter is unavailable in this browser.");
  }

  const runExec = async (accel) => {
    if (modelDef.isAdaptiveLoop) {
      return await runAdaptiveLoopOnce({ modelDef, accelerator: accel, imageNhwc, maxSteps, jsdThreshold, baseUrl, cacheName });
    }
    return await runSingleGraphOnce({ modelDef, accelerator: accel, imageNhwc, baseUrl, cacheName });
  };

  try {
    return await runExec(targetAccel);
  } catch (err) {
    if (requestedAccelerator === "auto" && targetAccel === "webgpu") {
      if (modelDef.isAdaptiveLoop) {
        evictCompiledModel(modelDef.splitKeys.prelude, "webgpu");
        evictCompiledModel(modelDef.splitKeys.step, "webgpu");
        evictCompiledModel(modelDef.splitKeys.coda, "webgpu");
      } else {
        evictCompiledModel(modelDef.modelKey, "webgpu");
      }
      const res = await runExec("wasm");
      res.fallbackFromWebgpu = true;
      res.fallbackReason = err?.message || String(err);
      return res;
    }
    throw err;
  }
}

let cachedCaps = null;

self.onmessage = async (ev) => {
  const { id, cmd, payload } = ev.data || {};
  try {
    if (cmd === "probe") {
      cachedCaps = await probeCapabilities();
      self.postMessage({ id, ok: true, result: cachedCaps });
    } else if (cmd === "clear_models") {
      clearCompiledCache();
      self.postMessage({ id, ok: true, result: { cleared: true } });
    } else if (cmd === "run_model") {
      if (!cachedCaps) cachedCaps = await probeCapabilities();
      const { modelId, imageNhwc, requestedAccelerator = "auto", maxSteps = 6, jsdThreshold = 0.002, baseUrl = null, cacheName = MODEL_CACHE_NAME } = payload || {};
      const modelDef = BUNDLED_MODELS.find((m) => m.id === modelId) || BUNDLED_MODELS[0];
      postProgress("infer", `Running ${modelDef.shortTitle}...`);
      const res = await runModelWithFallback({
        modelDef,
        imageNhwc,
        requestedAccelerator,
        maxSteps,
        jsdThreshold,
        baseUrl,
        cacheName,
        caps: cachedCaps,
      });
      self.postMessage({ id, ok: true, result: res });
    } else if (cmd === "compare_all") {
      if (!cachedCaps) cachedCaps = await probeCapabilities();
      const { imageNhwc, requestedAccelerator = "auto", maxSteps = 6, jsdThreshold = 0.002, baseUrl = null, cacheName = MODEL_CACHE_NAME } = payload || {};
      const results = [];
      for (let i = 0; i < BUNDLED_MODELS.length; i++) {
        const modelDef = BUNDLED_MODELS[i];
        postProgress("infer", `Benchmarking (${i + 1}/${BUNDLED_MODELS.length}): ${modelDef.shortTitle}...`);
        const res = await runModelWithFallback({
          modelDef,
          imageNhwc,
          requestedAccelerator,
          maxSteps,
          jsdThreshold,
          baseUrl,
          cacheName,
          caps: cachedCaps,
        });
        results.push(res);
      }
      self.postMessage({ id, ok: true, result: results });
    } else {
      throw new Error(`Unknown worker command: ${cmd}`);
    }
  } catch (err) {
    self.postMessage({ id, ok: false, error: err?.stack || err?.message || String(err) });
  }
};
