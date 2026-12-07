export const MODEL_CACHE_NAME = "grainloop-edge-models-v1";

export const MODEL_FILES = {
  loopvit_prelude: {
    localPath: "models/litert/grainet_loopvit_prelude_dynamic_int8.tflite",
    approxMb: 0.128,
    preferredAccelerator: "auto",
  },
  loopvit_step: {
    localPath: "models/litert/grainet_loopvit_step_dynamic_int8.tflite",
    approxMb: 0.177,
    preferredAccelerator: "auto",
  },
  loopvit_coda: {
    localPath: "models/litert/grainet_loopvit_coda_dynamic_int8.tflite",
    approxMb: 0.043,
    preferredAccelerator: "auto",
  },
  loopvit_static_t4: {
    localPath: "models/litert/grainet_loopvit_static_t4_dynamic_int8.tflite",
    approxMb: 0.375,
    preferredAccelerator: "auto",
  },
  mesh_graphormer: {
    localPath: "models/litert/grainet_mesh_graphormer_dynamic_int8.tflite",
    approxMb: 0.798,
    preferredAccelerator: "auto",
  },
  graphgps_vig: {
    localPath: "models/litert/grainet_graphgps_vig_dynamic_int8.tflite",
    approxMb: 0.472,
    preferredAccelerator: "auto",
  },
  mobilenetv3_aspp: {
    localPath: "models/litert/grainet_mobilenetv3_aspp_dynamic_int8.tflite",
    approxMb: 0.970,
    preferredAccelerator: "auto",
  },
  convnext_nano: {
    localPath: "models/litert/grainet_convnext_nano_dynamic_int8.tflite",
    approxMb: 1.395,
    preferredAccelerator: "auto",
  },
  fcn_resnet: {
    localPath: "models/litert/grainet_fcn_resnet_dynamic_int8.tflite",
    approxMb: 1.729,
    // LiteRT.js WebGPU delegate hits GpuModelBuilder::UpdateOutputTensors shape mismatch on strided 1x1 Conv2D shortcuts
    preferredAccelerator: "wasm",
  },
};

export const BUNDLED_MODELS = [
  {
    id: "loop_grain_vit_adaptive",
    shortTitle: "LoopGrainViT-Adaptive",
    badgeTag: "Weight-Tied Loop • Early Exit T=1..6",
    citationWarrant: "Huginn + LoopViT + LoopSight + Ouro • Pure JAX Flax NNX",
    accentColor: "#8B5CF6",
    isAdaptiveLoop: true,
    splitKeys: {
      prelude: "loopvit_prelude",
      step: "loopvit_step",
      coda: "loopvit_coda",
    },
    sizeMb: 0.348,
  },
  {
    id: "loop_grain_vit_static",
    shortTitle: "LoopGrainViT-Static (T=4)",
    badgeTag: "Single-File FlatBuffer Dedup • T=4",
    citationWarrant: "Unrolled 4-Tick Weight-Shared Looped ViT • Pure JAX",
    accentColor: "#A855F7",
    isAdaptiveLoop: false,
    modelKey: "loopvit_static_t4",
    sizeMb: 0.375,
  },
  {
    id: "mesh_graphormer",
    shortTitle: "MeshGraphormer (1.25x0.5m)",
    badgeTag: "Multi-Hop MPNN + Geodesic GraphAttn",
    citationWarrant: "Lin et al. (2021) + Pfaff et al. (2021) • Pure JAX",
    accentColor: "#3B82F6",
    isAdaptiveLoop: false,
    modelKey: "mesh_graphormer",
    sizeMb: 0.798,
  },
  {
    id: "graphgps_vig",
    shortTitle: "GraphGPS-ViG",
    badgeTag: "MRConv + Global Feature Affinity",
    citationWarrant: "Han et al. (2022) + Rampasek et al. (2022) • Pure JAX",
    accentColor: "#EC4899",
    isAdaptiveLoop: false,
    modelKey: "graphgps_vig",
    sizeMb: 0.472,
  },
  {
    id: "mobilenetv3_aspp",
    shortTitle: "MobileNetV3-ASPP",
    badgeTag: "Inverted SE + 4-Branch ASPP",
    citationWarrant: "Howard et al. (2019) + Chen et al. (2017) • Pure JAX",
    accentColor: "#10B981",
    isAdaptiveLoop: false,
    modelKey: "mobilenetv3_aspp",
    sizeMb: 0.970,
  },
  {
    id: "convnext_nano",
    shortTitle: "ConvNeXt-Nano",
    badgeTag: "7x7 Depthwise Separable CNN",
    citationWarrant: "Liu et al. (2022, CVPR) • Pure JAX",
    accentColor: "#06B6D4",
    isAdaptiveLoop: false,
    modelKey: "convnext_nano",
    sizeMb: 1.395,
  },
  {
    id: "fcn_resnet",
    shortTitle: "FCN-ResNet (HESS'21)",
    badgeTag: "Lang et al. 2021 Baseline + Dual Head",
    citationWarrant: "Lang et al. (2021, HESS) • Pure JAX",
    accentColor: "#F59E0B",
    isAdaptiveLoop: false,
    modelKey: "fcn_resnet",
    sizeMb: 1.729,
  },
];

export function resolveModelUrl(key, opts = {}) {
  const entry = MODEL_FILES[key];
  if (!entry) throw new Error(`Unknown model registry key: ${key}`);
  return resolveRelativeUrl(entry.localPath, opts.baseUrl);
}

export function resolveRelativeUrl(relPath, baseUrl = null) {
  if (baseUrl) {
    return new URL(relPath, baseUrl).href;
  }
  if (typeof globalThis.location !== "undefined" && globalThis.location?.href) {
    return new URL(`./${relPath.replace(/^\.\//, "")}`, globalThis.location.href).href;
  }
  return `./${relPath.replace(/^\.\//, "")}`;
}

export async function fetchCachedModelBytes(url, { cacheName = MODEL_CACHE_NAME, onProgress = null } = {}) {
  let cache = null;
  if (typeof globalThis.caches !== "undefined") {
    try {
      cache = await globalThis.caches.open(cacheName);
      const cachedResp = await cache.match(url);
      if (cachedResp && cachedResp.ok) {
        const buf = await cachedResp.arrayBuffer();
        const bytes = new Uint8Array(buf);
        onProgress?.({ url, loaded: bytes.byteLength, total: bytes.byteLength, cached: true });
        return bytes;
      }
    } catch (_) {
      cache = null;
    }
  }

  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status} loading ${url}`);
  }

  const contentLen = Number(resp.headers.get("content-length") || 0);
  let bytes;
  if (resp.body && typeof resp.body.getReader === "function") {
    const reader = resp.body.getReader();
    const chunks = [];
    let loaded = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (value && value.byteLength) {
        chunks.push(value);
        loaded += value.byteLength;
        onProgress?.({ url, loaded, total: contentLen || loaded, cached: false });
      }
    }
    bytes = new Uint8Array(loaded);
    let offset = 0;
    for (const c of chunks) {
      bytes.set(c, offset);
      offset += c.byteLength;
    }
  } else {
    const buf = await resp.arrayBuffer();
    bytes = new Uint8Array(buf);
    onProgress?.({ url, loaded: bytes.byteLength, total: bytes.byteLength, cached: false });
  }

  if (cache) {
    try {
      const storeResp = new Response(bytes, {
        status: 200,
        headers: {
          "Content-Type": "application/octet-stream",
          "Content-Length": String(bytes.byteLength),
        },
      });
      await cache.put(url, storeResp);
    } catch (_) {
      // Cache quota exceeded or restricted; continue without caching.
    }
  }

  return bytes;
}

export async function clearModelCache(cacheName = MODEL_CACHE_NAME) {
  if (typeof globalThis.caches === "undefined") return false;
  return await globalThis.caches.delete(cacheName);
}
