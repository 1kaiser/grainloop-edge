import {
  EDGES_CM,
  INPUT_HEIGHT,
  INPUT_WIDTH,
  LOOP_BUDGET_MODES,
  REFERENCE_GSD_CM_PER_PX,
  analyzeFromPdf21,
  buildGradationCsv,
  buildGradationJson,
  compareArrays,
  computeGsdCmPerPx,
  computeGsdFromReferenceWidthCm,
  preprocessRgbaToTile,
} from "./gradation_analytics.js";
import { BUNDLED_MODELS, MODEL_CACHE_NAME, clearModelCache } from "./model_registry.js";
import {
  buildClippedHeatmapRgba,
  enrichSegmentationWithSpatialFeatures,
  groupPebblesBySieveBin,
  lookupPebbleAtPoint,
  segmentGravelPebbles,
  sizeCmToColorRgb,
} from "./pebble_segmenter.js";

const acceleratorSelect = document.getElementById("acceleratorSelect");
const modelSelect = document.getElementById("modelSelect");
const budgetWrap = document.getElementById("budgetWrap");
const downloadProgressEl = document.getElementById("downloadProgress");
const clearCacheBtn = document.getElementById("clearCacheBtn");
const runBtn = document.getElementById("runBtn");
const compareAllBtn = document.getElementById("compareAllBtn");
const fileInput = document.getElementById("fileInput");
const cameraBtn = document.getElementById("cameraBtn");
const captureCamBtn = document.getElementById("captureCamBtn");
const toggleMeshBtn = document.getElementById("toggleMeshBtn");
const calModeSelect = document.getElementById("calModeSelect");
const heightTiltSliders = document.getElementById("heightTiltSliders");
const heightSlider = document.getElementById("heightSlider");
const heightVal = document.getElementById("heightVal");
const tiltSlider = document.getElementById("tiltSlider");
const tiltVal = document.getElementById("tiltVal");
const refWidthSliderWrap = document.getElementById("refWidthSliderWrap");
const refWidthSlider = document.getElementById("refWidthSlider");
const refWidthVal = document.getElementById("refWidthVal");
const gsdReadout = document.getElementById("gsdReadout");
const exportCsvBtn = document.getElementById("exportCsvBtn");
const exportJsonBtn = document.getElementById("exportJsonBtn");
const themeBtn = document.getElementById("themeBtn");
const refsBtn = document.getElementById("refsBtn");
const refsModal = document.getElementById("refsModal");
const refsCloseBtn = document.getElementById("refsCloseBtn");
const adapterBadge = document.getElementById("adapterBadge");
const statusBadge = document.getElementById("statusBadge");
const logBox = document.getElementById("logBox");

const tileCanvas = document.getElementById("tileCanvas");
const cameraVideo = document.getElementById("cameraVideo");
const tileCaption = document.getElementById("tileCaption");
const tileGtTag = document.getElementById("tileGtTag");
const cdfCanvas = document.getElementById("cdfCanvas");
const pdfCanvas = document.getElementById("pdfCanvas");
const loopCanvas = document.getElementById("loopCanvas");
const cdfHoverReadout = document.getElementById("cdfHoverReadout");
const toggleOverlayBtn = document.getElementById("toggleOverlayBtn");
const loopSubtitle = document.getElementById("loopSubtitle");
const benchSummary = document.getElementById("benchSummary");
const benchBody = document.getElementById("benchBody");
const dropZone = document.getElementById("dropZone");
const uploadStripWrap = document.getElementById("uploadStripWrap");
const uploadStrip = document.getElementById("uploadStrip");
const uploadStripCount = document.getElementById("uploadStripCount");
const exportBatchCsvBtn = document.getElementById("exportBatchCsvBtn");
const advancedDrawer = document.getElementById("advancedDrawer");
const statScaleReadout = document.getElementById("statScaleReadout");
const cdfModelTag = document.getElementById("cdfModelTag");
const sceneModeBar = document.getElementById("sceneModeBar");
const heatmapLegend = document.getElementById("heatmapLegend");
const legendMin = document.getElementById("legendMin");
const legendGrad = document.getElementById("legendGrad");
const legendMax = document.getElementById("legendMax");
const ctmSubBar = document.getElementById("ctmSubBar");
const ctmTickWrap = document.getElementById("ctmTickWrap");
const togglePebbleBgBtn = document.getElementById("togglePebbleBgBtn");

const params = new URLSearchParams(window.location.search);

const state = {
  selectedModelId: params.get("model") || BUNDLED_MODELS[0].id,
  budgetKey: params.get("budget") || "AUTO_EARLY_EXIT",
  acceleratorMode: params.get("accelerator") || "auto",
  theme: params.get("theme") === "dark" ? "dark" : "light",
  activeDemoSlot: Number.isFinite(Number(params.get("tile"))) ? Math.max(0, Math.min(3, Number(params.get("tile")))) : 0,
  isUploadedInput: false,
  uploadedItems: [],
  activeUploadId: null,
  inputLabel: "Tile #1",
  showMeshOverlay: false,
  sceneMode: "size", // "size" | "ctm" | "photo" | "mesh"
  ctmSubMode: "dense_dm", // "dense_dm" | "wave" | "sync"
  ctmTickIdx: -1,
  showPebbleBg: true,
  segmentation: null,
  pebbleSprites: new Map(),
  activeSpatialFeatures: null,
  hoverBinIdx: -1,
  hoverPebbleId: -1,
  compareAllOverlay: true,
  inspectedSieveIdx: -1,
  demoMeta: null,
  cpuRefs: null,
  activeFloatNhwc: null,
  activeTileRgba: null,
  rawOutputsByModel: {}, // unscaled raw model outputs { pdf21, dmDirectCm, stepEntropies, stepDmDirectCm, ... }
  metricsByModel: {}, // scaled GradationMetrics
  comparisonOrder: [],
  caps: null,
  cameraStream: null,
  isBusy: false,
};
let uploadSeq = 1;

for (const m of BUNDLED_MODELS) {
  const opt = document.createElement("option");
  opt.value = m.id;
  opt.textContent = `${m.shortTitle} (${(m.sizeMb * 1000).toFixed(0)} KB)`;
  modelSelect.appendChild(opt);
}
if (!BUNDLED_MODELS.some((m) => m.id === state.selectedModelId)) {
  state.selectedModelId = BUNDLED_MODELS[0].id;
}
modelSelect.value = state.selectedModelId;
if (["auto", "webgpu", "wasm"].includes(state.acceleratorMode)) {
  acceleratorSelect.value = state.acceleratorMode;
}
if (!LOOP_BUDGET_MODES[state.budgetKey]) {
  state.budgetKey = "AUTO_EARLY_EXIT";
}

function log(msg) {
  console.log(`[GrainLoop-Web] ${msg}`);
  logBox.textContent = logBox.textContent === "Ready." ? msg : `${logBox.textContent}\n${msg}`;
  logBox.scrollTop = logBox.scrollHeight;
}

function setStatus(text, kind = "") {
  statusBadge.textContent = text;
  statusBadge.className = `status-note ${kind}`.trim();
}

function applyTheme(themeName) {
  state.theme = themeName === "dark" ? "dark" : "light";
  document.documentElement.setAttribute("data-theme", state.theme);
  themeBtn.textContent = state.theme === "dark" ? "Light Mode" : "Dark Mode";
  renderCharts();
}

function getCssVar(name, fallback) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;
}

function modelAccent(modelId) {
  return BUNDLED_MODELS.find((m) => m.id === modelId)?.accentColor || "#94A3B8";
}

function computeCurrentGsd() {
  const mode = calModeSelect.value;
  let gsd = REFERENCE_GSD_CM_PER_PX;
  let tilt = 0;
  if (mode === "height_tilt") {
    const h = Number(heightSlider.value);
    tilt = Number(tiltSlider.value);
    gsd = computeGsdCmPerPx({ cameraHeightMeters: h, nadirTiltDeg: tilt });
  } else if (mode === "ref_width") {
    gsd = computeGsdFromReferenceWidthCm(Number(refWidthSlider.value));
  }
  const scaleFactor = gsd / REFERENCE_GSD_CM_PER_PX;
  gsdReadout.textContent = `GSD ${gsd.toFixed(3)} cm/px (${scaleFactor.toFixed(2)}x)`;
  if (statScaleReadout) statScaleReadout.textContent = `${gsd.toFixed(2)} cm/px`;
  return { gsdCmPerPx: gsd, gsdScaleFactor: scaleFactor, tiltDeg: tilt };
}

function getCurrentDemoTile() {
  if (state.isUploadedInput || !state.demoMeta?.tiles) return null;
  return state.demoMeta.tiles[state.activeDemoSlot] || null;
}

function getCpuReference(modelId) {
  if (state.isUploadedInput || !state.cpuRefs?.tiles) return null;
  const tileRef = state.cpuRefs.tiles[String(state.activeDemoSlot)];
  return tileRef?.models?.[modelId] || null;
}

// --- Web Worker Bridge ---
const worker = new Worker(new URL("./workers/grainloop_litert_worker.js", import.meta.url), { type: "module" });
let workerMsgId = 1;
const pendingWorker = new Map();

worker.onmessage = (ev) => {
  const msg = ev.data || {};
  if (msg.type === "progress") {
    if (msg.stage === "download") {
      const pct = msg.total ? `${Math.round((msg.loaded / msg.total) * 100)}%` : `${(msg.loaded / 1024).toFixed(0)} KB`;
      downloadProgressEl.textContent = `${msg.cached ? "Cache" : "Fetch"} ${msg.detail}: ${pct}`;
    } else {
      downloadProgressEl.textContent = msg.detail || msg.stage;
    }
    return;
  }
  const p = pendingWorker.get(msg.id);
  if (!p) return;
  pendingWorker.delete(msg.id);
  if (msg.ok) p.resolve(msg.result);
  else p.reject(new Error(msg.error || "Worker error"));
};

worker.onerror = (err) => {
  log(`Worker fatal: ${err.message || err}`);
};

function callWorker(cmd, payload = {}) {
  const id = workerMsgId++;
  return new Promise((resolve, reject) => {
    pendingWorker.set(id, { resolve, reject });
    worker.postMessage({ id, cmd, payload });
  });
}

// --- Scene Viewport & Segmented Heatmap Helpers ---
function ensurePebbleSprite(pebble) {
  if (!state.segmentation || !state.activeTileRgba) return null;
  if (state.pebbleSprites.has(pebble.id)) return state.pebbleSprites.get(pebble.id);
  const { width, height, labels, boundaryMask } = state.segmentation;
  const cw = Math.max(1, pebble.x1 - pebble.x0 + 1);
  const ch = Math.max(1, pebble.y1 - pebble.y0 + 1);
  const c = document.createElement("canvas");
  c.width = cw;
  c.height = ch;
  const ctx = c.getContext("2d");
  const imgData = ctx.createImageData(cw, ch);
  const out = imgData.data;
  const src = state.activeTileRgba;
  const rimCol = sizeCmToColorRgb(pebble.nominalDmCm * (computeCurrentGsd().gsdScaleFactor || 1));

  for (let y = pebble.y0; y <= pebble.y1; y++) {
    const rowOff = y * width;
    const dRow = (y - pebble.y0) * cw;
    for (let x = pebble.x0; x <= pebble.x1; x++) {
      const idx = rowOff + x;
      if (labels[idx] !== pebble.id) continue;
      const dj = (dRow + (x - pebble.x0)) * 4;
      const sj = idx * 4;
      if (boundaryMask[idx]) {
        out[dj] = Math.round(src[sj] * 0.45 + rimCol[0] * 0.55);
        out[dj + 1] = Math.round(src[sj + 1] * 0.45 + rimCol[1] * 0.55);
        out[dj + 2] = Math.round(src[sj + 2] * 0.45 + rimCol[2] * 0.55);
        out[dj + 3] = 245;
      } else {
        out[dj] = src[sj];
        out[dj + 1] = src[sj + 1];
        out[dj + 2] = src[sj + 2];
        out[dj + 3] = 255;
      }
    }
  }
  ctx.putImageData(imgData, 0, 0);
  state.pebbleSprites.set(pebble.id, c);
  return c;
}

function updateSceneControlsUi() {
  if (sceneModeBar) {
    sceneModeBar.querySelectorAll("button[data-scene-mode]").forEach((btn) => {
      const m = btn.getAttribute("data-scene-mode");
      if (m === "mesh") {
        btn.classList.toggle("active", state.showMeshOverlay || state.sceneMode === "mesh");
      } else {
        btn.classList.toggle("active", state.sceneMode === m);
      }
    });
  }
  if (togglePebbleBgBtn) {
    togglePebbleBgBtn.classList.toggle("active", state.showPebbleBg);
  }
  if (ctmSubBar) {
    ctmSubBar.style.display = state.sceneMode === "ctm" ? "flex" : "none";
    ctmSubBar.querySelectorAll("button[data-ctm-sub]").forEach((btn) => {
      btn.classList.toggle("active", btn.getAttribute("data-ctm-sub") === state.ctmSubMode);
    });
  }
  if (ctmTickWrap) {
    const sf = state.activeSpatialFeatures;
    const nTicks = sf?.stepDeltaMaps?.length || 0;
    const activeTick = state.ctmTickIdx >= 0 && state.ctmTickIdx < nTicks ? state.ctmTickIdx : nTicks - 1;
    if (nTicks > 0) {
      ctmTickWrap.innerHTML = Array.from({ length: nTicks }, (_, i) => {
        const cls = i === activeTick ? "active" : "";
        return `<button type="button" class="pill-sm ${cls}" data-ctm-tick="${i}">t${i + 1}</button>`;
      }).join("");
      ctmTickWrap.querySelectorAll("button[data-ctm-tick]").forEach((b) => {
        b.addEventListener("click", () => {
          state.ctmTickIdx = Number(b.getAttribute("data-ctm-tick"));
          updateSceneControlsUi();
          renderTileCanvas();
        });
      });
    } else {
      ctmTickWrap.innerHTML = `<span style="font-size:10px;color:var(--muted);">Run LoopGrainViT-Adaptive for CTM ticks</span>`;
    }
  }
  if (heatmapLegend && legendMin && legendGrad && legendMax) {
    const showLegend = state.sceneMode === "size" || state.sceneMode === "ctm";
    heatmapLegend.style.display = showLegend ? "flex" : "none";
    const scale = computeCurrentGsd().gsdScaleFactor || 1;
    if (state.sceneMode === "ctm" && state.ctmSubMode === "wave") {
      legendMin.textContent = "Low Δh";
      legendGrad.className = "legend-grad wave";
      legendMax.textContent = "CTM Focus";
    } else if (state.sceneMode === "ctm" && state.ctmSubMode === "sync") {
      legendMin.textContent = "0.35 Sync";
      legendGrad.className = "legend-grad sync";
      legendMax.textContent = "1.0 Coherent";
    } else {
      legendMin.textContent = `${(1.0 * scale).toFixed(scale === 1 ? 0 : 1)} cm`;
      legendGrad.className = "legend-grad";
      legendMax.textContent = `${Math.round(14 * scale)}+ cm`;
    }
  }
}

let hoverRafPending = false;
function scheduleHoverPaint() {
  if (hoverRafPending) return;
  hoverRafPending = true;
  requestAnimationFrame(() => {
    hoverRafPending = false;
    renderTileCanvas();
    const demoTile = getCurrentDemoTile();
    const primary = state.metricsByModel[state.selectedModelId] || Object.values(state.metricsByModel)[0] || null;
    const allList = state.comparisonOrder.map((id) => state.metricsByModel[id]).filter(Boolean);
    renderCdfChart(primary, allList, demoTile);
  });
}

function renderTileCanvas() {
  const ctx = tileCanvas.getContext("2d");
  tileCanvas.width = INPUT_WIDTH;
  tileCanvas.height = INPUT_HEIGHT;
  ctx.clearRect(0, 0, INPUT_WIDTH, INPUT_HEIGHT);
  if (state.activeTileRgba) {
    const scale = computeCurrentGsd().gsdScaleFactor || 1.0;
    const rgbaToDraw =
      state.segmentation && (state.sceneMode === "size" || state.sceneMode === "ctm")
        ? buildClippedHeatmapRgba(state.segmentation, state.activeTileRgba, {
            mode: state.sceneMode,
            ctmSubMode: state.ctmSubMode,
            tickIdx: state.ctmTickIdx,
            gsdScaleFactor: scale,
            spatialFeatures: state.activeSpatialFeatures,
            highlightBin: state.hoverBinIdx,
            highlightPebbleId: state.hoverPebbleId,
          })
        : new Uint8ClampedArray(state.activeTileRgba);
    const imgData = new ImageData(rgbaToDraw, INPUT_WIDTH, INPUT_HEIGHT);
    ctx.putImageData(imgData, 0, 0);
  }
  if (state.showMeshOverlay || state.sceneMode === "mesh") {
    const accent = modelAccent(state.selectedModelId);
    const padX = 10;
    const padY = 18;
    const w = INPUT_WIDTH - padX * 2;
    const h = INPUT_HEIGHT - padY * 2;
    ctx.strokeStyle = accent;
    ctx.lineWidth = 2;
    ctx.strokeRect(padX, padY, w, h);

    const rows = 12;
    const cols = 6;
    const dx = w / (cols - 1);
    const dy = h / (rows - 1);
    ctx.strokeStyle = `${accent}55`;
    ctx.lineWidth = 1;
    for (let r = 0; r < rows; r++) {
      const y = padY + r * dy;
      ctx.beginPath();
      ctx.moveTo(padX, y);
      ctx.lineTo(padX + w, y);
      ctx.stroke();
    }
    for (let c = 0; c < cols; c++) {
      const x = padX + c * dx;
      ctx.beginPath();
      ctx.moveTo(x, padY);
      ctx.lineTo(x, padY + h);
      ctx.stroke();
    }
    ctx.fillStyle = `${accent}cc`;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        ctx.beginPath();
        ctx.arc(padX + c * dx, padY + r * dy, 2.2, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }
}

// --- HiDPI Canvas Helpers ---
function prepHiDpiCanvas(canvas) {
  const rect = canvas.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const cssW = Math.max(260, Math.floor(rect.width || 600));
  const cssH = Math.max(110, Math.floor(rect.height || 180));
  if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w: cssW, h: cssH };
}

function renderCdfChart(primary, allList, demoTile) {
  const { ctx, w, h } = prepHiDpiCanvas(cdfCanvas);
  const bg = getCssVar("--canvas-bg", "#0b1120");
  const gridCol = getCssVar("--grid-line", "#1e293b");
  const labelCol = getCssVar("--chart-label", "#52525B");
  const badgeCol = getCssVar("--chart-badge", "#18181B");
  const goldCol = getCssVar("--gt-gold", "#D97706");
  const accentCol = getCssVar("--accent", "#0F766E");
  const fillCol = getCssVar("--chart-fill", "rgba(15, 118, 110, 0.10)");
  const isAdvOpen = Boolean(advancedDrawer?.open);

  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, w, h);

  if (!primary) return;

  const scale = primary.gsdScaleFactor;
  const leftPad = 42;
  const rightPad = 16;
  const topPad = 16;
  const bottomPad = 24;
  const plotW = Math.max(20, w - leftPad - rightPad);
  const plotH = Math.max(20, h - topPad - bottomPad);
  const minD = 0.8 * scale;
  const maxD = 200.0 * scale;
  const lnMin = Math.log(minD);
  const lnMax = Math.log(maxD);

  const xForD = (dCm) => {
    const cl = Math.min(maxD, Math.max(minD, dCm));
    return leftPad + ((Math.log(cl) - lnMin) / Math.max(lnMax - lnMin, 1e-5)) * plotW;
  };
  const yForPct = (p) => topPad + (1 - Math.min(1, Math.max(0, p))) * plotH;

  ctx.font = "11px ui-monospace, monospace";
  ctx.strokeStyle = gridCol;
  ctx.lineWidth = 1;

  for (const ht of [0, 0.25, 0.5, 0.75, 1.0]) {
    const y = yForPct(ht);
    ctx.beginPath();
    ctx.moveTo(leftPad, y);
    ctx.lineTo(leftPad + plotW, y);
    ctx.stroke();
    ctx.fillStyle = labelCol;
    ctx.fillText(`${Math.round(ht * 100)}%`, 5, y + 4);
  }

  for (const vt of [1, 2, 5, 10, 20, 50, 100, 200]) {
    const sv = vt * scale;
    const x = xForD(sv);
    ctx.beginPath();
    ctx.moveTo(x, topPad);
    ctx.lineTo(x, topPad + plotH);
    ctx.stroke();
    ctx.fillStyle = labelCol;
    const lbl = sv < 10 ? (Number.isInteger(sv) ? String(sv) : sv.toFixed(1)) : String(Math.round(sv));
    ctx.fillText(lbl, x - 6, topPad + plotH + 16);
  }

  if (state.showPebbleBg && state.segmentation?.pebbles?.length) {
    const bins = groupPebblesBySieveBin(state.segmentation.pebbles, scale);
    ctx.save();
    ctx.beginPath();
    ctx.rect(leftPad, topPad, plotW, plotH);
    ctx.clip();

    for (let b = 0; b < 21; b++) {
      const list = bins[b];
      const bx0 = b === 0 ? leftPad : xForD(EDGES_CM[b] * scale);
      const bx1 = xForD(EDGES_CM[b + 1] * scale);
      const colW = Math.max(6, bx1 - bx0);
      const isHoverBin = state.hoverBinIdx === b;

      if (isHoverBin) {
        ctx.fillStyle = state.theme === "dark" ? "rgba(16, 185, 129, 0.16)" : "rgba(15, 118, 110, 0.12)";
        ctx.fillRect(bx0, topPad, colW, plotH);
      }
      if (!list.length) continue;

      const maxStack = Math.min(7, list.length);
      let yCursor = topPad + plotH - 2;
      for (let k = 0; k < maxStack; k++) {
        const peb = list[k];
        const sprite = ensurePebbleSprite(peb);
        if (!sprite) continue;
        const maxDrawW = Math.max(8, Math.min(28, colW * 0.90));
        const maxDrawH = Math.max(10, Math.min(34, 8 + Math.sqrt(peb.area) * 1.45));
        const fitScale = Math.min(maxDrawW / sprite.width, maxDrawH / sprite.height);
        const dw = Math.max(5, sprite.width * fitScale);
        const dh = Math.max(5, sprite.height * fitScale);
        if (yCursor - dh < topPad + 8) break;
        const jx = ((k % 3) - 1) * Math.min(4, Math.max(0, (colW - dw) * 0.35));
        const dx = Math.max(bx0 + 1, Math.min(bx1 - dw - 1, 0.5 * (bx0 + bx1 - dw) + jx));
        const dy = yCursor - dh;
        const isPebHit = state.hoverPebbleId === peb.id;
        ctx.globalAlpha = isPebHit || isHoverBin ? 0.90 : state.theme === "dark" ? 0.36 : 0.44;
        ctx.drawImage(sprite, dx, dy, dw, dh);
        yCursor = dy - 2;
      }
    }
    ctx.restore();
  }

  const curves = state.compareAllOverlay && allList.length > 1 ? allList : [primary];
  if (demoTile?.cdf22 && (curves.length > 1 || isAdvOpen)) {
    ctx.save();
    ctx.strokeStyle = goldCol;
    ctx.lineWidth = 2.2;
    ctx.setLineDash([7, 5]);
    ctx.beginPath();
    for (let i = 1; i < 22; i++) {
      const px = xForD(EDGES_CM[i] * scale);
      const py = yForPct(demoTile.cdf22[i]);
      if (i === 1) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.restore();
  }

  if (curves.length === 1) {
    ctx.save();
    ctx.fillStyle = state.showPebbleBg ? (state.theme === "dark" ? "rgba(16,185,129,0.06)" : "rgba(15,118,110,0.05)") : fillCol;
    ctx.beginPath();
    ctx.moveTo(xForD(EDGES_CM[1] * primary.gsdScaleFactor), yForPct(0));
    for (let i = 1; i < 22; i++) {
      ctx.lineTo(xForD(EDGES_CM[i] * primary.gsdScaleFactor), yForPct(primary.cdf22[i]));
    }
    ctx.lineTo(xForD(EDGES_CM[21] * primary.gsdScaleFactor), yForPct(0));
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  for (const m of curves) {
    const isPrim = m.modelId === primary.modelId;
    ctx.save();
    ctx.strokeStyle = curves.length === 1 ? accentCol : modelAccent(m.modelId);
    ctx.globalAlpha = isPrim ? 1.0 : 0.48;
    ctx.lineWidth = isPrim ? 2.8 : 1.7;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.beginPath();
    for (let i = 1; i < 22; i++) {
      const px = xForD(EDGES_CM[i] * m.gsdScaleFactor);
      const py = yForPct(m.cdf22[i]);
      if (i === 1) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.restore();
  }

  const markers = isAdvOpen
    ? [
        ["D10", primary.d10Cm, 0.10, "#0284C7"],
        ["D50", primary.d50Cm, 0.50, accentCol],
        ["D65", primary.d65Cm, 0.65, "#7C3AED"],
        ["D84", primary.d84Cm, 0.84, accentCol],
      ]
    : [
        ["D50", primary.d50Cm, 0.50, accentCol],
        ["D84", primary.d84Cm, 0.84, accentCol],
      ];
  ctx.font = '600 10.5px "Google Sans", Inter, system-ui, sans-serif';
  for (const [tag, dVal, pct, col] of markers) {
    const mx = xForD(dVal);
    const my = yForPct(pct);
    ctx.fillStyle = col;
    ctx.beginPath();
    ctx.arc(mx, my, 4.2, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = badgeCol;
    const tx = Math.min(mx + 7, leftPad + plotW - 60);
    const ty = pct > 0.8 ? my + 13 : my + 12;
    ctx.fillText(`${tag} ${dVal.toFixed(1)}`, tx, ty);
  }

  ctx.fillStyle = badgeCol;
  if (state.inspectedSieveIdx >= 1 && state.inspectedSieveIdx <= 21) {
    const si = state.inspectedSieveIdx;
    const sv = EDGES_CM[si] * scale;
    const sx = xForD(sv);
    const sy = yForPct(primary.cdf22[si]);
    ctx.strokeStyle = "#38BDF8";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(sx, topPad);
    ctx.lineTo(sx, topPad + plotH);
    ctx.stroke();
    ctx.fillStyle = "#38BDF8";
    ctx.beginPath();
    ctx.arc(sx, sy, 5, 0, Math.PI * 2);
    ctx.fill();
    const gtPart = demoTile?.cdf22 ? ` | GT ${(demoTile.cdf22[si] * 100).toFixed(1)}%` : "";
    const txt = `Sieve ${sv.toFixed(1)} cm: ${(primary.cdf22[si] * 100).toFixed(1)}% passing${gtPart}`;
    ctx.fillStyle = badgeCol;
    ctx.fillText(txt, leftPad + 4, topPad - 7);
    cdfHoverReadout.textContent = txt;
  } else {
    const gtTxt = demoTile?.gt_dm_cm ? ` • GT ${Number(demoTile.gt_dm_cm).toFixed(2)} cm` : "";
    ctx.fillText(`dm ${primary.primaryDmCm.toFixed(2)} cm (Fehr ${primary.dmFehrCm.toFixed(2)} cm)${gtTxt}`, leftPad + 4, topPad - 7);
  }
}

function renderPdfChart(primary, demoTile) {
  const { ctx, w, h } = prepHiDpiCanvas(pdfCanvas);
  const bg = getCssVar("--canvas-bg", "#0b1120");
  const labelCol = getCssVar("--chart-label", "#94a3b8");
  const goldCol = getCssVar("--gt-gold", "#fbbf24");

  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, w, h);
  if (!primary) return;

  const leftPad = 24;
  const rightPad = 10;
  const topPad = 18;
  const bottomPad = 20;
  const plotW = Math.max(20, w - leftPad - rightPad);
  const plotH = Math.max(20, h - topPad - bottomPad);

  let maxVal = 0.16;
  for (const v of primary.pdf21) if (v > maxVal) maxVal = v;
  if (demoTile?.pdf21) for (const v of demoTile.pdf21) if (v > maxVal) maxVal = v;
  maxVal *= 1.12;

  const n = 21;
  const slotW = plotW / n;
  const barCol = modelAccent(primary.modelId);
  ctx.font = "10px ui-monospace, monospace";

  for (let i = 0; i < n; i++) {
    const x0 = leftPad + i * slotW;
    if (demoTile?.pdf21) {
      const gh = Math.min(1, Math.max(0, demoTile.pdf21[i] / maxVal)) * plotH;
      ctx.fillStyle = goldCol;
      ctx.globalAlpha = 0.30;
      ctx.fillRect(x0 + 1, topPad + plotH - gh, Math.max(2, slotW - 2), gh);
      ctx.globalAlpha = 1.0;
    }
    const bh = Math.min(1, Math.max(0, primary.pdf21[i] / maxVal)) * plotH;
    ctx.fillStyle = barCol;
    ctx.fillRect(x0 + 2, topPad + plotH - bh, Math.max(2, slotW - 4), bh);

    if (i % 4 === 0 || i === 20) {
      const eCm = EDGES_CM[i + 1] * primary.gsdScaleFactor;
      const lbl = eCm < 10 ? eCm.toFixed(0) : String(Math.round(eCm));
      ctx.fillStyle = labelCol;
      ctx.fillText(lbl, x0, topPad + plotH + 14);
    }
  }
  ctx.fillStyle = labelCol;
  ctx.fillText(`${primary.modelTitle} PDF`, leftPad + 2, topPad - 5);
}

function renderLoopChart(primary) {
  const { ctx, w, h } = prepHiDpiCanvas(loopCanvas);
  const bg = getCssVar("--canvas-bg", "#0b1120");
  const labelCol = getCssVar("--chart-label", "#94a3b8");
  const badgeCol = getCssVar("--chart-badge", "#f8fafc");

  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, w, h);

  const ents = primary?.stepEntropies;
  if (!ents || !ents.length) {
    loopSubtitle.textContent = "Fixed Feed-Forward";
    ctx.font = "11px sans-serif";
    ctx.fillStyle = labelCol;
    ctx.fillText("Select LoopGrainViT-Adaptive or Static (T=4) for per-tick entropy curve.", 14, h / 2 + 4);
    return;
  }

  const exitStep = primary.exitStep || ents.length;
  loopSubtitle.textContent = `Halted at T=${exitStep}/${primary.maxSteps || ents.length}`;

  const leftPad = 28;
  const rightPad = 32;
  const topPad = 22;
  const bottomPad = 22;
  const plotW = Math.max(20, w - leftPad - rightPad);
  const plotH = Math.max(20, h - topPad - bottomPad);

  const minE = Math.min(...ents) * 0.96;
  const maxE = Math.max(minE + 0.08, Math.max(...ents) * 1.04);

  ctx.strokeStyle = "#EC4899";
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  for (let i = 0; i < ents.length; i++) {
    const tx = ents.length > 1 ? leftPad + (i / (ents.length - 1)) * plotW : leftPad + plotW * 0.5;
    const ty = topPad + (1 - Math.min(1, Math.max(0, (ents[i] - minE) / (maxE - minE)))) * plotH;
    if (i === 0) ctx.moveTo(tx, ty);
    else ctx.lineTo(tx, ty);
  }
  ctx.stroke();

  ctx.font = "10.5px ui-monospace, monospace";
  for (let i = 0; i < ents.length; i++) {
    const tx = ents.length > 1 ? leftPad + (i / (ents.length - 1)) * plotW : leftPad + plotW * 0.5;
    const ty = topPad + (1 - Math.min(1, Math.max(0, (ents[i] - minE) / (maxE - minE)))) * plotH;
    const halted = i + 1 === exitStep;
    ctx.fillStyle = halted ? "#10B981" : "#EC4899";
    ctx.beginPath();
    ctx.arc(tx, ty, halted ? 5.2 : 3.6, 0, Math.PI * 2);
    ctx.fill();

    const dmPart = primary.stepDmDirectCm?.[i] !== undefined ? ` (${primary.stepDmDirectCm[i].toFixed(1)}cm)` : "";
    const lbl = `t${i + 1}${dmPart}`;
    const txtW = ctx.measureText(lbl).width;
    const lx = Math.max(6, Math.min(w - txtW - 6, tx - txtW * 0.5));
    ctx.fillStyle = halted ? badgeCol : labelCol;
    ctx.fillText(lbl, lx, topPad + plotH + 14);
  }
  ctx.fillStyle = labelCol;
  ctx.fillText(`Entropy H(t): ${ents[0].toFixed(3)} -> ${ents[ents.length - 1].toFixed(3)}`, leftPad, topPad - 7);
}

function renderCharts() {
  const demoTile = getCurrentDemoTile();
  const primary = state.metricsByModel[state.selectedModelId] || Object.values(state.metricsByModel)[0] || null;
  const allList = state.comparisonOrder.map((id) => state.metricsByModel[id]).filter(Boolean);
  renderTileCanvas();
  renderCdfChart(primary, allList, demoTile);
  renderPdfChart(primary, demoTile);
  renderLoopChart(primary);
}

function recomputeScaledMetricsAndRender() {
  const { gsdCmPerPx, gsdScaleFactor, tiltDeg } = computeCurrentGsd();
  const demoTile = getCurrentDemoTile();

  state.metricsByModel = {};
  for (const [mid, raw] of Object.entries(state.rawOutputsByModel)) {
    state.metricsByModel[mid] = analyzeFromPdf21({
      modelId: mid,
      modelTitle: raw.modelTitle,
      rawPdf21: raw.pdf21,
      gsdScaleFactor,
      inferenceTimeMs: raw.inferenceTimeMs,
      compileMs: raw.compileMs,
      actualAccelerator: raw.actualAccelerator,
      fallbackFromWebgpu: raw.fallbackFromWebgpu,
      rawDirectDmCm: raw.dmDirectCm,
      exitStep: raw.exitStep,
      maxSteps: raw.maxSteps,
      stepEntropies: raw.stepEntropies,
      stepDmDirectCm: raw.stepDmDirectCm,
      stepJsdDeltas: raw.stepJsdDeltas,
    });
  }

  const primary = state.metricsByModel[state.selectedModelId] || Object.values(state.metricsByModel)[0] || null;
  if (primary) {
    document.getElementById("heroDm").textContent = `${primary.primaryDmCm.toFixed(2)} cm`;
    const gtErrStr = demoTile ? ` • GT ${demoTile.gt_dm_cm.toFixed(2)} cm` : "";
    const fehrEl = document.getElementById("heroFehrVal");
    if (fehrEl) fehrEl.textContent = `${primary.dmFehrCm.toFixed(2)} cm${gtErrStr}`;
    document.getElementById("heroUscsBadge").textContent = `${primary.uscsCode} • ${primary.uscsDescription.split(" (")[0]}`;
    const descEl = document.getElementById("heroUscsDesc");
    if (descEl) descEl.textContent = primary.uscsDescription;
    document.getElementById("statD50").textContent = `${primary.d50Cm.toFixed(2)} cm`;
    document.getElementById("statD84").textContent = `${primary.d84Cm.toFixed(2)} cm`;
    document.getElementById("statManning").textContent = primary.manningStricklerN.toFixed(3);
    if (cdfModelTag) cdfModelTag.textContent = primary.modelTitle;
    document.getElementById("qD10").textContent = `${primary.d10Cm.toFixed(1)} cm`;
    document.getElementById("qD30").textContent = `${primary.d30Cm.toFixed(1)} cm`;
    document.getElementById("qD60").textContent = `${primary.d60Cm.toFixed(1)} cm`;
    document.getElementById("qD65").textContent = `${primary.d65Cm.toFixed(1)} cm`;
    document.getElementById("qD90").textContent = `${primary.d90Cm.toFixed(1)} cm`;
    document.getElementById("qCuCc").textContent = `${primary.cu.toFixed(1)} / ${primary.cc.toFixed(2)}`;
    document.getElementById("qSigma").textContent = primary.geometricSortingSigmaG.toFixed(2);
    document.getElementById("qArch").textContent = primary.modelTitle;

    const raw = state.rawOutputsByModel[primary.modelId];
    const cpuRef = getCpuReference(primary.modelId);
    const par = cpuRef ? compareArrays(raw.pdf21, cpuRef.pdf21) : null;
    const dmErr = cpuRef ? Math.abs(raw.dmDirectCm - cpuRef.dm_direct_cm) : null;
    document.getElementById("aAccel").textContent =
      primary.actualAccelerator.toUpperCase() + (primary.fallbackFromWebgpu ? " (WASM fallback)" : "");
    document.getElementById("aParity").textContent = par ? `cos ${par.cos_sim?.toFixed(4)} | Δdm ${dmErr.toFixed(3)}` : "Uploaded (No Ref)";
    document.getElementById("aLatency").textContent = `${primary.inferenceTimeMs.toFixed(1)} ms / ${primary.compileMs.toFixed(0)} ms`;
    document.getElementById("aLoop").textContent = primary.exitStep ? `T=${primary.exitStep}/${primary.maxSteps}` : "Static";
    document.getElementById("aGsd").textContent = `${gsdCmPerPx.toFixed(3)} (${gsdScaleFactor.toFixed(2)}x)`;
    document.getElementById("aGtErr").textContent = demoTile ? `${Math.abs(primary.primaryDmCm - demoTile.gt_dm_cm).toFixed(2)} cm` : "—";

    exportCsvBtn.disabled = false;
    exportJsonBtn.disabled = false;
  }

  // Render benchmark table
  const orderedIds = state.comparisonOrder.length ? state.comparisonOrder : Object.keys(state.metricsByModel);
  const rowsHtml = orderedIds
    .map((mid) => {
      const m = state.metricsByModel[mid];
      const raw = state.rawOutputsByModel[mid];
      if (!m || !raw) return "";
      const ref = getCpuReference(mid);
      const par = ref ? compareArrays(raw.pdf21, ref.pdf21) : null;
      const selectedCls = mid === state.selectedModelId ? "selected" : "";
      const accLabel = m.actualAccelerator.toUpperCase() + (m.fallbackFromWebgpu ? "*" : "");
      return `<tr class="bench-row ${selectedCls}" data-model-id="${mid}">
        <td><span class="dot" style="background:${modelAccent(mid)}"></span>${m.modelTitle}</td>
        <td>${accLabel}</td>
        <td>${m.primaryDmCm.toFixed(2)} cm</td>
        <td>${m.dmFehrCm.toFixed(2)} cm</td>
        <td>${m.d50Cm.toFixed(1)} cm</td>
        <td>${m.uscsCode}</td>
        <td>${par ? par.cos_sim?.toFixed(4) : "—"}</td>
        <td>${m.inferenceTimeMs.toFixed(1)} ms</td>
      </tr>`;
    })
    .filter(Boolean);

  if (rowsHtml.length) {
    benchBody.innerHTML = rowsHtml.join("");
    benchBody.querySelectorAll("tr.bench-row").forEach((tr) => {
      tr.addEventListener("click", () => {
        const mid = tr.getAttribute("data-model-id");
        if (mid) selectModel(mid, !state.metricsByModel[mid]);
      });
    });
    benchSummary.textContent = `${rowsHtml.length}/7 models ready • GSD ${gsdCmPerPx.toFixed(3)} cm/px`;
  }

  renderCharts();
  renderUploadStrip();
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function makeThumbnailDataUrl(tileRgba) {
  const fullC = document.createElement("canvas");
  fullC.width = INPUT_WIDTH;
  fullC.height = INPUT_HEIGHT;
  fullC.getContext("2d").putImageData(new ImageData(new Uint8ClampedArray(tileRgba), INPUT_WIDTH, INPUT_HEIGHT), 0, 0);
  const thumbC = document.createElement("canvas");
  thumbC.width = 40;
  thumbC.height = 100;
  thumbC.getContext("2d").drawImage(fullC, 0, 0, thumbC.width, thumbC.height);
  return thumbC.toDataURL("image/jpeg", 0.8);
}

function renderUploadStrip() {
  if (!uploadStripWrap || !uploadStrip) return;
  if (!state.uploadedItems.length) {
    uploadStripWrap.style.display = "none";
    uploadStrip.innerHTML = "";
    return;
  }
  uploadStripWrap.style.display = "flex";
  const doneItems = state.uploadedItems.filter((it) => it.status === "done");
  if (uploadStripCount) {
    uploadStripCount.textContent = `Uploaded Images (${doneItems.length}/${state.uploadedItems.length} analyzed)`;
  }
  if (exportBatchCsvBtn) {
    exportBatchCsvBtn.style.display = doneItems.length >= 2 ? "inline-flex" : "none";
  }
  const { gsdScaleFactor } = computeCurrentGsd();
  uploadStrip.innerHTML = state.uploadedItems
    .map((item) => {
      const raw = item.rawOutputsByModel[state.selectedModelId] || Object.values(item.rawOutputsByModel)[0] || null;
      let subText = "Queued...";
      let subCls = "";
      if (item.status === "error") {
        subText = `Error: ${item.error || "failed"}`;
        subCls = "err";
      } else if (raw) {
        const m = analyzeFromPdf21({
          modelId: raw.modelId,
          modelTitle: raw.modelTitle,
          rawPdf21: raw.pdf21,
          gsdScaleFactor,
          rawDirectDmCm: raw.dmDirectCm,
        });
        subText = `${m.primaryDmCm.toFixed(2)} cm • D50 ${m.d50Cm.toFixed(1)} • ${m.uscsCode}`;
        subCls = "ok";
      } else if (item.status === "running") {
        subText = "Analyzing...";
      }
      const activeCls = item.id === state.activeUploadId ? "active" : "";
      return `<div class="upload-item ${activeCls}" data-upload-id="${item.id}" data-status="${item.status}" role="button" tabindex="0">
        <img class="upload-thumb" src="${item.thumbUrl}" alt="${escapeHtml(item.name)}" />
        <div class="upload-item-meta">
          <div class="upload-item-name" title="${escapeHtml(item.name)}">${escapeHtml(item.name)}</div>
          <div class="upload-item-sub ${subCls}">${escapeHtml(subText)}</div>
        </div>
      </div>`;
    })
    .join("");

  uploadStrip.querySelectorAll(".upload-item").forEach((el) => {
    const id = el.getAttribute("data-upload-id");
    el.addEventListener("click", () => activateUploadedItem(id));
    el.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" || ev.key === " ") {
        ev.preventDefault();
        activateUploadedItem(id);
      }
    });
  });
}

async function activateUploadedItem(itemId) {
  const item = state.uploadedItems.find((x) => x.id === itemId);
  if (!item) return;
  stopCamera();
  state.activeUploadId = item.id;
  state.isUploadedInput = true;
  state.inputLabel = item.name;
  state.activeFloatNhwc = item.floatNhwc;
  state.activeTileRgba = item.tileRgba;
  state.rawOutputsByModel = { ...item.rawOutputsByModel };
  state.metricsByModel = {};
  state.comparisonOrder = Object.keys(item.rawOutputsByModel);
  state.inspectedSieveIdx = -1;
  document.querySelectorAll(".tile-btn").forEach((b) => b.classList.remove("active"));
  tileCaption.textContent = item.name;
  tileGtTag.textContent = `${item.srcW}x${item.srcH} -> 200x500`;
  state.hoverBinIdx = -1;
  state.hoverPebbleId = -1;
  state.activeSpatialFeatures =
    item.spatialFeatures ||
    item.rawOutputsByModel[state.selectedModelId]?.spatialFeatures ||
    Object.values(item.rawOutputsByModel).find((r) => r?.spatialFeatures)?.spatialFeatures ||
    null;
  state.segmentation = item.segmentation || segmentGravelPebbles(prepRgbaFallback(item), INPUT_WIDTH, INPUT_HEIGHT);
  item.segmentation = state.segmentation;
  enrichSegmentationWithSpatialFeatures(state.segmentation, state.activeSpatialFeatures);
  state.pebbleSprites = item.pebbleSprites || new Map();
  item.pebbleSprites = state.pebbleSprites;
  updateSceneControlsUi();
  renderTileCanvas();
  renderUploadStrip();
  if (!state.rawOutputsByModel[state.selectedModelId] && !state.isBusy) {
    await runSingleModel(state.selectedModelId);
  } else {
    recomputeScaledMetricsAndRender();
  }
}

function prepRgbaFallback(item) {
  return item.tileRgba;
}

async function loadDemoTile(slotIdx) {
  stopCamera();
  state.activeUploadId = null;
  state.isUploadedInput = false;
  state.activeDemoSlot = slotIdx;
  document.querySelectorAll(".tile-btn").forEach((b) => {
    b.classList.toggle("active", Number(b.getAttribute("data-tile")) === slotIdx);
  });
  const tileMeta = state.demoMeta?.tiles?.[slotIdx];
  const fileName = tileMeta?.file_name || `sample_tile_${slotIdx}.png`;
  state.inputLabel = tileMeta ? `Tile #${slotIdx + 1}: ${tileMeta.tile_name}` : `Tile #${slotIdx + 1}`;
  tileCaption.textContent = state.inputLabel;
  tileGtTag.textContent = tileMeta ? `GT ${Number(tileMeta.gt_dm_cm).toFixed(2)} cm` : "200x500";

  const img = new Image();
  await new Promise((resolve, reject) => {
    img.onload = resolve;
    img.onerror = () => reject(new Error(`Failed loading sample_tiles/${fileName}`));
    img.src = `./sample_tiles/${fileName}`;
  });
  const tmpCanvas = document.createElement("canvas");
  tmpCanvas.width = img.naturalWidth;
  tmpCanvas.height = img.naturalHeight;
  const ctx = tmpCanvas.getContext("2d");
  ctx.drawImage(img, 0, 0);
  const rgba = ctx.getImageData(0, 0, img.naturalWidth, img.naturalHeight).data;
  const prep = preprocessRgbaToTile(rgba, img.naturalWidth, img.naturalHeight);
  state.activeFloatNhwc = prep.floatNhwc;
  state.activeTileRgba = prep.tileRgba;
  state.rawOutputsByModel = {};
  state.metricsByModel = {};
  state.comparisonOrder = [];
  state.inspectedSieveIdx = -1;
  state.hoverBinIdx = -1;
  state.hoverPebbleId = -1;
  state.activeSpatialFeatures = null;
  state.segmentation = segmentGravelPebbles(prep.tileRgba, INPUT_WIDTH, INPUT_HEIGHT);
  state.pebbleSprites = new Map();
  updateSceneControlsUi();
  renderTileCanvas();
  renderUploadStrip();
}

async function setImageFromSourceElement(el, srcW, srcH, label, { addToUploadStrip = false } = {}) {
  const tmp = document.createElement("canvas");
  tmp.width = srcW;
  tmp.height = srcH;
  const ctx = tmp.getContext("2d");
  ctx.drawImage(el, 0, 0, srcW, srcH);
  const rgba = ctx.getImageData(0, 0, srcW, srcH).data;
  const prep = preprocessRgbaToTile(rgba, srcW, srcH);
  const seg = segmentGravelPebbles(prep.tileRgba, INPUT_WIDTH, INPUT_HEIGHT);
  const spriteMap = new Map();

  let uploadItem = null;
  if (addToUploadStrip) {
    uploadItem = {
      id: `up_${uploadSeq++}`,
      name: label,
      srcW,
      srcH,
      thumbUrl: makeThumbnailDataUrl(prep.tileRgba),
      floatNhwc: prep.floatNhwc,
      tileRgba: prep.tileRgba,
      rawOutputsByModel: {},
      segmentation: seg,
      pebbleSprites: spriteMap,
      spatialFeatures: null,
      status: "running",
      error: null,
    };
    state.uploadedItems.push(uploadItem);
    state.activeUploadId = uploadItem.id;
  } else {
    state.activeUploadId = null;
  }

  state.isUploadedInput = true;
  state.inputLabel = label;
  state.activeFloatNhwc = prep.floatNhwc;
  state.activeTileRgba = prep.tileRgba;
  state.rawOutputsByModel = {};
  state.metricsByModel = {};
  state.comparisonOrder = [];
  state.inspectedSieveIdx = -1;
  state.hoverBinIdx = -1;
  state.hoverPebbleId = -1;
  state.activeSpatialFeatures = null;
  state.segmentation = seg;
  state.pebbleSprites = spriteMap;
  document.querySelectorAll(".tile-btn").forEach((b) => b.classList.remove("active"));
  tileCaption.textContent = label;
  tileGtTag.textContent = `${srcW}x${srcH} -> 200x500`;
  updateSceneControlsUi();
  renderTileCanvas();
  renderUploadStrip();
  return uploadItem;
}

async function decodeImageFileToSource(file) {
  const img = new Image();
  const url = URL.createObjectURL(file);
  try {
    await new Promise((res, rej) => {
      img.onload = res;
      img.onerror = () => rej(new Error(`Could not decode ${file.name || "image"}`));
      img.src = url;
    });
    return { img, srcW: img.naturalWidth, srcH: img.naturalHeight };
  } finally {
    URL.revokeObjectURL(url);
  }
}

async function handleUploadedFiles(fileList) {
  const files = Array.from(fileList || []).filter(
    (f) => f && (f.type?.startsWith("image/") || /\.(png|jpe?g|webp|bmp|gif)$/i.test(f.name || ""))
  );
  if (!files.length) return;
  stopCamera();

  while (state.isBusy) {
    await new Promise((r) => setTimeout(r, 40));
  }

  for (const file of files) {
    const label = file.name || `Image #${uploadSeq}`;
    let uploadItem = null;
    try {
      const { img, srcW, srcH } = await decodeImageFileToSource(file);
      uploadItem = await setImageFromSourceElement(img, srcW, srcH, label, { addToUploadStrip: true });
      const res = await runSingleModel(state.selectedModelId);
      if (uploadItem && res) {
        uploadItem.rawOutputsByModel[res.modelId] = res;
        uploadItem.status = "done";
      }
    } catch (err) {
      if (uploadItem) {
        uploadItem.status = "error";
        uploadItem.error = err?.message || String(err);
      }
      log(`Upload failed (${label}): ${err?.message || err}`);
    }
    renderUploadStrip();
  }
}

function updateBudgetUi() {
  const m = BUNDLED_MODELS.find((x) => x.id === state.selectedModelId);
  budgetWrap.style.display = m?.isAdaptiveLoop ? "grid" : "none";
  budgetWrap.querySelectorAll("button[data-budget]").forEach((btn) => {
    btn.classList.toggle("active", btn.getAttribute("data-budget") === state.budgetKey);
  });
}

async function selectModel(modelId, autoRunIfMissing = true) {
  state.selectedModelId = modelId;
  modelSelect.value = modelId;
  updateBudgetUi();
  if (autoRunIfMissing && state.activeFloatNhwc && !state.rawOutputsByModel[modelId]) {
    await runSingleModel(modelId);
  } else {
    recomputeScaledMetricsAndRender();
  }
}

async function runSingleModel(modelId = state.selectedModelId) {
  if (!state.activeFloatNhwc || state.isBusy) return null;
  state.isBusy = true;
  runBtn.disabled = true;
  compareAllBtn.disabled = true;
  const budget = LOOP_BUDGET_MODES[state.budgetKey] || LOOP_BUDGET_MODES.AUTO_EARLY_EXIT;
  setStatus("Analyzing...", "warn");
  try {
    const res = await callWorker("run_model", {
      modelId,
      imageNhwc: state.activeFloatNhwc,
      requestedAccelerator: state.acceleratorMode,
      maxSteps: budget.maxSteps,
      jsdThreshold: budget.jsdThreshold,
      baseUrl: window.location.href,
      cacheName: MODEL_CACHE_NAME,
    });
    state.rawOutputsByModel[modelId] = res;
    if (!state.comparisonOrder.includes(modelId)) state.comparisonOrder.push(modelId);
    if (res.spatialFeatures) {
      state.activeSpatialFeatures = res.spatialFeatures;
      state.ctmTickIdx = -1;
      enrichSegmentationWithSpatialFeatures(state.segmentation, res.spatialFeatures);
    }
    if (state.activeUploadId) {
      const upItem = state.uploadedItems.find((x) => x.id === state.activeUploadId);
      if (upItem) {
        upItem.rawOutputsByModel[modelId] = res;
        if (res.spatialFeatures) upItem.spatialFeatures = res.spatialFeatures;
        upItem.status = "done";
        upItem.error = null;
      }
    }
    updateSceneControlsUi();
    recomputeScaledMetricsAndRender();
    setStatus("Runs 100% in your browser", "ok");
    downloadProgressEl.textContent = `${res.modelTitle} ready (${res.actualAccelerator.toUpperCase()} • ${res.inferenceTimeMs.toFixed(0)} ms)`;
    log(
      `${res.modelTitle} [${res.actualAccelerator}${res.fallbackFromWebgpu ? " fallback" : ""}]: dm=${res.dmDirectCm.toFixed(2)} cm, infer=${res.inferenceTimeMs.toFixed(1)} ms`
    );
    return res;
  } catch (err) {
    setStatus("Error", "err");
    log(`ERROR: ${err.message}`);
    throw err;
  } finally {
    state.isBusy = false;
    runBtn.disabled = false;
    compareAllBtn.disabled = false;
  }
}

async function compareAllModels() {
  if (!state.activeFloatNhwc || state.isBusy) return null;
  if (advancedDrawer) advancedDrawer.open = true;
  state.isBusy = true;
  runBtn.disabled = true;
  compareAllBtn.disabled = true;
  const budget = LOOP_BUDGET_MODES[state.budgetKey] || LOOP_BUDGET_MODES.AUTO_EARLY_EXIT;
  setStatus("Comparing all 7 models...", "warn");
  try {
    const list = await callWorker("compare_all", {
      imageNhwc: state.activeFloatNhwc,
      requestedAccelerator: state.acceleratorMode,
      maxSteps: budget.maxSteps,
      jsdThreshold: budget.jsdThreshold,
      baseUrl: window.location.href,
      cacheName: MODEL_CACHE_NAME,
    });
    state.comparisonOrder = list.map((r) => r.modelId);
    for (const r of list) {
      state.rawOutputsByModel[r.modelId] = r;
      if (r.spatialFeatures) {
        state.activeSpatialFeatures = r.spatialFeatures;
        state.ctmTickIdx = -1;
        enrichSegmentationWithSpatialFeatures(state.segmentation, r.spatialFeatures);
      }
    }
    if (state.activeUploadId) {
      const upItem = state.uploadedItems.find((x) => x.id === state.activeUploadId);
      if (upItem) {
        for (const r of list) {
          upItem.rawOutputsByModel[r.modelId] = r;
          if (r.spatialFeatures) upItem.spatialFeatures = r.spatialFeatures;
        }
        upItem.status = "done";
      }
    }
    updateSceneControlsUi();
    recomputeScaledMetricsAndRender();
    requestAnimationFrame(() => renderCharts());
    setStatus("All 7 benchmarked locally", "ok");
    const gpuCnt = list.filter((r) => r.actualAccelerator === "webgpu").length;
    const wasmCnt = list.length - gpuCnt;
    downloadProgressEl.textContent = `All ${list.length} models ready (${gpuCnt} WebGPU, ${wasmCnt} WASM)`;
    log(`Completed 7-architecture benchmark in browser (${list.map((r) => `${r.modelId}:${r.actualAccelerator}`).join(", ")})`);
    return list;
  } catch (err) {
    setStatus("Error", "err");
    log(`ERROR (Compare All): ${err.message}`);
    throw err;
  } finally {
    state.isBusy = false;
    runBtn.disabled = false;
    compareAllBtn.disabled = false;
  }
}

function stopCamera() {
  if (state.cameraStream) {
    state.cameraStream.getTracks().forEach((t) => t.stop());
    state.cameraStream = null;
  }
  cameraVideo.srcObject = null;
  cameraVideo.style.display = "none";
  tileCanvas.style.display = "block";
  captureCamBtn.style.display = "none";
  cameraBtn.classList.remove("active");
  cameraBtn.textContent = "Live Camera";
}

async function toggleCamera() {
  if (state.cameraStream) {
    stopCamera();
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" }, audio: false });
    state.cameraStream = stream;
    cameraVideo.srcObject = stream;
    cameraVideo.style.display = "block";
    tileCanvas.style.display = "none";
    captureCamBtn.style.display = "inline-flex";
    cameraBtn.classList.add("active");
    cameraBtn.textContent = "Stop Camera";
    log("Camera stream started. Aim nadir over gravel bed and click Scan Frame.");
  } catch (err) {
    log(`Camera unavailable: ${err.message}`);
  }
}

function downloadBlob(filename, content, mime) {
  const blob = new Blob([content], { type: mime });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1500);
}

// --- Event Listeners ---
acceleratorSelect.addEventListener("change", async () => {
  state.acceleratorMode = acceleratorSelect.value;
  state.rawOutputsByModel = {};
  state.activeSpatialFeatures = null;
  if (state.activeUploadId) {
    const upItem = state.uploadedItems.find((x) => x.id === state.activeUploadId);
    if (upItem) {
      upItem.rawOutputsByModel = {};
      upItem.spatialFeatures = null;
    }
  }
  await runSingleModel(state.selectedModelId);
});

modelSelect.addEventListener("change", () => selectModel(modelSelect.value, true));

budgetWrap.querySelectorAll("button[data-budget]").forEach((btn) => {
  btn.addEventListener("click", async () => {
    state.budgetKey = btn.getAttribute("data-budget");
    updateBudgetUi();
    await runSingleModel("loop_grain_vit_adaptive");
  });
});

document.querySelectorAll(".tile-btn").forEach((btn) => {
  btn.addEventListener("click", async () => {
    const slot = Number(btn.getAttribute("data-tile"));
    await loadDemoTile(slot);
    if (state.comparisonOrder.length > 1) await compareAllModels();
    else await runSingleModel(state.selectedModelId);
  });
});

runBtn.addEventListener("click", () => runSingleModel(state.selectedModelId));
compareAllBtn.addEventListener("click", () => compareAllModels());

fileInput.addEventListener("change", async () => {
  const files = fileInput.files ? Array.from(fileInput.files) : [];
  fileInput.value = "";
  if (files.length) await handleUploadedFiles(files);
});

if (dropZone) {
  dropZone.addEventListener("click", (ev) => {
    if (ev.target.closest("label, button, select, input, a")) return;
    fileInput.click();
  });
  dropZone.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" || ev.key === " ") {
      ev.preventDefault();
      fileInput.click();
    }
  });
  ["dragenter", "dragover"].forEach((evt) => {
    dropZone.addEventListener(evt, (ev) => {
      ev.preventDefault();
      dropZone.classList.add("drag-over");
    });
  });
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));
  dropZone.addEventListener("drop", async (ev) => {
    ev.preventDefault();
    dropZone.classList.remove("drag-over");
    if (ev.dataTransfer?.files?.length) {
      await handleUploadedFiles(ev.dataTransfer.files);
    }
  });
}

window.addEventListener("dragover", (ev) => ev.preventDefault());
window.addEventListener("drop", (ev) => ev.preventDefault());
window.addEventListener("paste", async (ev) => {
  const items = ev.clipboardData?.items;
  if (!items) return;
  const imgFiles = [];
  for (const it of items) {
    if (it.kind === "file" && it.type?.startsWith("image/")) {
      const f = it.getAsFile();
      if (f) imgFiles.push(f);
    }
  }
  if (imgFiles.length) await handleUploadedFiles(imgFiles);
});

cameraBtn.addEventListener("click", () => toggleCamera());
captureCamBtn.addEventListener("click", async () => {
  if (!state.cameraStream || !cameraVideo.videoWidth) return;
  const camLabel = `Camera Capture #${uploadSeq}`;
  const upItem = await setImageFromSourceElement(cameraVideo, cameraVideo.videoWidth, cameraVideo.videoHeight, camLabel, {
    addToUploadStrip: true,
  });
  stopCamera();
  try {
    const res = await runSingleModel(state.selectedModelId);
    if (upItem && res) {
      upItem.rawOutputsByModel[res.modelId] = res;
      upItem.status = "done";
    }
  } catch (err) {
    if (upItem) {
      upItem.status = "error";
      upItem.error = err?.message || String(err);
    }
  }
  renderUploadStrip();
});

if (sceneModeBar) {
  sceneModeBar.querySelectorAll("button[data-scene-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const m = btn.getAttribute("data-scene-mode");
      if (m === "mesh") {
        state.showMeshOverlay = !state.showMeshOverlay;
        if (state.showMeshOverlay && state.sceneMode === "photo") {
          state.sceneMode = "mesh";
        } else if (!state.showMeshOverlay && state.sceneMode === "mesh") {
          state.sceneMode = "photo";
        }
      } else {
        state.sceneMode = m;
      }
      updateSceneControlsUi();
      renderTileCanvas();
    });
  });
} else {
  toggleMeshBtn.addEventListener("click", () => {
    state.showMeshOverlay = !state.showMeshOverlay;
    toggleMeshBtn.classList.toggle("active", state.showMeshOverlay);
    renderTileCanvas();
  });
}

if (ctmSubBar) {
  ctmSubBar.querySelectorAll("button[data-ctm-sub]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.ctmSubMode = btn.getAttribute("data-ctm-sub");
      updateSceneControlsUi();
      renderTileCanvas();
    });
  });
}

if (togglePebbleBgBtn) {
  togglePebbleBgBtn.addEventListener("click", () => {
    state.showPebbleBg = !state.showPebbleBg;
    updateSceneControlsUi();
    renderCharts();
  });
}

tileCanvas.addEventListener("mousemove", (ev) => {
  if (!state.segmentation) return;
  const rect = tileCanvas.getBoundingClientRect();
  const tx = ((ev.clientX - rect.left) / Math.max(1, rect.width)) * INPUT_WIDTH;
  const ty = ((ev.clientY - rect.top) / Math.max(1, rect.height)) * INPUT_HEIGHT;
  const scale = computeCurrentGsd().gsdScaleFactor || 1.0;
  const hit = lookupPebbleAtPoint(state.segmentation, tx, ty, scale);
  if (hit) {
    if (state.hoverPebbleId !== hit.pebble.id || state.hoverBinIdx !== hit.binIdx) {
      state.hoverPebbleId = hit.pebble.id;
      state.hoverBinIdx = hit.binIdx;
      const nnTxt = hit.pebble.neuralDmCm ? ` • CTM ${(hit.pebble.neuralDmCm * scale).toFixed(2)} cm` : "";
      cdfHoverReadout.textContent = `Pebble #${hit.pebble.id}: b-axis ${hit.dCm.toFixed(2)} cm${nnTxt} • Bin [${EDGES_CM[hit.binIdx] * scale}..${EDGES_CM[hit.binIdx + 1] * scale} cm]`;
      scheduleHoverPaint();
    }
  } else if (state.hoverPebbleId !== -1 || state.hoverBinIdx !== -1) {
    state.hoverPebbleId = -1;
    state.hoverBinIdx = -1;
    cdfHoverReadout.textContent = "Hover photo or curve to highlight matching stone sizes";
    scheduleHoverPaint();
  }
});

tileCanvas.addEventListener("mouseleave", () => {
  if (state.hoverPebbleId !== -1 || state.hoverBinIdx !== -1) {
    state.hoverPebbleId = -1;
    state.hoverBinIdx = -1;
    cdfHoverReadout.textContent = "Hover photo or curve to highlight matching stone sizes";
    scheduleHoverPaint();
  }
});

if (advancedDrawer) {
  advancedDrawer.addEventListener("toggle", () => {
    if (advancedDrawer.open) requestAnimationFrame(() => renderCharts());
  });
}

if (statScaleReadout) {
  statScaleReadout.addEventListener("click", () => {
    if (advancedDrawer) {
      advancedDrawer.open = true;
      advancedDrawer.scrollIntoView({ behavior: "smooth", block: "nearest" });
      requestAnimationFrame(() => renderCharts());
    }
  });
}

toggleOverlayBtn.addEventListener("click", () => {
  state.compareAllOverlay = !state.compareAllOverlay;
  toggleOverlayBtn.textContent = state.compareAllOverlay ? "All 7 Overlay" : "Single Curve";
  toggleOverlayBtn.classList.toggle("active", state.compareAllOverlay);
  renderCharts();
});

calModeSelect.addEventListener("change", () => {
  const m = calModeSelect.value;
  heightTiltSliders.style.display = m === "height_tilt" ? "flex" : "none";
  refWidthSliderWrap.style.display = m === "ref_width" ? "grid" : "none";
  state.pebbleSprites = new Map();
  updateSceneControlsUi();
  recomputeScaledMetricsAndRender();
});

heightSlider.addEventListener("input", () => {
  heightVal.textContent = `${Number(heightSlider.value).toFixed(2)} m`;
  state.pebbleSprites = new Map();
  updateSceneControlsUi();
  recomputeScaledMetricsAndRender();
});
tiltSlider.addEventListener("input", () => {
  tiltVal.textContent = `${Number(tiltSlider.value).toFixed(1)}°`;
  state.pebbleSprites = new Map();
  updateSceneControlsUi();
  recomputeScaledMetricsAndRender();
});
refWidthSlider.addEventListener("input", () => {
  refWidthVal.textContent = `${Number(refWidthSlider.value).toFixed(0)} cm`;
  state.pebbleSprites = new Map();
  updateSceneControlsUi();
  recomputeScaledMetricsAndRender();
});

cdfCanvas.addEventListener("mousemove", (ev) => {
  const primary = state.metricsByModel[state.selectedModelId];
  if (!primary) return;
  const rect = cdfCanvas.getBoundingClientRect();
  const x = ev.clientX - rect.left;
  const scale = primary.gsdScaleFactor;
  const leftPad = 42;
  const rightPad = 16;
  const plotW = Math.max(20, rect.width - leftPad - rightPad);
  const lnMin = Math.log(0.8 * scale);
  const lnMax = Math.log(200.0 * scale);
  const t = Math.max(0, Math.min(1, (x - leftPad) / plotW));
  const dHover = Math.exp(lnMin + t * (lnMax - lnMin));
  let binIdx = 20;
  for (let b = 0; b < 21; b++) {
    if (dHover < EDGES_CM[b + 1] * scale) {
      binIdx = b;
      break;
    }
  }
  if (state.hoverBinIdx !== binIdx || state.hoverPebbleId !== -1) {
    state.hoverBinIdx = binIdx;
    state.hoverPebbleId = -1;
    const nInBin = state.segmentation ? groupPebblesBySieveBin(state.segmentation.pebbles, scale)[binIdx].length : 0;
    const passPct = (primary.cdf22[binIdx + 1] * 100).toFixed(1);
    cdfHoverReadout.textContent = `Bin [${(EDGES_CM[binIdx] * scale).toFixed(1)}..${(EDGES_CM[binIdx + 1] * scale).toFixed(1)} cm]: ${nInBin} segmented clast(s) • ${passPct}% passing`;
    scheduleHoverPaint();
  }
});

cdfCanvas.addEventListener("mouseleave", () => {
  if (state.hoverBinIdx !== -1 || state.hoverPebbleId !== -1) {
    state.hoverBinIdx = -1;
    state.hoverPebbleId = -1;
    cdfHoverReadout.textContent = "Hover photo or curve to highlight matching stone sizes";
    scheduleHoverPaint();
  }
});

cdfCanvas.addEventListener("click", (ev) => {
  const primary = state.metricsByModel[state.selectedModelId];
  if (!primary) return;
  const rect = cdfCanvas.getBoundingClientRect();
  const x = ev.clientX - rect.left;
  const scale = primary.gsdScaleFactor;
  const leftPad = 42;
  const rightPad = 16;
  const plotW = Math.max(20, rect.width - leftPad - rightPad);
  const lnMin = Math.log(0.8 * scale);
  const lnMax = Math.log(200.0 * scale);
  let bestIdx = -1;
  let bestDist = Infinity;
  for (let i = 1; i <= 21; i++) {
    const dCm = Math.min(200.0 * scale, Math.max(0.8 * scale, EDGES_CM[i] * scale));
    const px = leftPad + ((Math.log(dCm) - lnMin) / Math.max(lnMax - lnMin, 1e-5)) * plotW;
    const dist = Math.abs(x - px);
    if (dist < bestDist) {
      bestDist = dist;
      bestIdx = i;
    }
  }
  state.inspectedSieveIdx = state.inspectedSieveIdx === bestIdx ? -1 : bestIdx;
  renderCharts();
});

clearCacheBtn.addEventListener("click", async () => {
  await callWorker("clear_models");
  await clearModelCache(MODEL_CACHE_NAME);
  downloadProgressEl.textContent = "Cleared Browser Cache API.";
  log("Cleared LiteRT Cache API weights and compiled worker cache.");
});

exportCsvBtn.addEventListener("click", () => {
  const rows = state.comparisonOrder.map((id) => state.metricsByModel[id]).filter(Boolean);
  if (!rows.length) return;
  const g = computeCurrentGsd();
  downloadBlob(`grainloop_${state.inputLabel.replace(/[^a-zA-Z0-9_-]+/g, "_")}.csv`, buildGradationCsv(rows, g), "text/csv");
});

if (exportBatchCsvBtn) {
  exportBatchCsvBtn.addEventListener("click", () => {
    const g = computeCurrentGsd();
    const rows = state.uploadedItems
      .map((item) => {
        const raw = item.rawOutputsByModel[state.selectedModelId] || Object.values(item.rawOutputsByModel)[0] || null;
        if (!raw) return null;
        return analyzeFromPdf21({
          modelId: raw.modelId,
          modelTitle: `${item.name} — ${raw.modelTitle}`,
          rawPdf21: raw.pdf21,
          gsdScaleFactor: g.gsdScaleFactor,
          inferenceTimeMs: raw.inferenceTimeMs,
          actualAccelerator: raw.actualAccelerator,
          rawDirectDmCm: raw.dmDirectCm,
          exitStep: raw.exitStep,
        });
      })
      .filter(Boolean);
    if (!rows.length) return;
    downloadBlob("grainloop_uploaded_batch.csv", buildGradationCsv(rows, g), "text/csv");
  });
}

exportJsonBtn.addEventListener("click", () => {
  const primary = state.metricsByModel[state.selectedModelId];
  const rows = state.comparisonOrder.map((id) => state.metricsByModel[id]).filter(Boolean);
  if (!primary) return;
  const g = computeCurrentGsd();
  downloadBlob(
    `grainloop_${state.inputLabel.replace(/[^a-zA-Z0-9_-]+/g, "_")}.json`,
    buildGradationJson(primary, rows, { inputLabel: state.inputLabel, ...g }),
    "application/json"
  );
});

themeBtn.addEventListener("click", () => applyTheme(state.theme === "dark" ? "light" : "dark"));
refsBtn.addEventListener("click", () => refsModal.classList.add("open"));
refsCloseBtn.addEventListener("click", () => refsModal.classList.remove("open"));
refsModal.addEventListener("click", (ev) => {
  if (ev.target === refsModal) refsModal.classList.remove("open");
});
window.addEventListener("keydown", (ev) => {
  if (ev.key === "Escape" && refsModal.classList.contains("open")) {
    refsModal.classList.remove("open");
  }
});

window.addEventListener("resize", () => renderCharts());

function buildAgentReport() {
  const primary = state.metricsByModel[state.selectedModelId] || null;
  const cpuTile = state.cpuRefs?.tiles?.[String(state.activeDemoSlot)]?.models || {};
  const parityByModel = {};
  for (const [mid, raw] of Object.entries(state.rawOutputsByModel)) {
    const ref = cpuTile[mid];
    if (ref) {
      parityByModel[mid] = {
        actual_accelerator: raw.actualAccelerator,
        fallback_from_webgpu: Boolean(raw.fallbackFromWebgpu),
        infer_ms: raw.inferenceTimeMs,
        compile_ms: raw.compileMs,
        pdf_parity: compareArrays(raw.pdf21, ref.pdf21),
        dm_abs_err_cm: Number(Math.abs(raw.dmDirectCm - ref.dm_direct_cm).toFixed(6)),
        cpu_dm_cm: ref.dm_direct_cm,
        web_dm_cm: raw.dmDirectCm,
      };
    }
  }
  return {
    webgpu_supported: Boolean(state.caps?.webgpuSupported),
    adapter: state.caps?.adapterInfo || null,
    crossOriginIsolated: Boolean(state.caps?.crossOriginIsolated),
    active_tile_slot: state.activeDemoSlot,
    selected_model_id: state.selectedModelId,
    primary_metrics: primary,
    models_run: Object.keys(state.rawOutputsByModel),
    parity_by_model: parityByModel,
  };
}

window.GRAINLOOP_AGENT_API = {
  version: "1.1.0",
  skillUrl: "./skills/grainloop-edge-webgpu/SKILL.md",
  llmsUrl: "./llms.txt",
  getSkillMarkdown: async () => {
    const el = document.getElementById("grainloop-agent-skill");
    if (el?.textContent?.trim()) return el.textContent.trim();
    const resp = await fetch("./skills/grainloop-edge-webgpu/SKILL.md");
    if (!resp.ok) throw new Error(`HTTP ${resp.status} fetching SKILL.md`);
    return await resp.text();
  },
  getState: buildAgentReport,
  getSegmentationSummary: () => {
    const scale = computeCurrentGsd().gsdScaleFactor || 1.0;
    const bins = state.segmentation ? groupPebblesBySieveBin(state.segmentation.pebbles, scale) : [];
    const nonEmptyBins = bins.filter((arr) => arr.length > 0).length;
    return {
      pebbleCount: state.segmentation?.pebbles?.length || 0,
      nonEmptyBins,
      sceneMode: state.sceneMode,
      ctmSubMode: state.ctmSubMode,
      showPebbleBg: state.showPebbleBg,
      hasSpatialFeatures: Boolean(state.activeSpatialFeatures?.stepDeltaMaps?.length && state.activeSpatialFeatures?.stepDenseDmMaps?.length),
      tickCount: state.activeSpatialFeatures?.stepDeltaMaps?.length || 0,
      fgCoverage: Number((state.segmentation?.fgCoverage || 0).toFixed(3)),
    };
  },
  getUploadedItems: () =>
    state.uploadedItems.map((it) => ({
      id: it.id,
      name: it.name,
      srcW: it.srcW,
      srcH: it.srcH,
      status: it.status,
      error: it.error,
      active: it.id === state.activeUploadId,
      raw: it.rawOutputsByModel[state.selectedModelId] || Object.values(it.rawOutputsByModel)[0] || null,
      allRaw: it.rawOutputsByModel,
    })),
  selectTile: loadDemoTile,
  selectModel: (id) => selectModel(id, true),
  setTheme: applyTheme,
  setSceneMode: (mode, subMode = null) => {
    state.sceneMode = mode;
    if (subMode) state.ctmSubMode = subMode;
    updateSceneControlsUi();
    renderTileCanvas();
  },
  setGsdCalibration: ({ mode = "nominal", cameraHeightMeters, nadirTiltDeg, referenceWidthCm } = {}) => {
    const normalizedMode = mode === "default" ? "nominal" : mode;
    const allowed = new Set(["nominal", "height_tilt", "ref_width"]);
    const nextMode = allowed.has(normalizedMode) ? normalizedMode : "nominal";
    calModeSelect.value = nextMode;
    heightTiltSliders.style.display = nextMode === "height_tilt" ? "flex" : "none";
    refWidthSliderWrap.style.display = nextMode === "ref_width" ? "grid" : "none";
    if (cameraHeightMeters !== undefined && Number.isFinite(Number(cameraHeightMeters))) {
      heightSlider.value = String(cameraHeightMeters);
      heightVal.textContent = `${Number(heightSlider.value).toFixed(2)} m`;
    }
    if (nadirTiltDeg !== undefined && Number.isFinite(Number(nadirTiltDeg))) {
      tiltSlider.value = String(nadirTiltDeg);
      tiltVal.textContent = `${Number(tiltSlider.value).toFixed(1)}°`;
    }
    if (referenceWidthCm !== undefined && Number.isFinite(Number(referenceWidthCm))) {
      refWidthSlider.value = String(referenceWidthCm);
      refWidthVal.textContent = `${Number(refWidthSlider.value).toFixed(0)} cm`;
    }
    state.pebbleSprites = new Map();
    updateSceneControlsUi();
    recomputeScaledMetricsAndRender();
    return computeCurrentGsd();
  },
  analyzeImageUrl: async (url, { label = "Agent Image", modelId = state.selectedModelId } = {}) => {
    if (!url || typeof url !== "string") throw new Error("analyzeImageUrl requires a URL string");
    const img = new Image();
    img.crossOrigin = "anonymous";
    await new Promise((res, rej) => {
      img.onload = res;
      img.onerror = () => rej(new Error(`Failed loading image URL: ${url}`));
      img.src = url;
    });
    const upItem = await setImageFromSourceElement(
      img,
      img.naturalWidth || img.width,
      img.naturalHeight || img.height,
      label,
      { addToUploadStrip: true }
    );
    try {
      const res = await runSingleModel(modelId);
      if (upItem && res) {
        upItem.rawOutputsByModel[res.modelId] = res;
        upItem.status = "done";
        upItem.error = null;
      }
      renderUploadStrip();
      window.__webgpuReport = buildAgentReport();
      return {
        state: buildAgentReport(),
        segmentation: window.GRAINLOOP_AGENT_API.getSegmentationSummary(),
      };
    } catch (err) {
      if (upItem) {
        upItem.status = "error";
        upItem.error = err?.message || String(err);
      }
      renderUploadStrip();
      throw err;
    }
  },
  runModel: runSingleModel,
  compareAll: compareAllModels,
  exportCsv: () => {
    const rows = state.comparisonOrder.map((id) => state.metricsByModel[id]).filter(Boolean);
    if (!rows.length) throw new Error("No gradation metrics populated yet");
    return buildGradationCsv(rows, computeCurrentGsd());
  },
  exportJson: () => {
    const primary = state.metricsByModel[state.selectedModelId];
    const rows = state.comparisonOrder.map((id) => state.metricsByModel[id]).filter(Boolean);
    if (!primary) throw new Error("No gradation metrics populated yet");
    return buildGradationJson(primary, rows, { inputLabel: state.inputLabel, ...computeCurrentGsd() });
  },
};

async function init() {
  if (params.get("noinit") === "1") return;
  updateSceneControlsUi();
  applyTheme(state.theme);
  updateBudgetUi();
  setStatus("Loading model...", "warn");
  try {
    const [metaResp, refResp, caps] = await Promise.all([
      fetch("./sample_tiles/demo_tiles_metadata.json"),
      fetch("./sample_tiles/cpu_reference_predictions.json"),
      callWorker("probe"),
    ]);
    if (metaResp.ok) state.demoMeta = await metaResp.json();
    if (refResp.ok) state.cpuRefs = await refResp.json();
    state.caps = caps;

    if (caps.webgpuSupported) {
      const devLabel = caps.adapterInfo?.device || caps.adapterInfo?.architecture || caps.adapterInfo?.vendor || "Active";
      adapterBadge.textContent = `WebGPU: ${devLabel}`;
      adapterBadge.className = "badge ok";
      log(`WebGPU adapter ready (${JSON.stringify(caps.adapterInfo)}), WASM dir: ${caps.wasmDir}`);
    } else {
      adapterBadge.textContent = "WASM XNNPACK (No WebGPU)";
      adapterBadge.className = "badge warn";
      log(`WebGPU unavailable; running LiteRT.js XNNPACK WASM (${caps.wasmDir}).`);
    }

    await loadDemoTile(state.activeDemoSlot);

    const autorun = params.get("autorun") !== "0";
    const doCompareAll = params.get("compareAll") === "1";
    if (doCompareAll) {
      await compareAllModels();
    } else if (autorun) {
      await runSingleModel(state.selectedModelId);
    } else {
      setStatus("Ready", "ok");
    }

    window.__webgpuReport = buildAgentReport();
    window.__grainloopDone = true;
  } catch (err) {
    window.__grainloopError = err?.stack || err?.message || String(err);
    setStatus("Error", "err");
    log(`Initialization failed: ${err?.message || err}`);
  }
}

init();
