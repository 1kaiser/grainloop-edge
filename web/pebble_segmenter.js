/**
 * In-Browser Marker-Controlled Watershed Pebble Segmenter, Clipped Scene Heatmaps,
 * Sakana CTM Wave/Synchronization Overlay Mapping, and Sieve-Bin Pebble Grouping.
 * Pure typed-array implementation with zero DOM dependencies (runs in Node & Browser).
 */

import { EDGES_CM, REFERENCE_GSD_CM_PER_PX } from "./gradation_analytics.js";

function gaussianSmooth5Separable(src, width, height) {
  const tmp = new Float32Array(width * height);
  const dst = new Float32Array(width * height);
  // Horizontal [1, 4, 6, 4, 1] / 16
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const xm2 = x >= 2 ? x - 2 : 0;
      const xm1 = x >= 1 ? x - 1 : 0;
      const xp1 = x + 1 < width ? x + 1 : width - 1;
      const xp2 = x + 2 < width ? x + 2 : width - 1;
      tmp[row + x] =
        (src[row + xm2] + 4 * src[row + xm1] + 6 * src[row + x] + 4 * src[row + xp1] + src[row + xp2]) * 0.0625;
    }
  }
  // Vertical
  for (let y = 0; y < height; y++) {
    const ym2 = (y >= 2 ? y - 2 : 0) * width;
    const ym1 = (y >= 1 ? y - 1 : 0) * width;
    const y0 = y * width;
    const yp1 = (y + 1 < height ? y + 1 : height - 1) * width;
    const yp2 = (y + 2 < height ? y + 2 : height - 1) * width;
    for (let x = 0; x < width; x++) {
      dst[y0 + x] = (tmp[ym2 + x] + 4 * tmp[ym1 + x] + 6 * tmp[y0 + x] + 4 * tmp[yp1 + x] + tmp[yp2 + x]) * 0.0625;
    }
  }
  return dst;
}

function boxLocalMean(src, width, height, radius = 12) {
  const stride = width + 1;
  const sat = new Float64Array(stride * (height + 1));
  for (let y = 0; y < height; y++) {
    let rowSum = 0;
    const sOff = y * width;
    const cur = (y + 1) * stride;
    const prev = y * stride;
    for (let x = 0; x < width; x++) {
      rowSum += src[sOff + x];
      sat[cur + x + 1] = sat[prev + x + 1] + rowSum;
    }
  }
  const out = new Float32Array(width * height);
  for (let y = 0; y < height; y++) {
    const y0 = Math.max(0, y - radius);
    const y1 = Math.min(height - 1, y + radius);
    const r0 = y0 * stride;
    const r1 = (y1 + 1) * stride;
    const h = y1 - y0 + 1;
    for (let x = 0; x < width; x++) {
      const x0 = Math.max(0, x - radius);
      const x1 = Math.min(width - 1, x + radius);
      const area = h * (x1 - x0 + 1);
      const sum = sat[r1 + x1 + 1] - sat[r0 + x1 + 1] - sat[r1 + x0] + sat[r0 + x0];
      out[y * width + x] = sum / area;
    }
  }
  return out;
}

function sobelMagnitude(src, width, height) {
  const grad = new Float32Array(width * height);
  let maxG = 0;
  for (let y = 0; y < height; y++) {
    const ym = y > 0 ? y - 1 : 0;
    const yp = y + 1 < height ? y + 1 : height - 1;
    for (let x = 0; x < width; x++) {
      const xm = x > 0 ? x - 1 : 0;
      const xp = x + 1 < width ? x + 1 : width - 1;
      const tl = src[ym * width + xm], tc = src[ym * width + x], tr = src[ym * width + xp];
      const ml = src[y * width + xm], mr = src[y * width + xp];
      const bl = src[yp * width + xm], bc = src[yp * width + x], br = src[yp * width + xp];
      const gx = -tl + tr - 2 * ml + 2 * mr - bl + br;
      const gy = -tl - 2 * tc - tr + bl + 2 * bc + br;
      const g = Math.hypot(gx, gy);
      grad[y * width + x] = g;
      if (g > maxG) maxG = g;
    }
  }
  return { grad, maxG };
}

function percentileFromArray(arr, maxVal, pct = 82) {
  if (maxVal <= 1e-8) return 0;
  const hist = new Uint32Array(512);
  const scale = 511 / maxVal;
  for (let i = 0; i < arr.length; i++) {
    const b = Math.min(511, Math.max(0, (arr[i] * scale) | 0));
    hist[b]++;
  }
  const target = (arr.length * pct) / 100;
  let acc = 0;
  for (let b = 0; b < 512; b++) {
    acc += hist[b];
    if (acc >= target) return (b / 511) * maxVal;
  }
  return maxVal;
}

function morphOpeningCross(mask, width, height) {
  const eroded = new Uint8Array(width * height);
  for (let y = 0; y < height; y++) {
    const row = y * width;
    const ym = y > 0 ? (y - 1) * width : row;
    const yp = y + 1 < height ? (y + 1) * width : row;
    for (let x = 0; x < width; x++) {
      if (!mask[row + x]) continue;
      const xm = x > 0 ? x - 1 : x;
      const xp = x + 1 < width ? x + 1 : x;
      if (mask[ym + x] && mask[yp + x] && mask[row + xm] && mask[row + xp]) {
        eroded[row + x] = 1;
      }
    }
  }
  const opened = new Uint8Array(width * height);
  for (let y = 0; y < height; y++) {
    const row = y * width;
    const ym = y > 0 ? (y - 1) * width : row;
    const yp = y + 1 < height ? (y + 1) * width : row;
    for (let x = 0; x < width; x++) {
      const xm = x > 0 ? x - 1 : x;
      const xp = x + 1 < width ? x + 1 : x;
      if (eroded[row + x] || eroded[ym + x] || eroded[yp + x] || eroded[row + xm] || eroded[row + xp]) {
        opened[row + x] = 1;
      }
    }
  }
  return opened;
}

// Exact O(W*H) Felzenszwalb-Huttenlocher 2D Euclidean Distance Transform
function edt1d(f, n, out, v, z) {
  let k = 0;
  v[0] = 0;
  z[0] = -1e12;
  z[1] = 1e12;
  for (let q = 1; q < n; q++) {
    let s = (f[q] + q * q - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
    while (s <= z[k]) {
      k--;
      s = (f[q] + q * q - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
    }
    k++;
    v[k] = q;
    z[k] = s;
    z[k + 1] = 1e12;
  }
  k = 0;
  for (let q = 0; q < n; q++) {
    while (z[k + 1] < q) k++;
    const dx = q - v[k];
    out[q] = dx * dx + f[v[k]];
  }
}

function computeEdt2D(fgMask, width, height) {
  const INF = 1e9;
  const nMax = Math.max(width, height);
  const fCol = new Float32Array(height);
  const outCol = new Float32Array(height);
  const tmpGrid = new Float32Array(width * height);
  const fRow = new Float32Array(width);
  const outRow = new Float32Array(width);
  const vBuf = new Int32Array(nMax + 1);
  const zBuf = new Float32Array(nMax + 2);

  for (let x = 0; x < width; x++) {
    for (let y = 0; y < height; y++) {
      fCol[y] = fgMask[y * width + x] ? INF : 0.0;
    }
    edt1d(fCol, height, outCol, vBuf, zBuf);
    for (let y = 0; y < height; y++) {
      tmpGrid[y * width + x] = outCol[y];
    }
  }

  const dist = new Float32Array(width * height);
  let maxDist = 0;
  for (let y = 0; y < height; y++) {
    const off = y * width;
    for (let x = 0; x < width; x++) fRow[x] = tmpGrid[off + x];
    edt1d(fRow, width, outRow, vBuf, zBuf);
    for (let x = 0; x < width; x++) {
      const d = fgMask[off + x] ? Math.sqrt(Math.max(0, outRow[x])) : 0.0;
      dist[off + x] = d;
      if (d > maxDist) maxDist = d;
    }
  }
  return { dist, maxDist };
}

function smooth3x3Sep(src, width, height) {
  const tmp = new Float32Array(width * height);
  const dst = new Float32Array(width * height);
  for (let y = 0; y < height; y++) {
    const r = y * width;
    for (let x = 0; x < width; x++) {
      const xm = x > 0 ? x - 1 : 0;
      const xp = x + 1 < width ? x + 1 : width - 1;
      tmp[r + x] = 0.25 * src[r + xm] + 0.5 * src[r + x] + 0.25 * src[r + xp];
    }
  }
  for (let y = 0; y < height; y++) {
    const ym = (y > 0 ? y - 1 : 0) * width;
    const y0 = y * width;
    const yp = (y + 1 < height ? y + 1 : height - 1) * width;
    for (let x = 0; x < width; x++) {
      dst[y0 + x] = 0.25 * tmp[ym + x] + 0.5 * tmp[y0 + x] + 0.25 * tmp[yp + x];
    }
  }
  return dst;
}

function extractSeedMarkers(distSm, distRaw, fgMask, width, height) {
  const N = width * height;
  const locMax = new Uint8Array(N);
  const rWin = 3;
  for (let y = 0; y < height; y++) {
    const y0 = Math.max(0, y - rWin);
    const y1 = Math.min(height - 1, y + rWin);
    for (let x = 0; x < width; x++) {
      const idx = y * width + x;
      if (!fgMask[idx] || distRaw[idx] < 2.0) continue;
      const val = distSm[idx];
      const x0 = Math.max(0, x - rWin);
      const x1 = Math.min(width - 1, x + rWin);
      let isMax = true;
      for (let yy = y0; yy <= y1 && isMax; yy++) {
        const off = yy * width;
        for (let xx = x0; xx <= x1; xx++) {
          if (distSm[off + xx] > val) {
            isMax = false;
            break;
          }
        }
      }
      if (isMax) locMax[idx] = 1;
    }
  }

  // Merge adjacent local maxima via 8-connected components
  const markers = new Int32Array(N);
  const stack = new Int32Array(N);
  let nextLabel = 0;
  for (let i = 0; i < N; i++) {
    if (!locMax[i] || markers[i] !== 0) continue;
    nextLabel++;
    markers[i] = nextLabel;
    let sp = 0;
    stack[sp++] = i;
    while (sp > 0) {
      const cur = stack[--sp];
      const cx = cur % width;
      const cy = (cur / width) | 0;
      for (let dy = -1; dy <= 1; dy++) {
        const ny = cy + dy;
        if (ny < 0 || ny >= height) continue;
        for (let dx = -1; dx <= 1; dx++) {
          if (dx === 0 && dy === 0) continue;
          const nx = cx + dx;
          if (nx < 0 || nx >= width) continue;
          const ni = ny * width + nx;
          if (locMax[ni] && markers[ni] === 0) {
            markers[ni] = nextLabel;
            stack[sp++] = ni;
          }
        }
      }
    }
  }
  return { markers, nMarkers: nextLabel };
}

function watershedFloodFg(markers, distSm, maxDist, fgMask, width, height) {
  const N = width * height;
  const labels = new Int32Array(N);
  const queued = new Uint8Array(N);
  const NUM_BUCKETS = 512;
  const head = new Int32Array(NUM_BUCKETS).fill(-1);
  const next = new Int32Array(N).fill(-1);
  const invRange = maxDist > 1e-6 ? 511 / maxDist : 0;

  for (let i = 0; i < N; i++) {
    if (!fgMask[i]) {
      labels[i] = -1;
    } else if (markers[i] > 0) {
      labels[i] = markers[i];
      queued[i] = 1;
    }
  }

  const pushPixel = (idx) => {
    if (queued[idx] || labels[idx] !== 0) return;
    queued[idx] = 1;
    const b = Math.max(0, Math.min(511, Math.round((maxDist - distSm[idx]) * invRange)));
    next[idx] = head[b];
    head[b] = idx;
  };

  for (let i = 0; i < N; i++) {
    if (markers[i] <= 0) continue;
    const x = i % width;
    const y = (i / width) | 0;
    for (let dy = -1; dy <= 1; dy++) {
      const ny = y + dy;
      if (ny < 0 || ny >= height) continue;
      for (let dx = -1; dx <= 1; dx++) {
        if (dx === 0 && dy === 0) continue;
        const nx = x + dx;
        if (nx < 0 || nx >= width) continue;
        pushPixel(ny * width + nx);
      }
    }
  }

  for (let b = 0; b < NUM_BUCKETS; b++) {
    while (head[b] !== -1) {
      const cur = head[b];
      head[b] = next[cur];
      const cx = cur % width;
      const cy = (cur / width) | 0;
      let bestLbl = 0;
      let bestDist = -1e9;
      for (let dy = -1; dy <= 1; dy++) {
        const ny = cy + dy;
        if (ny < 0 || ny >= height) continue;
        for (let dx = -1; dx <= 1; dx++) {
          if (dx === 0 && dy === 0) continue;
          const nx = cx + dx;
          if (nx < 0 || nx >= width) continue;
          const ni = ny * width + nx;
          const nl = labels[ni];
          if (nl > 0 && distSm[ni] > bestDist) {
            bestDist = distSm[ni];
            bestLbl = nl;
          }
        }
      }
      if (bestLbl > 0) {
        labels[cur] = bestLbl;
        for (let dy = -1; dy <= 1; dy++) {
          const ny = cy + dy;
          if (ny < 0 || ny >= height) continue;
          for (let dx = -1; dx <= 1; dx++) {
            if (dx === 0 && dy === 0) continue;
            const nx = cx + dx;
            if (nx < 0 || nx >= width) continue;
            pushPixel(ny * width + nx);
          }
        }
      }
    }
  }

  for (let i = 0; i < N; i++) {
    if (labels[i] < 0) labels[i] = 0;
  }
  return labels;
}

export function upsampleMeshGrid(meshGrid, meshH = 32, meshW = 13, width = 200, height = 500) {
  const out = new Float32Array(width * height);
  if (!meshGrid || meshGrid.length !== meshH * meshW) return out;
  const syMax = meshH - 1;
  const sxMax = meshW - 1;
  const yScale = height > 1 ? syMax / (height - 1) : 0;
  const xScale = width > 1 ? sxMax / (width - 1) : 0;
  for (let y = 0; y < height; y++) {
    const gy = y * yScale;
    const y0 = Math.min(syMax, gy | 0);
    const y1 = Math.min(syMax, y0 + 1);
    const wy = gy - y0;
    const rowOff = y * width;
    for (let x = 0; x < width; x++) {
      const gx = x * xScale;
      const x0 = Math.min(sxMax, gx | 0);
      const x1 = Math.min(sxMax, x0 + 1);
      const wx = gx - x0;
      const v00 = meshGrid[y0 * meshW + x0];
      const v01 = meshGrid[y0 * meshW + x1];
      const v10 = meshGrid[y1 * meshW + x0];
      const v11 = meshGrid[y1 * meshW + x1];
      out[rowOff + x] = (v00 * (1 - wx) + v01 * wx) * (1 - wy) + (v10 * (1 - wx) + v11 * wx) * wy;
    }
  }
  return out;
}

export function enrichSegmentationWithSpatialFeatures(segResult, spatialFeatures = null) {
  if (!segResult) return segResult;
  const { width, height, labels, pebbles, idToIndex } = segResult;
  for (const p of pebbles) {
    p.neuralDmCm = null;
    p.syncScore = null;
    p.waveScores = [];
  }
  if (!spatialFeatures) {
    segResult.spatialFeatures = null;
    return segResult;
  }

  const meshH = spatialFeatures.meshH || 32;
  const meshW = spatialFeatures.meshW || 13;
  const denseMaps = spatialFeatures.stepDenseDmMaps || [];
  const waveMaps = spatialFeatures.stepDeltaMaps || [];
  const lastDense = denseMaps.length ? upsampleMeshGrid(denseMaps[denseMaps.length - 1], meshH, meshW, width, height) : null;
  const syncGrid = spatialFeatures.syncMap ? upsampleMeshGrid(spatialFeatures.syncMap, meshH, meshW, width, height) : null;
  const waveGrids = waveMaps.map((wm) => upsampleMeshGrid(wm, meshH, meshW, width, height));

  const nPeb = pebbles.length;
  const denseAcc = new Float64Array(nPeb);
  const syncAcc = new Float64Array(nPeb);
  const waveAccs = waveGrids.map(() => new Float64Array(nPeb));

  for (let i = 0; i < labels.length; i++) {
    const lbl = labels[i];
    if (lbl <= 0) continue;
    const pIdx = idToIndex.get(lbl);
    if (pIdx === undefined) continue;
    if (lastDense) denseAcc[pIdx] += lastDense[i];
    if (syncGrid) syncAcc[pIdx] += syncGrid[i];
    for (let w = 0; w < waveGrids.length; w++) {
      waveAccs[w][pIdx] += waveGrids[w][i];
    }
  }

  for (let k = 0; k < nPeb; k++) {
    const p = pebbles[k];
    const invA = 1 / Math.max(1, p.area);
    p.neuralDmCm = lastDense ? Number((denseAcc[k] * invA).toFixed(3)) : null;
    p.syncScore = syncGrid ? Number((syncAcc[k] * invA).toFixed(4)) : null;
    p.waveScores = waveAccs.map((acc) => Number((acc[k] * invA).toFixed(4)));
  }
  segResult.spatialFeatures = spatialFeatures;
  return segResult;
}

export function segmentGravelPebbles(tileRgba, width = 200, height = 500, { spatialFeatures = null } = {}) {
  const N = width * height;
  const lum = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    const j = i * 4;
    lum[i] = (0.299 * tileRgba[j] + 0.587 * tileRgba[j + 1] + 0.114 * tileRgba[j + 2]) / 255.0;
  }

  const smooth = gaussianSmooth5Separable(lum, width, height);
  const localMean = boxLocalMean(smooth, width, height, 12);
  const { grad, maxG } = sobelMagnitude(smooth, width, height);
  const p82 = percentileFromArray(grad, maxG, 82);

  const rawFg = new Uint8Array(N);
  for (let i = 0; i < N; i++) {
    if (smooth[i] > localMean[i] - 0.055 && smooth[i] > 0.22 && grad[i] < p82) {
      rawFg[i] = 1;
    }
  }

  const fgMask = morphOpeningCross(rawFg, width, height);
  const { dist, maxDist } = computeEdt2D(fgMask, width, height);
  const distSm = smooth3x3Sep(dist, width, height);
  const { markers, nMarkers } = extractSeedMarkers(distSm, dist, fgMask, width, height);
  const labels = watershedFloodFg(markers, distSm, maxDist, fgMask, width, height);

  // Measure connected regions
  const stride = nMarkers + 1;
  const areas = new Int32Array(stride);
  const sumX = new Float64Array(stride);
  const sumY = new Float64Array(stride);
  const minX = new Int32Array(stride).fill(width);
  const minY = new Int32Array(stride).fill(height);
  const maxX = new Int32Array(stride).fill(-1);
  const maxY = new Int32Array(stride).fill(-1);

  for (let y = 0; y < height; y++) {
    const off = y * width;
    for (let x = 0; x < width; x++) {
      const id = labels[off + x];
      if (id <= 0) continue;
      areas[id]++;
      sumX[id] += x;
      sumY[id] += y;
      if (x < minX[id]) minX[id] = x;
      if (x > maxX[id]) maxX[id] = x;
      if (y < minY[id]) minY[id] = y;
      if (y > maxY[id]) maxY[id] = y;
    }
  }

  // Filter valid pebbles >= 18 px and remap labels so tiny fragments drop cleanly
  const validMap = new Int32Array(stride);
  const pebbles = [];
  const idToIndex = new Map();
  let keptId = 0;
  for (let id = 1; id <= nMarkers; id++) {
    if (areas[id] < 18) continue;
    keptId++;
    validMap[id] = keptId;
    idToIndex.set(keptId, pebbles.length);
    pebbles.push({
      id: keptId,
      area: areas[id],
      cx: sumX[id] / areas[id],
      cy: sumY[id] / areas[id],
      x0: minX[id],
      y0: minY[id],
      x1: maxX[id],
      y1: maxY[id],
      nominalDmCm: 0,
      bAxisPx: 0,
      aAxisPx: 0,
      aspectRatio: 1,
      circularity: 1,
      neuralDmCm: null,
      syncScore: null,
      waveScores: [],
    });
  }

  const sxx = new Float64Array(pebbles.length);
  const syy = new Float64Array(pebbles.length);
  const sxy = new Float64Array(pebbles.length);
  for (let y = 0; y < height; y++) {
    const off = y * width;
    for (let x = 0; x < width; x++) {
      const oldId = labels[off + x];
      const newId = oldId > 0 ? validMap[oldId] : 0;
      labels[off + x] = newId;
      if (newId > 0) {
        const pIdx = newId - 1;
        const p = pebbles[pIdx];
        const dx = x - p.cx;
        const dy = y - p.cy;
        sxx[pIdx] += dx * dx;
        syy[pIdx] += dy * dy;
        sxy[pIdx] += dx * dy;
      }
    }
  }

  const boundaryMask = new Uint8Array(N);
  let fgPixels = 0;
  for (let y = 0; y < height; y++) {
    const off = y * width;
    for (let x = 0; x < width; x++) {
      const id = labels[off + x];
      if (id <= 0) continue;
      fgPixels++;
      const l = x > 0 ? labels[off + x - 1] : 0;
      const r = x + 1 < width ? labels[off + x + 1] : 0;
      const u = y > 0 ? labels[(y - 1) * width + x] : 0;
      const d = y + 1 < height ? labels[(y + 1) * width + x] : 0;
      if (l !== id || r !== id || u !== id || d !== id) {
        boundaryMask[off + x] = 1;
      }
    }
  }

  for (let i = 0; i < pebbles.length; i++) {
    const p = pebbles[i];
    const cxx = sxx[i] / p.area;
    const cyy = syy[i] / p.area;
    const cxy = sxy[i] / p.area;
    const halfTr = 0.5 * (cxx + cyy);
    const det = cxx * cyy - cxy * cxy;
    const disc = Math.sqrt(Math.max(0, halfTr * halfTr - det));
    const lMax = Math.max(0.25, halfTr + disc);
    const lMin = Math.max(0.25, halfTr - disc);
    p.bAxisPx = 4.0 * Math.sqrt(lMin);
    p.aAxisPx = 4.0 * Math.sqrt(lMax);
    p.nominalDmCm = Number((REFERENCE_GSD_CM_PER_PX * p.bAxisPx).toFixed(3));
    p.aspectRatio = Number((p.aAxisPx / Math.max(0.5, p.bAxisPx)).toFixed(2));
    const boxArea = Math.max(1, (p.x1 - p.x0 + 1) * (p.y1 - p.y0 + 1));
    p.circularity = Number(Math.min(1, p.area / (0.7854 * p.aAxisPx * p.bAxisPx + 1)).toFixed(3));
    p.fillRatio = Number((p.area / boxArea).toFixed(3));
  }

  const res = {
    width,
    height,
    labels,
    boundaryMask,
    pebbles,
    idToIndex,
    fgCoverage: fgPixels / N,
    lum,
    spatialFeatures: null,
  };
  if (spatialFeatures) {
    enrichSegmentationWithSpatialFeatures(res, spatialFeatures);
  }
  return res;
}

const SIZE_STOPS = [
  [1.2, [13, 148, 136]],   // Teal (fine pebbles)
  [2.8, [34, 197, 94]],    // Green
  [5.2, [234, 179, 8]],    // Amber
  [8.8, [249, 115, 22]],   // Orange
  [14.0, [220, 38, 38]],   // Coral Red (coarse cobbles)
];

function lerpPalette(stops, val) {
  if (val <= stops[0][0]) return stops[0][1];
  for (let i = 1; i < stops.length; i++) {
    if (val <= stops[i][0]) {
      const [v0, c0] = stops[i - 1];
      const [v1, c1] = stops[i];
      const t = (val - v0) / Math.max(1e-6, v1 - v0);
      return [
        Math.round(c0[0] + (c1[0] - c0[0]) * t),
        Math.round(c0[1] + (c1[1] - c0[1]) * t),
        Math.round(c0[2] + (c1[2] - c0[2]) * t),
      ];
    }
  }
  return stops[stops.length - 1][1];
}

export function sizeCmToColorRgb(dmCm) {
  return lerpPalette(SIZE_STOPS, dmCm);
}

const WAVE_STOPS = [
  [0.0, [30, 41, 59]],
  [0.33, [14, 165, 233]],
  [0.66, [245, 158, 11]],
  [1.0, [244, 63, 94]],
];

const SYNC_STOPS = [
  [0.35, [99, 102, 241]],
  [0.68, [20, 184, 166]],
  [1.0, [250, 204, 21]],
];

export function groupPebblesBySieveBin(pebbles, gsdScaleFactor = 1.0) {
  const bins = Array.from({ length: 21 }, () => []);
  for (const p of pebbles || []) {
    const dCm = p.nominalDmCm * gsdScaleFactor;
    let binIdx = 20;
    for (let b = 0; b < 21; b++) {
      if (dCm < EDGES_CM[b + 1]) {
        binIdx = b;
        break;
      }
    }
    bins[binIdx].push(p);
  }
  for (const bArr of bins) {
    bArr.sort((a, b) => b.circularity * Math.sqrt(b.area) - a.circularity * Math.sqrt(a.area));
  }
  return bins;
}

export function buildClippedHeatmapRgba(
  segResult,
  tileRgba,
  {
    mode = "size",
    ctmSubMode = "dense_dm",
    tickIdx = -1,
    gsdScaleFactor = 1.0,
    spatialFeatures = null,
    highlightBin = -1,
    highlightPebbleId = -1,
  } = {}
) {
  const out = new Uint8ClampedArray(tileRgba);
  if (!segResult || mode === "photo" || mode === "mesh") return out;

  const { width, height, labels, boundaryMask, pebbles, idToIndex } = segResult;
  const N = width * height;
  const sf = spatialFeatures || segResult.spatialFeatures;

  const pebbleColor = new Array(pebbles.length);
  const pebbleBin = new Int32Array(pebbles.length);
  for (let i = 0; i < pebbles.length; i++) {
    const d = pebbles[i].nominalDmCm * gsdScaleFactor;
    let bIdx = 20;
    for (let b = 0; b < 21; b++) {
      if (d < EDGES_CM[b + 1]) {
        bIdx = b;
        break;
      }
    }
    pebbleBin[i] = bIdx;
    pebbleColor[i] = sizeCmToColorRgb(d);
  }

  let ctmField = null;
  let ctmMin = 0;
  let ctmMax = 1;
  let resolvedSub = ctmSubMode;
  if (mode === "ctm" && sf) {
    const mh = sf.meshH || 32;
    const mw = sf.meshW || 13;
    if (ctmSubMode === "dense_dm" && sf.stepDenseDmMaps?.length) {
      const ti = tickIdx >= 0 && tickIdx < sf.stepDenseDmMaps.length ? tickIdx : sf.stepDenseDmMaps.length - 1;
      ctmField = upsampleMeshGrid(sf.stepDenseDmMaps[ti], mh, mw, width, height);
    } else if (ctmSubMode === "wave" && sf.stepDeltaMaps?.length) {
      const ti = tickIdx >= 0 && tickIdx < sf.stepDeltaMaps.length ? tickIdx : sf.stepDeltaMaps.length - 1;
      ctmField = upsampleMeshGrid(sf.stepDeltaMaps[ti], mh, mw, width, height);
      ctmMin = Infinity;
      ctmMax = -Infinity;
      for (let i = 0; i < N; i++) {
        if (labels[i] <= 0) continue;
        if (ctmField[i] < ctmMin) ctmMin = ctmField[i];
        if (ctmField[i] > ctmMax) ctmMax = ctmField[i];
      }
      if (!Number.isFinite(ctmMin) || ctmMax <= ctmMin + 1e-6) {
        ctmMin = 0;
        ctmMax = 1;
      }
    } else if (sf.syncMap) {
      resolvedSub = "sync";
      ctmField = upsampleMeshGrid(sf.syncMap, mh, mw, width, height);
    }
  }

  const hasHighlight = highlightBin >= 0 || highlightPebbleId > 0;
  for (let i = 0; i < N; i++) {
    const lbl = labels[i];
    if (lbl <= 0) continue; // Strict segmentation mask clip: dark crevices untouched!
    const pIdx = idToIndex.get(lbl);
    if (pIdx === undefined) continue;

    let rgb;
    if (mode === "ctm" && ctmField) {
      if (resolvedSub === "dense_dm") {
        rgb = sizeCmToColorRgb(ctmField[i] * gsdScaleFactor);
      } else if (resolvedSub === "wave") {
        rgb = lerpPalette(WAVE_STOPS, (ctmField[i] - ctmMin) / Math.max(1e-6, ctmMax - ctmMin));
      } else {
        rgb = lerpPalette(SYNC_STOPS, ctmField[i]);
      }
    } else {
      rgb = pebbleColor[pIdx];
    }

    const isMatch = (highlightBin >= 0 && pebbleBin[pIdx] === highlightBin) || (highlightPebbleId > 0 && lbl === highlightPebbleId);
    const alpha = hasHighlight ? (isMatch ? 0.72 : 0.20) : 0.54;
    const j = i * 4;
    const r0 = tileRgba[j], g0 = tileRgba[j + 1], b0 = tileRgba[j + 2];

    if (boundaryMask[i]) {
      const edgeW = isMatch ? 0.85 : hasHighlight ? 0.25 : 0.55;
      const er = isMatch ? 255 : Math.max(0, rgb[0] * 0.45);
      const eg = isMatch ? 255 : Math.max(0, rgb[1] * 0.45);
      const eb = isMatch ? 255 : Math.max(0, rgb[2] * 0.45);
      out[j] = Math.round(r0 * (1 - edgeW) + er * edgeW);
      out[j + 1] = Math.round(g0 * (1 - edgeW) + eg * edgeW);
      out[j + 2] = Math.round(b0 * (1 - edgeW) + eb * edgeW);
    } else {
      out[j] = Math.round(r0 * (1 - alpha) + rgb[0] * alpha);
      out[j + 1] = Math.round(g0 * (1 - alpha) + rgb[1] * alpha);
      out[j + 2] = Math.round(b0 * (1 - alpha) + rgb[2] * alpha);
    }
  }
  return out;
}

export function lookupPebbleAtPoint(segResult, x, y, gsdScaleFactor = 1.0) {
  if (!segResult) return null;
  const ix = Math.max(0, Math.min(segResult.width - 1, Math.round(x)));
  const iy = Math.max(0, Math.min(segResult.height - 1, Math.round(y)));
  const lbl = segResult.labels[iy * segResult.width + ix];
  if (lbl <= 0) return null;
  const idx = segResult.idToIndex.get(lbl);
  if (idx === undefined) return null;
  const p = segResult.pebbles[idx];
  const dCm = p.nominalDmCm * gsdScaleFactor;
  let binIdx = 20;
  for (let b = 0; b < 21; b++) {
    if (dCm < EDGES_CM[b + 1]) {
      binIdx = b;
      break;
    }
  }
  return { pebble: p, binIdx, dCm };
}
