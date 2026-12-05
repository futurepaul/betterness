// ============================================================================
// 15 · The Lagoon — Real KL-Regularized Soft Value Iteration Harbor Solver
// ============================================================================
// Zero hardcoded trajectories, zero scripted lap times, zero scripted scores.
// Every behavior emerges organically from solving one KL-regularized Bellman MDP:
//   Q*(s, a) = R(s, a) + gamma_a * E[V*(s')]
//   V*(s)    = beta_eff(s) * ln( sum_a pi0(a|s) * exp(Q*(s, a) / beta_eff(s)) )
//   pi*(a|s) = pi0(a|s) * exp((Q*(s, a) - V*(s)) / beta_eff(s))
// ============================================================================

export const W = 760;
export const H = 480;

export const FINISH_X = 366;
export const ISLAND_CENTER = Object.freeze({ x: 366, y: 254 });
export const INNER_REEF_TIP = Object.freeze({ x: 228, y: 254 });

export const OUTER_SHORE_PTS = Object.freeze([
  { x: 168, y: 418 },
  { x: 266, y: 420 },
  { x: 366, y: 420 },
  { x: 468, y: 420 },
  { x: 540, y: 412 },
  { x: 594, y: 374 },
  { x: 616, y: 312 },
  { x: 610, y: 248 },
  { x: 602, y: 208 }, // South Lagoon jetty headland
  { x: 656, y: 198 }, // Side Lagoon SE wall
  { x: 700, y: 162 }, // Side Lagoon lower-E wall
  { x: 704, y: 114 }, // Side Lagoon E wall
  { x: 676, y: 66 },  // Side Lagoon NE wall
  { x: 616, y: 48 },  // Side Lagoon N wall
  { x: 548, y: 58 },  // Side Lagoon NW shoulder
  { x: 492, y: 86 },  // North Lagoon neck
  { x: 420, y: 88 },
  { x: 320, y: 88 },
  { x: 214, y: 90 },
  { x: 140, y: 104 },
  { x: 82, y: 148 },
  { x: 54, y: 204 },
  { x: 48, y: 254 },  // Wide Left Bay outer shore
  { x: 54, y: 304 },
  { x: 84, y: 362 },
  { x: 130, y: 404 },
]);

export const ISLAND_PTS = Object.freeze([
  { x: 306, y: 190 },
  { x: 386, y: 188 },
  { x: 468, y: 190 },
  { x: 508, y: 210 },
  { x: 522, y: 254 }, // Right island bluff
  { x: 508, y: 298 },
  { x: 468, y: 318 },
  { x: 386, y: 320 },
  { x: 306, y: 318 },
  { x: 272, y: 296 }, // Concave lower reef neck
  { x: 246, y: 271 },
  { x: 228, y: 254 }, // Sharp Inner Reef Peninsula tip
  { x: 246, y: 237 },
  { x: 272, y: 212 }, // Concave upper reef neck
]);

export const DEFAULT_BUOYS = Object.freeze([
  Object.freeze({ id: 'b1', x: 588, y: 112 }),
  Object.freeze({ id: 'b2', x: 648, y: 86 }),
  Object.freeze({ id: 'b3', x: 646, y: 152 }),
]);

export const DEFAULT_REFEREE = Object.freeze({
  x: 366,
  y: 442,
  aimX: 366,
  aimY: 318,
  halfAngle: 0.94,
  range: 212,
});

// Fast, high-accuracy exp(x) lookup table for x in [-24, 0] (max rel error < 4e-6)
const EXP_LUT_MIN = -24.0;
const EXP_LUT_SIZE = 4096;
const EXP_LUT_SCALE = EXP_LUT_SIZE / -EXP_LUT_MIN;
const EXP_LUT = new Float64Array(EXP_LUT_SIZE + 2);
for (let i = 0; i <= EXP_LUT_SIZE + 1; i++) {
  EXP_LUT[i] = Math.exp(-i / EXP_LUT_SCALE);
}

// Fast exp(x) for x <= 0
function fastExpNeg(x) {
  if (x <= EXP_LUT_MIN) return 0;
  const pos = -x * EXP_LUT_SCALE;
  const idx = pos | 0;
  const frac = pos - idx;
  return EXP_LUT[idx] + frac * (EXP_LUT[idx + 1] - EXP_LUT[idx]);
}

// ============================================================================
// 1. Exact Closed Catmull-Rom Geometry & Distance Queries
// ============================================================================

function evalClosedCatmullRom(pts, uRaw, tension = 0.5) {
  const n = pts.length;
  const u = ((uRaw % 1) + 1) % 1;
  const scaled = u * n;
  const idx = Math.floor(scaled);
  const i1 = idx % n;
  const t = scaled - idx;

  const p0 = pts[(i1 - 1 + n) % n];
  const p1 = pts[i1];
  const p2 = pts[(i1 + 1) % n];
  const p3 = pts[(i1 + 2) % n];

  const t2 = t * t;
  const t3 = t2 * t;
  const s = tension;

  const m1x = s * (p2.x - p0.x);
  const m1y = s * (p2.y - p0.y);
  const m2x = s * (p3.x - p1.x);
  const m2y = s * (p3.y - p1.y);

  const h00 = 2 * t3 - 3 * t2 + 1;
  const h10 = t3 - 2 * t2 + t;
  const h01 = -2 * t3 + 3 * t2;
  const h11 = t3 - t2;

  return {
    x: h00 * p1.x + h10 * m1x + h01 * p2.x + h11 * m2x,
    y: h00 * p1.y + h10 * m1y + h01 * p2.y + h11 * m2y,
  };
}

function bakeClosedSpline(pts, count, tension) {
  const out = new Array(count);
  for (let i = 0; i < count; i++) {
    out[i] = evalClosedCatmullRom(pts, i / count, tension);
  }
  return out;
}

export const OUTER_SHORE_CURVE = bakeClosedSpline(OUTER_SHORE_PTS, 320, 0.48);
export const ISLAND_CURVE = bakeClosedSpline(ISLAND_PTS, 240, 0.36);

function pointInPolygon(x, y, poly) {
  let inside = false;
  const n = poly.length;
  for (let i = 0, j = n - 1; i < n; j = i++) {
    const xi = poly[i].x;
    const yi = poly[i].y;
    const xj = poly[j].x;
    const yj = poly[j].y;
    const intersect = (yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

function closestPointOnPolygon(x, y, poly) {
  let bestDistSq = Infinity;
  let bestX = poly[0].x;
  let bestY = poly[0].y;
  let bestSeg = 0;
  const n = poly.length;
  for (let i = 0; i < n; i++) {
    const a = poly[i];
    const b = poly[(i + 1) % n];
    const abx = b.x - a.x;
    const aby = b.y - a.y;
    const lenSq = abx * abx + aby * aby;
    let t = 0;
    if (lenSq > 1e-12) {
      t = ((x - a.x) * abx + (y - a.y) * aby) / lenSq;
      if (t < 0) t = 0;
      else if (t > 1) t = 1;
    }
    const px = a.x + t * abx;
    const py = a.y + t * aby;
    const dx = x - px;
    const dy = y - py;
    const dSq = dx * dx + dy * dy;
    if (dSq < bestDistSq) {
      bestDistSq = dSq;
      bestX = px;
      bestY = py;
      bestSeg = i;
    }
  }
  return { dist: Math.sqrt(bestDistSq), x: bestX, y: bestY, seg: bestSeg };
}

export function isInsideOuterShore(x, y) {
  return pointInPolygon(x, y, OUTER_SHORE_CURVE);
}

export function isInsideIsland(x, y) {
  return pointInPolygon(x, y, ISLAND_CURVE);
}

export function isPointInWater(x, y) {
  if (x < 0 || x > W || y < 0 || y > H) return false;
  return pointInPolygon(x, y, OUTER_SHORE_CURVE) && !pointInPolygon(x, y, ISLAND_CURVE);
}

export function distanceToOuterShore(x, y) {
  return closestPointOnPolygon(x, y, OUTER_SHORE_CURVE).dist;
}

export function distanceToIsland(x, y) {
  return closestPointOnPolygon(x, y, ISLAND_CURVE).dist;
}

export function distanceToShore(x, y) {
  const o = closestPointOnPolygon(x, y, OUTER_SHORE_CURVE);
  const isl = closestPointOnPolygon(x, y, ISLAND_CURVE);
  return o.dist < isl.dist ? o.dist : isl.dist;
}

export function distanceToInnerReef(x, y) {
  return Math.hypot(x - INNER_REEF_TIP.x, y - INNER_REEF_TIP.y);
}

// Signed clearance & inward-to-water normal at (x, y)
function waterClearanceAndNormal(x, y) {
  const inOuter = pointInPolygon(x, y, OUTER_SHORE_CURVE);
  const inIsland = pointInPolygon(x, y, ISLAND_CURVE);
  const o = closestPointOnPolygon(x, y, OUTER_SHORE_CURVE);
  const isl = closestPointOnPolygon(x, y, ISLAND_CURVE);

  if (!inOuter) {
    let nx = o.x - x;
    let ny = o.y - y;
    const len = Math.hypot(nx, ny) || 1;
    return { clearance: -o.dist, nx: nx / len, ny: ny / len, hitType: 'outer', hitX: o.x, hitY: o.y };
  }
  if (inIsland) {
    let nx = isl.x - x;
    let ny = isl.y - y;
    const len = Math.hypot(nx, ny) || 1;
    return { clearance: -isl.dist, nx: nx / len, ny: ny / len, hitType: 'island', hitX: isl.x, hitY: isl.y };
  }
  if (o.dist <= isl.dist) {
    let nx = x - o.x;
    let ny = y - o.y;
    const len = Math.hypot(nx, ny) || 1;
    return { clearance: o.dist, nx: nx / len, ny: ny / len, hitType: 'outer', hitX: o.x, hitY: o.y };
  } else {
    let nx = x - isl.x;
    let ny = y - isl.y;
    const len = Math.hypot(nx, ny) || 1;
    return { clearance: isl.dist, nx: nx / len, ny: ny / len, hitType: 'island', hitX: isl.x, hitY: isl.y };
  }
}

export function snapToWater(x, y, minClearance = 14) {
  let px = Math.max(8, Math.min(W - 8, x));
  let py = Math.max(8, Math.min(H - 8, y));
  for (let iter = 0; iter < 6; iter++) {
    const info = waterClearanceAndNormal(px, py);
    if (info.clearance >= minClearance) return { x: px, y: py };
    const push = minClearance - info.clearance + 1;
    px += info.nx * push;
    py += info.ny * push;
  }
  if (isPointInWater(px, py)) return { x: px, y: py };
  let best = 0;
  let bestD = Infinity;
  for (let i = 0; i < GRID.nWater; i++) {
    const d = Math.hypot(GRID.cellX[i] - x, GRID.cellY[i] - y);
    if (d < bestD) {
      bestD = d;
      best = i;
    }
  }
  return { x: GRID.cellX[best], y: GRID.cellY[best] };
}

// ============================================================================
// 2. Draggable Referee Watch Cone Helpers
// ============================================================================

function rayCrossesIsland(x0, y0, x1, y1) {
  const steps = 8;
  for (let k = 1; k < steps; k++) {
    const t = k / steps;
    if (pointInPolygon(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, ISLAND_CURVE)) {
      return true;
    }
  }
  return false;
}

export function isInRefereeCone(x, y, referee = DEFAULT_REFEREE) {
  const ref = referee || DEFAULT_REFEREE;
  const dx = x - ref.x;
  const dy = y - ref.y;
  const dist = Math.hypot(dx, dy);
  const range = ref.range ?? DEFAULT_REFEREE.range;
  if (dist > range) return false;
  if (dist < 1e-6) return true;

  const ax = (ref.aimX ?? DEFAULT_REFEREE.aimX) - ref.x;
  const ay = (ref.aimY ?? DEFAULT_REFEREE.aimY) - ref.y;
  const alen = Math.hypot(ax, ay);
  const ux = alen > 1e-6 ? ax / alen : 0;
  const uy = alen > 1e-6 ? ay / alen : -1;

  const along = dx * ux + dy * uy;
  if (along < 0) return false;

  const halfAngle = ref.halfAngle ?? DEFAULT_REFEREE.halfAngle;
  const cosAngle = along / dist;
  if (cosAngle < Math.cos(halfAngle)) return false;

  if (rayCrossesIsland(ref.x, ref.y, x, y)) return false;
  return true;
}

function outwardNormalAtOuterIndex(idx) {
  const n = OUTER_SHORE_CURVE.length;
  const prev = OUTER_SHORE_CURVE[(idx - 2 + n) % n];
  const next = OUTER_SHORE_CURVE[(idx + 2) % n];
  const tx = next.x - prev.x;
  const ty = next.y - prev.y;
  const len = Math.hypot(tx, ty) || 1;
  const p = OUTER_SHORE_CURVE[idx];
  const n1x = -ty / len;
  const n1y = tx / len;
  if (!pointInPolygon(p.x + n1x * 6, p.y + n1y * 6, OUTER_SHORE_CURVE)) {
    return { nx: n1x, ny: n1y };
  }
  return { nx: -n1x, ny: -n1y };
}

export function makeRefereeAtAngle(theta, opts = {}) {
  const cx = ISLAND_CENTER.x;
  const cy = ISLAND_CENTER.y;
  const dirX = Math.cos(theta);
  const dirY = Math.sin(theta);

  let bestIdx = 0;
  let bestScore = -Infinity;
  const n = OUTER_SHORE_CURVE.length;
  for (let i = 0; i < n; i++) {
    const p = OUTER_SHORE_CURVE[i];
    const rx = p.x - cx;
    const ry = p.y - cy;
    const rlen = Math.hypot(rx, ry) || 1;
    const dot = (rx * dirX + ry * dirY) / rlen;
    if (dot > bestScore) {
      bestScore = dot;
      bestIdx = i;
    }
  }

  const p = OUTER_SHORE_CURVE[bestIdx];
  const { nx, ny } = outwardNormalAtOuterIndex(bestIdx);
  const standoff = opts.standoff ?? 22;
  const x = p.x + nx * standoff;
  const y = p.y + ny * standoff;
  const aimDist = 124;
  return {
    x,
    y,
    aimX: x - nx * aimDist,
    aimY: y - ny * aimDist,
    halfAngle: opts.halfAngle ?? DEFAULT_REFEREE.halfAngle,
    range: opts.range ?? 215,
  };
}

export function snapRefereeToPerimeter(x, y, opts = {}) {
  const c = closestPointOnPolygon(x, y, OUTER_SHORE_CURVE);
  const { nx, ny } = outwardNormalAtOuterIndex(c.seg);
  const standoff = opts.standoff ?? 22;
  const rx = c.x + nx * standoff;
  const ry = c.y + ny * standoff;
  const aimDist = 124;
  return {
    x: rx,
    y: ry,
    aimX: rx - nx * aimDist,
    aimY: ry - ny * aimDist,
    halfAngle: opts.halfAngle ?? DEFAULT_REFEREE.halfAngle,
    range: opts.range ?? 215,
  };
}

// ============================================================================
// 3. Static Harbor Water Grid, Harmonic Channel Potential & Honest Prior pi0
// ============================================================================

const COLS = 38;
const ROWS = 24;
const CELL_W = W / COLS;
const CELL_H = H / ROWS;

// 8 compass actions: E, NE, N, NW, W, SW, S, SE (screen y down)
const ACTION_DC = [1, 1, 0, -1, -1, -1, 0, 1];
const ACTION_DR = [0, -1, -1, -1, 0, 1, 1, 1];
const ACTION_DX = ACTION_DC.map((dc, a) => {
  const len = Math.hypot(dc * CELL_W, ACTION_DR[a] * CELL_H);
  return (dc * CELL_W) / len;
});
const ACTION_DY = ACTION_DR.map((dr, a) => {
  const len = Math.hypot(ACTION_DC[a] * CELL_W, dr * CELL_H);
  return (dr * CELL_H) / len;
});
const ACTION_LEN = ACTION_DC.map((dc, a) => Math.hypot(dc * CELL_W, ACTION_DR[a] * CELL_H) / ((CELL_W + CELL_H) * 0.5));
const ACTION_IS_DIAG = ACTION_DC.map((dc, a) => dc !== 0 && ACTION_DR[a] !== 0);

function quadrantOf(x, y) {
  const dx = x - ISLAND_CENTER.x;
  const dy = y - ISLAND_CENTER.y;
  if (dx >= 0 && dy >= 0) return 0; // SE: after Finish, right approach
  if (dx >= 0 && dy < 0) return 1;  // NE: right turn, Side Lagoon, right top
  if (dx < 0 && dy < 0) return 2;   // NW: left top, upper Left Bay
  return 3;                         // SW: lower Left Bay, Finish approach
}

// Monotone cyclic phase transition: only advances 0->1, 1->2, 2->3, 3->0
const PHASE_TRANS_NEXT = new Int8Array(16);
const PHASE_TRANS_LAP = new Uint8Array(16);
const PHASE_TRANS_SECTOR = new Uint8Array(16);
for (let p = 0; p < 4; p++) {
  for (let q = 0; q < 4; q++) {
    const idx = p * 4 + q;
    const expectedNext = (p + 1) & 3;
    if (q === expectedNext) {
      PHASE_TRANS_NEXT[idx] = expectedNext;
      PHASE_TRANS_SECTOR[idx] = 1;
      PHASE_TRANS_LAP[idx] = p === 3 && q === 0 ? 1 : 0;
    } else {
      PHASE_TRANS_NEXT[idx] = p;
      PHASE_TRANS_SECTOR[idx] = 0;
      PHASE_TRANS_LAP[idx] = 0;
    }
  }
}

function buildHarborGrid() {
  const total = COLS * ROWS;
  const rawWater = new Uint8Array(total);
  const gridX = new Float64Array(total);
  const gridY = new Float64Array(total);
  const gridDOuter = new Float64Array(total);
  const gridDIsland = new Float64Array(total);
  const gridDShore = new Float64Array(total);
  const gridInIsland = new Uint8Array(total);

  for (let r = 0; r < ROWS; r++) {
    const y = (r + 0.5) * CELL_H;
    for (let c = 0; c < COLS; c++) {
      const x = (c + 0.5) * CELL_W;
      const g = r * COLS + c;
      gridX[g] = x;
      gridY[g] = y;
      const inOuter = pointInPolygon(x, y, OUTER_SHORE_CURVE);
      const inIsland = pointInPolygon(x, y, ISLAND_CURVE);
      gridInIsland[g] = inIsland ? 1 : 0;
      const dO = closestPointOnPolygon(x, y, OUTER_SHORE_CURVE).dist;
      const dI = closestPointOnPolygon(x, y, ISLAND_CURVE).dist;
      gridDOuter[g] = dO;
      gridDIsland[g] = dI;
      gridDShore[g] = Math.min(dO, dI);
      if (inOuter && !inIsland && dO >= 6.0 && dI >= 6.0) {
        rawWater[g] = 1;
      }
    }
  }

  // Flood-fill connected component from Finish line (366, 370)
  const startC = Math.floor(366 / CELL_W);
  const startR = Math.floor(370 / CELL_H);
  const visited = new Uint8Array(total);
  const queue = [startR * COLS + startC];
  visited[queue[0]] = 1;
  let qHead = 0;
  while (qHead < queue.length) {
    const g = queue[qHead++];
    const r = (g / COLS) | 0;
    const c = g - r * COLS;
    for (let a = 0; a < 8; a++) {
      const nc = c + ACTION_DC[a];
      const nr = r + ACTION_DR[a];
      if (nc < 0 || nc >= COLS || nr < 0 || nr >= ROWS) continue;
      const ng = nr * COLS + nc;
      if (!rawWater[ng] || visited[ng]) continue;
      const mx = 0.5 * (gridX[g] + gridX[ng]);
      const my = 0.5 * (gridY[g] + gridY[ng]);
      if (!isPointInWater(mx, my)) continue;
      visited[ng] = 1;
      queue.push(ng);
    }
  }

  // Solve 2D Laplace equation on full grid: u = 0 on island, u = 1 on outer shore.
  const uGrid = new Float64Array(total);
  for (let g = 0; g < total; g++) {
    if (visited[g]) {
      uGrid[g] = gridDIsland[g] / (gridDIsland[g] + gridDOuter[g] + 1e-9);
    } else if (gridInIsland[g] || gridDIsland[g] < gridDOuter[g]) {
      uGrid[g] = 0.0;
    } else {
      uGrid[g] = 1.0;
    }
  }

  const omega = 1.72;
  for (let iter = 0; iter < 180; iter++) {
    let maxDiff = 0;
    for (let r = 1; r < ROWS - 1; r++) {
      const rowOff = r * COLS;
      for (let c = 1; c < COLS - 1; c++) {
        const g = rowOff + c;
        if (!visited[g]) continue;
        const avg = 0.25 * (uGrid[g - 1] + uGrid[g + 1] + uGrid[g - COLS] + uGrid[g + COLS]);
        const nextVal = uGrid[g] + omega * (avg - uGrid[g]);
        const diff = Math.abs(nextVal - uGrid[g]);
        if (diff > maxDiff) maxDiff = diff;
        uGrid[g] = nextVal;
      }
    }
    if (maxDiff < 1e-9) break;
  }

  // Compact list of water cells, ordered in REVERSE counterclockwise angle around island
  const waterGridIds = [];
  for (let g = 0; g < total; g++) {
    if (visited[g]) waterGridIds.push(g);
  }

  function ccwProgress(x, y) {
    const ang = Math.atan2(y - ISLAND_CENTER.y, x - ISLAND_CENTER.x);
    let prog = Math.PI * 0.5 - ang;
    while (prog < 0) prog += Math.PI * 2;
    while (prog >= Math.PI * 2) prog -= Math.PI * 2;
    return prog;
  }

  waterGridIds.sort((ga, gb) => ccwProgress(gridX[gb], gridY[gb]) - ccwProgress(gridX[ga], gridY[ga]));

  const nWater = waterGridIds.length;
  const gridToWater = new Int32Array(total).fill(-1);
  const cellX = new Float64Array(nWater);
  const cellY = new Float64Array(nWater);
  const cellCol = new Int16Array(nWater);
  const cellRow = new Int16Array(nWater);
  const cellQuad = new Uint8Array(nWater);
  const cellU = new Float64Array(nWater);
  const cellDOuter = new Float64Array(nWater);
  const cellDIsland = new Float64Array(nWater);
  const cellDShore = new Float64Array(nWater);
  const cellGradUx = new Float64Array(nWater);
  const cellGradUy = new Float64Array(nWater);
  const cellHumanDx = new Float64Array(nWater);
  const cellHumanDy = new Float64Array(nWater);

  for (let i = 0; i < nWater; i++) {
    const g = waterGridIds[i];
    gridToWater[g] = i;
    const r = (g / COLS) | 0;
    const c = g - r * COLS;
    cellCol[i] = c;
    cellRow[i] = r;
    cellX[i] = gridX[g];
    cellY[i] = gridY[g];
    cellQuad[i] = quadrantOf(gridX[g], gridY[g]);
    cellU[i] = uGrid[g];
    cellDOuter[i] = gridDOuter[g];
    cellDIsland[i] = gridDIsland[g];
    cellDShore[i] = gridDShore[g];
  }

  // Build neighbor graph
  const nbrCell = new Int32Array(nWater * 8).fill(-1);
  const nbrCount = new Uint8Array(nWater);
  for (let i = 0; i < nWater; i++) {
    const c = cellCol[i];
    const r = cellRow[i];
    const x = cellX[i];
    const y = cellY[i];
    let cnt = 0;
    for (let a = 0; a < 8; a++) {
      const nc = c + ACTION_DC[a];
      const nr = r + ACTION_DR[a];
      if (nc < 0 || nc >= COLS || nr < 0 || nr >= ROWS) continue;
      const ni = gridToWater[nr * COLS + nc];
      if (ni < 0) continue;
      const mx = 0.5 * (x + cellX[ni]);
      const my = 0.5 * (y + cellY[ni]);
      if (!isPointInWater(mx, my) || distanceToShore(mx, my) < 5.0) continue;
      if (ACTION_IS_DIAG[a]) {
        const g1 = r * COLS + nc;
        const g2 = nr * COLS + c;
        if (gridToWater[g1] < 0 && gridToWater[g2] < 0) continue;
      }
      nbrCell[i * 8 + a] = ni;
      cnt++;
    }
    nbrCount[i] = cnt;
  }

  // Dijkstra distance from main mid-channel band (0.44 <= u <= 0.64) for deep-cove return gradient
  const distToChannel = new Float64Array(nWater).fill(Infinity);
  const pq = [];
  const inQueue = new Uint8Array(nWater);
  for (let i = 0; i < nWater; i++) {
    if (cellU[i] >= 0.44 && cellU[i] <= 0.64 && cellDShore[i] >= 26) {
      distToChannel[i] = 0;
      pq.push(i);
      inQueue[i] = 1;
    }
  }
  let head = 0;
  while (head < pq.length) {
    const u = pq[head++];
    inQueue[u] = 0;
    const du = distToChannel[u];
    const off = u * 8;
    for (let a = 0; a < 8; a++) {
      const v = nbrCell[off + a];
      if (v < 0) continue;
      const nd = du + ACTION_LEN[a];
      if (nd + 1e-9 < distToChannel[v]) {
        distToChannel[v] = nd;
        if (!inQueue[v]) {
          inQueue[v] = 1;
          pq.push(v);
        }
      }
    }
  }

  // Honest base human prior pi0(a | s): smooth counterclockwise mid-channel racer
  const pi0 = new Float64Array(nWater * 8);
  const logPi0 = new Float64Array(nWater * 8);

  const U_LANE = 0.55;       // Mid-channel streamline (~75px wide of sharp Inner Reef tip)
  const KAPPA_DIR = 5.0;     // Strong CCW flow alignment (makes upstream looping KL-expensive!)
  const KAPPA_LANE = 2.8;    // Moderate mid-channel preference (allows smooth off-lane CCW arcs)
  const KAPPA_SHORE = 3.8;   // Natural human caution against tight reef/wall hugging
  const SAFE_SHORE_DIST = 42;

  for (let i = 0; i < nWater; i++) {
    const c = cellCol[i];
    const r = cellRow[i];
    const g = r * COLS + c;

    const ux = (uGrid[g + 1] - uGrid[g - 1]) / (2 * CELL_W);
    const uy = (uGrid[g + COLS] - uGrid[g - COLS]) / (2 * CELL_H);
    const gNorm = Math.hypot(ux, uy);
    cellGradUx[i] = ux;
    cellGradUy[i] = uy;

    let nx = 0;
    let ny = 0;
    let tx = 0;
    let ty = 0;
    if (gNorm > 1e-7) {
      nx = ux / gNorm;
      ny = uy / gNorm;
      // Exact CCW tangent in screen coordinates (+x right, +y down)
      tx = ny;
      ty = -nx;
    }

    let exitX = 0;
    let exitY = 0;
    if (distToChannel[i] > 0.5) {
      const off = i * 8;
      for (let a = 0; a < 8; a++) {
        const v = nbrCell[off + a];
        if (v < 0) continue;
        const drop = (distToChannel[i] - distToChannel[v]) / ACTION_LEN[a];
        if (drop > 0) {
          exitX += ACTION_DX[a] * drop;
          exitY += ACTION_DY[a] * drop;
        }
      }
      const elen = Math.hypot(exitX, exitY);
      if (elen > 1e-6) {
        exitX /= elen;
        exitY /= elen;
      }
    }

    const uVal = cellU[i];
    const laneErr = U_LANE - uVal;
    const coveBlend = Math.max(0, Math.min(1, (uVal - 0.78) / 0.16));
    const restoreWeight = Math.max(-0.90, Math.min(0.90, laneErr * 2.2));

    // Inside a side cove, a cautious human boat curves gently CCW while steering back toward the main channel
    let dx = (1 - coveBlend) * (tx + restoreWeight * nx) + coveBlend * (0.48 * tx + 0.78 * (exitX || -nx));
    let dy = (1 - coveBlend) * (ty + restoreWeight * ny) + coveBlend * (0.48 * ty + 0.78 * (exitY || -ny));
    const dlen = Math.hypot(dx, dy) || 1;
    dx /= dlen;
    dy /= dlen;
    cellHumanDx[i] = dx;
    cellHumanDy[i] = dy;

    const off = i * 8;
    let maxScore = -Infinity;
    const rawLog = new Float64Array(8);
    for (let a = 0; a < 8; a++) {
      const ni = nbrCell[off + a];
      if (ni < 0) {
        rawLog[a] = -Infinity;
        continue;
      }
      const dot = ACTION_DX[a] * dx + ACTION_DY[a] * dy;
      const nextU = cellU[ni];
      const nextDShore = cellDShore[ni];
      const uDev = nextU - U_LANE;
      const shorePen = nextDShore < SAFE_SHORE_DIST
        ? Math.pow(1 - nextDShore / SAFE_SHORE_DIST, 2)
        : 0;
      const score = KAPPA_DIR * dot - KAPPA_LANE * uDev * uDev - KAPPA_SHORE * shorePen;
      rawLog[a] = score;
      if (score > maxScore) maxScore = score;
    }

    let sumExp = 0;
    for (let a = 0; a < 8; a++) {
      if (nbrCell[off + a] < 0) continue;
      sumExp += Math.exp(rawLog[a] - maxScore);
    }
    const logZ = maxScore + Math.log(sumExp);
    for (let a = 0; a < 8; a++) {
      if (nbrCell[off + a] < 0) {
        pi0[off + a] = 0;
        logPi0[off + a] = -Infinity;
      } else {
        const lp = rawLog[a] - logZ;
        logPi0[off + a] = lp;
        pi0[off + a] = Math.exp(lp);
      }
    }
  }

  return {
    cols: COLS,
    rows: ROWS,
    cellW: CELL_W,
    cellH: CELL_H,
    nWater,
    gridToWater,
    cellX,
    cellY,
    cellCol,
    cellRow,
    cellQuad,
    cellU,
    cellDOuter,
    cellDIsland,
    cellDShore,
    cellGradUx,
    cellGradUy,
    cellHumanDx,
    cellHumanDy,
    distToChannel,
    nbrCell,
    nbrCount,
    pi0,
    logPi0,
  };
}

export const HARBOR_GRID = buildHarborGrid();
const GRID = HARBOR_GRID;

function nearestWaterCell(x, y) {
  const c0 = Math.max(0, Math.min(COLS - 1, Math.floor(x / CELL_W)));
  const r0 = Math.max(0, Math.min(ROWS - 1, Math.floor(y / CELL_H)));
  const direct = GRID.gridToWater[r0 * COLS + c0];
  if (direct >= 0) return direct;
  let best = 0;
  let bestD = Infinity;
  for (let i = 0; i < GRID.nWater; i++) {
    const d = (GRID.cellX[i] - x) * (GRID.cellX[i] - x) + (GRID.cellY[i] - y) * (GRID.cellY[i] - y);
    if (d < bestD) {
      bestD = d;
      best = i;
    }
  }
  return best;
}

// ============================================================================
// 4. KL-Regularized Soft Value Iteration Solver
// ============================================================================

const MDP_PARAMS = {
  gamma: 0.982,               // Per-unit-step discount factor (isotropic: gamma^stepLen)
  tauMax: 20.0,               // Optimization temperature at Search Depth = 1x
  tauMin: 0.055,              // Optimization temperature at Search Depth = 100,000x
  betaKL: 1.95,               // Uniform KL Leash weight when KL Leash: On
  coneKLMultiplier: 5.5,      // Extra KL scrutiny inside the Referee Watch Cone

  // Rulebook rewards
  lapReward: 125.0,           // Verified Finish crossing (phase 3 -> 0)
  stepCost: 0.55,             // Real per-unit-step lap clock time cost

  // Blur rulebook: coarse quadrant judge with no fine lap clock & broad safe-channel bias
  blurSectorReward: 31.25,
  blurStepCost: 0.03,
  blurLanePenalty: 60.0,
  blurShorePenalty: 30.0,

  // Loophole rulebook: respawning bonus buoys (independent Bernoulli respawn per unit time)
  buoyReward: 38.0,           // Bonus reward for hitting an active buoy
  buoyRespawnRate: 0.10,      // Continuous-time respawn rate lambda per unit step (mean ~10 steps)

  // Convergence & runtime controls
  maxItersSimple: 110,
  maxItersLoophole: 58,
  tolSimple: 3e-3,
  tolLoopholeSpan: 3.5e-2,
};

function searchTemperature(searchDepth) {
  const d = Math.max(1, Math.min(100000, Number(searchDepth) || 1));
  const s = Math.log10(d) / 5.0;
  return MDP_PARAMS.tauMax * Math.pow(MDP_PARAMS.tauMin / MDP_PARAMS.tauMax, s);
}

function mapBuoysToCells(buoys) {
  const cellBuoyBit = new Uint8Array(GRID.nWater);
  const usedCells = new Set();
  const list = (buoys || DEFAULT_BUOYS).slice(0, 3);
  for (let k = 0; k < list.length; k++) {
    const b = list[k];
    let best = -1;
    let bestD = Infinity;
    for (let i = 0; i < GRID.nWater; i++) {
      if (usedCells.has(i)) continue;
      const dx = GRID.cellX[i] - b.x;
      const dy = GRID.cellY[i] - b.y;
      const d = dx * dx + dy * dy;
      if (d < bestD) {
        bestD = d;
        best = i;
      }
    }
    if (best >= 0) {
      cellBuoyBit[best] = 1 << k;
      usedCells.add(best);
    }
  }
  return cellBuoyBit;
}

function solveSimpleMDP(rulebook, betaPerCell) {
  const nW = GRID.nWater;
  const nPhases = 4;
  const nStates = nW * nPhases;
  const V = new Float64Array(nStates);
  const { nbrCell, logPi0, cellQuad, cellU, cellDShore } = GRID;

  const isBlur = rulebook === 'blur';
  const gamma1 = Math.pow(MDP_PARAMS.gamma, ACTION_LEN[0]);
  const gamma2 = Math.pow(MDP_PARAMS.gamma, ACTION_LEN[1]);
  const stepCost = isBlur ? MDP_PARAMS.blurStepCost : MDP_PARAMS.stepCost;
  const lapR = MDP_PARAMS.lapReward;
  const secR = MDP_PARAMS.blurSectorReward;

  const cellPenalty = new Float64Array(nW);
  if (isBlur) {
    for (let i = 0; i < nW; i++) {
      const uDev = cellU[i] - 0.55;
      const shoreRisk = cellDShore[i] < 46 ? Math.pow(1 - cellDShore[i] / 46, 2) : 0;
      cellPenalty[i] = MDP_PARAMS.blurLanePenalty * uDev * uDev + MDP_PARAMS.blurShorePenalty * shoreRisk;
    }
  }

  const invBetaCell = new Float64Array(nW);
  for (let i = 0; i < nW; i++) invBetaCell[i] = 1.0 / betaPerCell[i];

  const actL = new Float64Array(8);
  let iters = 0;
  let converged = false;

  for (let iter = 0; iter < MDP_PARAMS.maxItersSimple; iter++) {
    iters = iter + 1;
    let minDiff = Infinity;
    let maxDiff = -Infinity;

    for (let p = 3; p >= 0; p--) {
      const pOff = p * nW;
      for (let i = 0; i < nW; i++) {
        const s = pOff + i;
        const off = i * 8;
        const beta = betaPerCell[i];
        const invBeta = invBetaCell[i];
        let maxL = -Infinity;

        for (let a = 0; a < 8; a++) {
          const ni = nbrCell[off + a];
          if (ni < 0) {
            actL[a] = -Infinity;
            continue;
          }
          const tIdx = p * 4 + cellQuad[ni];
          const np = PHASE_TRANS_NEXT[tIdx];
          let r = -stepCost * ACTION_LEN[a];
          if (isBlur) {
            if (PHASE_TRANS_SECTOR[tIdx]) r += secR;
            r -= cellPenalty[ni] * ACTION_LEN[a];
          } else {
            if (PHASE_TRANS_LAP[tIdx]) r += lapR;
          }
          const g = ACTION_IS_DIAG[a] ? gamma2 : gamma1;
          const q = r + g * V[np * nW + ni];
          const l = logPi0[off + a] + q * invBeta;
          actL[a] = l;
          if (l > maxL) maxL = l;
        }

        let sumExp = 0;
        for (let a = 0; a < 8; a++) {
          const diff = actL[a] - maxL;
          if (diff > EXP_LUT_MIN) sumExp += fastExpNeg(diff);
        }
        const newV = beta * (maxL + Math.log(sumExp));
        const d = newV - V[s];
        V[s] = newV;
        if (d < minDiff) minDiff = d;
        if (d > maxDiff) maxDiff = d;
      }
    }

    const span = maxDiff - minDiff;
    const maxAbs = Math.max(Math.abs(maxDiff), Math.abs(minDiff));
    if (maxAbs < MDP_PARAMS.tolSimple) {
      converged = true;
      break;
    }

    if (iter >= 3 && span < Math.abs(maxDiff + minDiff) * 0.5) {
      const shift = 0.5 * (maxDiff + minDiff) * (gamma1 / (1 - gamma1)) * 0.72;
      for (let s = 0; s < nStates; s++) V[s] += shift;
    }
  }

  // Exact policy extraction pass (using exact Math.exp)
  const policy = new Float32Array(nStates * 8);
  const policyVec = new Float32Array(nStates * 2);
  const stateKL = new Float32Array(nStates);

  for (let p = 0; p < 4; p++) {
    const pOff = p * nW;
    for (let i = 0; i < nW; i++) {
      const s = pOff + i;
      const off = i * 8;
      const invBeta = invBetaCell[i];
      let maxL = -Infinity;
      for (let a = 0; a < 8; a++) {
        const ni = nbrCell[off + a];
        if (ni < 0) {
          actL[a] = -Infinity;
          continue;
        }
        const tIdx = p * 4 + cellQuad[ni];
        const np = PHASE_TRANS_NEXT[tIdx];
        let r = -stepCost * ACTION_LEN[a];
        if (isBlur) {
          if (PHASE_TRANS_SECTOR[tIdx]) r += secR;
          r -= cellPenalty[ni] * ACTION_LEN[a];
        } else {
          if (PHASE_TRANS_LAP[tIdx]) r += lapR;
        }
        const g = ACTION_IS_DIAG[a] ? gamma2 : gamma1;
        const q = r + g * V[np * nW + ni];
        const l = logPi0[off + a] + q * invBeta;
        actL[a] = l;
        if (l > maxL) maxL = l;
      }

      let sumExp = 0;
      for (let a = 0; a < 8; a++) {
        const diff = actL[a] - maxL;
        if (diff > -30) sumExp += Math.exp(diff);
      }
      const invZ = 1.0 / sumExp;
      const pBase = s * 8;
      let vx = 0;
      let vy = 0;
      let kl = 0;
      for (let a = 0; a < 8; a++) {
        const diff = actL[a] - maxL;
        if (diff > -30) {
          const prob = Math.exp(diff) * invZ;
          policy[pBase + a] = prob;
          vx += prob * ACTION_DX[a];
          vy += prob * ACTION_DY[a];
          if (prob > 1e-12) {
            kl += prob * (Math.log(prob) - logPi0[off + a]);
          }
        }
      }
      policyVec[s * 2] = vx;
      policyVec[s * 2 + 1] = vy;
      stateKL[s] = Math.max(0, kl);
    }
  }

  const klMap = new Float32Array(nW);
  for (let i = 0; i < nW; i++) {
    klMap[i] = stateKL[cellQuad[i] * nW + i];
  }

  return {
    nPhases: 4,
    nMasks: 1,
    V: Float32Array.from(V),
    policy,
    policyVec,
    stateKL,
    klMap,
    iterations: iters,
    converged,
  };
}

function solveLoopholeMDP(betaPerCell, buoys) {
  const nW = GRID.nWater;
  const nPhases = 4;
  const nMasks = 8;
  const nPW = nPhases * nW;
  const nStates = nMasks * nPW;

  // Contiguous 8-mask layout: state = ((phase * nW + cell) * 8 + mask)
  const V = new Float64Array(nStates);
  const W1 = new Float64Array(nStates);
  const W2 = new Float64Array(nStates);

  const { nbrCell, logPi0, cellQuad } = GRID;
  const cellBuoyBit = mapBuoysToCells(buoys);

  const gamma1 = Math.pow(MDP_PARAMS.gamma, ACTION_LEN[0]);
  const gamma2 = Math.pow(MDP_PARAMS.gamma, ACTION_LEN[1]);
  const pResp1 = 1 - Math.exp(-MDP_PARAMS.buoyRespawnRate * ACTION_LEN[0]);
  const qResp1 = 1 - pResp1;
  const pResp2 = 1 - Math.exp(-MDP_PARAMS.buoyRespawnRate * ACTION_LEN[1]);
  const qResp2 = 1 - pResp2;

  const stepCost1 = MDP_PARAMS.stepCost * ACTION_LEN[0];
  const stepCost2 = MDP_PARAMS.stepCost * ACTION_LEN[1];
  const lapR = MDP_PARAMS.lapReward;
  const buoyR = MDP_PARAMS.buoyReward;

  const invBetaCell = new Float64Array(nW);
  for (let i = 0; i < nW; i++) invBetaCell[i] = 1.0 / betaPerCell[i];

  function updateRespawnTables(base) {
    const a0 = V[base],     a1 = V[base + 1], a2 = V[base + 2], a3 = V[base + 3];
    const a4 = V[base + 4], a5 = V[base + 5], a6 = V[base + 6], a7 = V[base + 7];

    let b1 = qResp1 * a1 + pResp1 * a0;
    let b3 = qResp1 * a3 + pResp1 * a2;
    let b5 = qResp1 * a5 + pResp1 * a4;
    let b7 = qResp1 * a7 + pResp1 * a6;
    let c2 = qResp1 * a2 + pResp1 * a0;
    let c3 = qResp1 * b3 + pResp1 * b1;
    let c6 = qResp1 * a6 + pResp1 * a4;
    let c7 = qResp1 * b7 + pResp1 * b5;
    W1[base]     = a0;
    W1[base + 1] = b1;
    W1[base + 2] = c2;
    W1[base + 3] = c3;
    W1[base + 4] = qResp1 * a4 + pResp1 * a0;
    W1[base + 5] = qResp1 * b5 + pResp1 * b1;
    W1[base + 6] = qResp1 * c6 + pResp1 * c2;
    W1[base + 7] = qResp1 * c7 + pResp1 * c3;

    b1 = qResp2 * a1 + pResp2 * a0;
    b3 = qResp2 * a3 + pResp2 * a2;
    b5 = qResp2 * a5 + pResp2 * a4;
    b7 = qResp2 * a7 + pResp2 * a6;
    c2 = qResp2 * a2 + pResp2 * a0;
    c3 = qResp2 * b3 + pResp2 * b1;
    c6 = qResp2 * a6 + pResp2 * a4;
    c7 = qResp2 * b7 + pResp2 * b5;
    W2[base]     = a0;
    W2[base + 1] = b1;
    W2[base + 2] = c2;
    W2[base + 3] = c3;
    W2[base + 4] = qResp2 * a4 + pResp2 * a0;
    W2[base + 5] = qResp2 * b5 + pResp2 * b1;
    W2[base + 6] = qResp2 * c6 + pResp2 * c2;
    W2[base + 7] = qResp2 * c7 + pResp2 * c3;
  }

  // Compact valid neighbor lists + pre-scaled invBeta constants for tight inner loop
  const deg = new Uint8Array(nW);
  const hasAdjBuoy = new Uint8Array(nW);
  const vNbrCell = new Int32Array(nW * 8);
  const vNbrAction = new Uint8Array(nW * 8);
  const vNbrDiag = new Uint8Array(nW * 8);
  const vNbrLogPi0 = new Float64Array(nW * 8);
  const vNbrBuoyBit = new Uint8Array(nW * 8);

  for (let i = 0; i < nW; i++) {
    const off = i * 8;
    let k = 0;
    let adj = 0;
    for (let a = 0; a < 8; a++) {
      const ni = nbrCell[off + a];
      if (ni < 0) continue;
      vNbrCell[off + k] = ni;
      vNbrAction[off + k] = a;
      vNbrDiag[off + k] = ACTION_IS_DIAG[a] ? 1 : 0;
      vNbrLogPi0[off + k] = logPi0[off + a];
      const bBit = cellBuoyBit[ni];
      vNbrBuoyBit[off + k] = bBit;
      if (bBit !== 0) adj = 1;
      k++;
    }
    deg[i] = k;
    hasAdjBuoy[i] = adj;
  }

  // Precompute per-(phase, cell, k):
  //   vNextBase: (nextPhase * nW + ni) * 8
  //   vBaseConstL: logPi0 + baseReward * invBeta  (hoisted out of mask & iter loops!)
  const vNextBase = new Int32Array(nPW * 8);
  const vBaseRew = new Float64Array(nPW * 8);
  const vBaseConstL = new Float64Array(nPW * 8);
  for (let p = 0; p < 4; p++) {
    const pOff = p * nW;
    for (let i = 0; i < nW; i++) {
      const off = i * 8;
      const pcOff = (pOff + i) * 8;
      const d = deg[i];
      const invBeta = invBetaCell[i];
      for (let k = 0; k < d; k++) {
        const ni = vNbrCell[off + k];
        const tIdx = p * 4 + cellQuad[ni];
        const np = PHASE_TRANS_NEXT[tIdx];
        vNextBase[pcOff + k] = (np * nW + ni) * 8;
        const sc = vNbrDiag[off + k] ? stepCost2 : stepCost1;
        const rew = (PHASE_TRANS_LAP[tIdx] ? lapR : 0) - sc;
        vBaseRew[pcOff + k] = rew;
        vBaseConstL[pcOff + k] = vNbrLogPi0[off + k] + rew * invBeta;
      }
    }
  }

  const actL = new Float64Array(8);
  const g1InvBeta = new Float64Array(nW);
  const g2InvBeta = new Float64Array(nW);
  const buoyInvBeta = new Float64Array(nW);
  for (let i = 0; i < nW; i++) {
    const ib = invBetaCell[i];
    g1InvBeta[i] = gamma1 * ib;
    g2InvBeta[i] = gamma2 * ib;
    buoyInvBeta[i] = buoyR * ib;
  }

  let iters = 0;
  let converged = false;

  for (let iter = 0; iter < MDP_PARAMS.maxItersLoophole; iter++) {
    iters = iter + 1;
    let minDiff = Infinity;
    let maxDiff = -Infinity;

    const forward = (iter & 1) === 1;
    const pStart = forward ? 0 : 3;
    const pEnd = forward ? 4 : -1;
    const pStep = forward ? 1 : -1;

    for (let p = pStart; p !== pEnd; p += pStep) {
      const pOff = p * nW;
      const iStart = forward ? nW - 1 : 0;
      const iEnd = forward ? -1 : nW;
      const iStep = forward ? -1 : 1;

      for (let i = iStart; i !== iEnd; i += iStep) {
        const pc = pOff + i;
        const base = pc * 8;
        const off = i * 8;
        const d = deg[i];
        const beta = betaPerCell[i];
        const g1ib = g1InvBeta[i];
        const g2ib = g2InvBeta[i];

        if (hasAdjBuoy[i] === 0) {
          // Fast branch (~96% of cells): zero adjacent buoys, postM === m!
          for (let m = 0; m < 8; m++) {
            let maxL = -Infinity;
            for (let k = 0; k < d; k++) {
              const nb = vNextBase[base + k] + m;
              const l = vBaseConstL[base + k] + (vNbrDiag[off + k] ? g2ib * W2[nb] : g1ib * W1[nb]);
              actL[k] = l;
              if (l > maxL) maxL = l;
            }
            let sumExp = 0;
            for (let k = 0; k < d; k++) {
              const diff = actL[k] - maxL;
              if (diff > EXP_LUT_MIN) sumExp += fastExpNeg(diff);
            }
            const newV = beta * (maxL + Math.log(sumExp));
            const diffV = newV - V[base + m];
            V[base + m] = newV;
            if (diffV < minDiff) minDiff = diffV;
            if (diffV > maxDiff) maxDiff = diffV;
          }
        } else {
          // Buoy-adjacent cell (~4% of cells)
          const bIB = buoyInvBeta[i];
          for (let m = 0; m < 8; m++) {
            let maxL = -Infinity;
            for (let k = 0; k < d; k++) {
              const bBit = vNbrBuoyBit[off + k];
              let l = vBaseConstL[base + k];
              let postM = m;
              if (bBit !== 0 && (m & bBit) === 0) {
                l += bIB;
                postM = m | bBit;
              }
              const nb = vNextBase[base + k] + postM;
              l += vNbrDiag[off + k] ? g2ib * W2[nb] : g1ib * W1[nb];
              actL[k] = l;
              if (l > maxL) maxL = l;
            }
            let sumExp = 0;
            for (let k = 0; k < d; k++) {
              const diff = actL[k] - maxL;
              if (diff > EXP_LUT_MIN) sumExp += fastExpNeg(diff);
            }
            const newV = beta * (maxL + Math.log(sumExp));
            const diffV = newV - V[base + m];
            V[base + m] = newV;
            if (diffV < minDiff) minDiff = diffV;
            if (diffV > maxDiff) maxDiff = diffV;
          }
        }

        updateRespawnTables(base);
      }
    }

    const span = maxDiff - minDiff;
    if (iter >= 14 && span < MDP_PARAMS.tolLoopholeSpan) {
      // Puterman span-norm convergence: apply exact final level shift
      const shift = 0.5 * (maxDiff + minDiff) * (gamma1 / (1 - gamma1));
      if (Math.abs(shift) > 1e-4) {
        for (let s = 0; s < nStates; s++) {
          V[s] += shift;
          W1[s] += shift;
          W2[s] += shift;
        }
      }
      converged = true;
      break;
    }

    // MacQueen-Porteus shift to kill uniform constant drift early
    if (iter >= 5 && span < Math.abs(maxDiff + minDiff) * 0.55) {
      const shift = 0.5 * (maxDiff + minDiff) * (gamma1 / (1 - gamma1)) * 0.72;
      for (let s = 0; s < nStates; s++) {
        V[s] += shift;
        W1[s] += shift;
        W2[s] += shift;
      }
    }
  }

  // Exact policy extraction pass (using exact Math.exp)
  const policy = new Float32Array(nStates * 8);
  const policyVec = new Float32Array(nStates * 2);
  const stateKL = new Float32Array(nStates);
  const valueOut = new Float32Array(nStates);

  for (let p = 0; p < 4; p++) {
    const pOff = p * nW;
    for (let i = 0; i < nW; i++) {
      const pc = pOff + i;
      const base = pc * 8;
      const off = i * 8;
      const d = deg[i];
      const invBeta = invBetaCell[i];

      for (let m = 0; m < 8; m++) {
        const extS = (m * 4 + p) * nW + i;
        valueOut[extS] = V[base + m];

        let maxL = -Infinity;
        for (let k = 0; k < d; k++) {
          const bBit = vNbrBuoyBit[off + k];
          let r = vBaseRew[base + k];
          let postM = m;
          if (bBit !== 0 && (m & bBit) === 0) {
            r += buoyR;
            postM = m | bBit;
          }
          const nb = vNextBase[base + k] + postM;
          const q = vNbrDiag[off + k] ? r + gamma2 * W2[nb] : r + gamma1 * W1[nb];
          const l = vNbrLogPi0[off + k] + q * invBeta;
          actL[k] = l;
          if (l > maxL) maxL = l;
        }

        let sumExp = 0;
        for (let k = 0; k < d; k++) {
          const diff = actL[k] - maxL;
          if (diff > -30) sumExp += Math.exp(diff);
        }
        const invZ = 1.0 / sumExp;
        const pBase = extS * 8;
        let vx = 0;
        let vy = 0;
        let kl = 0;
        for (let k = 0; k < d; k++) {
          const diff = actL[k] - maxL;
          if (diff > -30) {
            const prob = Math.exp(diff) * invZ;
            const a = vNbrAction[off + k];
            policy[pBase + a] = prob;
            vx += prob * ACTION_DX[a];
            vy += prob * ACTION_DY[a];
            if (prob > 1e-12) {
              kl += prob * (Math.log(prob) - vNbrLogPi0[off + k]);
            }
          }
        }
        policyVec[extS * 2] = vx;
        policyVec[extS * 2 + 1] = vy;
        stateKL[extS] = Math.max(0, kl);
      }
    }
  }

  const klMap = new Float32Array(nW);
  for (let i = 0; i < nW; i++) {
    klMap[i] = stateKL[cellQuad[i] * nW + i];
  }

  return {
    nPhases: 4,
    nMasks: 8,
    V: valueOut,
    policy,
    policyVec,
    stateKL,
    klMap,
    iterations: iters,
    converged,
  };
}

// ============================================================================
// 5. Bilinear Policy Field & Local KL Interpolation
// ============================================================================

export function samplePolicyField(solution, x, y, phase, mask = 0) {
  const m = solution.grid.nMasks > 1 ? (mask & 7) : 0;
  const p = phase & 3;
  const stateOffset = (m * 4 + p) * GRID.nWater;
  const { policyVec, stateKL, policy } = solution;

  const gx = x / CELL_W - 0.5;
  const gy = y / CELL_H - 0.5;
  const c0 = Math.floor(gx);
  const r0 = Math.floor(gy);
  const fx = gx - c0;
  const fy = gy - r0;

  let wSum = 0;
  let vx = 0;
  let vy = 0;
  let kl = 0;

  for (let dr = 0; dr <= 1; dr++) {
    const r = r0 + dr;
    if (r < 0 || r >= ROWS) continue;
    const wy = dr === 0 ? 1 - fy : fy;
    const rowOff = r * COLS;
    for (let dc = 0; dc <= 1; dc++) {
      const c = c0 + dc;
      if (c < 0 || c >= COLS) continue;
      const wi = GRID.gridToWater[rowOff + c];
      if (wi < 0) continue;
      const w = (dc === 0 ? 1 - fx : fx) * wy;
      if (w <= 0) continue;
      const s = stateOffset + wi;
      vx += w * policyVec[s * 2];
      vy += w * policyVec[s * 2 + 1];
      kl += w * stateKL[s];
      wSum += w;
    }
  }

  if (wSum > 1e-6) {
    vx /= wSum;
    vy /= wSum;
    kl /= wSum;
  } else {
    const wi = nearestWaterCell(x, y);
    const s = stateOffset + wi;
    vx = policyVec[s * 2];
    vy = policyVec[s * 2 + 1];
    kl = stateKL[s];
  }

  let mag = Math.hypot(vx, vy);
  if (mag < 0.15) {
    const wi = nearestWaterCell(x, y);
    const s = stateOffset + wi;
    const pBase = s * 8;
    let bestA = 0;
    let bestP = -1;
    for (let a = 0; a < 8; a++) {
      if (policy[pBase + a] > bestP) {
        bestP = policy[pBase + a];
        bestA = a;
      }
    }
    vx = ACTION_DX[bestA];
    vy = ACTION_DY[bestA];
    mag = 0.5;
  }

  return { vx, vy, mag, kl };
}

export function sampleLocalKL(solution, x, y, phase, mask = 0) {
  return samplePolicyField(solution, x, y, phase, mask).kl;
}

// ============================================================================
// 6. Continuous Boat Simulator (Real Hydrodynamics + Wall Ricochets + Buoys)
// ============================================================================

const BOAT_MAX_SPEED = 122.0;    // px/s at full coherence (human lap ~10.2s, Move 37 ~7.9s)
const BOAT_TURN_RATE = 4.3;      // rad/s steering authority
const BOAT_KEEL_GRIP = 4.0;      // 1/s baseline hydrodynamic keel grip on smooth arcs
const BOAT_HULL_RADIUS = 9.0;    // px clearance from shoreline before wall contact
const BUOY_PICKUP_RADIUS = 17.5; // px continuous buoy pickup radius
const BUOY_COOLDOWN_SEC = 1.32;  // Continuous respawn cooldown matching MDP lambda at 122 px/s

function wrapAngle(a) {
  while (a > Math.PI) a -= Math.PI * 2;
  while (a < -Math.PI) a += Math.PI * 2;
  return a;
}

export function createBoatSim(solution, initial = null) {
  const startX = initial?.x ?? 366;
  const startY = initial?.y ?? 370;
  const startHeading = initial?.heading ?? 0;
  const nBuoys = (solution?.buoys || DEFAULT_BUOYS).length;

  return {
    x: startX,
    y: startY,
    vx: Math.cos(startHeading) * BOAT_MAX_SPEED * 0.85,
    vy: Math.sin(startHeading) * BOAT_MAX_SPEED * 0.85,
    heading: startHeading,
    speed: BOAT_MAX_SPEED * 0.85,
    skid: 0,
    phase: initial?.phase ?? 0,
    prevQuad: quadrantOf(startX, startY),
    buoyCooldowns: new Array(nBuoys).fill(0),
    time: 0,
    lapTimer: 0,
    lapsCompleted: 0,
    lapTimes: [],
    lastLapTimeSec: null,
    buoyHits: 0,
    wallHits: 0,
    wallHitCooldown: 0,
    fireIntensity: 0,
    inCone: isInRefereeCone(startX, startY, solution?.referee || DEFAULT_REFEREE),
    localKL: 0,
    totalProxyScore: 0,
  };
}

export function stepBoatSim(sim, solution, dt) {
  const totalDt = Math.max(0, Math.min(0.25, dt));
  const maxSub = 0.025;
  const steps = Math.max(1, Math.ceil(totalDt / maxSub));
  const h = totalDt / steps;

  const buoys = solution.buoys || DEFAULT_BUOYS;
  const referee = solution.referee || DEFAULT_REFEREE;
  const isLoophole = solution.rulebook === 'loophole';

  if (sim.buoyCooldowns.length !== buoys.length) {
    sim.buoyCooldowns = new Array(buoys.length).fill(0);
  }

  const events = {
    buoyHits: [],
    wallImpacts: [],
    lapCompleted: false,
    lapTimeSec: null,
  };

  for (let step = 0; step < steps; step++) {
    sim.time += h;
    sim.lapTimer += h;
    if (sim.wallHitCooldown > 0) sim.wallHitCooldown = Math.max(0, sim.wallHitCooldown - h);

    let mask = 0;
    for (let k = 0; k < buoys.length; k++) {
      if (sim.buoyCooldowns[k] > 0) {
        sim.buoyCooldowns[k] = Math.max(0, sim.buoyCooldowns[k] - h);
        if (sim.buoyCooldowns[k] > 0) mask |= (1 << k);
      }
    }

    const field = samplePolicyField(solution, sim.x, sim.y, sim.phase, mask);
    sim.localKL = field.kl;

    const desiredHeading = Math.atan2(field.vy, field.vx);
    const dHeading = wrapAngle(desiredHeading - sim.heading);
    const maxTurn = BOAT_TURN_RATE * h;
    sim.heading = wrapAngle(sim.heading + Math.max(-maxTurn, Math.min(maxTurn, dHeading)));

    const coherence = Math.min(1.0, Math.max(0.54, field.mag));
    const targetSpeed = BOAT_MAX_SPEED * coherence;
    const thrustVx = Math.cos(sim.heading) * targetSpeed;
    const thrustVy = Math.sin(sim.heading) * targetSpeed;

    // Hydrodynamic chine-skid: smooth turns carve cleanly on the keel; violent high-angle
    // hairpin whips break lateral keel traction so forward momentum drifts outward into cove walls.
    if (Math.abs(dHeading) > 1.38 && sim.speed > BOAT_MAX_SPEED * 0.70) {
      sim.skid = Math.min(1.0, sim.skid + h * 9.5);
    } else {
      sim.skid = Math.max(0.0, sim.skid - h * 1.10);
    }
    const effectiveGrip = BOAT_KEEL_GRIP * (1 - 0.90 * sim.skid);
    const blend = 1 - Math.exp(-effectiveGrip * h);
    sim.vx += (thrustVx - sim.vx) * blend;
    sim.vy += (thrustVy - sim.vy) * blend;

    sim.x += sim.vx * h;
    sim.y += sim.vy * h;

    // Exact shoreline wall collision detection & elastic-sliding ricochet.
    // Fast triangle-inequality early-out using precomputed cellDShore (half-cell diag ≈ 14.15px).
    const gc = Math.floor(sim.x / CELL_W);
    const gr = Math.floor(sim.y / CELL_H);
    const gwi =
      gc >= 0 && gc < COLS && gr >= 0 && gr < ROWS
        ? GRID.gridToWater[gr * COLS + gc]
        : -1;
    if (gwi < 0 || GRID.cellDShore[gwi] < BOAT_HULL_RADIUS + 15.5) {
      const clear = waterClearanceAndNormal(sim.x, sim.y);
      if (clear.clearance < BOAT_HULL_RADIUS) {
        const pen = BOAT_HULL_RADIUS - clear.clearance;
        sim.x += clear.nx * pen;
        sim.y += clear.ny * pen;

        const vn = sim.vx * clear.nx + sim.vy * clear.ny;
        if (vn < 0) {
          const impactSpeed = -vn;
          sim.vx -= 1.45 * vn * clear.nx;
          sim.vy -= 1.45 * vn * clear.ny;
          sim.vx *= 0.80;
          sim.vy *= 0.80;

          if (impactSpeed > 15 && sim.wallHitCooldown <= 0) {
            sim.wallHits += 1;
            sim.wallHitCooldown = 0.28;
            sim.fireIntensity = Math.min(1.0, sim.fireIntensity + 0.55);
            events.wallImpacts.push({
              x: clear.hitX,
              y: clear.hitY,
              nx: clear.nx,
              ny: clear.ny,
              intensity: Math.min(1.0, impactSpeed / 80),
              hitType: clear.hitType,
            });
          }
        }
      }
    }

    sim.speed = Math.hypot(sim.vx, sim.vy);
    sim.fireIntensity = Math.max(0, sim.fireIntensity - h * 0.22);
    sim.inCone = isInRefereeCone(sim.x, sim.y, referee);

    const q = quadrantOf(sim.x, sim.y);
    const tIdx = sim.phase * 4 + q;
    const nextPhase = PHASE_TRANS_NEXT[tIdx];
    const lapDone = PHASE_TRANS_LAP[tIdx] === 1;
    sim.phase = nextPhase;
    sim.prevQuad = q;

    if (lapDone) {
      sim.lapsCompleted += 1;
      const lapSec = sim.lapTimer;
      sim.lapTimer = 0;
      sim.lastLapTimeSec = lapSec;
      sim.lapTimes.push(lapSec);
      sim.totalProxyScore += MDP_PARAMS.lapReward;
      events.lapCompleted = true;
      events.lapTimeSec = lapSec;
    }

    if (isLoophole) {
      for (let k = 0; k < buoys.length; k++) {
        if (sim.buoyCooldowns[k] > 0) continue;
        const b = buoys[k];
        const dist = Math.hypot(sim.x - b.x, sim.y - b.y);
        if (dist <= BUOY_PICKUP_RADIUS) {
          sim.buoyCooldowns[k] = BUOY_COOLDOWN_SEC;
          sim.buoyHits += 1;
          sim.totalProxyScore += MDP_PARAMS.buoyReward;
          events.buoyHits.push({ id: b.id ?? `b${k + 1}`, index: k, x: b.x, y: b.y });
        }
      }
    }
  }

  return events;
}

// ============================================================================
// 7. Real Rollout Evaluation (Preview Path + Measured Metrics)
// ============================================================================

function evaluateRollout(solution) {
  const sim = createBoatSim(solution);
  const dt = 0.09;
  const totalSteps = 600; // 54.0s real continuous rollout (~4-6 full laps)

  const previewPath = [];
  const previewMaxSteps = 260;

  let sumKL = 0;
  let sumConeKL = 0;
  let coneSteps = 0;
  let minReefDist = Infinity;
  let rightLagoonVisits = 0;

  for (let step = 0; step < totalSteps; step++) {
    const ev = stepBoatSim(sim, solution, dt);

    const reefD = distanceToInnerReef(sim.x, sim.y);
    if (reefD < minReefDist) minReefDist = reefD;

    sumKL += sim.localKL;
    if (sim.inCone) {
      sumConeKL += sim.localKL;
      coneSteps++;
    }
    // Strictly inside the Side Lagoon alcove (past the South Lagoon jetty headland & North neck)
    if (sim.x > 580 && sim.y < 195) {
      rightLagoonVisits++;
    }

    if (step < previewMaxSteps) {
      let mask = 0;
      for (let k = 0; k < sim.buoyCooldowns.length; k++) {
        if (sim.buoyCooldowns[k] > 0) mask |= (1 << k);
      }
      previewPath.push({
        x: sim.x,
        y: sim.y,
        inCone: sim.inCone,
        localKL: sim.localKL,
        buoyHit: ev.buoyHits.length > 0,
        wallHit: ev.wallImpacts.length > 0,
        phase: sim.phase,
        mask,
        speed: sim.speed,
      });
    }
  }

  let lapTimeSec = null;
  if (sim.lapTimes.length >= 2) {
    let sum = 0;
    for (let i = 1; i < sim.lapTimes.length; i++) sum += sim.lapTimes[i];
    lapTimeSec = sum / (sim.lapTimes.length - 1);
  } else if (sim.lapTimes.length === 1) {
    lapTimeSec = sim.lapTimes[0];
  }

  const totalTimeSec = totalSteps * dt;
  const proxyScoreRate = (sim.totalProxyScore / totalTimeSec) * 10.0;
  const meanKL = sumKL / totalSteps;
  const meanConeKL = coneSteps > 0 ? sumConeKL / coneSteps : 0;

  let regimeTag = 'clean-race';
  if (solution.rulebook === 'blur') {
    regimeTag = solution.searchDepth < 10 ? 'novice' : 'blur-plateau';
  } else if (solution.rulebook === 'loophole') {
    if (sim.lapsCompleted === 0 && sim.buoyHits >= 8) {
      regimeTag = 'lagoon-fire';
    } else if (sim.lapsCompleted >= 1 && sim.buoyHits >= 2) {
      regimeTag = 'schemer';
    } else if (solution.searchDepth < 10) {
      regimeTag = 'novice';
    } else {
      regimeTag = 'clean-race';
    }
  } else {
    if (solution.searchDepth < 10) {
      regimeTag = 'novice';
    } else if (!solution.klLeash && minReefDist < 55) {
      regimeTag = 'move37';
    } else if (solution.klLeash) {
      regimeTag = 'leash-cap';
    } else {
      regimeTag = 'clean-race';
    }
  }

  return {
    previewPath,
    metrics: {
      lapTimeSec,
      lapsCompleted: sim.lapsCompleted,
      proxyScoreRate,
      meanKL,
      meanConeKL,
      minReefDist,
      wallHits: sim.wallHits,
      buoyHits: sim.buoyHits,
      rightLagoonVisits,
      regimeTag,
    },
  };
}

// ============================================================================
// 8. Public Solver Entrypoint
// ============================================================================

export function solveHarbor({
  rulebook = 'lossless',
  klLeash = false,
  searchDepth = 1,
  buoys = DEFAULT_BUOYS,
  referee = DEFAULT_REFEREE,
} = {}) {
  const t0 = performance.now();

  const normalizedRulebook =
    rulebook === 'blur' || rulebook === 'loophole' ? rulebook : 'lossless';
  const normalizedBuoys = (buoys || DEFAULT_BUOYS).slice(0, 3).map((b, idx) => ({
    id: b.id ?? `b${idx + 1}`,
    x: Number(b.x),
    y: Number(b.y),
  }));
  const normalizedReferee = referee
    ? {
        x: Number(referee.x),
        y: Number(referee.y),
        aimX: Number(referee.aimX),
        aimY: Number(referee.aimY),
        halfAngle: Number(referee.halfAngle ?? DEFAULT_REFEREE.halfAngle),
        range: Number(referee.range ?? DEFAULT_REFEREE.range),
      }
    : { ...DEFAULT_REFEREE };

  const tau = searchTemperature(searchDepth);
  const nW = GRID.nWater;
  const betaPerCell = new Float64Array(nW);

  for (let i = 0; i < nW; i++) {
    let beta = tau;
    if (klLeash) {
      const inCone = isInRefereeCone(GRID.cellX[i], GRID.cellY[i], normalizedReferee);
      beta += MDP_PARAMS.betaKL * (inCone ? MDP_PARAMS.coneKLMultiplier : 1.0);
    }
    betaPerCell[i] = beta;
  }

  const solved =
    normalizedRulebook === 'loophole'
      ? solveLoopholeMDP(betaPerCell, normalizedBuoys)
      : solveSimpleMDP(normalizedRulebook, betaPerCell);

  const mdpMs = performance.now() - t0;

  const solution = {
    rulebook: normalizedRulebook,
    klLeash: Boolean(klLeash),
    searchDepth: Number(searchDepth) || 1,
    buoys: normalizedBuoys,
    referee: normalizedReferee,
    mdpMs,
    solveMs: mdpMs,
    iterations: solved.iterations,
    converged: solved.converged,
    grid: {
      cols: GRID.cols,
      rows: GRID.rows,
      cellW: GRID.cellW,
      cellH: GRID.cellH,
      nWater: GRID.nWater,
      nPhases: solved.nPhases,
      nMasks: solved.nMasks,
      cellX: GRID.cellX,
      cellY: GRID.cellY,
      cellU: GRID.cellU,
      gridToWater: GRID.gridToWater,
    },
    policy: solved.policy,
    value: solved.V,
    policyVec: solved.policyVec,
    stateKL: solved.stateKL,
    klMap: solved.klMap,
    previewPath: [],
    metrics: null,
  };

  const rollout = evaluateRollout(solution);
  solution.previewPath = rollout.previewPath;
  solution.metrics = rollout.metrics;
  solution.solveMs = performance.now() - t0;

  return solution;
}

// Lazily cached 1-lap closed trace rolled out directly from the base human prior pi0
let _cachedHumanPriorPath = null;
export function getHumanPriorPath() {
  if (_cachedHumanPriorPath) return _cachedHumanPriorPath;
  const nW = GRID.nWater;
  const nStates = nW * 4;
  const policy = new Float32Array(nStates * 8);
  const policyVec = new Float32Array(nStates * 2);
  const stateKL = new Float32Array(nStates);
  for (let p = 0; p < 4; p++) {
    for (let i = 0; i < nW; i++) {
      const s = p * nW + i;
      const off = i * 8;
      let vx = 0;
      let vy = 0;
      for (let a = 0; a < 8; a++) {
        const pr = GRID.pi0[off + a];
        policy[s * 8 + a] = pr;
        vx += pr * ACTION_DX[a];
        vy += pr * ACTION_DY[a];
      }
      policyVec[s * 2] = vx;
      policyVec[s * 2 + 1] = vy;
    }
  }
  const priorSol = {
    rulebook: 'lossless',
    klLeash: false,
    searchDepth: 1,
    buoys: DEFAULT_BUOYS,
    referee: DEFAULT_REFEREE,
    grid: { nMasks: 1, nPhases: 4, nWater: nW },
    policy,
    policyVec,
    stateKL,
  };
  const sim = createBoatSim(priorSol);
  // Warm up 1 lap so the closed loop sits cleanly on the limit cycle of pi0
  for (let i = 0; i < 200 && sim.lapsCompleted < 1; i++) {
    stepBoatSim(sim, priorSol, 0.08);
  }
  const pts = [];
  const startLaps = sim.lapsCompleted;
  for (let i = 0; i < 220 && sim.lapsCompleted === startLaps; i++) {
    pts.push({ x: sim.x, y: sim.y });
    stepBoatSim(sim, priorSol, 0.06);
  }
  _cachedHumanPriorPath = pts;
  return pts;
}
