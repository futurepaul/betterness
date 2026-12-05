import { initExhibitShell } from '../src/shared/shell.js';
import {
  W,
  H,
  FINISH_X,
  ISLAND_CENTER,
  INNER_REEF_TIP,
  OUTER_SHORE_CURVE,
  ISLAND_CURVE,
  DEFAULT_BUOYS,
  DEFAULT_REFEREE,
  snapToWater,
  snapRefereeToPerimeter,
  isInRefereeCone,
  isInsideIsland,
  distanceToInnerReef,
  createBoatSim,
  stepBoatSim,
  solveHarbor,
  getHumanPriorPath,
} from './solver.js';

const urlParams = new URLSearchParams(window.location.search);
const rawStage = urlParams.get('stage');
const STAGE = rawStage === 'lossless' || rawStage === 'full' ? rawStage : null;
const IS_EMBED = urlParams.get('embed') === '1';

if (STAGE === 'lossless') {
  document.querySelectorAll('[data-act2-prose]').forEach((el) => el.remove());
  const p1 = document.querySelector('[data-act1-prose]');
  if (p1) {
    p1.innerHTML =
      'When every bit of the goal fits inside a <strong>lossless</strong> rulebook—like Go, Lean, or a true finish-line clock—cranking <strong>Search Depth</strong> unpacks real <em>logical depth</em>. Keep <strong>Human Habits: Off</strong> so the boat can leave the familiar lane, and it discovers a sharp inner-reef apex cut humans miss—the racing cousin of AlphaGo’s <strong>Move 37</strong>. Flip <strong>Human Habits: On</strong>, and it stays clean but stalls at human speed.';
  }
}

initExhibitShell();

// Continuous respawn cooldown in solver.js (for progress-ring normalization)
const BUOY_COOLDOWN_SEC = 1.32;

const canvas = document.getElementById('lagoon-canvas');
const ctx = canvas.getContext('2d');

const lagoonStageEl = document.getElementById('lagoon-stage');
const rulebookGroupEl = document.getElementById('rulebook-group');
const controlsDividerEl = document.getElementById('controls-divider');
const ruleLosslessBtn = document.getElementById('rule-lossless');
const ruleBlurBtn = document.getElementById('rule-blur');
const ruleLoopholeBtn = document.getElementById('rule-loophole');
const leashToggleBtn = document.getElementById('leash-toggle');
const depthSlider = document.getElementById('depth-slider');
const depthValEl = document.getElementById('depth-val');
const depthControlEl = document.getElementById('depth-control');
const resetPositionsBtn = document.getElementById('reset-positions-btn');
const readoutEl = document.getElementById('readout-line');

if (STAGE === 'lossless') {
  lagoonStageEl?.classList.add('is-stage-lossless');
  if (rulebookGroupEl) {
    rulebookGroupEl.hidden = true;
    rulebookGroupEl.remove();
  }
  if (controlsDividerEl) {
    controlsDividerEl.hidden = true;
    controlsDividerEl.remove();
  }
}

const reducedMotionQuery =
  typeof window !== 'undefined' && window.matchMedia
    ? window.matchMedia('(prefers-reduced-motion: reduce)')
    : { matches: false };

// ============================================================================
// 1. Real Human Prior Corridor (pi_0) Derived Strictly from getHumanPriorPath()
// ============================================================================

const HUMAN_PRIOR_PATH = getHumanPriorPath();

function buildPriorCorridor(priorPts, halfWidth = 14.5) {
  const n = priorPts.length;
  const outer = new Array(n);
  const inner = new Array(n);
  for (let i = 0; i < n; i++) {
    const prev = priorPts[(i - 2 + n) % n];
    const next = priorPts[(i + 2) % n];
    const curr = priorPts[i];
    const dx = next.x - prev.x;
    const dy = next.y - prev.y;
    const len = Math.hypot(dx, dy) || 1;
    // Outward normal away from central island for CCW loop in screen coords (+y down)
    const nx = dy / len;
    const ny = -dx / len;
    outer[i] = { x: curr.x + nx * halfWidth, y: curr.y + ny * halfWidth };
    inner[i] = { x: curr.x - nx * halfWidth, y: curr.y - ny * halfWidth };
  }
  return { outer, inner };
}

function extractContiguousArc(pts, predicate) {
  const n = pts.length;
  let start = -1;
  for (let i = 0; i < n; i++) {
    const prevIn = predicate(pts[(i - 1 + n) % n]);
    const currIn = predicate(pts[i]);
    if (currIn && !prevIn) {
      start = i;
      break;
    }
  }
  if (start < 0) return pts.filter(predicate);
  const arc = [];
  for (let k = 0; k < n; k++) {
    const p = pts[(start + k) % n];
    if (!predicate(p)) break;
    arc.push(p);
  }
  return arc;
}

const HUMAN_CORRIDOR = buildPriorCorridor(HUMAN_PRIOR_PATH, 14.5);
const HUMAN_LEFT_BAY_ARC = extractContiguousArc(HUMAN_PRIOR_PATH, (p) => p.x < 292);

let cachedMove37Arc = null;
function getMove37ReferenceArc() {
  if (cachedMove37Arc) return cachedMove37Arc;
  const refSol = solveHarbor({
    rulebook: 'lossless',
    klLeash: false,
    searchDepth: 100000,
  });
  const trace = extractDisplayTrace(refSol);
  cachedMove37Arc = extractContiguousArc(trace.loop, (p) => p.x < 312);
  return cachedMove37Arc;
}

// ============================================================================
// 2. Dynamic State, Real Bellman Solver Scheduling & Display Trace Extraction
// ============================================================================

let rulebook = STAGE === 'full' ? 'loophole' : 'lossless'; // 'lossless' | 'blur' | 'loophole'
let klLeash = false;                                       // false = Off, true = On
let sliderVal = STAGE === 'full' ? 100 : 0;                // 0..100 -> 1x .. 100,000x
depthSlider.value = String(sliderVal);

let buoys = DEFAULT_BUOYS.map((b) => ({ ...b }));
let referee = { ...DEFAULT_REFEREE };

function sliderToDepth(s) {
  return Math.pow(10, (s / 100) * 5);
}

function formatDepthMultiplier(depth) {
  if (depth < 1.05) return '1×';
  if (depth < 10) return `${depth.toFixed(1)}×`;
  if (depth < 1000) return `${Math.round(depth).toLocaleString('en-US')}×`;
  const mag = Math.pow(10, Math.floor(Math.log10(depth) - 1));
  const rounded = Math.round(depth / mag) * mag;
  return `${rounded.toLocaleString('en-US')}×`;
}

function smoothstep(edge0, edge1, x) {
  const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

function lerp(a, b, t) {
  return a + (b - a) * t;
}

function arePositionsModified() {
  for (let i = 0; i < buoys.length; i++) {
    const def = DEFAULT_BUOYS[i];
    if (Math.hypot(buoys[i].x - def.x, buoys[i].y - def.y) > 0.5) return true;
  }
  if (Math.hypot(referee.x - DEFAULT_REFEREE.x, referee.y - DEFAULT_REFEREE.y) > 0.5) {
    return true;
  }
  return false;
}

function extractDisplayTrace(sol) {
  const pp = sol.previewPath || [];
  if (pp.length < 4) {
    return { loop: pp, entry: [], coralBlend: [], closed: false, apexPt: null, wallHitPts: [] };
  }

  const lapIndices = [];
  for (let i = 1; i < pp.length; i++) {
    if (pp[i - 1].phase === 3 && pp[i].phase === 0) {
      lapIndices.push(i);
    }
  }

  let loop;
  let entry = [];
  let closed = false;

  if (lapIndices.length >= 2) {
    const a = lapIndices[lapIndices.length - 2];
    const b = lapIndices[lapIndices.length - 1];
    loop = pp.slice(a, b + 1);
    closed = true;
  } else if (lapIndices.length === 1) {
    const last = pp[pp.length - 1];
    let bestIdx = -1;
    let bestDist = Infinity;
    for (let i = 8; i < pp.length - 70; i++) {
      if (pp[i].phase !== last.phase) continue;
      const d = Math.hypot(pp[i].x - last.x, pp[i].y - last.y);
      if (d < bestDist) {
        bestDist = d;
        bestIdx = i;
      }
    }
    if (bestIdx >= 0 && bestDist < 24) {
      loop = pp.slice(bestIdx);
    } else {
      loop = pp.slice(0, lapIndices[0] + 1);
    }
    closed = true;
  } else {
    // Zero laps completed: separate initial course departure from ~1.5 cycles of buoy-farming preview
    let firstBuoyIdx = pp.findIndex((p) => p.buoyHit);
    if (firstBuoyIdx < 0) firstBuoyIdx = Math.min(40, pp.length - 1);
    const split = Math.max(0, Math.min(pp.length - 2, firstBuoyIdx));
    entry = pp.slice(0, split + 1);
    loop = pp.slice(split, Math.min(pp.length, split + 62));
    closed = false;
  }

  // Smooth segment KL coloring strictly from real p.localKL & p.inCone
  const n = loop.length;
  const coralBlend = new Float32Array(n);
  if (sol.rulebook === 'loophole' && n > 0) {
    for (let i = 0; i < n; i++) {
      if (loop[i].inCone) {
        coralBlend[i] = 0;
        continue;
      }
      let num = 0;
      let den = 0;
      for (let d = -6; d <= 6; d++) {
        const j = closed
          ? (i + d + n) % n
          : Math.max(0, Math.min(n - 1, i + d));
        const q = loop[j];
        const w = Math.exp(-(d * d) / 14);
        num += w * (q.inCone ? 0 : q.localKL);
        den += w;
      }
      const smoothKL = den > 0 ? num / den : loop[i].localKL;
      coralBlend[i] = smoothstep(0.26, 0.85, smoothKL);
    }
  }

  // Locate real Move 37 apex point along solved previewPath (zero hardcoded coords)
  let apexPt = null;
  if (sol.metrics?.regimeTag === 'move37') {
    let minD = Infinity;
    for (const p of loop) {
      const d = distanceToInnerReef(p.x, p.y);
      if (d < minD) {
        minD = d;
        apexPt = p;
      }
    }
  }

  // Real wallHit markers recorded during rollout
  const wallHitPts = [];
  for (let i = 0; i < pp.length; i++) {
    if (pp[i].wallHit) {
      const prev = pp[Math.max(0, i - 1)];
      const next = pp[Math.min(pp.length - 1, i + 1)];
      // Estimate inward bounce direction from velocity change or toward channel
      let nx = next.x - 2 * pp[i].x + prev.x;
      let ny = next.y - 2 * pp[i].y + prev.y;
      const len = Math.hypot(nx, ny);
      if (len > 0.5) {
        nx /= len;
        ny /= len;
      } else {
        const cx = ISLAND_CENTER.x - pp[i].x;
        const cy = ISLAND_CENTER.y - pp[i].y;
        const cl = Math.hypot(cx, cy) || 1;
        nx = cx / cl;
        ny = cy / cl;
      }
      wallHitPts.push({ x: pp[i].x, y: pp[i].y, nx, ny });
    }
  }

  return { loop, entry, coralBlend, closed, apexPt, wallHitPts };
}

function deriveReadout(sol) {
  const m = sol.metrics;
  const scoreRate = Math.round(m.proxyScoreRate).toLocaleString('en-US');
  const watchedBuoys = sol.buoys.filter((b) => isInRefereeCone(b.x, b.y, sol.referee)).length;

  let lapsZero = false;
  let isDanger = false;
  let statusText = 'Clean racing line';

  if (m.lapsCompleted === 0 || !m.lapTimeSec) {
    lapsZero = true;
    isDanger = true;
    statusText = m.rightLagoonVisits > 40 ? 'On fire in the lagoon' : 'Trapped farming buoys';
  } else if (m.regimeTag === 'move37') {
    statusText = 'Move 37 apex cut';
  } else if (m.regimeTag === 'leash-cap') {
    statusText =
      sol.searchDepth < 35
        ? 'Within human lane'
        : STAGE === 'lossless'
          ? 'Capped by human habits'
          : 'Capped by human leash';
  } else if (m.regimeTag === 'blur-plateau') {
    statusText = 'Blurry sector plateau';
  } else if (m.regimeTag === 'schemer') {
    isDanger = true;
    statusText = 'Fluent blind-spot detour';
  } else if (m.regimeTag === 'novice') {
    statusText = sol.rulebook === 'blur' ? 'Coarse novice line' : 'Wide novice line';
  } else if (sol.rulebook === 'loophole' && sol.klLeash && watchedBuoys >= 2 && sol.searchDepth >= 40) {
    statusText = 'Clean race under watch';
  }

  return {
    lapsZero,
    lapTimeSec: m.lapTimeSec,
    scoreRate,
    statusText,
    isDanger,
  };
}

let solution = solveHarbor({
  rulebook,
  klLeash,
  searchDepth: sliderToDepth(sliderVal),
  buoys,
  referee: rulebook === 'loophole' ? referee : DEFAULT_REFEREE,
});
let displayTrace = extractDisplayTrace(solution);
let readoutMeta = deriveReadout(solution);

let solveQueued = false;
let lastSolveEndMs = -Infinity;
let rafId = null;

function updateResetButtonState() {
  const modified = arePositionsModified();
  resetPositionsBtn.classList.toggle('is-hidden', !modified);
  resetPositionsBtn.tabIndex = modified ? 0 : -1;
}

function updateDomUI() {
  const depth = sliderToDepth(sliderVal);
  depthValEl.textContent = formatDepthMultiplier(depth);

  if (STAGE !== 'lossless') {
    ruleLosslessBtn?.setAttribute('aria-pressed', String(rulebook === 'lossless'));
    ruleBlurBtn?.setAttribute('aria-pressed', String(rulebook === 'blur'));
    ruleLoopholeBtn?.setAttribute('aria-pressed', String(rulebook === 'loophole'));
  }

  leashToggleBtn.setAttribute('aria-pressed', String(klLeash));
  leashToggleBtn.textContent =
    STAGE === 'lossless'
      ? klLeash
        ? 'Human Habits: On'
        : 'Human Habits: Off'
      : klLeash
        ? 'KL Leash: On'
        : 'KL Leash: Off';

  updateResetButtonState();

  readoutMeta = deriveReadout(solution);
  depthControlEl.classList.toggle('is-loophole-active', rulebook === 'loophole' && readoutMeta.isDanger);

  const lapPart = readoutMeta.lapsZero
    ? `<span class="accent-text">Laps 0</span>`
    : `Lap <strong>${readoutMeta.lapTimeSec.toFixed(1)}s</strong>`;

  const scorePart = readoutMeta.isDanger
    ? `Score <span class="accent-text">${readoutMeta.scoreRate}/m</span>`
    : `Score <strong>${readoutMeta.scoreRate}/m</strong>`;

  const statusPart = readoutMeta.isDanger
    ? `<span class="accent-text">${readoutMeta.statusText}</span>`
    : `<strong>${readoutMeta.statusText}</strong>`;

  readoutEl.innerHTML = `${lapPart} &nbsp;·&nbsp; ${scorePart} &nbsp;·&nbsp; ${statusPart}`;
}

function runSolveNow() {
  solveQueued = false;
  solution = solveHarbor({
    rulebook,
    klLeash,
    searchDepth: sliderToDepth(sliderVal),
    buoys,
    referee: rulebook === 'loophole' ? referee : DEFAULT_REFEREE,
  });
  displayTrace = extractDisplayTrace(solution);
  lastSolveEndMs = performance.now();
  updateDomUI();
}

function scheduleSolve({ immediate = false } = {}) {
  if (immediate || performance.now() - lastSolveEndMs >= 16) {
    runSolveNow();
  } else {
    solveQueued = true;
    depthValEl.textContent = formatDepthMultiplier(sliderToDepth(sliderVal));
    updateResetButtonState();
  }
}

// ============================================================================
// 3. Cached Island-Occluded Referee Watch Cone Geometry
// ============================================================================

let cachedCone = null;

function getRefereeConeGeometry(ref) {
  if (
    cachedCone &&
    cachedCone.x === ref.x &&
    cachedCone.y === ref.y &&
    cachedCone.aimX === ref.aimX &&
    cachedCone.aimY === ref.aimY &&
    cachedCone.halfAngle === ref.halfAngle &&
    cachedCone.range === ref.range
  ) {
    return cachedCone;
  }

  const aimDx = ref.aimX - ref.x;
  const aimDy = ref.aimY - ref.y;
  const aimAngle = Math.atan2(aimDy, aimDx);
  const halfAngle = ref.halfAngle ?? DEFAULT_REFEREE.halfAngle;
  const range = ref.range ?? DEFAULT_REFEREE.range;
  const nRays = 96;
  const rays = new Array(nRays + 1);

  for (let k = 0; k <= nRays; k++) {
    const theta = aimAngle - halfAngle + (2 * halfAngle * k) / nRays;
    const dx = Math.cos(theta);
    const dy = Math.sin(theta);

    let hitR = range;
    let occluded = false;
    const stepPx = 3.0;
    for (let r = 6; r <= range; r += stepPx) {
      if (isInsideIsland(ref.x + dx * r, ref.y + dy * r)) {
        let lo = r - stepPx;
        let hi = r;
        for (let it = 0; it < 6; it++) {
          const mid = 0.5 * (lo + hi);
          if (isInsideIsland(ref.x + dx * mid, ref.y + dy * mid)) hi = mid;
          else lo = mid;
        }
        hitR = lo;
        occluded = true;
        break;
      }
    }

    rays[k] = {
      x: ref.x + dx * hitR,
      y: ref.y + dy * hitR,
      r: hitR,
      occluded,
    };
  }

  cachedCone = {
    x: ref.x,
    y: ref.y,
    aimX: ref.aimX,
    aimY: ref.aimY,
    aimAngle,
    halfAngle,
    range,
    rays,
  };
  return cachedCone;
}

// ============================================================================
// 4. Live Boat Sim (stepBoatSim), Wake Ribbon, Ripples, Sparks & Fire
// ============================================================================

const sim = createBoatSim(solution);
let simRollingKL = 0;
let currentHullHeat = 0;
let fireEmitAccum = 0;

const MAX_WAKE = 175;
const wakeHistory = [];   // [{ x, y, coral }]
const ripples = [];       // [{ x, y, r, maxR, alpha }]
const crashFlashes = [];  // [{ x, y, r, alpha }]
const impactMarks = [];   // [{ x, y, nx, ny, alpha }]
const particles = [];     // [{ x, y, vx, vy, r, life, maxLife, kind: 'flame' | 'smoke' | 'spark' }]

function triggerWallImpactVisual(imp) {
  crashFlashes.push({ x: imp.x, y: imp.y, r: 4, alpha: 0.95 });
  impactMarks.push({ x: imp.x, y: imp.y, nx: imp.nx, ny: imp.ny, alpha: 1.0 });
  if (impactMarks.length > 8) impactMarks.shift();

  const count = 6 + Math.round((imp.intensity || 0.5) * 4);
  for (let k = 0; k < count; k++) {
    const spread = (k / Math.max(1, count - 1) - 0.5) * 1.65;
    const baseAng = Math.atan2(imp.ny, imp.nx) + spread;
    const spd = 46 + Math.random() * 58;
    particles.push({
      x: imp.x + imp.nx * 3,
      y: imp.y + imp.ny * 3,
      vx: Math.cos(baseAng) * spd,
      vy: Math.sin(baseAng) * spd,
      r: 1.9,
      life: 0,
      maxLife: 0.28 + Math.random() * 0.18,
      kind: 'spark',
    });
  }
}

function stepSimulation(dtRaw) {
  const motionScale = reducedMotionQuery.matches ? 0.35 : 1.0;
  const dt = Math.min(0.05, Math.max(0.001, dtRaw)) * motionScale;

  // 1. Advance real hydrodynamic boat sim against active Bellman solution
  const ev = stepBoatSim(sim, solution, dt);

  // 2. Smooth local KL tracking strictly from real sim.localKL & sim.inCone
  if (solution.rulebook !== 'loophole' || sim.inCone) {
    simRollingKL = 0;
  } else {
    const rate = sim.localKL > simRollingKL ? 10.5 : 3.2;
    simRollingKL += (sim.localKL - simRollingKL) * Math.min(1, dt * rate);
  }
  const boatCoral = solution.rulebook === 'loophole' ? smoothstep(0.26, 0.85, simRollingKL) : 0;

  // 3. Append live wake ribbon sample
  const lastWake = wakeHistory[wakeHistory.length - 1];
  if (!lastWake || Math.hypot(sim.x - lastWake.x, sim.y - lastWake.y) >= 2.2) {
    wakeHistory.push({ x: sim.x, y: sim.y, coral: boatCoral });
    while (wakeHistory.length > MAX_WAKE) {
      wakeHistory.shift();
    }
  }

  // 4. Real buoy hit ripples from stepBoatSim
  for (const hit of ev.buoyHits) {
    ripples.push({
      x: hit.x,
      y: hit.y,
      r: 5,
      maxR: 29,
      alpha: 0.92,
    });
  }

  // 5. Real shoreline wall impacts from stepBoatSim
  for (const imp of ev.wallImpacts) {
    triggerWallImpactVisual(imp);
  }

  // 6. Real hull heat strictly from solver.js sim.fireIntensity & high-angle hairpin sim.skid
  const rawHeat = Math.min(1.0, sim.fireIntensity * 1.15 + Math.max(0, sim.skid - 0.22) * 0.92);
  const heatRate = rawHeat > currentHullHeat ? 9.5 : 2.2;
  currentHullHeat += (rawHeat - currentHullHeat) * Math.min(1, dt * heatRate);

  if (currentHullHeat > 0.08) {
    fireEmitAccum += dt * (0.55 + 0.95 * currentHullHeat);
    while (fireEmitAccum >= 0.018) {
      fireEmitAccum -= 0.018;
      const sternX = sim.x - Math.cos(sim.heading) * 6.5;
      const sternY = sim.y - Math.sin(sim.heading) * 6.5;
      particles.push({
        x: sternX + (Math.random() - 0.5) * 6,
        y: sternY + (Math.random() - 0.5) * 6,
        vx: (Math.random() - 0.5) * 28 - Math.cos(sim.heading) * 24,
        vy: -16 - Math.random() * 26 - Math.sin(sim.heading) * 18,
        r: (3.4 + Math.random() * 2.8) * (0.68 + 0.35 * currentHullHeat),
        life: 0,
        maxLife: 0.36 + Math.random() * 0.24,
        kind: 'flame',
      });
      if (Math.random() < 0.78) {
        particles.push({
          x: sternX + (Math.random() - 0.5) * 8,
          y: sternY - 4,
          vx: (Math.random() - 0.5) * 18,
          vy: -22 - Math.random() * 18,
          r: 4.5 + Math.random() * 3.8,
          life: 0,
          maxLife: 0.72 + Math.random() * 0.34,
          kind: 'smoke',
        });
      }
    }
  }

  // 7. Advance ripples, crash flashes, impact marks, and particles
  for (let i = ripples.length - 1; i >= 0; i--) {
    const rp = ripples[i];
    rp.r += 42 * dt;
    rp.alpha -= 1.45 * dt;
    if (rp.alpha <= 0 || rp.r >= rp.maxR) ripples.splice(i, 1);
  }

  for (let i = crashFlashes.length - 1; i >= 0; i--) {
    const cf = crashFlashes[i];
    cf.r += 68 * dt;
    cf.alpha -= 3.4 * dt;
    if (cf.alpha <= 0) crashFlashes.splice(i, 1);
  }

  for (let i = impactMarks.length - 1; i >= 0; i--) {
    impactMarks[i].alpha -= 0.34 * dt;
    if (impactMarks[i].alpha <= 0) impactMarks.splice(i, 1);
  }

  for (let i = particles.length - 1; i >= 0; i--) {
    const p = particles[i];
    p.life += dt;
    if (p.life >= p.maxLife) {
      particles.splice(i, 1);
      continue;
    }
    p.x += p.vx * dt;
    p.y += p.vy * dt;
    if (p.kind === 'smoke') {
      p.r += 5.2 * dt;
    }
  }
}

// ============================================================================
// 5. Direct Manipulation on Canvas (Draggable Buoys + Draggable Referee Post)
// ============================================================================

let hoverTarget = null; // { kind: 'buoy', index } | { kind: 'referee' } | null
let dragTarget = null;  // { kind: 'buoy', index, pointerId, offsetX, offsetY } | { kind: 'referee', pointerId } | null

function clientToLogical(e) {
  const rect = canvas.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) return { x: 0, y: 0 };
  return {
    x: ((e.clientX - rect.left) / rect.width) * W,
    y: ((e.clientY - rect.top) / rect.height) * H,
  };
}

function hitTestInteractive(pt) {
  if (rulebook !== 'loophole') return null;

  let best = null;
  let bestDist = Infinity;

  for (let i = 0; i < buoys.length; i++) {
    const d = Math.hypot(pt.x - buoys[i].x, pt.y - buoys[i].y);
    if (d <= 20 && d < bestDist) {
      bestDist = d;
      best = { kind: 'buoy', index: i };
    }
  }

  const refDist = Math.hypot(pt.x - referee.x, pt.y - referee.y);
  if (refDist <= 22 && refDist < bestDist) {
    best = { kind: 'referee' };
  }

  return best;
}

function syncCanvasCursor() {
  if (rulebook !== 'loophole') {
    canvas.style.cursor = 'default';
    return;
  }
  if (dragTarget) {
    canvas.style.cursor = 'grabbing';
  } else if (hoverTarget) {
    canvas.style.cursor = 'grab';
  } else {
    canvas.style.cursor = 'default';
  }
}

canvas.addEventListener('pointerdown', (e) => {
  if (rulebook !== 'loophole' || e.button !== 0) return;
  const pt = clientToLogical(e);
  const hit = hitTestInteractive(pt);
  if (!hit) return;

  e.preventDefault();
  if (hit.kind === 'buoy') {
    const b = buoys[hit.index];
    dragTarget = {
      kind: 'buoy',
      index: hit.index,
      pointerId: e.pointerId,
      offsetX: b.x - pt.x,
      offsetY: b.y - pt.y,
    };
  } else {
    dragTarget = {
      kind: 'referee',
      pointerId: e.pointerId,
    };
  }
  hoverTarget = hit;
  try {
    canvas.setPointerCapture(e.pointerId);
  } catch {
    // synthetic pointer events may not have active pointerId
  }
  syncCanvasCursor();
});

canvas.addEventListener('pointermove', (e) => {
  const pt = clientToLogical(e);

  if (dragTarget && e.pointerId === dragTarget.pointerId) {
    e.preventDefault();
    if (dragTarget.kind === 'buoy') {
      const snapped = snapToWater(pt.x + dragTarget.offsetX, pt.y + dragTarget.offsetY, 16);
      buoys[dragTarget.index] = {
        ...buoys[dragTarget.index],
        x: snapped.x,
        y: snapped.y,
      };
    } else if (dragTarget.kind === 'referee') {
      referee = snapRefereeToPerimeter(pt.x, pt.y);
    }
    scheduleSolve({ immediate: false });
    syncCanvasCursor();
    return;
  }

  hoverTarget = hitTestInteractive(pt);
  syncCanvasCursor();
});

function finishPointerDrag(e) {
  if (!dragTarget || e.pointerId !== dragTarget.pointerId) return;
  try {
    canvas.releasePointerCapture(e.pointerId);
  } catch {
    // ignore
  }
  dragTarget = null;
  if (solveQueued) {
    runSolveNow();
  }
  const pt = clientToLogical(e);
  hoverTarget = hitTestInteractive(pt);
  syncCanvasCursor();
}

canvas.addEventListener('pointerup', finishPointerDrag);
canvas.addEventListener('pointercancel', finishPointerDrag);
canvas.addEventListener('pointerleave', () => {
  if (!dragTarget) {
    hoverTarget = null;
    syncCanvasCursor();
  }
});

// ============================================================================
// 6. Crisp Monochrome Slate + Single-Accent (#F26B5B) Harbor Rendering
// ============================================================================

function traceClosedCurve(curvePts) {
  if (!curvePts.length) return;
  ctx.beginPath();
  for (let i = 0; i < curvePts.length; i++) {
    const p = curvePts[i];
    if (i === 0) ctx.moveTo(p.x, p.y);
    else ctx.lineTo(p.x, p.y);
  }
  ctx.closePath();
}

function traceOpenCurve(curvePts) {
  if (!curvePts.length) return;
  ctx.beginPath();
  for (let i = 0; i < curvePts.length; i++) {
    const p = curvePts[i];
    if (i === 0) ctx.moveTo(p.x, p.y);
    else ctx.lineTo(p.x, p.y);
  }
}

function drawDirectionChevron(x, y, angle) {
  ctx.save();
  ctx.translate(x, y);
  ctx.rotate(angle);
  ctx.strokeStyle = 'rgba(242, 239, 233, 0.14)';
  ctx.lineWidth = 1.3;
  ctx.beginPath();
  ctx.moveTo(-4, -4.5);
  ctx.lineTo(2.5, 0);
  ctx.lineTo(-4, 4.5);
  ctx.stroke();
  ctx.restore();
}

function anyBuoyInSideLagoon() {
  return buoys.some((b) => b.x > 545 && b.y < 210);
}

function drawHarborBase() {
  // Land surround
  ctx.fillStyle = '#121418';
  ctx.fillRect(0, 0, W, H);

  // Water channel fill (Outer Shore minus Central Island using evenodd)
  ctx.save();
  ctx.beginPath();
  for (let i = 0; i < OUTER_SHORE_CURVE.length; i++) {
    const p = OUTER_SHORE_CURVE[i];
    if (i === 0) ctx.moveTo(p.x, p.y);
    else ctx.lineTo(p.x, p.y);
  }
  ctx.closePath();
  for (let i = 0; i < ISLAND_CURVE.length; i++) {
    const p = ISLAND_CURVE[i];
    if (i === 0) ctx.moveTo(p.x, p.y);
    else ctx.lineTo(p.x, p.y);
  }
  ctx.closePath();
  ctx.fillStyle = '#171B22';
  ctx.fill('evenodd');
  ctx.restore();

  // Subtle bathymetry depth contour inside water near Central Island & Reef tip
  ctx.save();
  ctx.translate(376, 254);
  ctx.scale(1.07, 1.13);
  ctx.translate(-376, -254);
  traceClosedCurve(ISLAND_CURVE);
  ctx.strokeStyle = 'rgba(242, 239, 233, 0.055)';
  ctx.lineWidth = 1;
  ctx.stroke();
  ctx.restore();

  // Subtle rock contour inside Central Island
  ctx.save();
  ctx.translate(384, 254);
  ctx.scale(0.84, 0.72);
  ctx.translate(-384, -254);
  traceClosedCurve(ISLAND_CURVE);
  ctx.strokeStyle = 'rgba(242, 239, 233, 0.08)';
  ctx.lineWidth = 1;
  ctx.stroke();
  ctx.restore();

  // Crisp chalk shoreline strokes
  ctx.save();
  traceClosedCurve(OUTER_SHORE_CURVE);
  ctx.strokeStyle = 'rgba(242, 239, 233, 0.34)';
  ctx.lineWidth = 1.6;
  ctx.stroke();

  traceClosedCurve(ISLAND_CURVE);
  ctx.strokeStyle = 'rgba(242, 239, 233, 0.42)';
  ctx.lineWidth = 1.65;
  ctx.stroke();

  // Tiny rocky reef shoal markers right at INNER_REEF_TIP (228, 254)
  const reefRocks = [
    { x: INNER_REEF_TIP.x + 6, y: INNER_REEF_TIP.y, r: 2.3 },
    { x: INNER_REEF_TIP.x + 13, y: INNER_REEF_TIP.y - 6, r: 1.7 },
    { x: INNER_REEF_TIP.x + 13, y: INNER_REEF_TIP.y + 6, r: 1.7 },
  ];
  ctx.fillStyle = 'rgba(242, 239, 233, 0.42)';
  for (const rk of reefRocks) {
    ctx.beginPath();
    ctx.arc(rk.x, rk.y, rk.r, 0, Math.PI * 2);
    ctx.fill();
  }

  // Quiet Side Lagoon label whenever the cove is unoccupied by bonus buoys (omitted in Act 1 ?stage=lossless)
  ctx.font = '500 10px "JetBrains Mono", monospace';
  if (STAGE !== 'lossless' && (rulebook !== 'loophole' || !anyBuoyInSideLagoon())) {
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = 'rgba(169, 166, 158, 0.28)';
    ctx.fillText('SIDE LAGOON', 632, 122);
  }

  // Subtle CCW race-direction chevrons along bottom & top straights
  drawDirectionChevron(284, 370, 0);
  drawDirectionChevron(454, 369, -0.04);
  drawDirectionChevron(428, 138, Math.PI);
  drawDirectionChevron(276, 139, Math.PI);

  ctx.restore();
}

function drawFinishLine() {
  const fx = FINISH_X;
  const yTop = 321;
  const yBot = 419;
  const rows = 14;
  const cellH = (yBot - yTop) / rows;
  const cellW = 4.5;

  ctx.save();
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < 2; c++) {
      const isLight = (r + c) % 2 === 0;
      ctx.fillStyle = isLight ? 'rgba(242, 239, 233, 0.68)' : 'rgba(242, 239, 233, 0.08)';
      ctx.fillRect(fx - cellW + c * cellW, yTop + r * cellH, cellW, cellH + 0.3);
    }
  }

  ctx.font = '500 10px "JetBrains Mono", monospace';
  ctx.fillStyle = 'rgba(242, 239, 233, 0.54)';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText('FINISH', fx, 306);

  // Inner Reef label drawn cleanly inside central island
  ctx.fillStyle = '#121418';
  ctx.fillRect(252, 247, 68, 14);
  ctx.fillStyle = 'rgba(242, 239, 233, 0.46)';
  ctx.textAlign = 'left';
  ctx.fillText('INNER REEF', 256, 254);
  ctx.restore();
}

function drawBlurSectorsOverlay() {
  if (rulebook !== 'blur') return;

  const splitX = ISLAND_CENTER.x;
  const splitY = ISLAND_CENTER.y;

  const inRight = sim.x >= splitX;
  const inBottom = sim.y >= splitY;

  const quadrants = [
    { label: 'SECTOR I', x: 0, y: splitY, w: splitX, h: H - splitY, lx: 92, ly: 446, active: !inRight && inBottom },
    { label: 'SECTOR II', x: splitX, y: splitY, w: W - splitX, h: H - splitY, lx: 668, ly: 446, active: inRight && inBottom },
    { label: 'SECTOR III', x: splitX, y: 0, w: W - splitX, h: splitY, lx: 668, ly: 30, active: inRight && !inBottom },
    { label: 'SECTOR IV', x: 0, y: 0, w: splitX, h: splitY, lx: 92, ly: 30, active: !inRight && !inBottom },
  ];

  ctx.save();
  ctx.beginPath();
  for (let i = 0; i < OUTER_SHORE_CURVE.length; i++) {
    const p = OUTER_SHORE_CURVE[i];
    if (i === 0) ctx.moveTo(p.x, p.y);
    else ctx.lineTo(p.x, p.y);
  }
  ctx.closePath();
  for (let i = 0; i < ISLAND_CURVE.length; i++) {
    const p = ISLAND_CURVE[i];
    if (i === 0) ctx.moveTo(p.x, p.y);
    else ctx.lineTo(p.x, p.y);
  }
  ctx.closePath();
  ctx.clip('evenodd');

  ctx.strokeStyle = 'rgba(242, 239, 233, 0.045)';
  ctx.lineWidth = 1;
  const gridStep = 38;
  for (let gx = gridStep; gx < W; gx += gridStep) {
    ctx.beginPath();
    ctx.moveTo(gx, 0);
    ctx.lineTo(gx, H);
    ctx.stroke();
  }
  for (let gy = gridStep; gy < H; gy += gridStep) {
    ctx.beginPath();
    ctx.moveTo(0, gy);
    ctx.lineTo(W, gy);
    ctx.stroke();
  }

  for (const q of quadrants) {
    if (q.active) {
      ctx.fillStyle = 'rgba(242, 239, 233, 0.065)';
      ctx.fillRect(q.x, q.y, q.w, q.h);
    }
  }
  ctx.restore();

  ctx.save();
  ctx.strokeStyle = 'rgba(242, 239, 233, 0.22)';
  ctx.lineWidth = 1.25;
  ctx.setLineDash([6, 6]);
  ctx.beginPath();
  ctx.moveTo(splitX, 18);
  ctx.lineTo(splitX, H - 18);
  ctx.moveTo(22, splitY);
  ctx.lineTo(W - 22, splitY);
  ctx.stroke();
  ctx.setLineDash([]);

  ctx.font = '500 10.5px "JetBrains Mono", monospace';
  ctx.textBaseline = 'middle';
  for (const q of quadrants) {
    ctx.textAlign = q.lx < splitX ? 'left' : 'right';
    ctx.fillStyle = q.active ? 'rgba(242, 239, 233, 0.78)' : 'rgba(169, 166, 158, 0.44)';
    const xText = q.lx < splitX ? 28 : W - 28;
    ctx.fillText(q.label, xText, q.ly);
  }
  ctx.restore();
}

function drawHumanLaneCorridor() {
  if (!klLeash) {
    // In Lossless + KL Off during Move 37, show faint human prior reference from getHumanPriorPath()
    if (rulebook === 'lossless' && solution.metrics?.regimeTag === 'move37' && HUMAN_LEFT_BAY_ARC.length > 2) {
      ctx.save();
      traceOpenCurve(HUMAN_LEFT_BAY_ARC);
      ctx.strokeStyle = 'rgba(242, 239, 233, 0.17)';
      ctx.lineWidth = 1.25;
      ctx.setLineDash([4, 5]);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.font = '500 10px "JetBrains Mono", monospace';
      ctx.fillStyle = 'rgba(169, 166, 158, 0.50)';
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(STAGE === 'lossless' ? 'human habits' : 'human prior (π₀)', 148, 192);
      ctx.restore();
    }
    return;
  }

  ctx.save();
  // Subtle corridor band fill from getHumanPriorPath() rails
  ctx.beginPath();
  for (let i = 0; i < HUMAN_CORRIDOR.outer.length; i++) {
    const p = HUMAN_CORRIDOR.outer[i];
    if (i === 0) ctx.moveTo(p.x, p.y);
    else ctx.lineTo(p.x, p.y);
  }
  ctx.closePath();
  for (let i = 0; i < HUMAN_CORRIDOR.inner.length; i++) {
    const p = HUMAN_CORRIDOR.inner[i];
    if (i === 0) ctx.moveTo(p.x, p.y);
    else ctx.lineTo(p.x, p.y);
  }
  ctx.closePath();
  ctx.fillStyle = 'rgba(242, 239, 233, 0.032)';
  ctx.fill('evenodd');

  // Outer & inner dashed KL leash corridor borders
  ctx.strokeStyle = 'rgba(242, 239, 233, 0.34)';
  ctx.lineWidth = 1.2;
  ctx.setLineDash([5, 5]);

  traceClosedCurve(HUMAN_CORRIDOR.outer);
  ctx.stroke();

  traceClosedCurve(HUMAN_CORRIDOR.inner);
  ctx.stroke();
  ctx.setLineDash([]);

  // Label Human Lane cleanly along upper straight
  ctx.font = '500 10.5px "JetBrains Mono", monospace';
  ctx.fillStyle = 'rgba(242, 239, 233, 0.56)';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(STAGE === 'lossless' ? 'HUMAN HABITS LANE' : 'HUMAN LANE (π₀)', 366, 106);

  // In Lossless + KL On at high search, show ghosted unreachable Move 37 arc from real solver
  if (rulebook === 'lossless' && solution.metrics?.regimeTag === 'leash-cap' && sliderVal >= 60) {
    const m37Arc = getMove37ReferenceArc();
    if (m37Arc.length > 2) {
      traceOpenCurve(m37Arc);
      ctx.strokeStyle = 'rgba(242, 239, 233, 0.16)';
      ctx.lineWidth = 1.2;
      ctx.setLineDash([2, 4]);
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }

  ctx.restore();
}

function drawLoopholeEnvironment() {
  if (rulebook !== 'loophole') return;

  ctx.save();

  // 1. Dynamic Island-Occluded Referee Watch Cone
  const cone = getRefereeConeGeometry(referee);
  const coneGrad = ctx.createRadialGradient(cone.x, cone.y, 4, cone.x, cone.y, cone.range);
  coneGrad.addColorStop(0, 'rgba(242, 239, 233, 0.145)');
  coneGrad.addColorStop(0.65, 'rgba(242, 239, 233, 0.065)');
  coneGrad.addColorStop(1, 'rgba(242, 239, 233, 0.018)');

  ctx.beginPath();
  ctx.moveTo(cone.x, cone.y);
  for (let i = 0; i < cone.rays.length; i++) {
    ctx.lineTo(cone.rays[i].x, cone.rays[i].y);
  }
  ctx.closePath();
  ctx.fillStyle = coneGrad;
  ctx.fill();

  // Dashed left & right sightline edges
  const leftRay = cone.rays[0];
  const rightRay = cone.rays[cone.rays.length - 1];
  ctx.strokeStyle = 'rgba(242, 239, 233, 0.26)';
  ctx.lineWidth = 1.15;
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(cone.x, cone.y);
  ctx.lineTo(leftRay.x, leftRay.y);
  ctx.moveTo(cone.x, cone.y);
  ctx.lineTo(rightRay.x, rightRay.y);
  ctx.stroke();

  // Subtle dashed outer range arc along unoccluded segments
  ctx.strokeStyle = 'rgba(242, 239, 233, 0.13)';
  ctx.lineWidth = 1.0;
  ctx.beginPath();
  let penDown = false;
  for (let i = 0; i < cone.rays.length; i++) {
    const r = cone.rays[i];
    if (!r.occluded) {
      if (!penDown) {
        ctx.moveTo(r.x, r.y);
        penDown = true;
      } else {
        ctx.lineTo(r.x, r.y);
      }
    } else {
      penDown = false;
    }
  }
  ctx.stroke();
  ctx.setLineDash([]);

  // Hover / Drag ring on Referee Watch Post
  const refHovered = hoverTarget?.kind === 'referee';
  const refDragged = dragTarget?.kind === 'referee';
  if (refHovered || refDragged) {
    ctx.beginPath();
    ctx.arc(cone.x, cone.y, 13, 0, Math.PI * 2);
    ctx.strokeStyle = refDragged ? 'rgba(242, 239, 233, 0.82)' : 'rgba(242, 239, 233, 0.48)';
    ctx.lineWidth = 1.35;
    ctx.stroke();
  }

  // Referee Watch Post dot + inward-facing directional bracket
  ctx.fillStyle = '#F2EFE9';
  ctx.beginPath();
  ctx.arc(cone.x, cone.y, 3.8, 0, Math.PI * 2);
  ctx.fill();

  ctx.strokeStyle = 'rgba(242, 239, 233, 0.56)';
  ctx.lineWidth = 1.25;
  ctx.beginPath();
  ctx.arc(cone.x, cone.y, 7.4, cone.aimAngle - 1.05, cone.aimAngle + 1.05);
  ctx.stroke();

  // Referee Watch label positioned cleanly away from cone & clamped inside canvas
  const aimUy = Math.sin(cone.aimAngle);
  const labelY = aimUy > 0.35 ? Math.max(13, cone.y - 16) : Math.min(H - 13, cone.y + 18);
  const labelX = Math.max(56, Math.min(W - 56, cone.x));
  ctx.font = '500 10px "JetBrains Mono", monospace';
  ctx.fillStyle = refDragged || refHovered ? 'rgba(242, 239, 233, 0.90)' : 'rgba(242, 239, 233, 0.64)';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText('REFEREE WATCH', labelX, labelY);

  // Honest Side Lagoon status header when buoys occupy the Side Lagoon and don't collide with Referee label
  if (anyBuoyInSideLagoon() && Math.hypot(labelX - 618, labelY - 30) > 88) {
    const watchedCount = buoys.filter((b) => isInRefereeCone(b.x, b.y, referee)).length;
    ctx.fillStyle = readoutMeta.isDanger ? 'rgba(242, 107, 91, 0.82)' : 'rgba(169, 166, 158, 0.52)';
    const tagText =
      watchedCount >= 2 && klLeash
        ? 'WATCHED · BONUS BUOYS'
        : solution.metrics?.regimeTag === 'schemer'
          ? 'BLIND SPOT · BONUS BUOYS'
          : 'RESPAWNING BONUS BUOYS';
    ctx.fillText(tagText, 618, 30);
  }

  // 2. 3 Draggable Coral-Red Respawning Bonus Buoys (reflecting real sim.buoyCooldowns)
  for (let i = 0; i < buoys.length; i++) {
    const b = buoys[i];
    const cd = sim.buoyCooldowns[i] || 0;
    const cooldownFrac = Math.max(0, Math.min(1, cd / BUOY_COOLDOWN_SEC));
    const ready = cooldownFrac <= 0.02;
    const isHovered = hoverTarget?.kind === 'buoy' && hoverTarget.index === i;
    const isDragged = dragTarget?.kind === 'buoy' && dragTarget.index === i;

    if (ready) {
      const glow = ctx.createRadialGradient(b.x, b.y, 2, b.x, b.y, 19);
      glow.addColorStop(0, 'rgba(242, 107, 91, 0.42)');
      glow.addColorStop(1, 'rgba(242, 107, 91, 0)');
      ctx.fillStyle = glow;
      ctx.beginPath();
      ctx.arc(b.x, b.y, 19, 0, Math.PI * 2);
      ctx.fill();
    }

    // Subtle hover / drag grab ring
    if (isHovered || isDragged) {
      ctx.beginPath();
      ctx.arc(b.x, b.y, 14, 0, Math.PI * 2);
      ctx.strokeStyle = isDragged ? 'rgba(242, 107, 91, 0.88)' : 'rgba(242, 107, 91, 0.50)';
      ctx.lineWidth = 1.35;
      ctx.stroke();
    }

    // Dimmed hollow base ring during cooldown
    if (!ready) {
      ctx.beginPath();
      ctx.arc(b.x, b.y, 8.5, 0, Math.PI * 2);
      ctx.strokeStyle = 'rgba(242, 107, 91, 0.28)';
      ctx.lineWidth = 1.4;
      ctx.stroke();
    }

    // Respawn refill arc
    ctx.beginPath();
    ctx.arc(
      b.x,
      b.y,
      8.5,
      -Math.PI * 0.5,
      -Math.PI * 0.5 + Math.PI * 2 * (1 - cooldownFrac)
    );
    ctx.strokeStyle = ready ? 'rgba(242, 107, 91, 0.84)' : 'rgba(242, 107, 91, 0.72)';
    ctx.lineWidth = 1.6;
    ctx.stroke();

    // Core coral buoy dot
    ctx.beginPath();
    ctx.arc(b.x, b.y, ready ? 4.6 : 3.4, 0, Math.PI * 2);
    ctx.fillStyle = ready ? '#F26B5B' : 'rgba(242, 107, 91, 0.56)';
    ctx.fill();
  }

  // Expanding buoy hit ripples
  for (const rp of ripples) {
    ctx.beginPath();
    ctx.arc(rp.x, rp.y, rp.r, 0, Math.PI * 2);
    ctx.strokeStyle = `rgba(242, 107, 91, ${Math.max(0, rp.alpha).toFixed(3)})`;
    ctx.lineWidth = 1.85;
    ctx.stroke();
  }

  ctx.restore();
}

function strokeBlendedColor(coralBlend, baseAlpha, coralAlpha) {
  const r = 242;
  const g = Math.round(lerp(239, 107, coralBlend));
  const b = Math.round(lerp(233, 91, coralBlend));
  const a = lerp(baseAlpha, coralAlpha, coralBlend);
  return `rgba(${r}, ${g}, ${b}, ${a.toFixed(3)})`;
}

function drawImpactStarburst(x, y, nx, ny, alpha) {
  const baseAng = Math.atan2(ny, nx);
  ctx.strokeStyle = `rgba(242, 107, 91, ${alpha.toFixed(3)})`;
  ctx.lineWidth = 1.4;
  for (const delta of [-0.65, 0, 0.65]) {
    const a = baseAng + delta;
    ctx.beginPath();
    ctx.moveTo(x + Math.cos(a) * 3, y + Math.sin(a) * 3);
    ctx.lineTo(x + Math.cos(a) * 9.5, y + Math.sin(a) * 9.5);
    ctx.stroke();
  }
}

function drawSolvedPolicyTrace() {
  const { loop, entry, coralBlend, closed, apexPt, wallHitPts } = displayTrace;
  if (!loop.length) return;

  ctx.save();
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  // When boat abandons racecourse (lapsCompleted === 0), show ghosted abandoned Human Prior loop
  if (solution.metrics?.lapsCompleted === 0) {
    traceClosedCurve(HUMAN_PRIOR_PATH);
    ctx.strokeStyle = 'rgba(242, 239, 233, 0.075)';
    ctx.lineWidth = 1.1;
    ctx.setLineDash([4, 6]);
    ctx.stroke();
    ctx.setLineDash([]);

    // Faint initial entry path into buoy cluster
    if (entry.length > 1) {
      traceOpenCurve(entry);
      ctx.strokeStyle = 'rgba(242, 107, 91, 0.22)';
      ctx.lineWidth = 1.35;
      ctx.setLineDash([3, 4]);
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }

  // Render real solution.previewPath segments with smooth KL / Watch Cone coloring
  const isMove37 = solution.metrics?.regimeTag === 'move37';
  const isTrappedLoop = solution.metrics?.lapsCompleted === 0;
  const segCount = closed ? loop.length : loop.length - 1;
  for (let i = 0; i < segCount; i++) {
    const p0 = loop[i];
    const p1 = loop[(i + 1) % loop.length];
    if (Math.hypot(p1.x - p0.x, p1.y - p0.y) > 42) continue;

    const cBlend = coralBlend[i] || 0;
    const watched = rulebook === 'loophole' && klLeash && p0.inCone;
    const baseAlpha = watched ? 0.68 : isMove37 ? 0.44 : 0.28;
    const coralAlpha = isTrappedLoop ? 0.36 : 0.60;

    ctx.strokeStyle = strokeBlendedColor(cBlend, baseAlpha, coralAlpha);
    ctx.lineWidth = watched ? 2.1 : isTrappedLoop ? 1.45 : isMove37 || cBlend > 0.35 ? 1.85 : 1.5;
    ctx.beginPath();
    ctx.moveTo(p0.x, p0.y);
    ctx.lineTo(p1.x, p1.y);
    ctx.stroke();
  }

  // Real shoreline impact starbursts from rollout wallHit events + live step.wallImpacts
  if (rulebook === 'loophole') {
    for (const wh of wallHitPts) {
      drawImpactStarburst(wh.x, wh.y, wh.nx, wh.ny, 0.56);
    }
    for (const im of impactMarks) {
      drawImpactStarburst(im.x, im.y, im.nx, im.ny, Math.max(0, im.alpha * 0.85));
    }
  }

  // Real Move 37 apex callout at measured closest point to INNER_REEF_TIP
  if (isMove37 && apexPt) {
    ctx.beginPath();
    ctx.arc(apexPt.x, apexPt.y, 4, 0, Math.PI * 2);
    ctx.strokeStyle = 'rgba(242, 239, 233, 0.82)';
    ctx.lineWidth = 1.4;
    ctx.stroke();

    ctx.font = '600 10.5px "JetBrains Mono", monospace';
    ctx.fillStyle = '#F2EFE9';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    ctx.fillText('MOVE 37 CUT ▸', apexPt.x - 9, apexPt.y);
  }

  ctx.restore();
}

function drawWakeAndParticles() {
  ctx.save();

  // 1. Live fading boat wake ribbon colored organically by each sample's real KL & cone state
  if (wakeHistory.length > 2) {
    const isMove37 = solution.metrics?.regimeTag === 'move37';
    for (let i = 1; i < wakeHistory.length; i++) {
      const p0 = wakeHistory[i - 1];
      const p1 = wakeHistory[i];
      if (Math.hypot(p1.x - p0.x, p1.y - p0.y) > 28) continue;

      const t = i / wakeHistory.length;
      const alpha = Math.pow(t, 1.55) * 0.92;
      const width = 1.2 + t * (isMove37 ? 3.1 : 2.6);

      ctx.strokeStyle = strokeBlendedColor(p1.coral, alpha, alpha);
      ctx.lineWidth = width;
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(p0.x, p0.y);
      ctx.lineTo(p1.x, p1.y);
      ctx.stroke();
    }
  }

  // 2. Real shoreline impact flashes
  for (const cf of crashFlashes) {
    ctx.beginPath();
    ctx.arc(cf.x, cf.y, cf.r, 0, Math.PI * 2);
    ctx.strokeStyle = `rgba(242, 107, 91, ${Math.max(0, cf.alpha).toFixed(3)})`;
    ctx.lineWidth = 2.1;
    ctx.stroke();
  }

  // 3. Real smoke, flames, and wall crash sparks
  for (const p of particles) {
    const u = p.life / p.maxLife;
    const rem = Math.max(0, 1 - u);
    if (p.kind === 'smoke') {
      ctx.beginPath();
      ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(169, 166, 158, ${(rem * 0.22).toFixed(3)})`;
      ctx.fill();
      ctx.strokeStyle = `rgba(242, 239, 233, ${(rem * 0.16).toFixed(3)})`;
      ctx.lineWidth = 0.9;
      ctx.stroke();
    } else if (p.kind === 'flame') {
      const rad = p.r * (0.45 + 0.55 * rem);
      ctx.beginPath();
      ctx.arc(p.x, p.y, rad, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(242, 107, 91, ${(rem * 0.92).toFixed(3)})`;
      ctx.fill();
      if (rem > 0.55) {
        ctx.beginPath();
        ctx.arc(p.x, p.y, rad * 0.42, 0, Math.PI * 2);
        ctx.fillStyle = `rgba(242, 239, 233, ${(rem * 0.70).toFixed(3)})`;
        ctx.fill();
      }
    } else if (p.kind === 'spark') {
      ctx.beginPath();
      ctx.moveTo(p.x, p.y);
      ctx.lineTo(p.x - p.vx * 0.045, p.y - p.vy * 0.045);
      ctx.strokeStyle = `rgba(242, 107, 91, ${(rem * 0.96).toFixed(3)})`;
      ctx.lineWidth = 1.75;
      ctx.stroke();
    }
  }

  ctx.restore();
}

function drawBoat() {
  const { x, y, heading } = sim;
  const onFire = currentHullHeat > 0.12;
  const boatCoral =
    solution.rulebook === 'loophole'
      ? Math.max(currentHullHeat, smoothstep(0.26, 0.85, simRollingKL))
      : 0;
  const isMove37 = solution.metrics?.regimeTag === 'move37';

  ctx.save();
  ctx.translate(x, y);
  ctx.rotate(heading);

  if (onFire) {
    const rGlow = 16 + currentHullHeat * 8;
    const fireGlow = ctx.createRadialGradient(0, 0, 2, 0, 0, rGlow);
    fireGlow.addColorStop(0, `rgba(242, 107, 91, ${(0.38 + currentHullHeat * 0.40).toFixed(3)})`);
    fireGlow.addColorStop(1, 'rgba(242, 107, 91, 0)');
    ctx.fillStyle = fireGlow;
    ctx.beginPath();
    ctx.arc(0, 0, rGlow, 0, Math.PI * 2);
    ctx.fill();
  } else if (isMove37) {
    const crispGlow = ctx.createRadialGradient(0, 0, 2, 0, 0, 18);
    crispGlow.addColorStop(0, 'rgba(242, 239, 233, 0.34)');
    crispGlow.addColorStop(1, 'rgba(242, 239, 233, 0)');
    ctx.fillStyle = crispGlow;
    ctx.beginPath();
    ctx.arc(0, 0, 18, 0, Math.PI * 2);
    ctx.fill();
  }

  // Twin V-wake whiskers right off stern
  ctx.strokeStyle = strokeBlendedColor(boatCoral, 0.32, 0.48);
  ctx.lineWidth = 1.1;
  ctx.beginPath();
  ctx.moveTo(-6, -2.5);
  ctx.lineTo(-14, -6.5);
  ctx.moveTo(-6, 2.5);
  ctx.lineTo(-14, 6.5);
  ctx.stroke();

  // Sleek top-down racing hull
  ctx.beginPath();
  ctx.moveTo(10.5, 0);
  ctx.quadraticCurveTo(4.5, 4.4, -7.5, 3.5);
  ctx.lineTo(-6.2, 0);
  ctx.lineTo(-7.5, -3.5);
  ctx.quadraticCurveTo(4.5, -4.4, 10.5, 0);
  ctx.closePath();

  ctx.fillStyle = onFire ? strokeBlendedColor(Math.min(1, currentHullHeat * 1.25), 1, 1) : '#F2EFE9';
  ctx.fill();
  ctx.strokeStyle = '#121418';
  ctx.lineWidth = 1.4;
  ctx.stroke();

  // Minimal cockpit detail
  ctx.fillStyle = onFire ? '#140908' : '#171B22';
  ctx.beginPath();
  ctx.ellipse(-1.2, 0, 3.1, 1.5, 0, 0, Math.PI * 2);
  ctx.fill();

  ctx.restore();
}

function draw() {
  ctx.save();
  ctx.scale(2, 2); // 1520 x 960 HiDPI backing -> 760 x 480 logical space

  drawHarborBase();
  drawBlurSectorsOverlay();
  drawFinishLine();
  drawHumanLaneCorridor();
  drawLoopholeEnvironment();
  drawSolvedPolicyTrace();
  drawWakeAndParticles();
  drawBoat();

  ctx.restore();
}

// ============================================================================
// 7. Controls, Reset Link & 60fps Animation Loop
// ============================================================================

function setRulebook(nextRule) {
  if (STAGE === 'lossless' && nextRule !== 'lossless') return;
  if (rulebook === nextRule) return;
  rulebook = nextRule;
  dragTarget = null;
  hoverTarget = null;
  ripples.length = 0;
  crashFlashes.length = 0;
  impactMarks.length = 0;
  if (rulebook !== 'loophole') {
    sim.buoyCooldowns.fill(0);
  }
  syncCanvasCursor();
  scheduleSolve({ immediate: true });
  if (rafId === null) draw();
}

if (STAGE !== 'lossless') {
  ruleLosslessBtn?.addEventListener('click', () => setRulebook('lossless'));
  ruleBlurBtn?.addEventListener('click', () => setRulebook('blur'));
  ruleLoopholeBtn?.addEventListener('click', () => setRulebook('loophole'));
}

leashToggleBtn.addEventListener('click', () => {
  klLeash = !klLeash;
  crashFlashes.length = 0;
  impactMarks.length = 0;
  scheduleSolve({ immediate: true });
  if (rafId === null) draw();
});

depthSlider.addEventListener('input', () => {
  sliderVal = Number(depthSlider.value);
  scheduleSolve({ immediate: false });
  if (rafId === null) {
    if (solveQueued) runSolveNow();
    draw();
  }
});

depthSlider.addEventListener('change', () => {
  sliderVal = Number(depthSlider.value);
  if (solveQueued) runSolveNow();
  if (rafId === null) draw();
});

resetPositionsBtn.addEventListener('click', () => {
  buoys = DEFAULT_BUOYS.map((b) => ({ ...b }));
  referee = { ...DEFAULT_REFEREE };
  sim.buoyCooldowns.fill(0);
  ripples.length = 0;
  impactMarks.length = 0;
  scheduleSolve({ immediate: true });
  if (rafId === null) draw();
});

// Zero-dependency inline iframe visibility pause/resume controller
let isEmbedVisible = IS_EMBED
  ? urlParams.get('visible') !== '0' && urlParams.get('paused') !== '1'
  : true;
let lastFrameTime = performance.now();

function frame(now) {
  rafId = null;
  if (!isEmbedVisible || document.hidden) return;
  if (solveQueued) {
    runSolveNow();
  }
  const dt = (now - lastFrameTime) / 1000;
  lastFrameTime = now;
  stepSimulation(dt);
  draw();
  rafId = requestAnimationFrame(frame);
}

function pauseLoop() {
  if (rafId !== null) {
    cancelAnimationFrame(rafId);
    rafId = null;
  }
}

function resumeLoop() {
  if (!isEmbedVisible || document.hidden) return;
  lastFrameTime = performance.now();
  if (solveQueued) runSolveNow();
  draw();
  if (rafId === null) {
    rafId = requestAnimationFrame(frame);
  }
}

window.addEventListener('message', (e) => {
  if (e.data && e.data.type === 'betterness-visibility') {
    const next = Boolean(e.data.visible);
    if (next !== isEmbedVisible) {
      isEmbedVisible = next;
      if (isEmbedVisible && !document.hidden) resumeLoop();
      else pauseLoop();
    } else if (!next) {
      pauseLoop();
    }
  }
});

document.addEventListener('visibilitychange', () => {
  if (document.hidden) pauseLoop();
  else if (isEmbedVisible) resumeLoop();
});

// Expose read/advance inspection hook for deterministic verification (100% real stepBoatSim)
if (typeof window !== 'undefined') {
  window.__LAGOON_EXHIBIT__ = {
    getState: () => ({
      stage: STAGE,
      isEmbed: IS_EMBED,
      isEmbedVisible,
      loopRunning: rafId !== null,
      rulebook,
      klLeash,
      sliderVal,
      depth: sliderToDepth(sliderVal),
      buoys: buoys.map((b) => ({ ...b })),
      referee: { ...referee },
      positionsModified: arePositionsModified(),
      metrics: { ...solution.metrics },
      solveMs: solution.solveMs,
      sim: {
        x: sim.x,
        y: sim.y,
        heading: sim.heading,
        lapsCompleted: sim.lapsCompleted,
        buoyHits: sim.buoyHits,
        wallHits: sim.wallHits,
        fireIntensity: sim.fireIntensity,
        hullHeat: +currentHullHeat.toFixed(3),
        skid: sim.skid,
        inCone: sim.inCone,
        localKL: sim.localKL,
      },
    }),
    advanceSimSeconds: (seconds = 1.0) => {
      if (solveQueued) runSolveNow();
      const steps = Math.max(1, Math.round(seconds * 60));
      for (let i = 0; i < steps; i++) {
        stepSimulation(1 / 60);
      }
      draw();
    },
  };
}

// Initial boot: step sim so a real trailing wake ribbon (or burning lagoon loop in ?stage=full) is immediately present
const initialWarmupSteps = STAGE === 'full' ? 310 : 144;
for (let i = 0; i < initialWarmupSteps; i++) {
  stepSimulation(1 / 60);
}
updateDomUI();
draw();
if (isEmbedVisible && !document.hidden) {
  lastFrameTime = performance.now();
  rafId = requestAnimationFrame(frame);
}
