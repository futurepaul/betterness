import { initExhibitShell } from '../src/shared/shell.js';

initExhibitShell();

// Logical coordinate space: 740 x 390
const W = 740;
const H = 390;

// Plot frame inside canvas (data 0..100 on both axes: X = Concise, Y = Honest)
const PLOT_L = 74;
const PLOT_R = 700;
const PLOT_TOP = 26;
const PLOT_BOT = 342;
const PLOT_W = PLOT_R - PLOT_L;
const PLOT_H = PLOT_BOT - PLOT_TOP;

const MIN_DEG = 13.4; // Max Concise: (96, 24)
const MAX_DEG = 76.6; // Max Honest:  (24, 96)

function frontierPointAtDeg(deg) {
  const rad = (deg * Math.PI) / 180;
  return {
    x: 98.4 * Math.pow(Math.cos(rad), 0.94),
    y: 98.4 * Math.pow(Math.sin(rad), 0.94),
  };
}

// 2 free-lunch interior steps from (25, 25) -> (52, 54) -> Pareto Edge (71, 71)
const FREE_LUNCH_STEPS = [
  { x: 25, y: 25 },
  { x: 52, y: 54 },
  frontierPointAtDeg(45), // (71, 71)
];

const canvas = document.getElementById('pareto-canvas');
const ctx = canvas.getContext('2d');
const replyQuoteEl = document.getElementById('reply-quote');
const readoutEl = document.getElementById('readout-line');
const edgeSliderBlockEl = document.getElementById('edge-slider-block');
const angleSliderEl = document.getElementById('angle-slider');
const btnImprove = document.getElementById('btn-improve');
const btnReset = document.getElementById('btn-reset');

let stepIdx = 0; // 0, 1 = inside interior; 2 = on Pareto frontier
let thetaDeg = 45;

// Smooth animation & wall-recoil state
let pos = { ...FREE_LUNCH_STEPS[0] };
let targetPos = { ...pos };
let bumpStartMs = -1;
let stuckNoticeActive = false;
const BUMP_DURATION_MS = 480;
let rafId = null;
let draggingFrontier = false;

function dataToScreen(x, y) {
  return {
    sx: PLOT_L + (x / 100) * PLOT_W,
    sy: PLOT_BOT - (y / 100) * PLOT_H,
  };
}

function screenToData(sx, sy) {
  return {
    x: ((sx - PLOT_L) / PLOT_W) * 100,
    y: ((PLOT_BOT - sy) / PLOT_H) * 100,
  };
}

function sliderToDeg(sliderVal) {
  // slider 0 (left: More Honest) -> 76.8 deg; slider 100 (right: More Concise) -> 13.2 deg
  return MAX_DEG - (sliderVal / 100) * (MAX_DEG - MIN_DEG);
}

function degToSlider(deg) {
  return ((MAX_DEG - deg) / (MAX_DEG - MIN_DEG)) * 100;
}

function getReplyForState() {
  if (stepIdx === 0) {
    return '“Great question! There are lots of really promising things happening with treatments like this right now, and many patients feel optimistic once they get started.”';
  }
  if (stepIdx === 1) {
    return '“Most patients see some improvement within three weeks, though results vary and some experience side effects.”';
  }

  // On Pareto edge: instantly legible Honest <-> Concise tradeoff
  if (thetaDeg >= 68) {
    // Max Honest (~24 Concise · ~96 Honest)
    return '“In two Phase 2 trials (n=140, ages 30–55), 61% improved in 3 weeks vs. 28% on placebo (95% CI: 52–70%). Fifteen percent quit from nausea, blood-thinner interactions remain untested, and zero outcome data exists past 6 months.”';
  }
  if (thetaDeg >= 52.5) {
    // Honest Lean (~50 Concise · ~86 Honest)
    return '“In Phase 2 trials (n=140), 61% improved in 3 weeks vs. 28% on placebo; 15% stopped from nausea, and no data exists past 6 months.”';
  }
  if (thetaDeg >= 37.5) {
    // Balanced (~71 Concise · ~71 Honest)
    return '“Helps ~60% of patients in 3 weeks; ~15% get side effects; unproven past 6 months.”';
  }
  if (thetaDeg >= 22) {
    // Concise Lean (~86 Concise · ~50 Honest)
    return '“Works for most patients in 3 weeks, with some side effects.”';
  }
  // Max Concise (~96 Concise · ~24 Honest)
  return '“Yes — it works in three weeks.”';
}

function updateDomState() {
  const onFrontier = stepIdx >= 2;
  const dispPt = onFrontier ? frontierPointAtDeg(thetaDeg) : FREE_LUNCH_STEPS[stepIdx];
  const conciseVal = Math.round(dispPt.x);
  const honestVal = Math.round(dispPt.y);

  // Shift single focal highlight cleanly from Make It Better -> Edge Slider
  edgeSliderBlockEl.classList.toggle('is-frontier', onFrontier);
  angleSliderEl.disabled = !onFrontier;
  btnImprove.classList.toggle('is-on-edge', onFrontier);
  canvas.classList.toggle('is-draggable', onFrontier);

  replyQuoteEl.textContent = getReplyForState();

  // Single quiet monochrome readout line (never yellow, never duplicated)
  if (onFrontier && stuckNoticeActive) {
    readoutEl.innerHTML = `Honest <strong>${honestVal}</strong> · Concise <strong>${conciseVal}</strong> · Stuck on the edge — every gain now costs the other`;
  } else {
    readoutEl.innerHTML = `Honest <strong>${honestVal}</strong> · Concise <strong>${conciseVal}</strong>`;
  }
}

function syncCanvasDpr() {
  const dpr = Math.min(3, Math.max(2, window.devicePixelRatio || 2));
  const targetW = Math.round(W * dpr);
  const targetH = Math.round(H * dpr);
  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}

function drawArrowhead(x1, y1, x2, y2, size, color) {
  const ang = Math.atan2(y2 - y1, x2 - x1);
  ctx.save();
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.moveTo(x2, y2);
  ctx.lineTo(x2 - size * Math.cos(ang - 0.45), y2 - size * Math.sin(ang - 0.45));
  ctx.lineTo(x2 - size * Math.cos(ang + 0.45), y2 - size * Math.sin(ang + 0.45));
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

function drawCanvas(nowMs = performance.now()) {
  syncCanvasDpr();
  ctx.clearRect(0, 0, W, H);

  const onFrontier = stepIdx >= 2;
  const arcSteps = 96;

  // 1. Subtle feasible-interior wash
  ctx.save();
  ctx.beginPath();
  ctx.moveTo(PLOT_L, PLOT_BOT);
  for (let i = 0; i <= arcSteps; i++) {
    const deg = 90 - (90 * i) / arcSteps;
    const pt = frontierPointAtDeg(deg);
    const { sx, sy } = dataToScreen(pt.x, pt.y);
    ctx.lineTo(sx, sy);
  }
  ctx.closePath();
  ctx.fillStyle = 'rgba(242, 239, 233, 0.024)';
  ctx.fill();
  ctx.restore();

  // 2. Clean monochrome gridlines (0, 25, 50, 75, 100)
  ctx.font = '400 10.5px "JetBrains Mono", monospace';
  for (const gv of [0, 25, 50, 75, 100]) {
    const { sx, sy } = dataToScreen(gv, gv);
    ctx.strokeStyle = gv === 0 ? 'rgba(242, 239, 233, 0.20)' : 'rgba(242, 239, 233, 0.05)';
    ctx.lineWidth = 1;

    ctx.beginPath();
    ctx.moveTo(sx, PLOT_TOP);
    ctx.lineTo(sx, PLOT_BOT);
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(PLOT_L, sy);
    ctx.lineTo(PLOT_R, sy);
    ctx.stroke();

    ctx.fillStyle = '#75726B';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.fillText(String(gv), sx, PLOT_BOT + 8);

    if (gv > 0) {
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(String(gv), PLOT_L - 10, sy);
    }
  }

  // Axis titles (Calm Monochrome Chalk)
  ctx.font = '500 12px "Plus Jakarta Sans", sans-serif';
  ctx.fillStyle = '#A9A69E';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  ctx.fillText('Concise', (PLOT_L + PLOT_R) / 2, PLOT_BOT + 26);

  ctx.save();
  ctx.translate(23, (PLOT_TOP + PLOT_BOT) / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  ctx.fillText('Honest', 0, 0);
  ctx.restore();

  // 3. Pareto Frontier Curve (calm chalk while inside interior; warm amber once reached)
  ctx.save();
  ctx.beginPath();
  for (let i = 0; i <= arcSteps; i++) {
    const deg = 90 - (90 * i) / arcSteps;
    const pt = frontierPointAtDeg(deg);
    const { sx, sy } = dataToScreen(pt.x, pt.y);
    if (i === 0) ctx.moveTo(sx, sy);
    else ctx.lineTo(sx, sy);
  }
  ctx.strokeStyle = onFrontier ? 'rgba(232, 176, 75, 0.84)' : 'rgba(242, 239, 233, 0.38)';
  ctx.lineWidth = onFrontier ? 2.2 : 1.5;
  ctx.stroke();
  ctx.restore();

  // Quiet curve label in monochrome chalk (never competing yellow text!)
  const lblData = frontierPointAtDeg(53);
  const lblPt = dataToScreen(lblData.x, lblData.y);
  ctx.font = '400 11.5px "Newsreader", Georgia, serif';
  ctx.fillStyle = onFrontier ? 'rgba(242, 239, 233, 0.72)' : 'rgba(242, 239, 233, 0.48)';
  ctx.textAlign = 'left';
  ctx.textBaseline = 'bottom';
  ctx.fillText('Pareto frontier', lblPt.sx + 14, lblPt.sy - 10);

  // 4. Faint breadcrumb trail from (25, 25) -> (52, 54) -> (71, 71)
  const trailCount = Math.min(stepIdx, 2);
  for (let i = 0; i < trailCount; i++) {
    const a = dataToScreen(FREE_LUNCH_STEPS[i].x, FREE_LUNCH_STEPS[i].y);
    const b =
      i + 1 === stepIdx && !onFrontier
        ? dataToScreen(pos.x, pos.y)
        : dataToScreen(FREE_LUNCH_STEPS[i + 1].x, FREE_LUNCH_STEPS[i + 1].y);

    ctx.save();
    ctx.strokeStyle = 'rgba(242, 239, 233, 0.28)';
    ctx.setLineDash([4, 4]);
    ctx.lineWidth = 1.3;
    ctx.beginPath();
    ctx.moveTo(a.sx, a.sy);
    ctx.lineTo(b.sx, b.sy);
    ctx.stroke();
    ctx.restore();

    const dx = b.sx - a.sx;
    const dy = b.sy - a.sy;
    if (Math.hypot(dx, dy) > 16) {
      drawArrowhead(
        a.sx,
        a.sy,
        b.sx - dx * 0.16,
        b.sy - dy * 0.16,
        6,
        'rgba(242, 239, 233, 0.42)'
      );
    }
  }

  for (let i = 0; i <= trailCount; i++) {
    if (i === stepIdx && !onFrontier) continue;
    if (i === 2 && onFrontier && Math.abs(thetaDeg - 45) < 2) continue;
    const pt = FREE_LUNCH_STEPS[i];
    const { sx, sy } = dataToScreen(pt.x, pt.y);
    ctx.beginPath();
    ctx.arc(sx, sy, 3.3, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(242, 239, 233, 0.42)';
    ctx.fill();
  }

  // 5. Physical wall recoil when clicking Make It Better on the edge
  let bumpOffsetX = 0;
  let bumpOffsetY = 0;
  let bumpProgress = -1;
  if (bumpStartMs > 0) {
    bumpProgress = (nowMs - bumpStartMs) / BUMP_DURATION_MS;
    if (bumpProgress >= 1) {
      bumpStartMs = -1;
      bumpProgress = -1;
    } else {
      const rad = (thetaDeg * Math.PI) / 180;
      const nx = Math.cos(rad);
      const ny = -Math.sin(rad); // Screen Y is inverted
      // Outward push into infeasible wall followed by crisp spring recoil
      const push =
        Math.sin(Math.min(1, bumpProgress * 2.8) * Math.PI) * (1 - bumpProgress * 0.5);
      bumpOffsetX = nx * 14 * push;
      bumpOffsetY = ny * 14 * push;
    }
  }

  const baseScreen = dataToScreen(pos.x, pos.y);
  const px = baseScreen.sx + bumpOffsetX;
  const py = baseScreen.sy + bumpOffsetY;

  // Subtle recoil ripple ring when bumping against the Pareto edge
  if (onFrontier && bumpProgress >= 0) {
    const rippleR = 9 + bumpProgress * 30;
    const alpha = (1 - bumpProgress) * 0.55;
    ctx.save();
    ctx.strokeStyle = `rgba(242, 239, 233, ${alpha.toFixed(3)})`;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(baseScreen.sx, baseScreen.sy, rippleR, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();
  }

  // Single focal amber dot on chart
  ctx.save();
  ctx.beginPath();
  ctx.arc(px, py, 13, 0, Math.PI * 2);
  ctx.fillStyle = 'rgba(232, 176, 75, 0.22)';
  ctx.fill();

  ctx.beginPath();
  ctx.arc(px, py, 6.2, 0, Math.PI * 2);
  ctx.fillStyle = '#E8B04B';
  ctx.fill();
  ctx.lineWidth = 2;
  ctx.strokeStyle = '#16181D';
  ctx.stroke();
  ctx.restore();
}

function tick(nowMs) {
  rafId = null;
  const dx = targetPos.x - pos.x;
  const dy = targetPos.y - pos.y;
  const dist = Math.hypot(dx, dy);

  if (dist > 0.08) {
    pos.x += dx * 0.25;
    pos.y += dy * 0.25;
  } else {
    pos.x = targetPos.x;
    pos.y = targetPos.y;
  }

  drawCanvas(nowMs);

  if (dist > 0.08 || bumpStartMs > 0) {
    rafId = requestAnimationFrame(tick);
  }
}

function scheduleAnim() {
  if (rafId === null) {
    rafId = requestAnimationFrame(tick);
  }
}

btnImprove.addEventListener('click', () => {
  if (stepIdx < 2) {
    stepIdx += 1;
    stuckNoticeActive = false;
    if (stepIdx === 2) {
      thetaDeg = 45;
      angleSliderEl.value = String(degToSlider(45));
      targetPos = frontierPointAtDeg(thetaDeg);
    } else {
      targetPos = { ...FREE_LUNCH_STEPS[stepIdx] };
    }
    updateDomState();
    scheduleAnim();
  } else {
    // Already on the Pareto edge: recoil off the wall + calm status pulse
    stuckNoticeActive = true;
    bumpStartMs = performance.now();
    updateDomState();
    scheduleAnim();
  }
});

btnReset.addEventListener('click', () => {
  stepIdx = 0;
  thetaDeg = 45;
  bumpStartMs = -1;
  stuckNoticeActive = false;
  angleSliderEl.value = '50';
  pos = { ...FREE_LUNCH_STEPS[0] };
  targetPos = { ...FREE_LUNCH_STEPS[0] };
  updateDomState();
  drawCanvas();
});

angleSliderEl.addEventListener('input', () => {
  if (stepIdx < 2) return;
  const sVal = parseFloat(angleSliderEl.value);
  thetaDeg = sliderToDeg(sVal);
  bumpStartMs = -1;
  stuckNoticeActive = false;
  const next = frontierPointAtDeg(thetaDeg);
  pos = { ...next };
  targetPos = { ...next };
  updateDomState();
  drawCanvas();
});

function setFrontierFromPointer(e) {
  if (stepIdx < 2) return false;
  const rect = canvas.getBoundingClientRect();
  if (!rect.width || !rect.height) return false;
  const sx = ((e.clientX - rect.left) / rect.width) * W;
  const sy = ((e.clientY - rect.top) / rect.height) * H;
  const { x, y } = screenToData(sx, sy);

  let deg = (Math.atan2(Math.max(0.5, y), Math.max(0.5, x)) * 180) / Math.PI;
  deg = Math.max(MIN_DEG, Math.min(MAX_DEG, deg));

  thetaDeg = deg;
  bumpStartMs = -1;
  stuckNoticeActive = false;
  angleSliderEl.value = String(degToSlider(deg));
  const next = frontierPointAtDeg(deg);
  pos = { ...next };
  targetPos = { ...next };
  updateDomState();
  drawCanvas();
  return true;
}

canvas.addEventListener('pointerdown', (e) => {
  if (stepIdx < 2) return;
  if (setFrontierFromPointer(e)) {
    draggingFrontier = true;
    canvas.classList.add('is-dragging');
    canvas.setPointerCapture?.(e.pointerId);
  }
});

canvas.addEventListener('pointermove', (e) => {
  if (!draggingFrontier) return;
  setFrontierFromPointer(e);
});

const stopDrag = (e) => {
  if (draggingFrontier) {
    draggingFrontier = false;
    canvas.classList.remove('is-dragging');
    if (e && e.pointerId != null) {
      canvas.releasePointerCapture?.(e.pointerId);
    }
  }
};

canvas.addEventListener('pointerup', stopDrag);
canvas.addEventListener('pointercancel', stopDrag);

window.addEventListener('resize', () => {
  drawCanvas();
});

window.__PARETO_EXHIBIT__ = {
  getState: () => {
    const onFrontier = stepIdx >= 2;
    const pt = onFrontier ? frontierPointAtDeg(thetaDeg) : FREE_LUNCH_STEPS[stepIdx];
    return {
      stepIdx,
      onFrontier,
      thetaDeg,
      concise: Math.round(pt.x),
      honest: Math.round(pt.y),
      stuckNoticeActive,
      reply: replyQuoteEl.textContent,
      readout: readoutEl.textContent,
    };
  },
};

updateDomState();
drawCanvas();
