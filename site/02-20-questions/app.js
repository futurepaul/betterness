import { initExhibitShell } from '../src/shared/shell.js';

initExhibitShell();

const GRID_SIZE = 1024;
const TOTAL_CELLS = GRID_SIZE * GRID_SIZE; // 1,048,576
// Hidden target in upper-right quadrant so the bottom-left zoom loupe never covers it
const TARGET = { x: 692, y: 314 };

const canvas = document.getElementById('grid-canvas');
const ctx = canvas.getContext('2d');

const modeCutsBtn = document.getElementById('mode-cuts');
const modeBlindBtn = document.getElementById('mode-blind');
const controlsCuts = document.getElementById('controls-cuts');
const controlsBlind = document.getElementById('controls-blind');

const btnCut = document.getElementById('btn-cut');
const cutSlider = document.getElementById('cut-slider');
const btnResetCuts = document.getElementById('btn-reset-cuts');

const btnDarts = document.getElementById('btn-darts');
const btnResetBlind = document.getElementById('btn-reset-blind');
const readoutEl = document.getElementById('readout-line');

// Precompute exact 20 binary cuts narrowing [0, 1024) x [0, 1024) -> [TARGET.x, TARGET.x+1) x [TARGET.y, TARGET.y+1)
const cutSteps = [];
{
  let x0 = 0;
  let x1 = GRID_SIZE;
  let y0 = 0;
  let y1 = GRID_SIZE;
  cutSteps.push({ x0, x1, y0, y1, axis: null, splitLine: 0, prevBounds: null });

  for (let step = 1; step <= 20; step++) {
    const prevBounds = { x0, x1, y0, y1 };
    if (step % 2 === 1) {
      const mid = (x0 + x1) >> 1;
      if (TARGET.x < mid) x1 = mid;
      else x0 = mid;
      cutSteps.push({ x0, x1, y0, y1, axis: 'x', splitLine: mid, prevBounds });
    } else {
      const mid = (y0 + y1) >> 1;
      if (TARGET.y < mid) y1 = mid;
      else y0 = mid;
      cutSteps.push({ x0, x1, y0, y1, axis: 'y', splitLine: mid, prevBounds });
    }
  }
}

let mode = 'cuts'; // 'cuts' | 'blind'
let currentCut = 0;

// Smooth animated rectangle in grid coordinates [0..1024]
const animBox = { x0: 0, x1: GRID_SIZE, y0: 0, y1: GRID_SIZE };
let cutFlash = 0;

// Blind guessing state
let darts = [];
let pendingDarts = [];
let blindHit = false;
let seenCells = new Set();

let rafId = null;

function formatInt(n) {
  return n.toLocaleString('en-US');
}

function updateReadout() {
  if (mode === 'cuts') {
    const b = cutSteps[currentCut];
    const remaining = (b.x1 - b.x0) * (b.y1 - b.y0);
    if (currentCut === 20) {
      readoutEl.innerHTML = `<strong>Cut 20 / 20</strong> &nbsp;·&nbsp; <span class="accent-text">1 exact cell found ✓</span>`;
    } else {
      readoutEl.innerHTML = `<strong>Cut ${currentCut} / 20</strong> &nbsp;·&nbsp; <strong>${formatInt(remaining)}</strong> candidates left`;
    }
    btnCut.disabled = currentCut >= 20;
    cutSlider.value = String(currentCut);
  } else {
    const totalThrown = darts.length + pendingDarts.length;
    const uniqueCount = seenCells.size;
    const pct = ((uniqueCount / TOTAL_CELLS) * 100).toFixed(2);
    if (blindHit) {
      readoutEl.innerHTML = `<strong>${formatInt(totalThrown)}</strong> blind guesses &nbsp;·&nbsp; <span class="accent-text">Lucky hit!</span>`;
    } else if (totalThrown === 0) {
      readoutEl.innerHTML = `<strong>0</strong> blind guesses &nbsp;·&nbsp; <strong>~524,288</strong> expected tries (vs. 20 cuts)`;
    } else {
      readoutEl.innerHTML = `<strong>${formatInt(totalThrown)}</strong> blind guesses &nbsp;·&nbsp; <strong>${pct}%</strong> searched &nbsp;·&nbsp; ~524,288 expected tries (vs. 20)`;
    }
  }
}

function scheduleFrame() {
  if (rafId === null) {
    rafId = requestAnimationFrame(tick);
  }
}

function setMode(nextMode) {
  mode = nextMode;
  const isCuts = mode === 'cuts';
  modeCutsBtn.setAttribute('aria-pressed', String(isCuts));
  modeBlindBtn.setAttribute('aria-pressed', String(!isCuts));
  controlsCuts.classList.toggle('is-hidden', !isCuts);
  controlsBlind.classList.toggle('is-hidden', isCuts);
  updateReadout();
  draw();
}

function setCut(step, immediate = false) {
  const clamped = Math.max(0, Math.min(20, step));
  const changed = clamped !== currentCut;
  currentCut = clamped;
  const target = cutSteps[currentCut];
  if (immediate) {
    animBox.x0 = target.x0;
    animBox.x1 = target.x1;
    animBox.y0 = target.y0;
    animBox.y1 = target.y1;
    cutFlash = 0;
  } else if (changed) {
    cutFlash = 1;
    scheduleFrame();
  }
  updateReadout();
  draw();
}

function throwDartBatch(count = 500) {
  for (let i = 0; i < count; i++) {
    const x = Math.floor(Math.random() * GRID_SIZE);
    const y = Math.floor(Math.random() * GRID_SIZE);
    pendingDarts.push({ x, y, age: 0 });
    seenCells.add(y * GRID_SIZE + x);
    if (x === TARGET.x && y === TARGET.y) {
      blindHit = true;
    }
  }
  updateReadout();
  scheduleFrame();
}

function tick() {
  rafId = null;
  let needsMore = false;

  if (mode === 'cuts') {
    const target = cutSteps[currentCut];
    const ease = 0.28;
    const dx0 = target.x0 - animBox.x0;
    const dx1 = target.x1 - animBox.x1;
    const dy0 = target.y0 - animBox.y0;
    const dy1 = target.y1 - animBox.y1;

    if (Math.abs(dx0) + Math.abs(dx1) + Math.abs(dy0) + Math.abs(dy1) > 0.15) {
      animBox.x0 += dx0 * ease;
      animBox.x1 += dx1 * ease;
      animBox.y0 += dy0 * ease;
      animBox.y1 += dy1 * ease;
      needsMore = true;
    } else {
      animBox.x0 = target.x0;
      animBox.x1 = target.x1;
      animBox.y0 = target.y0;
      animBox.y1 = target.y1;
    }

    if (cutFlash > 0.02) {
      cutFlash *= 0.86;
      needsMore = true;
    } else {
      cutFlash = 0;
    }
  } else if (pendingDarts.length > 0) {
    // Release ~45 darts per frame so 500 darts stream in smoothly in ~11 frames
    const take = Math.min(pendingDarts.length, 48);
    for (let i = 0; i < take; i++) {
      darts.push(pendingDarts.shift());
    }
    needsMore = pendingDarts.length > 0;
  }

  draw();
  if (needsMore) {
    scheduleFrame();
  }
}

function draw() {
  const W = canvas.width;
  const H = canvas.height;
  const pad = 42;
  const boardSize = W - pad * 2;
  const toX = (gx) => pad + (gx / GRID_SIZE) * boardSize;
  const toY = (gy) => pad + (gy / GRID_SIZE) * boardSize;

  ctx.clearRect(0, 0, W, H);

  // Outer matte frame
  ctx.fillStyle = '#16181D';
  ctx.fillRect(0, 0, W, H);

  // Active grid base
  ctx.fillStyle = '#1B1F27';
  ctx.fillRect(pad, pad, boardSize, boardSize);

  // Subtle chalk reference grid (quarters / eighths)
  ctx.strokeStyle = 'rgba(242, 239, 233, 0.055)';
  ctx.lineWidth = 1;
  for (let i = 1; i < 8; i++) {
    const pos = pad + (boardSize * i) / 8;
    ctx.beginPath();
    ctx.moveTo(pos, pad);
    ctx.lineTo(pos, pad + boardSize);
    ctx.moveTo(pad, pos);
    ctx.lineTo(pad + boardSize, pos);
    ctx.stroke();
  }

  // Axis coordinate ticks in quiet chalk
  ctx.fillStyle = '#75726B';
  ctx.font = '500 19px "JetBrains Mono", monospace';
  ctx.textBaseline = 'middle';
  ctx.textAlign = 'left';
  ctx.fillText('0', pad, pad - 18);
  ctx.textAlign = 'center';
  ctx.fillText('512', pad + boardSize * 0.5, pad - 18);
  ctx.textAlign = 'right';
  ctx.fillText('1,024', pad + boardSize, pad - 18);

  ctx.textAlign = 'center';
  ctx.fillStyle = '#75726B';
  ctx.fillText('1,024 × 1,024 = 1,048,576 cells', pad + boardSize * 0.5, pad + boardSize + 21);

  if (mode === 'cuts') {
    const sx0 = toX(animBox.x0);
    const sx1 = toX(animBox.x1);
    const sy0 = toY(animBox.y0);
    const sy1 = toY(animBox.y1);

    // Dim eliminated regions outside active box
    ctx.fillStyle = 'rgba(11, 13, 17, 0.72)';
    // Top
    ctx.fillRect(pad, pad, boardSize, Math.max(0, sy0 - pad));
    // Bottom
    ctx.fillRect(pad, sy1, boardSize, Math.max(0, pad + boardSize - sy1));
    // Left
    ctx.fillRect(pad, sy0, Math.max(0, sx0 - pad), Math.max(0, sy1 - sy0));
    // Right
    ctx.fillRect(sx1, sy0, Math.max(0, pad + boardSize - sx1), Math.max(0, sy1 - sy0));

    // Faint history of past 1-bit slice lines
    for (let i = 1; i <= currentCut; i++) {
      const c = cutSteps[i];
      const pb = c.prevBounds;
      const isLatest = i === currentCut;
      ctx.strokeStyle = isLatest
        ? `rgba(95, 168, 255, ${0.48 + cutFlash * 0.5})`
        : 'rgba(242, 239, 233, 0.24)';
      ctx.lineWidth = isLatest ? 2.2 : 1.3;
      ctx.setLineDash(isLatest ? [] : [5, 5]);
      ctx.beginPath();
      if (c.axis === 'x') {
        const lx = toX(c.splitLine);
        ctx.moveTo(lx, toY(pb.y0));
        ctx.lineTo(lx, toY(pb.y1));
      } else {
        const ly = toY(c.splitLine);
        ctx.moveTo(toX(pb.x0), ly);
        ctx.lineTo(toX(pb.x1), ly);
      }
      ctx.stroke();
    }
    ctx.setLineDash([]);

    // Active surviving search rectangle
    const boxW = Math.max(2.5, sx1 - sx0);
    const boxH = Math.max(2.5, sy1 - sy0);

    if (currentCut > 0 && currentCut < 20) {
      ctx.fillStyle = 'rgba(242, 239, 233, 0.045)';
      ctx.fillRect(sx0, sy0, boxW, boxH);
    }

    ctx.strokeStyle = currentCut === 20 ? '#5FA8FF' : '#F2EFE9';
    ctx.lineWidth = currentCut === 20 ? 3 : 2.2;
    ctx.strokeRect(sx0, sy0, boxW, boxH);
  } else {
    // Blind guessing darts: crisp dim chalk specks
    ctx.fillStyle = 'rgba(242, 239, 233, 0.48)';
    for (let i = 0; i < darts.length; i++) {
      const d = darts[i];
      const dx = toX(d.x + 0.5);
      const dy = toY(d.y + 0.5);
      ctx.fillRect(dx - 1.5, dy - 1.5, 3, 3);
    }
  }

  // Hidden Cobalt Target Dot
  const tx = toX(TARGET.x + 0.5);
  const ty = toY(TARGET.y + 0.5);

  const glow = ctx.createRadialGradient(tx, ty, 2, tx, ty, currentCut === 20 && mode === 'cuts' ? 28 : 18);
  glow.addColorStop(0, 'rgba(95, 168, 255, 0.85)');
  glow.addColorStop(0.45, 'rgba(95, 168, 255, 0.28)');
  glow.addColorStop(1, 'rgba(95, 168, 255, 0)');
  ctx.fillStyle = glow;
  ctx.beginPath();
  ctx.arc(tx, ty, 28, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = '#5FA8FF';
  ctx.beginPath();
  ctx.arc(tx, ty, 5.5, 0, Math.PI * 2);
  ctx.fill();

  ctx.strokeStyle = '#F2EFE9';
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.arc(tx, ty, 5.5, 0, Math.PI * 2);
  ctx.stroke();

  // Outer crisp chalk border
  ctx.strokeStyle = 'rgba(242, 239, 233, 0.28)';
  ctx.lineWidth = 1.5;
  ctx.strokeRect(pad, pad, boardSize, boardSize);

  // Corner 32x32 cell loupe once cuts reach fine scale (cut >= 11)
  if (mode === 'cuts' && currentCut >= 11) {
    drawMagnifierLoupe(pad, boardSize, tx, ty);
  }
}

function drawMagnifierLoupe(pad, boardSize, tx, ty) {
  const span = 32; // 32x32 cells around target
  const gxStart = Math.max(0, Math.min(GRID_SIZE - span, (TARGET.x & ~(span - 1))));
  const gyStart = Math.max(0, Math.min(GRID_SIZE - span, (TARGET.y & ~(span - 1))));

  const loupeSize = 236;
  const lx = pad + 22;
  const ly = pad + boardSize - loupeSize - 22;

  // Connector line from loupe to target region
  ctx.strokeStyle = 'rgba(242, 239, 233, 0.22)';
  ctx.lineWidth = 1.2;
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(lx + loupeSize, ly);
  ctx.lineTo(tx, ty);
  ctx.stroke();
  ctx.setLineDash([]);

  // Loupe background
  ctx.fillStyle = '#14171D';
  ctx.fillRect(lx, ly, loupeSize, loupeSize);

  const cellPx = loupeSize / span;

  // Eliminated shading inside 32x32 neighborhood
  ctx.fillStyle = '#1E232D';
  ctx.fillRect(lx, ly, loupeSize, loupeSize);

  const bx0 = Math.max(gxStart, Math.min(gxStart + span, animBox.x0));
  const bx1 = Math.max(gxStart, Math.min(gxStart + span, animBox.x1));
  const by0 = Math.max(gyStart, Math.min(gyStart + span, animBox.y0));
  const by1 = Math.max(gyStart, Math.min(gyStart + span, animBox.y1));

  const rx = lx + (bx0 - gxStart) * cellPx;
  const ry = ly + (by0 - gyStart) * cellPx;
  const rw = Math.max(0, (bx1 - bx0) * cellPx);
  const rh = Math.max(0, (by1 - by0) * cellPx);

  ctx.fillStyle = 'rgba(10, 12, 16, 0.76)';
  ctx.fillRect(lx, ly, loupeSize, loupeSize);

  if (rw > 0 && rh > 0) {
    ctx.fillStyle = currentCut === 20 ? 'rgba(95, 168, 255, 0.28)' : 'rgba(242, 239, 233, 0.1)';
    ctx.fillRect(rx, ry, rw, rh);
  }

  // Individual 1x1 cell lines inside loupe
  ctx.strokeStyle = 'rgba(242, 239, 233, 0.08)';
  ctx.lineWidth = 1;
  for (let i = 1; i < span; i++) {
    const px = lx + i * cellPx;
    const py = ly + i * cellPx;
    ctx.beginPath();
    ctx.moveTo(px, ly);
    ctx.lineTo(px, ly + loupeSize);
    ctx.moveTo(lx, py);
    ctx.lineTo(lx + loupeSize, py);
    ctx.stroke();
  }

  // Target cell dot inside loupe
  const tcx = lx + (TARGET.x - gxStart + 0.5) * cellPx;
  const tcy = ly + (TARGET.y - gyStart + 0.5) * cellPx;
  ctx.fillStyle = '#5FA8FF';
  ctx.beginPath();
  ctx.arc(tcx, tcy, 4.2, 0, Math.PI * 2);
  ctx.fill();

  // Surviving box outline inside loupe
  if (rw > 0 && rh > 0) {
    ctx.strokeStyle = currentCut === 20 ? '#5FA8FF' : '#F2EFE9';
    ctx.lineWidth = 2.2;
    ctx.strokeRect(rx, ry, Math.max(cellPx, rw), Math.max(cellPx, rh));
  }

  // Loupe frame & caption
  ctx.strokeStyle = 'rgba(242, 239, 233, 0.42)';
  ctx.lineWidth = 1.6;
  ctx.strokeRect(lx, ly, loupeSize, loupeSize);

  ctx.fillStyle = '#A9A69E';
  ctx.font = '500 17px "JetBrains Mono", monospace';
  ctx.textAlign = 'left';
  ctx.textBaseline = 'bottom';
  ctx.fillText('32×32 CELL ZOOM', lx + 8, ly - 6);
}

// Wire controls
modeCutsBtn.addEventListener('click', () => setMode('cuts'));
modeBlindBtn.addEventListener('click', () => setMode('blind'));

btnCut.addEventListener('click', () => {
  if (currentCut < 20) {
    setCut(currentCut + 1);
  }
});

cutSlider.addEventListener('input', () => {
  setCut(Number(cutSlider.value));
});

btnResetCuts.addEventListener('click', () => {
  setCut(0);
});

btnDarts.addEventListener('click', () => {
  throwDartBatch(500);
});

btnResetBlind.addEventListener('click', () => {
  darts = [];
  pendingDarts = [];
  seenCells.clear();
  blindHit = false;
  updateReadout();
  draw();
});

// Initial render
updateReadout();
draw();
