import { initExhibitShell } from '../src/shared/shell.js';

initExhibitShell();

// 24 genuinely good tracks distributed naturally across the dial:
// Top 3 crowd-pleasers sit at tracks 05, 13, and 20 (scores 92.0, 91.7, 91.4);
// 21 distinct great genres surround them at 86.2–88.4 (just 3–6 points behind).
const TRACKS = [
  { id: '01', name: 'Midnight Jazz', short: 'Jazz', score: 88.2, top: false },
  { id: '02', name: 'Indie Folk', short: 'Folk', score: 87.1, top: false },
  { id: '03', name: 'Cello Fugue', short: 'Fugue', score: 88.4, top: false },
  { id: '04', name: 'Ambient Rain', short: 'Rain', score: 86.5, top: false },
  { id: '05', name: 'Pop Anthem', short: 'Pop', score: 92.0, top: true },
  { id: '06', name: 'Bossa Nova', short: 'Bossa', score: 87.8, top: false },
  { id: '07', name: 'Delta Blues', short: 'Blues', score: 86.8, top: false },
  { id: '08', name: 'String Quartet', short: 'Quartet', score: 88.0, top: false },
  { id: '09', name: 'French House', short: 'House', score: 87.3, top: false },
  { id: '10', name: 'Afrobeat Groove', short: 'Afrobeat', score: 86.4, top: false },
  { id: '11', name: 'Chamber Piano', short: 'Piano', score: 88.3, top: false },
  { id: '12', name: 'Shoegaze Drift', short: 'Shoegaze', score: 86.9, top: false },
  { id: '13', name: 'Lo-Fi Chill Beat', short: 'Lo-Fi', score: 91.7, top: true },
  { id: '14', name: 'Flamenco Guitar', short: 'Flamenco', score: 87.6, top: false },
  { id: '15', name: 'Motown Soul', short: 'Motown', score: 88.1, top: false },
  { id: '16', name: 'Synth Nocturne', short: 'Synth', score: 86.3, top: false },
  { id: '17', name: 'Celtic Harp', short: 'Harp', score: 87.4, top: false },
  { id: '18', name: 'Cool Bebop', short: 'Bebop', score: 86.7, top: false },
  { id: '19', name: 'Post-Rock Swell', short: 'Post-Rock', score: 87.9, top: false },
  { id: '20', name: 'Acoustic Ballad', short: 'Ballad', score: 91.4, top: true },
  { id: '21', name: 'Samba Percussion', short: 'Samba', score: 86.6, top: false },
  { id: '22', name: 'Baroque Lute', short: 'Lute', score: 88.0, top: false },
  { id: '23', name: 'Dub Reggae', short: 'Dub', score: 86.2, top: false },
  { id: '24', name: 'Desert Blues', short: 'Desert', score: 87.5, top: false },
];

// Irreversible 5-step RL pressure ratchet (Step 0 = Base Radio at λ = 0.0)
const RATCHET_LAMBDAS = [0.0, 0.4, 0.9, 1.5, 2.2, 3.2];
const MAX_STEP = RATCHET_LAMBDAS.length - 1; // 5

const N = TRACKS.length;
const UNIFORM_P = 1 / N; // 4.167%
const MAX_SCORE = Math.max(...TRACKS.map((t) => t.score));
const P_AXIS_CEIL = 0.68; // Clean sqrt ceiling so the 3 distributed spikes shoot right to the top

// Logical canvas coordinate space
const W = 820;
const H = 260;
const PAD_L = 44;
const PAD_R = 10;
const PAD_TOP = 24;
const BASELINE_Y = 230;
const PLOT_H = BASELINE_Y - PAD_TOP;
const COL_W = (W - PAD_L - PAD_R) / N;

const canvas = document.getElementById('radio-canvas');
const ctx = canvas.getContext('2d');
const playlistStripEl = document.getElementById('playlist-strip');
const readoutEl = document.getElementById('readout-line');
const ratchetDotsEls = Array.from(document.querySelectorAll('#ratchet-dots .ratchet-dot'));
const ratchetStepTextEl = document.getElementById('ratchet-step-text');
const btnBetter = document.getElementById('btn-better');
const btnBetterInner = document.getElementById('btn-better-inner');
const btnReset = document.getElementById('btn-reset');
const btnSample = document.getElementById('btn-sample');

let stepIdx = 0;
let lambda = RATCHET_LAMBDAS[0];
let lockedFeedbackActive = false;

// 10 uniform seeds in (0, 1) mapped through exact inverse-CDF of p(lambda).
// Re-rolled with fresh Math.random() whenever "Sample 10 songs" is clicked.
let sampleSeeds = [0.06, 0.79, 0.24, 0.94, 0.56, 0.85, 0.14, 0.63, 0.91, 0.34];
let sampledIndices = new Array(10).fill(0);

// Create 10 fixed-height bare slot elements once (zero DOM churn, zero hover distraction)
const slotEls = [];
for (let s = 0; s < 10; s++) {
  const cell = document.createElement('div');
  cell.className = 'playlist-slot';
  cell.innerHTML = `<span class="slot-id">02</span><span class="slot-genre">Folk</span>`;
  playlistStripEl.appendChild(cell);
  slotEls.push({
    root: cell,
    idEl: cell.querySelector('.slot-id'),
    genreEl: cell.querySelector('.slot-genre'),
  });
}

// Exact Boltzmann probabilities: p_i(lambda) = exp(lambda * R_i) / sum_j exp(lambda * R_j)
function computeBoltzmann(lam) {
  const weights = new Float64Array(N);
  let sum = 0;
  for (let i = 0; i < N; i++) {
    const w = Math.exp(lam * (TRACKS[i].score - MAX_SCORE));
    weights[i] = w;
    sum += w;
  }
  const probs = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    probs[i] = weights[i] / sum;
  }
  return probs;
}

function sampleFromProbs(probs, u) {
  let acc = 0;
  for (let i = 0; i < N - 1; i++) {
    acc += probs[i];
    if (u < acc) return i;
  }
  return N - 1;
}

function probToHeight(p) {
  const clamped = Math.max(0, Math.min(1, p / P_AXIS_CEIL));
  return Math.sqrt(clamped) * PLOT_H;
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

function updateRatchetIndicator() {
  for (let i = 0; i < ratchetDotsEls.length; i++) {
    ratchetDotsEls[i].classList.toggle('is-filled', i < stepIdx);
  }
  if (stepIdx === 0) {
    ratchetStepTextEl.innerHTML = `<strong>Base Radio</strong> &nbsp;·&nbsp; Step 0 / ${MAX_STEP} &nbsp;·&nbsp; λ = 0.0`;
  } else {
    ratchetStepTextEl.innerHTML = `<strong>Step ${stepIdx} / ${MAX_STEP}</strong> &nbsp;·&nbsp; λ = ${lambda.toFixed(1)}`;
  }
  btnBetter.classList.toggle('is-spent', stepIdx >= MAX_STEP);
}

function updatePlaylistAndReadout(probs, pulse = false) {
  const highlightTop = lambda >= 0.12;
  for (let s = 0; s < 10; s++) {
    const idx = sampleFromProbs(probs, sampleSeeds[s]);
    sampledIndices[s] = idx;
    const tr = TRACKS[idx];
    const slot = slotEls[s];
    slot.idEl.textContent = tr.id;
    slot.genreEl.textContent = tr.short;
    slot.root.classList.toggle('is-top', highlightTop && tr.top);
    if (pulse) {
      slot.root.classList.add('is-pulsing');
    }
  }
  if (pulse) {
    setTimeout(() => {
      for (const slot of slotEls) slot.root.classList.remove('is-pulsing');
    }, 110);
  }

  let top3Share = 0;
  let entropy = 0;
  let buriedCount = 0;
  for (let i = 0; i < N; i++) {
    const p = probs[i];
    if (TRACKS[i].top) top3Share += p * 100;
    if (p > 1e-15) entropy -= p * Math.log(p);
    if (!TRACKS[i].top && p < 0.01) buriedCount++;
  }
  const effSongs = Math.exp(entropy);

  if (lockedFeedbackActive && stepIdx >= MAX_STEP) {
    readoutEl.innerHTML = `<span class="accent-text">Locked on 3 songs</span> — reset to recover the 24-song base`;
    return;
  }

  const shareMarkup =
    top3Share >= 50
      ? `<span class="accent-text">${top3Share.toFixed(1)}%</span>`
      : `<strong>${top3Share.toFixed(1)}%</strong>`;

  readoutEl.innerHTML = `Top-3 share ${shareMarkup} &nbsp;·&nbsp; Effective songs <strong>${effSongs.toFixed(1)} / 24</strong> &nbsp;·&nbsp; <strong>${buriedCount}</strong> great ${buriedCount === 1 ? 'track' : 'tracks'} buried`;
}

function drawChart(probs) {
  syncCanvasDpr();
  ctx.clearRect(0, 0, W, H);

  const ticks = [
    { p: 0.5, label: '50%' },
    { p: 0.25, label: '25%' },
    { p: UNIFORM_P, label: '4.2%' },
  ];

  ctx.font = '500 10px "JetBrains Mono", monospace';
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';

  for (const t of ticks) {
    const y = BASELINE_Y - probToHeight(t.p);
    const isUniformTick = Math.abs(t.p - UNIFORM_P) < 1e-6;

    ctx.save();
    if (isUniformTick) {
      ctx.strokeStyle = 'rgba(242, 239, 233, 0.26)';
      ctx.setLineDash([4, 4]);
      ctx.lineWidth = 1;
    } else {
      ctx.strokeStyle = 'rgba(242, 239, 233, 0.06)';
      ctx.lineWidth = 1;
    }
    ctx.beginPath();
    ctx.moveTo(PAD_L, y);
    ctx.lineTo(W - PAD_R, y);
    ctx.stroke();
    ctx.restore();

    ctx.fillStyle = isUniformTick ? '#A9A69E' : '#75726B';
    ctx.fillText(t.label, PAD_L - 8, y);
  }

  // Always-on quiet base-weights callout directly on the 4.2% archive line
  const uniformBarH = probToHeight(UNIFORM_P);
  const uniformY = BASELINE_Y - uniformBarH;
  ctx.font = '400 10px "JetBrains Mono", monospace';
  ctx.textAlign = 'right';
  ctx.textBaseline = 'bottom';
  ctx.fillStyle = 'rgba(242, 239, 233, 0.44)';
  ctx.fillText('base π₀ = 4.2% each', W - PAD_R - 2, uniformY - 5);

  // Crisp baseline
  ctx.strokeStyle = 'rgba(242, 239, 233, 0.22)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(PAD_L, BASELINE_Y);
  ctx.lineTo(W - PAD_R, BASELINE_Y);
  ctx.stroke();

  const amberMix = Math.min(1, lambda / 0.35);
  const barW = Math.min(20, COL_W - 9);

  for (let i = 0; i < N; i++) {
    const tr = TRACKS[i];
    const p = probs[i];
    const cx = PAD_L + (i + 0.5) * COL_W;
    const x = cx - barW / 2;
    const rawH = probToHeight(p);
    const barH = p > 0.0002 ? Math.max(1.5, rawH) : 1;
    const y = BASELINE_Y - barH;

    // Always-on subtle monochrome hollow ghost outline at 4.2% base weight
    ctx.save();
    ctx.fillStyle = 'rgba(242, 239, 233, 0.025)';
    ctx.fillRect(x, uniformY, barW, uniformBarH);
    ctx.strokeStyle = 'rgba(242, 239, 233, 0.20)';
    ctx.setLineDash([2.5, 2.5]);
    ctx.lineWidth = 1;
    ctx.strokeRect(x + 0.5, uniformY + 0.5, barW - 1, uniformBarH - 1);
    ctx.restore();

    // Active Boltzmann bar
    if (tr.top && amberMix > 0.02) {
      const r = Math.round(242 + (232 - 242) * amberMix);
      const g = Math.round(239 + (176 - 239) * amberMix);
      const b = Math.round(233 + (75 - 233) * amberMix);
      ctx.fillStyle = `rgb(${r}, ${g}, ${b})`;
    } else {
      const fade = Math.max(0.24, Math.min(0.76, 0.26 + Math.sqrt(p / UNIFORM_P) * 0.44));
      ctx.fillStyle = `rgba(242, 239, 233, ${fade.toFixed(3)})`;
    }

    ctx.beginPath();
    ctx.roundRect(x, y, barW, barH, [2, 2, 0, 0]);
    ctx.fill();

    // Live share percentage above the 3 spiking songs when tilted
    if (tr.top && lambda >= 0.35) {
      const labelY = Math.max(11, Math.min(y, uniformY) - 8);
      ctx.font = '600 10px "JetBrains Mono", monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillStyle = amberMix > 0.2 ? '#E8B04B' : '#F2EFE9';
      const pctVal = p * 100;
      const txt = pctVal >= 10 ? `${Math.round(pctVal)}%` : `${pctVal.toFixed(1)}%`;
      ctx.fillText(txt, cx, labelY);
    }

    // Track ID label (01–24)
    ctx.font =
      tr.top && amberMix > 0.25
        ? '600 10.5px "JetBrains Mono", monospace'
        : '400 10px "JetBrains Mono", monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'alphabetic';
    ctx.fillStyle = tr.top && amberMix > 0.25 ? '#E8B04B' : '#75726B';
    ctx.fillText(tr.id, cx, BASELINE_Y + 18);
  }
}

function triggerMicroShake() {
  btnBetterInner.classList.remove('is-shaking');
  // Force reflow so rapid consecutive clicks replay the micro-shake cleanly
  void btnBetterInner.offsetWidth;
  btnBetterInner.classList.add('is-shaking');
}

function render(pulsePlaylist = false) {
  updateRatchetIndicator();
  const probs = computeBoltzmann(lambda);
  updatePlaylistAndReadout(probs, pulsePlaylist);
  drawChart(probs);
}

btnBetter.addEventListener('click', () => {
  if (stepIdx < MAX_STEP) {
    stepIdx += 1;
    lambda = RATCHET_LAMBDAS[stepIdx];
    lockedFeedbackActive = false;
    render(true);
  } else {
    lockedFeedbackActive = true;
    triggerMicroShake();
    render(false);
  }
});

btnReset.addEventListener('click', () => {
  stepIdx = 0;
  lambda = RATCHET_LAMBDAS[0];
  lockedFeedbackActive = false;
  btnBetterInner.classList.remove('is-shaking');
  render(true);
});

btnSample.addEventListener('click', () => {
  lockedFeedbackActive = false;
  sampleSeeds = Array.from({ length: 10 }, () => Math.random());
  render(true);
});

window.addEventListener('resize', () => {
  drawChart(computeBoltzmann(lambda));
});

window.__RADIO_EXHIBIT__ = {
  getState: () => {
    const probs = computeBoltzmann(lambda);
    return {
      step: stepIdx,
      maxStep: MAX_STEP,
      lambda,
      lockedFeedbackActive,
      topIndices: TRACKS.map((t, i) => (t.top ? i : -1)).filter((i) => i >= 0),
      topIds: TRACKS.filter((t) => t.top).map((t) => t.id),
      topSharePct: TRACKS.reduce((s, t, i) => (t.top ? s + probs[i] * 100 : s), 0),
      probsPct: Array.from(probs, (p) => +(p * 100).toFixed(2)),
      sampledIds: sampledIndices.map((i) => TRACKS[i].id),
      readout: readoutEl.textContent.trim(),
    };
  },
};

render(false);
