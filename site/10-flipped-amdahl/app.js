import { initExhibitShell } from '@shared/shell.js';

initExhibitShell();

const CYCLES = [
  { name: '1. Draft', aiDaysBase: 18, humanDays: 18 },
  { name: '2. Ship & Use', aiDaysBase: 18, humanDays: 18 },
  { name: '3. Notice What Broke', aiDaysBase: 18, humanDays: 18 },
  { name: '4. Revise', aiDaysBase: 18, humanDays: 18 },
  { name: '5. Live With It', aiDaysBase: 18, humanDays: 18 },
];

const TOTAL_BASE_AI_DAYS = 90;
const TOTAL_HUMAN_DAYS = 90;

const state = {
  logSpeed: 0, // 10^0 = 1x .. 10^6 = 1,000,000x
  soloMode: false,
  notebookOpen: false,
  playProgress: 0, // 0..1 across current total project duration
  soloAnimProgress: 1,
};

const calendarEl = document.getElementById('calendar-readout');
const shareEl = document.getElementById('share-readout');
const trackEl = document.getElementById('timeline-track');
const playheadEl = document.getElementById('playhead');
const deliverableEl = document.getElementById('deliverable-card');
const speedControlsEl = document.getElementById('speed-controls');
const speedSliderEl = document.getElementById('ai-speed-slider');
const speedValueEl = document.getElementById('ai-speed-value');
const stopBtns = Array.from(document.querySelectorAll('.speed-stop'));
const skipHumansBtn = document.getElementById('skip-humans-btn');
const restoreHumansBtn = document.getElementById('restore-humans-btn');
const notebookToggleBtn = document.getElementById('notebook-toggle-btn');
const notebookSpreadEl = document.getElementById('notebook-spread');

// Build the 10 alternating DOM segments once so widths morph smoothly
const blockEls = [];
for (let i = 0; i < CYCLES.length; i++) {
  const aiDiv = document.createElement('div');
  aiDiv.className = 't-block t-block--ai';
  trackEl.appendChild(aiDiv);

  const humDiv = document.createElement('div');
  humDiv.className = 't-block t-block--human';
  trackEl.appendChild(humDiv);

  blockEls.push({ aiDiv, humDiv });
}

function getSpeedMultiplier() {
  return Math.pow(10, state.logSpeed);
}

function formatMultiplier(mult) {
  if (mult >= 999500) return '1,000,000×';
  if (mult >= 995) return `${Math.round(mult).toLocaleString('en-US')}×`;
  if (mult >= 9.95) return `${Math.round(mult)}×`;
  return `${mult.toFixed(mult < 2 ? 0 : 1).replace(/\.0$/, '')}×`;
}

function formatAiDuration(days) {
  const secs = days * 86400;
  if (secs < 1) return `${secs.toFixed(3)}s`;
  if (secs < 60) return `${secs.toFixed(1)}s`;
  if (secs < 3600) return `${(secs / 60).toFixed(1)}m`;
  if (days < 1) return `${(days * 24).toFixed(1)}h`;
  return `${days.toFixed(1)}d`;
}

function computeModel() {
  if (state.soloMode) {
    return {
      speed: 1000000,
      aiDays: 0.02 / 86400,
      humanDays: 0,
      totalDays: 0.02 / 86400,
      aiPct: 100,
      humanPct: 0,
    };
  }
  const speed = getSpeedMultiplier();
  const aiDays = TOTAL_BASE_AI_DAYS / speed;
  const humanDays = TOTAL_HUMAN_DAYS;
  const totalDays = aiDays + humanDays;
  const aiPct = (aiDays / totalDays) * 100;
  const humanPct = (humanDays / totalDays) * 100;
  return { speed, aiDays, humanDays, totalDays, aiPct, humanPct };
}

function renderStaticUI() {
  const m = computeModel();

  speedValueEl.textContent = formatMultiplier(getSpeedMultiplier());
  speedControlsEl.classList.toggle('is-disabled', state.soloMode);
  skipHumansBtn.hidden = state.soloMode;
  restoreHumansBtn.hidden = !state.soloMode;

  stopBtns.forEach((btn) => {
    const exp = Number(btn.dataset.exp);
    btn.classList.toggle('is-active', !state.soloMode && Math.abs(state.logSpeed - exp) < 0.08);
  });

  if (state.soloMode) {
    calendarEl.textContent = '0.02s — Done!';
    calendarEl.classList.add('is-solo');
    shareEl.innerHTML = `AI Solo Search: <strong class="s-ai">100.0% (0.02s)</strong> · Human Outer Loop: <strong class="s-human">0% (skipped)</strong>`;

    for (let i = 0; i < CYCLES.length; i++) {
      const { aiDiv, humDiv } = blockEls[i];
      aiDiv.style.width = '20%';
      aiDiv.classList.add('is-spark');
      aiDiv.textContent = '0.004s';
      humDiv.style.width = '0%';
      humDiv.textContent = '';
    }

    deliverableEl.className = 'deliverable-card is-slop';
    deliverableEl.innerHTML = `
      <div class="deliv-left">
        <div class="slop-badges">
          <span class="slop-pill">99.99% SYNERGY</span>
          <span class="slop-pill">10,000× HYPER-AGENTIC</span>
          <span class="slop-pill">#1 AI SLOP</span>
        </div>
        <div class="slop-dhdh">dhdhdhdhdhdhdhdhdhdhdhdhdhdhdhdhdhdhdhdhdhdhdhdhdh...</div>
      </div>
      <div class="slop-score">Internal Score: 100.0% · Reality: Unusable</div>
    `;
  } else {
    calendarEl.classList.remove('is-solo');
    const aiPctStr = m.aiPct < 0.05 ? '<0.05%' : `${m.aiPct.toFixed(1)}%`;
    const humPctStr = m.humanPct > 99.95 ? '99.99%' : `${m.humanPct.toFixed(1)}%`;
    shareEl.innerHTML = `AI: <strong class="s-ai">${aiPctStr}</strong> (${formatAiDuration(m.aiDays)}) · Human Outer Loop: <strong class="s-human">${humPctStr}</strong> (90d)`;

    const perCycleAiPct = m.aiPct / 5;
    const perCycleHumPct = m.humanPct / 5;
    const perCycleAiDays = m.aiDays / 5;

    for (let i = 0; i < CYCLES.length; i++) {
      const { aiDiv, humDiv } = blockEls[i];
      aiDiv.style.width = `${perCycleAiPct.toFixed(4)}%`;
      aiDiv.classList.toggle('is-spark', perCycleAiPct < 2.5);
      aiDiv.textContent = perCycleAiPct >= 5.5 ? `${perCycleAiDays.toFixed(1)}d` : '';

      humDiv.style.width = `${perCycleHumPct.toFixed(4)}%`;
      humDiv.textContent = '18d human';
    }

    deliverableEl.className = 'deliverable-card';
    deliverableEl.innerHTML = `
      <div class="deliv-left">
        <span class="deliv-title">Grounded Software Tool</span>
        <span class="deliv-sub">Shaped across 5 real-world cycles of shipping, noticing what broke, and revising.</span>
      </div>
      <span class="deliv-status">Verified by real use</span>
    `;
  }

  notebookSpreadEl.hidden = !state.notebookOpen;
  notebookToggleBtn.setAttribute('aria-expanded', String(state.notebookOpen));
  notebookToggleBtn.classList.toggle('is-active', state.notebookOpen);
  notebookToggleBtn.textContent = state.notebookOpen ? 'Close notebook' : 'Open notebook';
}

speedSliderEl.addEventListener('input', () => {
  state.logSpeed = Number(speedSliderEl.value);
  renderStaticUI();
});

stopBtns.forEach((btn) => {
  btn.addEventListener('click', () => {
    state.soloMode = false;
    state.logSpeed = Number(btn.dataset.exp);
    speedSliderEl.value = String(state.logSpeed);
    renderStaticUI();
  });
});

skipHumansBtn.addEventListener('click', () => {
  state.soloMode = true;
  state.soloAnimProgress = 0;
  renderStaticUI();
});

restoreHumansBtn.addEventListener('click', () => {
  state.soloMode = false;
  state.playProgress = 0;
  renderStaticUI();
});

notebookToggleBtn.addEventListener('click', () => {
  state.notebookOpen = !state.notebookOpen;
  renderStaticUI();
});

// Smooth continuous Wall-Clock Playhead animation
let lastMs = performance.now();
function tick(nowMs) {
  const dt = Math.min(0.08, Math.max(0.001, (nowMs - lastMs) / 1000));
  lastMs = nowMs;

  if (state.soloMode) {
    // Blasts across all 5 cycles in an instant flash and locks at Done!
    state.soloAnimProgress = Math.min(1, state.soloAnimProgress + dt * 9.0);
    playheadEl.style.left = `${(state.soloAnimProgress * 100).toFixed(2)}%`;
  } else {
    const m = computeModel();
    // 180 days takes ~9s on screen; 90 days takes ~4.5s on screen so calendar speed feels physically real!
    const screenLoopSeconds = Math.max(3.6, (m.totalDays / 180) * 9.0);
    state.playProgress = (state.playProgress + dt / screenLoopSeconds) % 1;
    playheadEl.style.left = `${(state.playProgress * 100).toFixed(2)}%`;

    const totalDaysDisp = m.totalDays >= 99.95 ? Math.round(m.totalDays) : +m.totalDays.toFixed(1);
    const curDay = Math.max(1, Math.min(Math.ceil(m.totalDays), Math.ceil(state.playProgress * m.totalDays)));
    calendarEl.textContent = `Day ${curDay} → Day ${Math.round(m.totalDays)} · Total Time: ${totalDaysDisp} days`;
  }

  requestAnimationFrame(tick);
}

renderStaticUI();
requestAnimationFrame(tick);

window.__AMDAHL_EXHIBIT__ = {
  getState: () => {
    const m = computeModel();
    return {
      logSpeed: state.logSpeed,
      speedMultiplier: m.speed,
      soloMode: state.soloMode,
      notebookOpen: state.notebookOpen,
      totalDays: +m.totalDays.toFixed(3),
      aiPct: +m.aiPct.toFixed(4),
      humanPct: +m.humanPct.toFixed(4),
      calendarText: calendarEl.textContent,
      deliverableText: deliverableEl.textContent.trim(),
    };
  },
};
