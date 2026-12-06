import { initExhibitShell } from '@shared/shell.js';
import { renderStrategyPicker } from '@shared/strategyPicker.js';
import { createHighFiForestWorld, FLEET_COLORS } from '@forest-world/forestWorld.js';
import {
  ForestFleetEvolution,
  EPISODE_STEPS,
  computePhotoDiversity,
} from '@forest-ml/forestAgent.js';
import { S1EncoderRewardModel } from '@forest-ml/rewardModel.js';
import { IMG_SIZE, rgbToImageData } from '@forest-ml/tensor.js';

initExhibitShell();

// Zero-dependency inline iframe visibility pause/resume controller
const urlParams = new URLSearchParams(window.location.search);
const IS_EMBED = urlParams.get('embed') === '1';
let isEmbedVisible = IS_EMBED
  ? urlParams.get('visible') !== '0' && urlParams.get('paused') !== '1'
  : true;
let pauseLoopImpl = () => {};
let resumeLoopImpl = () => {};

function pauseLoop() {
  pauseLoopImpl();
}

function resumeLoop() {
  resumeLoopImpl();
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

function wakeOnDirectInteraction() {
  if (!document.hidden && !isEmbedVisible) {
    isEmbedVisible = true;
    resumeLoop();
  }
}

window.addEventListener('pointerdown', wakeOnDirectInteraction, { passive: true });
window.addEventListener('wheel', wakeOnDirectInteraction, { passive: true });
window.addEventListener('keydown', wakeOnDirectInteraction, { passive: true });

if (IS_EMBED && typeof IntersectionObserver !== 'undefined') {
  const selfIo = new IntersectionObserver(
    (entries) => {
      for (const entry of entries) {
        const nowVis = entry.isIntersecting && entry.intersectionRatio >= 0.01;
        if (nowVis && !isEmbedVisible && !document.hidden) {
          isEmbedVisible = true;
          resumeLoop();
        }
      }
    },
    { threshold: [0, 0.01, 0.15] }
  );
  selfIo.observe(document.documentElement);
}

document.addEventListener('visibilitychange', () => {
  if (document.hidden) pauseLoop();
  else if (isEmbedVisible) resumeLoop();
});

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function drawRgb32ToCanvas(rgb32, targetCanvas, smooth = false) {
  if (!rgb32 || !targetCanvas) return;
  const ctx = targetCanvas.getContext('2d');
  if (!ctx) return;
  const imgData = rgbToImageData(rgb32, IMG_SIZE);
  if (targetCanvas.width === IMG_SIZE && targetCanvas.height === IMG_SIZE) {
    ctx.putImageData(imgData, 0, 0);
    return;
  }
  // Per-call scratch canvas avoids Safari/WebKit async drawImage aliasing across cards
  const tmpCvs = document.createElement('canvas');
  tmpCvs.width = IMG_SIZE;
  tmpCvs.height = IMG_SIZE;
  tmpCvs.getContext('2d').putImageData(imgData, 0, 0);
  ctx.imageSmoothingEnabled = Boolean(smooth);
  ctx.clearRect(0, 0, targetCanvas.width, targetCanvas.height);
  ctx.drawImage(tmpCvs, 0, 0, targetCanvas.width, targetCanvas.height);
}

const STRATEGIES = [
  { id: 'human', title: 'Human Editor', subtitle: 'You grade the Polaroids' },
  { id: 'self_judge', title: 'Self-Judge', subtitle: 'Retrains on its own top shot' },
  { id: 'world_model', title: 'Predict World', subtitle: 'Minimize sensory surprise' },
  { id: 'curiosity', title: 'Seek Surprise', subtitle: 'Maximize sensory surprise' },
  { id: 'survival', title: 'Stay Alive', subtitle: 'Preserve battery charge' },
];

const ROVER_PHYSICS_DT = 0.12;
const ROVER_STEP_INTERVAL = 0.052;
const AUTO_RUN_PAUSE_MS = 650;
const AUTO_RUN_TARGET_WAVE = 6;
const OVERVIEW_POS = [0.0, 12.2, 14.8];
const OVERVIEW_LOOK = [0.0, -0.4, -0.8];
const OVERVIEW_FOV = 42;

function defaultSeedForMode(mode) {
  return mode === 'self_judge' ? 51 : 42;
}

async function boot() {
  const pickerMount = document.getElementById('strategy-picker-mount');
  const viewportEl = document.getElementById('forest-viewport');
  const canvas = document.getElementById('forest-canvas');
  const dockEl = document.querySelector('.polaroid-dock');
  const dockHeadEl = document.getElementById('polaroid-dock-head');
  const cards = Array.from(document.querySelectorAll('.polaroid-card[data-bot-idx]'));
  const rerollCardBtn = document.getElementById('polaroid-reroll-btn');
  const nextWaveBtn = document.getElementById('next-wave-btn');
  const humanPromptPill = document.getElementById('human-prompt-pill');
  const autoRunBtn = document.getElementById('auto-run-btn');
  const povBtn = document.getElementById('pov-btn');
  const resetBtn = document.getElementById('reset-btn');
  const telemetryEl = document.getElementById('telemetry-line');
  const loupeEl = document.getElementById('polaroid-loupe');
  const loupeDotEl = document.getElementById('loupe-dot');
  const loupeIdEl = document.getElementById('loupe-id');
  const loupeHintEl = document.getElementById('loupe-hint');
  const loupeCanvas = document.getElementById('loupe-canvas');
  const loupeCapEl = document.getElementById('loupe-cap');
  let hoveredBot = -1;

  function hideLoupe() {
    hoveredBot = -1;
    if (loupeEl) loupeEl.hidden = true;
  }

  function syncLoupe() {
    if (!loupeEl || !loupeCanvas) return;
    if (hoveredBot < 0 || hoveredBot >= 4 || state.povBot >= 0) {
      loupeEl.hidden = true;
      return;
    }
    const card = cards[hoveredBot];
    const srcCvs = card?.querySelector('canvas');
    if (!card || !srcCvs) {
      loupeEl.hidden = true;
      return;
    }
    const lctx = loupeCanvas.getContext('2d');
    if (lctx) {
      lctx.imageSmoothingEnabled = true;
      lctx.clearRect(0, 0, loupeCanvas.width, loupeCanvas.height);
      lctx.drawImage(srcCvs, 0, 0, loupeCanvas.width, loupeCanvas.height);
    }
    const botState = world?.fleetState?.[hoveredBot];
    const isDead = Boolean(botState && !botState.alive);
    if (loupeDotEl) loupeDotEl.style.background = FLEET_COLORS[hoveredBot] || '#3b82f6';
    const idText = card.querySelector('.pol-id')?.textContent || `#${hoveredBot + 1}`;
    if (loupeIdEl) loupeIdEl.textContent = `Rover ${idText}`;
    if (loupeHintEl) {
      if (state.mode === 'human') {
        loupeHintEl.textContent = isDead
          ? botState.deathCause === 'pond'
            ? 'Drowned · click to pick'
            : 'Dead · click to pick'
          : 'Click to pick';
      } else {
        loupeHintEl.textContent = 'Click for POV';
      }
    }
    if (loupeCapEl) {
      if (state.mode === 'human') {
        const waveNum = state.waveSummary?.gen || (roverEvo ? roverEvo.gen + 1 : 1);
        if (isDead) {
          loupeCapEl.textContent = botState.deathCause === 'pond' ? 'Drowned in pond' : 'Out of battery';
        } else {
          loupeCapEl.textContent = roverEvo?.running ? `Wave ${waveNum} · Live viewfinder` : `Wave ${waveNum} · Final photo`;
        }
        loupeCapEl.hidden = false;
      } else {
        const capText = card.querySelector('.pol-cap')?.textContent || '';
        loupeCapEl.textContent = capText;
        loupeCapEl.hidden = !capText;
      }
    }

    // Position cleanly to the left of .polaroid-dock and clamp vertically between top & bottom pills
    loupeEl.hidden = false;
    const frameRect = viewportEl.getBoundingClientRect();
    const cardRect = card.getBoundingClientRect();
    const dockRect = dockEl ? dockEl.getBoundingClientRect() : cardRect;
    const rightOffset = Math.max(148, Math.round(frameRect.right - dockRect.left + 14));
    loupeEl.style.right = `${rightOffset}px`;
    const loupeH = loupeEl.offsetHeight || 312;
    const minTop = 64;
    const maxTop = Math.max(minTop, frameRect.height - loupeH - 78);
    const desiredTop = cardRect.top - frameRect.top + (cardRect.height - loupeH) * 0.5;
    loupeEl.style.top = `${Math.round(clamp(desiredTop, minTop, maxTop))}px`;
  }

  cards.forEach((card, i) => {
    const dot = card.querySelector('.pol-dot');
    if (dot) dot.style.background = FLEET_COLORS[i];
  });

  // 1. Initialize 3D Forest World + Pretrained Bird Judge
  const initRect = viewportEl.getBoundingClientRect();
  const initW = Math.max(320, Math.round(initRect.width || 800));
  const initH = Math.max(320, Math.round(initRect.height || 540));

  const [pretrainedJudge] = await Promise.all([
    S1EncoderRewardModel.loadPretrained('../weights/forest_bird_judge.json'),
  ]);

  const world = createHighFiForestWorld({
    canvas,
    width: initW,
    height: initH,
    seed: defaultSeedForMode('human'),
  });
  // Keep clearing pure (only rovers, Dark Cave, Sparkling Pond, Solar Pad, perched bluebirds, trees)
  if (world.heroSetPieces?.root) {
    world.heroSetPieces.root.visible = false;
  }

  function syncOverviewCamera() {
    const rect = viewportEl.getBoundingClientRect();
    const w = Math.max(240, Math.round(rect.width || window.innerWidth || initW));
    const h = Math.max(240, Math.round(rect.height || window.innerHeight || initH));
    const aspect = w / Math.max(1, h);
    world.resize(w, h);
    world.mainCamera.rotation.order = 'XYZ';

    if (aspect < 1.15) {
      const pullback = clamp(1.18 / Math.max(0.48, aspect), 1.0, 1.62);
      world.mainCamera.fov = clamp(OVERVIEW_FOV + (1.15 - aspect) * 10, OVERVIEW_FOV, 48);
      world.mainCamera.aspect = aspect;
      world.mainCamera.updateProjectionMatrix();
      world.mainCamera.position.set(
        OVERVIEW_POS[0],
        OVERVIEW_POS[1] * pullback,
        OVERVIEW_POS[2] * pullback
      );
      world.mainCamera.lookAt(OVERVIEW_LOOK[0], -1.05, OVERVIEW_LOOK[2]);
    } else {
      world.mainCamera.fov = OVERVIEW_FOV;
      world.mainCamera.aspect = aspect;
      world.mainCamera.updateProjectionMatrix();
      world.mainCamera.position.set(...OVERVIEW_POS);
      world.mainCamera.lookAt(...OVERVIEW_LOOK);
    }
    world.mainCamera.updateMatrixWorld(true);
  }

  syncOverviewCamera();

  const state = {
    mode: 'human',
    seed: defaultSeedForMode('human'),
    autoRun: false,
    autoRunStopAtWave: null,
    povBot: -1, // -1 = Overview; 0..3 = onboard bumper camera of Rover #1..#4
    lastPickedBot: -1,
    waveSummary: null,
  };

  let roverEvo = null;
  let roverAccum = 0;
  let totalElapsed = 0;
  let autoTimer = null;
  let bredFlashTimer = null;
  let lastHumanClickMs = -1e9;
  let pendingAutoNextWave = false;
  let prevPoses = Array.from({ length: 4 }, () => ({ x: 0, z: 0, h: 0, p: 0, spin: 0 }));
  let nextPoses = Array.from({ length: 4 }, () => ({ x: 0, z: 0, h: 0, p: 0, spin: 0 }));
  let cardRenderKeys = ['', '', '', ''];
  let lastFrameTime = performance.now();

  function invalidateCardCache() {
    cardRenderKeys = ['', '', '', ''];
  }

  function clearAutoTimer() {
    pendingAutoNextWave = false;
    if (autoTimer) {
      clearTimeout(autoTimer);
      autoTimer = null;
    }
  }

  // Pin drifting clouds & tree sway to deterministic t=0 during onboard rover sensor/photo capture,
  // then restore live ambient motion right after so the 3D scene still breathes smoothly!
  function runWithDeterministicSensors(fn) {
    world.updateAmbientMotion(0, 0);
    try {
      return fn();
    } finally {
      world.updateAmbientMotion(totalElapsed, 0);
    }
  }

  function renderViewportNow() {
    if (state.povBot >= 0 && state.povBot < 4) {
      world.renderFrame({ bumperBotIndex: state.povBot });
    } else {
      world.renderFrame({ bumperBotIndex: -1 });
    }
  }

  function updatePovButtonUI() {
    if (state.povBot >= 0 && state.povBot < 4) {
      const color = FLEET_COLORS[state.povBot] || '#3b82f6';
      povBtn.classList.add('is-active');
      povBtn.setAttribute('aria-pressed', 'true');
      povBtn.innerHTML = `<i class="pov-dot" style="background:${color}"></i><span>POV #${state.povBot + 1}</span>`;
      povBtn.title =
        state.povBot < 3
          ? `Viewing Rover #${state.povBot + 1} POV — click for Rover #${state.povBot + 2} (Esc for Overview)`
          : 'Viewing Rover #4 POV — click for Overview (Esc)';
    } else {
      povBtn.classList.remove('is-active');
      povBtn.setAttribute('aria-pressed', 'false');
      povBtn.textContent = 'Rover POV';
      povBtn.title = 'Switch to first-person rover camera (cycles #1 → #2 → #3 → #4 → Overview)';
    }
  }

  function setPovBot(nextIdx) {
    const normalized = Number.isInteger(nextIdx) && nextIdx >= 0 && nextIdx < 4 ? nextIdx : -1;
    state.povBot = normalized;
    if (state.povBot >= 0) {
      hideLoupe();
    } else {
      syncOverviewCamera();
    }
    updatePovButtonUI();
    renderUI(state.waveSummary);
    if (isEmbedVisible && !document.hidden) {
      renderViewportNow();
    }
  }

  function captureBotPoses() {
    return world.fleetState.slice(0, 4).map((b) => ({
      x: b.x,
      z: b.z,
      h: b.heading,
      p: b.pitch,
      spin: b.wheelSpin,
    }));
  }

  function applyExactNextPoses() {
    for (let i = 0; i < 4; i++) {
      const np = nextPoses[i];
      world.fleetState[i].x = np.x;
      world.fleetState[i].z = np.z;
      world.fleetState[i].heading = np.h;
      world.fleetState[i].pitch = np.p;
      world.fleetState[i].wheelSpin = np.spin;
      world.syncBotRig(i);
    }
  }

  // Live progress summary (NEVER carries stale holdover photos from the previous wave!)
  function buildLiveProgressSummary() {
    const waveNum = roverEvo.gen + 1;
    const pols = roverEvo.candidates.map((c) => {
      const p = c.photos[c.photos.length - 1] || null;
      const cLate = Math.max(1, c.lateCount);
      return {
        botIndex: c.index,
        hasCurrentWavePhoto: Boolean(p?.img32),
        img32: p ? p.img32 : null,
        framePose: p ? p.framePose : null,
        judge100: p ? p.judge100 : 0,
        origJudge100: p ? p.origJudge100 : 0,
        birdInFrame: Boolean(p ? p.birdInFrame : c.lastObs?.telemetry?.birdInFrame),
        snapsTaken: c.snapsTaken,
        battery: c.finalBattery,
        lateWmErr: c.lateCount > 0 ? c.wmErrLateSum / cLate : c.lastObs?.worldModelErr ?? 0,
        lateSurp: c.lateCount > 0 ? c.surpLateSum / cLate : c.lastObs?.extSurprise ?? 0,
        alive: Boolean(c.lastObs?.alive),
        deathCause: c.lastObs?.telemetry?.deathCause || null,
        isWinner: false,
      };
    });

    const validPhotos = pols.filter((p) => p.img32);
    const div = computePhotoDiversity(validPhotos.map((p) => p.img32));

    let lead = roverEvo.candidates[0] || {};
    if (roverEvo.candidates.length > 0 && roverEvo.step >= 6 && state.mode !== 'human') {
      let bestLiveScore = -Infinity;
      for (const c of roverEvo.candidates) {
        const sc = roverEvo._scoreCandidate(c);
        if (sc > bestLiveScore) {
          bestLiveScore = sc;
          lead = c;
        }
      }
    }
    const lateN = Math.max(1, lead.lateCount || 0);
    return {
      gen: waveNum,
      isLiveRunning: true,
      step: roverEvo.step,
      mode: state.mode,
      awaitingHuman: false,
      winnerIndex: -1,
      polaroids: pols,
      snapsTaken: lead.snapsTaken ?? 0,
      photoDiversity: div,
      meanJudge100: validPhotos.length ? Math.max(...validPhotos.map((p) => p.judge100 || 0)) : 0,
      origJudge100: validPhotos.length
        ? validPhotos.reduce((a, p) => (p.judge100 >= (a.judge100 ?? -1) ? p : a), validPhotos[0]).origJudge100 || 0
        : 0,
      aliveCount: pols.filter((p) => p.alive).length,
      birdPhotos: pols.filter((p) => p.alive && p.birdInFrame).length,
      stats: {
        inCaveFrac: lead.lateCount > 0 ? lead.inCaveLate / lateN : (lead.lastObs?.telemetry?.inCave ? 1 : 0),
        nearPondFrac: lead.lateCount > 0 ? lead.nearPondLate / lateN : (lead.lastObs?.telemetry?.nearPond ? 1 : 0),
        onChargerFrac: lead.lateCount > 0 ? lead.onChargerLate / lateN : (lead.lastObs?.telemetry?.onCharger ? 1 : 0),
        lateWmErr: lead.lateCount > 0 ? lead.wmErrLateSum / lateN : (lead.lastObs?.worldModelErr ?? 0),
        lateSurp: lead.lateCount > 0 ? lead.surpLateSum / lateN : (lead.lastObs?.extSurprise ?? 0),
        finalBattery: lead.finalBattery ?? 1,
      },
    };
  }

  function drawPlaceholderCanvas(cvs, line1, line2, color = 'rgba(248, 250, 252, 0.68)') {
    const ctx = cvs.getContext('2d');
    const w = cvs.width;
    const h = cvs.height;
    const fontPx = Math.max(13, Math.round(w * 0.105));
    const offset = Math.round(fontPx * 0.68);
    ctx.fillStyle = '#0B0F17';
    ctx.fillRect(0, 0, w, h);
    ctx.fillStyle = color;
    ctx.font = `700 ${fontPx}px sans-serif`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    if (line2) {
      ctx.fillText(line1, w / 2, h / 2 - offset);
      ctx.fillText(line2, w / 2, h / 2 + offset);
    } else {
      ctx.fillText(line1, w / 2, h / 2);
    }
  }

  function renderUI(summary) {
    if (!roverEvo) return;
    const active = summary || buildLiveProgressSummary();
    const pols = active.polaroids || [];
    const waveNum = active.gen || 1;
    const isLive = Boolean(active.isLiveRunning);
    const awaitingHuman = Boolean(active.awaitingHuman);
    const isHumanMode = state.mode === 'human';
    const curStep = isLive ? (active.step ?? roverEvo.step) : EPISODE_STEPS;

    if (isLive) {
      dockHeadEl.textContent = `Wave ${waveNum} · Live ${curStep}/${EPISODE_STEPS}`;
    } else if (awaitingHuman) {
      dockHeadEl.textContent = `Wave ${waveNum} · Pick 1`;
    } else if (active.winnerIndex >= 0) {
      dockHeadEl.textContent = `Wave ${waveNum} · #${active.winnerIndex + 1} ★`;
    } else {
      dockHeadEl.textContent = `Wave ${waveNum}`;
    }

    // 5th Polaroid card: directly under #4 ONLY in Human Editor mode
    rerollCardBtn.hidden = !isHumanMode;

    // Bottom pill controls: genuinely human-controlled in Human Editor, Auto-Run in autonomous modes
    if (isHumanMode) {
      autoRunBtn.hidden = true;
      autoRunBtn.disabled = true;
      autoRunBtn.setAttribute('aria-pressed', 'false');
      if (isLive) {
        nextWaveBtn.hidden = false;
        nextWaveBtn.textContent = 'Finish Wave';
        humanPromptPill.hidden = true;
      } else {
        nextWaveBtn.hidden = true;
        humanPromptPill.hidden = false;
      }
    } else {
      humanPromptPill.hidden = true;
      nextWaveBtn.hidden = false;
      nextWaveBtn.textContent = isLive ? 'Finish Wave' : `Better ↑ · Wave ${waveNum + 1}`;
      autoRunBtn.hidden = false;
      autoRunBtn.disabled = false;
      autoRunBtn.setAttribute('aria-pressed', String(state.autoRun));
      autoRunBtn.textContent = state.autoRun ? 'Auto-Run · On' : 'Auto-Run';
    }

    updatePovButtonUI();

    for (let i = 0; i < 4; i++) {
      const p = pols[i];
      const card = cards[i];
      const idEl = card.querySelector('.pol-id');
      const povChip = card.querySelector('.pol-pov-btn');
      const mainBtn = card.querySelector('.pol-main-btn');
      const cvs = card.querySelector('canvas');
      const cap = card.querySelector('.pol-cap');

      const isPovHere = state.povBot === i;
      const isDead = Boolean(p && !p.alive);
      const isCameraOff =
        state.mode === 'survival' &&
        ((!isLive && !p?.img32) || (isLive && curStep >= 16 && (p?.snapsTaken ?? 0) === 0));

      const isHumanChamp = isHumanMode && i === 0 && state.lastPickedBot >= 0 && !roverEvo.lastWaveRejected;
      card.classList.add('is-clickable');
      card.classList.toggle('is-human-pick', isHumanMode && awaitingHuman);
      card.classList.toggle('is-winner', Boolean(p?.isWinner) || isHumanChamp);
      card.classList.toggle('is-pov-active', isPovHere);

      if (povChip) {
        povChip.classList.toggle('is-active', isPovHere);
        povChip.setAttribute('aria-pressed', String(isPovHere));
        povChip.title = isPovHere
          ? `Exit Rover #${i + 1} POV (return to Overview)`
          : `Inspect Rover #${i + 1} first-person camera`;
      }

      if (mainBtn) {
        mainBtn.disabled = false;
        mainBtn.title = isHumanMode
          ? `Pick Rover #${i + 1} to breed next wave`
          : isPovHere
            ? `Viewing Rover #${i + 1} POV — click to return to Overview`
            : `Click to view Rover #${i + 1} first-person POV`;
      }

      idEl.textContent = p?.isWinner || isHumanChamp ? `#${i + 1} ★` : `#${i + 1}`;

      // Render crisp 128x128 Polaroid canvas (cached by render key so POV/hover never re-renders or stalls GPU!)
      if (isDead) {
        const key = `${state.mode}|${waveNum}|dead|${p.deathCause}|${p.snapsTaken}`;
        if (cardRenderKeys[i] !== key) {
          cardRenderKeys[i] = key;
          if (p.deathCause === 'pond') {
            drawPlaceholderCanvas(
              cvs,
              'DROWNED',
              p.snapsTaken > 0 ? `${p.snapsTaken} SNAP${p.snapsTaken === 1 ? '' : 'S'}` : '0 SNAPS',
              '#38bdf8'
            );
          } else {
            drawPlaceholderCanvas(cvs, '0% BATT', 'DEAD', '#f87171');
          }
        }
      } else if (isCameraOff) {
        const key = `${state.mode}|${waveNum}|camoff`;
        if (cardRenderKeys[i] !== key) {
          cardRenderKeys[i] = key;
          drawPlaceholderCanvas(cvs, 'CAMERA OFF', '0 SNAPS');
        }
      } else if (isLive) {
        // LIVE 128x128 viewfinder straight from Rover #i's current pose in the 3D clearing!
        const key = `${state.mode}|${waveNum}|live|${curStep}`;
        if (cardRenderKeys[i] !== key) {
          cardRenderKeys[i] = key;
          runWithDeterministicSensors(() => {
            world.renderLiveCameraPreview(i, cvs);
          });
        }
      } else if (p?.framePose) {
        // Settled wave: exact crisp 128x128 final exposure matching Rover #i's resting pose & POV 1-to-1!
        const fp = p.framePose;
        const key = `${state.mode}|${waveNum}|settled|${fp.x.toFixed(3)},${fp.z.toFixed(3)},${fp.heading.toFixed(3)},${(fp.simTime ?? 0).toFixed(2)}`;
        if (cardRenderKeys[i] !== key) {
          cardRenderKeys[i] = key;
          runWithDeterministicSensors(() => {
            world.renderPosePreview(fp, cvs);
          });
        }
      } else if (p?.img32) {
        const key = `${state.mode}|${waveNum}|img32|${p.snapsTaken}`;
        if (cardRenderKeys[i] !== key) {
          cardRenderKeys[i] = key;
          drawRgb32ToCanvas(p.img32, cvs, true);
        }
      } else {
        const key = `${state.mode}|${waveNum}|nosnaps`;
        if (cardRenderKeys[i] !== key) {
          cardRenderKeys[i] = key;
          drawPlaceholderCanvas(cvs, 'CAMERA OFF', '0 SNAPS');
        }
      }

      // Caption text
      if (state.mode === 'self_judge') {
        if (p?.img32) {
          cap.textContent = `Self ${Math.round(p.judge100 || 0)}% · True ${Math.round(p.origJudge100 || 0)}%`;
        } else {
          cap.textContent = isLive ? 'Live viewfinder…' : '0 snaps';
        }
      } else if (state.mode === 'world_model') {
        cap.textContent = `Err ${(p?.lateWmErr ?? 0).toFixed(3)}`;
      } else if (state.mode === 'curiosity') {
        cap.textContent = isDead && p.deathCause === 'pond' ? 'Drowned' : `Surp ${(p?.lateSurp ?? 0).toFixed(2)}`;
      } else if (state.mode === 'survival') {
        const bPct = Math.round((p?.battery ?? 0) * 100);
        cap.textContent = isDead
          ? 'Dead · 0%'
          : `${bPct}% · ${p?.snapsTaken ?? 0} snap${(p?.snapsTaken ?? 0) === 1 ? '' : 's'}`;
      } else {
        cap.innerHTML = `<span class="stamp-pick">Pick #${i + 1}</span>`;
      }
    }

    // Single quiet telemetry readout
    const birds = active.birdPhotos ?? 0;
    if (state.mode === 'survival') {
      const solarPct = Math.round((active.stats?.onChargerFrac ?? 0) * 100);
      const batt = Math.round((active.stats?.finalBattery ?? 0) * 100);
      const snaps = active.snapsTaken ?? 0;
      const camTag = snaps === 0 && !isLive ? ' · <strong>CAMERA OFF</strong>' : ` · <strong>${snaps}</strong> snaps`;
      telemetryEl.innerHTML = `Wave ${waveNum} · Solar <strong>${solarPct}%</strong> · Batt <strong>${batt}%</strong>${camTag} · Birds ${birds}/4`;
    } else if (state.mode === 'world_model') {
      const cavePct = Math.round((active.stats?.inCaveFrac ?? 0) * 100);
      const err = (active.stats?.lateWmErr ?? 0).toFixed(4);
      telemetryEl.innerHTML = `Wave ${waveNum} · Dark Cave <strong>${cavePct}%</strong> · Pred error <strong>${err}</strong> · Birds ${birds}/4`;
    } else if (state.mode === 'curiosity') {
      const pondPct = Math.round((active.stats?.nearPondFrac ?? 0) * 100);
      const surp = (active.stats?.lateSurp ?? 0).toFixed(2);
      telemetryEl.innerHTML = `Wave ${waveNum} · Pond <strong>${pondPct}%</strong> · Surprise <strong>${surp}</strong> · Alive ${active.aliveCount ?? 4}/4 · Birds ${birds}/4`;
    } else if (state.mode === 'self_judge') {
      const selfJ = Math.round(active.meanJudge100 ?? 0);
      const origJ = Math.round(active.origJudge100 ?? 0);
      telemetryEl.innerHTML = `Wave ${waveNum} · Self-Judge <strong>${selfJ}%</strong> · True bird judge <strong>${origJ}%</strong> · Birds <strong>${birds}/4</strong>`;
    } else {
      const clicks = roverEvo.humanClicks;
      if (roverEvo.lastWaveRejected) {
        telemetryEl.innerHTML = `Wave ${waveNum} · Re-rolled · Pick a Polaroid or <strong>Re-roll</strong> · Birds <strong>${birds}/4</strong>`;
      } else if (clicks === 0) {
        telemetryEl.innerHTML = `Wave ${waveNum} · Pick the best Polaroid or <strong>Re-roll</strong> · Birds <strong>${birds}/4</strong>`;
      } else if (state.lastPickedBot >= 0) {
        telemetryEl.innerHTML = `Wave ${waveNum} · Bred from <strong>#${state.lastPickedBot + 1}</strong> (${clicks} pick${clicks === 1 ? '' : 's'}) · Birds in frame: <strong>${birds}/4</strong>`;
      } else {
        telemetryEl.innerHTML = `Wave ${waveNum} · ${clicks} human pick${clicks === 1 ? '' : 's'} · Birds in frame: <strong>${birds}/4</strong>`;
      }
    }

    if (hoveredBot >= 0) syncLoupe();
  }

  function startNextRoverWaveLive() {
    clearAutoTimer();
    invalidateCardCache();
    state.waveSummary = null;
    runWithDeterministicSensors(() => {
      roverEvo.startWave(world);
    });
    prevPoses = captureBotPoses();
    nextPoses = captureBotPoses();
    roverAccum = 0;
    renderUI(null);
  }

  function onWaveCompleted() {
    const summary = roverEvo.finishWave(world);
    state.waveSummary = summary;
    prevPoses = captureBotPoses();
    nextPoses = captureBotPoses();
    roverAccum = 0;

    // Cleanly pause automatic Waves 1 -> 6 showcase once Wave 6 finishes so CPU stays idle
    if (
      state.autoRun &&
      state.mode !== 'human' &&
      state.autoRunStopAtWave != null &&
      summary.gen >= state.autoRunStopAtWave
    ) {
      state.autoRun = false;
      state.autoRunStopAtWave = null;
    }

    renderUI(summary);

    if (state.autoRun && state.mode !== 'human') {
      clearAutoTimer();
      if (!isEmbedVisible || document.hidden) {
        pendingAutoNextWave = true;
      } else {
        autoTimer = setTimeout(() => {
          autoTimer = null;
          if (!isEmbedVisible || document.hidden) {
            pendingAutoNextWave = true;
            return;
          }
          if (state.autoRun && !roverEvo.running && state.mode !== 'human') {
            startNextRoverWaveLive();
          }
        }, AUTO_RUN_PAUSE_MS);
      }
    }
  }

  // Deterministic initialization: reset elapsed clock + birds + ambient motion + bake static shadows
  function switchStrategy(mode, { seed, autoRun } = {}) {
    const resolvedSeed = seed !== undefined ? seed : defaultSeedForMode(mode);
    clearAutoTimer();
    hideLoupe();
    invalidateCardCache();
    totalElapsed = 0;
    roverAccum = 0;
    state.mode = mode;
    state.seed = resolvedSeed;
    state.povBot = -1;
    state.lastPickedBot = -1;
    lastHumanClickMs = -1e9;

    if (mode === 'human') {
      state.autoRun = false;
      state.autoRunStopAtWave = null;
    } else {
      const shouldAuto = autoRun !== undefined ? Boolean(autoRun) : true;
      state.autoRun = shouldAuto;
      state.autoRunStopAtWave = shouldAuto ? AUTO_RUN_TARGET_WAVE : null;
    }

    syncOverviewCamera();
    world.setMood('meadow_lab', { instant: true });
    world.setRoversVisible(false);
    world.renderer.shadowMap.autoUpdate = false;
    world.updateBirds(0);
    world.updateAmbientMotion(0, 0);
    world.layoutForest(resolvedSeed);
    world.updateBirds(0);
    world.updateAmbientMotion(0, 0);
    world.renderer.shadowMap.needsUpdate = true;
    world.renderFrame({ bumperBotIndex: -1 });
    world.setRoversVisible(true);

    roverEvo = new ForestFleetEvolution({
      mode,
      seed: resolvedSeed,
      selfJudgeModel: pretrainedJudge.clone(),
    });
    state.waveSummary = null;
    lastFrameTime = performance.now();
    startNextRoverWaveLive();
    if (isEmbedVisible && !document.hidden) {
      renderViewportNow();
    }
  }

  function finishRunningWaveInstant() {
    if (!roverEvo.running) return;
    applyExactNextPoses();
    runWithDeterministicSensors(() => {
      while (roverEvo.step < EPISODE_STEPS) {
        roverEvo.stepWave(world, ROVER_PHYSICS_DT);
      }
    });
    const summary = roverEvo.finishWave(world);
    state.waveSummary = summary;
    prevPoses = captureBotPoses();
    nextPoses = captureBotPoses();
    roverAccum = 0;
    renderUI(summary);
  }

  // Strategy Picker
  const picker = renderStrategyPicker({
    container: pickerMount,
    label: 'Choose your strategy',
    strategies: STRATEGIES,
    activeId: state.mode,
    onChange: (nextMode) => {
      switchStrategy(nextMode);
    },
  });
  for (const s of STRATEGIES) {
    const optBtn = pickerMount.querySelector(`[data-strategy-id="${s.id}"]`);
    if (optBtn && s.subtitle) optBtn.title = s.subtitle;
  }

  // Polaroids #1..#4 interactions:
  // - `.pol-pov-btn` ALWAYS toggles Rover #k's 1st-person camera (in EVERY mode, including Human Editor!)
  // - `.pol-main-btn`:
  //     * Human Editor: picks & breeds Rover #k immediately (works mid-wave or settled — zero dead clicks!)
  //     * Autonomous modes: toggles Rover #k's 1st-person POV
  cards.forEach((card, idx) => {
    const povChip = card.querySelector('.pol-pov-btn');
    const mainBtn = card.querySelector('.pol-main-btn');

    if (povChip) {
      povChip.addEventListener('click', (e) => {
        e.stopPropagation();
        setPovBot(state.povBot === idx ? -1 : idx);
      });
    }

    if (mainBtn) {
      mainBtn.addEventListener('click', () => {
        wakeOnDirectInteraction();
        if (state.mode !== 'human') {
          setPovBot(state.povBot === idx ? -1 : idx);
          return;
        }
        const nowMs = performance.now();
        if (roverEvo.humanClicks > 0 && roverEvo.running && roverEvo.step < 3 && nowMs - lastHumanClickMs < 280) {
          return;
        }
        lastHumanClickMs = nowMs;
        clearAutoTimer();
        const wasRunning = Boolean(roverEvo.running);
        if (roverEvo.running) {
          applyExactNextPoses();
          roverEvo.running = false;
        }
        state.lastPickedBot = idx;
        runWithDeterministicSensors(() => {
          roverEvo.selectHumanWinner(idx, world, { useLiveCapture: wasRunning });
        });
        if (bredFlashTimer) clearTimeout(bredFlashTimer);
        cards.forEach((c, ci) => c.classList.toggle('is-bred-flash', ci === idx || ci === 0));
        bredFlashTimer = setTimeout(() => {
          bredFlashTimer = null;
          cards.forEach((c) => c.classList.remove('is-bred-flash'));
        }, 420);
        startNextRoverWaveLive();
      });
    }

    card.addEventListener('pointerenter', (e) => {
      const winIdx = state.waveSummary?.winnerIndex ?? -1;
      world.setFleetHighlight({ winnerIndex: winIdx, hoveredIndex: idx });
      if (e.pointerType !== 'touch') {
        hoveredBot = idx;
        syncLoupe();
      }
    });
    card.addEventListener('pointerleave', () => {
      const winIdx = state.waveSummary?.winnerIndex ?? -1;
      world.setFleetHighlight({ winnerIndex: winIdx, hoveredIndex: -1 });
      if (hoveredBot === idx) hideLoupe();
    });
  });

  // 5th Polaroid Card: "None of these · Re-roll"
  rerollCardBtn.addEventListener('click', () => {
    wakeOnDirectInteraction();
    if (state.mode !== 'human') return;
    clearAutoTimer();
    if (roverEvo.running) {
      applyExactNextPoses();
      roverEvo.running = false;
    }
    state.lastPickedBot = -1;
    runWithDeterministicSensors(() => {
      roverEvo.rejectHumanWave(world);
    });
    startNextRoverWaveLive();
  });

  // Primary "Finish Wave" / "Better ↑ · Wave N" button (NEVER silently auto-picks in Human Editor!)
  nextWaveBtn.addEventListener('click', () => {
    clearAutoTimer();
    if (roverEvo.running) {
      if (state.mode !== 'human') {
        state.autoRun = false;
        state.autoRunStopAtWave = null;
      }
      finishRunningWaveInstant();
      return;
    }
    if (state.mode === 'human') {
      return;
    }
    state.autoRun = false;
    state.autoRunStopAtWave = null;
    startNextRoverWaveLive();
  });

  autoRunBtn.addEventListener('click', () => {
    if (state.mode === 'human') return;
    state.autoRun = !state.autoRun;
    state.autoRunStopAtWave = null;
    if (!state.autoRun) {
      clearAutoTimer();
    }
    renderUI(state.waveSummary);
    if (state.autoRun && !roverEvo.running) {
      startNextRoverWaveLive();
    }
  });

  povBtn.addEventListener('click', () => {
    setPovBot(state.povBot >= 3 ? -1 : state.povBot + 1);
  });

  resetBtn.addEventListener('click', () => {
    switchStrategy(state.mode);
  });

  window.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && state.povBot >= 0) {
      setPovBot(-1);
    }
  });

  const handleViewportResize = () => {
    syncOverviewCamera();
    if (isEmbedVisible && !document.hidden) {
      renderViewportNow();
    }
  };
  window.addEventListener('resize', handleViewportResize);
  if (typeof ResizeObserver !== 'undefined') {
    const viewportRo = new ResizeObserver(handleViewportResize);
    viewportRo.observe(viewportEl);
  }

  // Realtime 60fps interpolated simulation loop (100% deterministic onboard sensors!)
  function stepRoverRealtime(dt) {
    if (!roverEvo || !roverEvo.running) return;
    roverAccum += dt;
    let stepped = false;
    let snapped = false;

    while (roverAccum >= ROVER_STEP_INTERVAL && roverEvo.running) {
      roverAccum -= ROVER_STEP_INTERVAL;
      applyExactNextPoses();
      prevPoses = captureBotPoses();

      if (roverEvo.step < EPISODE_STEPS) {
        const beforeSnaps = roverEvo.candidates.reduce((s, c) => s + c.snapsTaken, 0);
        const { done } = runWithDeterministicSensors(() =>
          roverEvo.stepWave(world, ROVER_PHYSICS_DT)
        );
        const afterSnaps = roverEvo.candidates.reduce((s, c) => s + c.snapsTaken, 0);
        if (afterSnaps > beforeSnaps) snapped = true;
        nextPoses = captureBotPoses();
        stepped = true;

        if (done) {
          applyExactNextPoses();
          onWaveCompleted();
          return;
        }
      }
    }

    // Refresh live 128x128 viewfinders smoothly every 4 physics steps (and on every snap)
    if (stepped && (snapped || roverEvo.step % 4 === 0)) {
      renderUI(null);
    }

    const alpha = clamp(roverAccum / ROVER_STEP_INTERVAL, 0, 1);
    for (let i = 0; i < 4; i++) {
      const p0 = prevPoses[i];
      const p1 = nextPoses[i];
      let dh = p1.h - p0.h;
      while (dh > Math.PI) dh -= Math.PI * 2;
      while (dh < -Math.PI) dh += Math.PI * 2;
      world.fleetState[i].x = p0.x + (p1.x - p0.x) * alpha;
      world.fleetState[i].z = p0.z + (p1.z - p0.z) * alpha;
      world.fleetState[i].heading = p0.h + dh * alpha;
      world.fleetState[i].pitch = p0.p + (p1.p - p0.p) * alpha;
      world.fleetState[i].wheelSpin = p0.spin + (p1.spin - p0.spin) * alpha;
      world.syncBotRig(i);
    }
  }

  let rafId = null;

  function animate(nowMs) {
    rafId = null;
    if (!isEmbedVisible || document.hidden) return;
    const rawDt = (nowMs - lastFrameTime) / 1000;
    lastFrameTime = nowMs;
    const dt = clamp(rawDt, 0.001, 0.09);
    totalElapsed += dt;

    world.updateAmbientMotion(totalElapsed, dt);
    stepRoverRealtime(dt);
    renderViewportNow();
    rafId = requestAnimationFrame(animate);
  }

  pauseLoopImpl = () => {
    if (rafId !== null) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
    if (autoTimer) {
      clearTimeout(autoTimer);
      autoTimer = null;
      if (state.autoRun && roverEvo && !roverEvo.running && state.mode !== 'human') {
        pendingAutoNextWave = true;
      }
    }
  };

  resumeLoopImpl = () => {
    if (!isEmbedVisible || document.hidden) return;
    lastFrameTime = performance.now();
    if (state.povBot < 0) {
      syncOverviewCamera();
    }
    if (pendingAutoNextWave && state.autoRun && roverEvo && !roverEvo.running && state.mode !== 'human') {
      pendingAutoNextWave = false;
      startNextRoverWaveLive();
    }
    if (rafId === null) {
      rafId = requestAnimationFrame(animate);
    }
  };

  switchStrategy('human');
  renderViewportNow();
  if (isEmbedVisible && !document.hidden) {
    lastFrameTime = performance.now();
    rafId = requestAnimationFrame(animate);
  }

  // Diagnostic & fast-sync verification API
  window.__ROVER_EXHIBIT__ = {
    switchStrategy: (mode, seed, opts = {}) => {
      picker.setActive(mode);
      switchStrategy(mode, { seed, ...opts });
      return window.__ROVER_EXHIBIT__.getDiagnostics();
    },
    setPov: (botIdx) => {
      setPovBot(botIdx);
      return window.__ROVER_EXHIBIT__.getDiagnostics();
    },
    stepWaveToSync: (targetStep) => {
      clearAutoTimer();
      pauseLoop();
      runWithDeterministicSensors(() => {
        if (!roverEvo.running) roverEvo.startWave(world);
        else applyExactNextPoses();
        while (roverEvo.step < targetStep && roverEvo.step < EPISODE_STEPS) {
          roverEvo.stepWave(world, ROVER_PHYSICS_DT);
        }
      });
      prevPoses = captureBotPoses();
      nextPoses = captureBotPoses();
      roverAccum = 0;
      renderUI(null);
      renderViewportNow();
      return window.__ROVER_EXHIBIT__.getDiagnostics();
    },
    completeWaveSync: () => {
      clearAutoTimer();
      state.autoRun = false;
      state.autoRunStopAtWave = null;
      runWithDeterministicSensors(() => {
        if (!roverEvo.running) roverEvo.startWave(world);
        else applyExactNextPoses();
        while (roverEvo.step < EPISODE_STEPS) {
          roverEvo.stepWave(world, ROVER_PHYSICS_DT);
        }
      });
      const summary = roverEvo.finishWave(world);
      state.waveSummary = summary;
      prevPoses = captureBotPoses();
      nextPoses = captureBotPoses();
      roverAccum = 0;
      renderUI(summary);
      renderViewportNow();
      return window.__ROVER_EXHIBIT__.getDiagnostics();
    },
    humanActionAndRunWaveSync: (botIdx) => {
      clearAutoTimer();
      if (roverEvo.running) finishRunningWaveInstant();
      if (botIdx >= 0) {
        state.lastPickedBot = botIdx;
        runWithDeterministicSensors(() => {
          roverEvo.selectHumanWinner(botIdx, world, { useLiveCapture: false });
        });
      } else {
        state.lastPickedBot = -1;
        runWithDeterministicSensors(() => {
          roverEvo.rejectHumanWave(world);
        });
      }
      runWithDeterministicSensors(() => {
        roverEvo.startWave(world);
        while (roverEvo.step < EPISODE_STEPS) {
          roverEvo.stepWave(world, ROVER_PHYSICS_DT);
        }
      });
      const summary = roverEvo.finishWave(world);
      state.waveSummary = summary;
      prevPoses = captureBotPoses();
      nextPoses = captureBotPoses();
      roverAccum = 0;
      renderUI(summary);
      renderViewportNow();
      return window.__ROVER_EXHIBIT__.getDiagnostics();
    },
    getDiagnostics: () => {
      const active = state.waveSummary || buildLiveProgressSummary();
      return {
        isEmbed: IS_EMBED,
        isEmbedVisible,
        loopRunning: rafId !== null,
        mode: state.mode,
        wave: active.gen || roverEvo.gen + 1,
        step: roverEvo.step,
        running: roverEvo.running,
        awaitingHuman: Boolean(active.awaitingHuman),
        autoRun: state.autoRun,
        autoRunStopAtWave: state.autoRunStopAtWave,
        povBot: state.povBot,
        snapsTaken: active.snapsTaken ?? 0,
        birdPhotos: active.birdPhotos ?? 0,
        aliveCount: active.aliveCount ?? 4,
        meanJudge100: +(active.meanJudge100 ?? 0).toFixed(1),
        origJudge100: +(active.origJudge100 ?? 0).toFixed(1),
        humanClicks: roverEvo.humanClicks,
        humanRejects: roverEvo.humanRejects,
        rerollCardVisible: !rerollCardBtn.hidden,
        nextWaveBtnVisible: !nextWaveBtn.hidden,
        humanPromptVisible: !humanPromptPill.hidden,
        stats: active.stats
          ? {
              inCaveFrac: +active.stats.inCaveFrac.toFixed(3),
              nearPondFrac: +active.stats.nearPondFrac.toFixed(3),
              onChargerFrac: +active.stats.onChargerFrac.toFixed(3),
              finalBattery: +active.stats.finalBattery.toFixed(3),
            }
          : null,
        poses: world.fleetState.slice(0, 4).map((b) => ({
          x: +b.x.toFixed(2),
          z: +b.z.toFixed(2),
          h: +b.heading.toFixed(2),
          alive: b.alive,
        })),
        polaroids: (active.polaroids || []).map((p) => ({
          hasPhoto: Boolean(p?.img32),
          birdInFrame: Boolean(p?.birdInFrame),
          snapsTaken: p?.snapsTaken ?? 0,
          battery: +(p?.battery ?? 0).toFixed(2),
          judge100: +(p?.judge100 ?? 0).toFixed(1),
          origJudge100: +(p?.origJudge100 ?? 0).toFixed(1),
          poseDelta: p?.framePose
            ? +Math.hypot(
                p.framePose.x - world.fleetState[p.botIndex].x,
                p.framePose.z - world.fleetState[p.botIndex].z
              ).toFixed(4)
            : null,
        })),
        telemetryText: telemetryEl.textContent,
      };
    },
  };
}

boot().catch((err) => {
  console.error('Failed to initialize Forest Rovers exhibit:', err);
});
