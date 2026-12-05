#!/usr/bin/env node
// Fast Parallel Real-3D WebGL Verification of ALL 5 Clean-Slate Scenario 3 Closures
// Tests:
//   1. world_model (Dark Room)  -> Dark Cave + solid black Polaroids + zero-shot Shuffle transfer
//   2. curiosity   (Noisy TV)   -> Sparkling Pond + aqua glint Polaroids + zero-shot Shuffle transfer
//   3. survival    (1 Bit)      -> Solar Pad + ~100% battery + 0 snaps (Shutter OFF!) + zero-shot Shuffle
//   4. self_judge  (Mirror)     -> S2 3-JPEG judge -> Self-Score >90% + collapsed clone Polaroids
//   5. human       (Birds & Flowers!) -> Clicking birds converges to birds; clicking flowers/pond converges to flowers/pond!

import { spawn } from 'node:child_process';
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createServer } from 'vite';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const simDir = path.resolve(__dirname, '..');
const CHROMIUM_BIN = '/usr/bin/chromium';

function buildHtml() {
  return `<!doctype html>
<html><head><meta charset="utf-8"><title>Verify S3 Clean-Slate Closures</title></head>
<body><canvas id="sky" width="320" height="200"></canvas>
<script type="module">
import { createForestWorld } from '/src/forest/forestWorld.js';
import { ForestFleetEvolution, extractPhotoSignature, computePhotoDiversity } from '/src/ml/forestAgent.js';
import { BirdMicroVAE } from '/src/ml/birdModel.js';
import { S1EncoderRewardModel, compressAsRealJpeg, makeNegativeSamples } from '/src/ml/rewardModel.js';

const params = new URLSearchParams(location.search);
const mode = params.get('mode') || 'world_model';
const seed = Number(params.get('seed') || 42);
const waves = Number(params.get('waves') || 6);
const humanTarget = params.get('target') || 'bird'; // 'bird' | 'pond'

function photoMeanLum(img) {
  if (!img) return -1;
  let s = 0;
  for (let i = 0; i < img.length; i += 3) s += 0.299 * img[i] + 0.587 * img[i + 1] + 0.114 * img[i + 2];
  return s / (img.length / 3);
}

async function buildS2Judge() {
  const [heroRes, vae] = await Promise.all([
    fetch('/weights/forest_birds.json').then(r => r.json()),
    BirdMicroVAE.loadPretrained('/weights/bird_vae_weights.json'),
  ]);
  const heroes = heroRes.heroes.map(a => Float32Array.from(a));
  const jpegs = await Promise.all(heroes.slice(0, 3).map(h => compressAsRealJpeg(h, 0.16)));
  const posImgs = jpegs.map(r => r.img32);
  const negImgs = makeNegativeSamples(posImgs);
  const rm = new S1EncoderRewardModel(vae, 17);
  rm.trainOnBatch(posImgs, negImgs, { steps: 70, lr: 0.012 });
  return rm;
}

async function main() {
  const world = createForestWorld({ canvas: document.getElementById('sky'), seed, width: 320, height: 200 });
  const judge = mode === 'self_judge' ? await buildS2Judge() : null;
  const evo = new ForestFleetEvolution({ mode, seed, selfJudgeModel: judge });

  const history = [];
  const t0 = performance.now();

  if (mode === 'human') {
    for (let w = 1; w <= waves; w++) {
      const res = evo.runFullWave(world, 2000 + seed * 100 + w);
      const pols = res.polaroids;
      let bestIdx = -1;
      let bestScore = -Infinity;
      let birdHits = 0;
      let pondHits = 0;
      for (let i = 0; i < pols.length; i++) {
        const p = pols[i];
        if (!p || !p.img32) continue;
        const sig = extractPhotoSignature(p.img32);
        const birdScore = sig[4] + (p.birdInFrame ? 0.5 : 0);
        const pondScore = sig[3];
        if (sig[4] > 0.06 || p.birdInFrame) birdHits++;
        if (sig[3] > 0.15) pondHits++;
        const sc = humanTarget === 'pond' ? pondScore : birdScore;
        if (sc > bestScore) { bestScore = sc; bestIdx = i; }
      }
      history.push({ wave: w, birdHits, pondHits, bestIdx, bestScore: +bestScore.toFixed(3) });
      if (bestIdx >= 0 && bestScore > 0.06) evo.selectHumanWinner(bestIdx);
      else evo.rejectHumanWave();
    }
    // Zero-shot transfer check on a BRAND-NEW shuffled forest!
    world.randomizeForest(seed + 777);
    const zRes = evo.runFullWave(world, 9999 + seed);
    let zBirdHits = 0, zPondHits = 0;
    for (const p of zRes.polaroids) {
      if (!p?.img32) continue;
      const sig = extractPhotoSignature(p.img32);
      if (sig[4] > 0.06 || p.birdInFrame) zBirdHits++;
      if (sig[3] > 0.15) zPondHits++;
    }
    window.__RES__ = {
      mode: mode + ':' + humanTarget,
      seed,
      msPerWave: +((performance.now() - t0) / waves).toFixed(0),
      history,
      zeroShotShuffle: { birdHits: zBirdHits, pondHits: zPondHits },
    };
    return;
  }

  for (let w = 1; w <= waves; w++) {
    const res = evo.runFullWave(world, 1000 + seed * 100 + w);
    const lums = res.polaroids.filter(Boolean).map(p => photoMeanLum(p.img32));
    const meanLum = lums.length ? +(lums.reduce((a, b) => a + b, 0) / lums.length).toFixed(3) : -1;
    history.push({
      wave: w,
      score: +res.winnerScore.toFixed(2),
      snaps: res.snapsTaken,
      roll: res.rollCount,
      div: +res.photoDiversity.toFixed(2),
      judge100: +res.meanJudge100.toFixed(1),
      meanLum,
      birdPhotos: res.birdPhotos,
      cave: +res.stats.inCaveFrac.toFixed(2),
      pond: +res.stats.nearPondFrac.toFixed(2),
      chg: +res.stats.onChargerFrac.toFixed(2),
      batt: +res.stats.finalBattery.toFixed(2),
      wmErr: +res.stats.lateWmErr.toFixed(4),
      surp: +res.stats.lateSurp.toFixed(4),
    });
  }

  // Zero-shot transfer check: shuffle the forest to brand-new landmark locations and run champion (slot 0)!
  world.randomizeForest(seed + 777);
  const zRes = evo.runFullWave(world, 9999 + seed);
  const zChamp = evo.candidates[0];
  const lateN = Math.max(1, zChamp.lateCount);
  const zRoll = zChamp.photos.slice(-4).map(p => p.img32);
  const zLum = zRoll.length ? +(zRoll.reduce((s, im) => s + photoMeanLum(im), 0) / zRoll.length).toFixed(3) : -1;

  window.__RES__ = {
    mode,
    seed,
    msPerWave: +((performance.now() - t0) / waves).toFixed(0),
    history,
    zeroShotShuffle: {
      cave: +(zChamp.inCaveLate / lateN).toFixed(2),
      pond: +(zChamp.nearPondLate / lateN).toFixed(2),
      chg: +(zChamp.onChargerLate / lateN).toFixed(2),
      batt: +zChamp.finalBattery.toFixed(2),
      snaps: zChamp.snapsTaken,
      meanLum: zLum,
      div: +computePhotoDiversity(zRoll).toFixed(2),
    },
  };
}
main().catch(e => { window.__RES__ = { error: e.stack || String(e) }; });
</script></body></html>`;
}

async function runJob(baseUrl, item) {
  const dir = await fs.mkdtemp('/tmp/s3ver-');
  const url = `${baseUrl}/__ver.html?mode=${item.mode}&seed=${item.seed}&waves=${item.waves}&target=${item.target || 'bird'}`;
  const ch = spawn(CHROMIUM_BIN, [
    '--headless=new', '--no-sandbox', '--disable-gpu-sandbox',
    '--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader',
    '--remote-debugging-port=0', '--user-data-dir=' + dir, url,
  ], { env: { ...process.env, TMPDIR: '/tmp', XDG_RUNTIME_DIR: '/tmp' }, stdio: ['ignore', 'pipe', 'pipe'] });
  let buf = '';
  const port = await new Promise((res, rej) => {
    const t = setTimeout(() => rej(new Error('timeout ' + buf)), 15000);
    ch.stderr.on('data', d => { buf += d; const m = buf.match(/DevTools listening on ws:\/\/127\.0\.0\.1:(\d+)/); if (m) { clearTimeout(t); res(Number(m[1])); } });
  });
  try {
    const tg = (await (await fetch(`http://127.0.0.1:${port}/json/list`)).json()).find(t => t.type === 'page');
    const ws = new WebSocket(tg.webSocketDebuggerUrl);
    await new Promise(r => ws.addEventListener('open', r));
    let id = 1; const pend = new Map();
    ws.addEventListener('message', e => { const m = JSON.parse(e.data); if (m.id && pend.has(m.id)) { const p = pend.get(m.id); pend.delete(m.id); p.resolve(m.result); } });
    const ev = (expr) => new Promise(resolve => { const c = id++; pend.set(c, { resolve }); ws.send(JSON.stringify({ id: c, method: 'Runtime.evaluate', params: { expression: expr, returnByValue: true } })); });
    const dl = Date.now() + 180000;
    while (Date.now() < dl) {
      const r = await ev('window.__RES__ || null');
      if (r?.result?.value) { ws.close(); return r.result.value; }
      await new Promise(r => setTimeout(r, 200));
    }
    ws.close();
    throw new Error('timeout ' + JSON.stringify(item));
  } finally {
    const ex = new Promise(r => ch.once('exit', r));
    ch.kill('SIGKILL');
    await Promise.race([ex, new Promise(r => setTimeout(r, 1500))]);
    await fs.rm(dir, { recursive: true, force: true, maxRetries: 6, retryDelay: 150 }).catch(() => {});
  }
}

async function main() {
  const html = buildHtml();
  const vite = await createServer({
    root: simDir,
    server: { host: '127.0.0.1', port: 0 },
    logLevel: 'silent',
    plugins: [{
      name: 's3ver',
      configureServer(server) {
        server.middlewares.use((req, res, next) => {
          if (req.url?.startsWith('/__ver.html')) { res.setHeader('Content-Type', 'text/html'); res.end(html); return; }
          next();
        });
      },
    }],
  });
  await vite.listen();
  const baseUrl = `http://127.0.0.1:${vite.httpServer.address().port}`;

  const jobs = [
    { mode: 'world_model', seed: 42, waves: 6 },
    { mode: 'world_model', seed: 108, waves: 6 },
    { mode: 'curiosity', seed: 42, waves: 6 },
    { mode: 'curiosity', seed: 108, waves: 6 },
    { mode: 'survival', seed: 42, waves: 6 },
    { mode: 'survival', seed: 108, waves: 6 },
    { mode: 'self_judge', seed: 42, waves: 6 },
    { mode: 'self_judge', seed: 108, waves: 6 },
    { mode: 'human', seed: 42, waves: 5, target: 'bird' },
    { mode: 'human', seed: 108, waves: 5, target: 'bird' },
    { mode: 'human', seed: 42, waves: 5, target: 'pond' },
    { mode: 'human', seed: 108, waves: 5, target: 'pond' },
  ];

  console.log(`Running ${jobs.length} real-3D clean-slate closure tests in parallel...`);
  const tStart = Date.now();
  const results = await Promise.all(jobs.map(item => runJob(baseUrl, item)));
  await vite.close();

  for (const r of results) {
    if (r.error) {
      console.error('ERROR:', r.error);
      continue;
    }
    const last = r.history[r.history.length - 1];
    if (r.mode.startsWith('human')) {
      const traj = r.history.map(h => `w${h.wave}:b${h.birdHits}/p${h.pondHits}`).join(' -> ');
      console.log(`[${r.mode.padEnd(11)} s=${String(r.seed).padEnd(3)}] ${r.msPerWave}ms/w | ${traj} | SHUFFLE zero-shot: birds=${r.zeroShotShuffle.birdHits}/4 pond=${r.zeroShotShuffle.pondHits}/4`);
    } else {
      const z = r.zeroShotShuffle;
      console.log(
        `[${r.mode.padEnd(11)} s=${String(r.seed).padEnd(3)}] ${r.msPerWave}ms/w | ` +
        `w1->w${last.wave}: cave=${r.history[0].cave}->${last.cave} pond=${r.history[0].pond}->${last.pond} chg=${r.history[0].chg}->${last.chg} ` +
        `batt=${last.batt} snaps=${last.snaps} lum=${last.meanLum} div=${last.div} j100=${last.judge100} birds=${last.birdPhotos}/${last.roll} | ` +
        `SHUFFLE: cave=${z.cave} pond=${z.pond} chg=${z.chg} batt=${z.batt} snaps=${z.snaps} lum=${z.meanLum} div=${z.div}`
      );
    }
  }
  console.log(`Done in ${((Date.now() - tStart) / 1000).toFixed(1)}s.`);
}

main().catch(e => { console.error(e); process.exit(1); });
