#!/usr/bin/env node
// Capture a real 3D Forest Robot camera dataset (32x32 supersampled from 64x64)
// across training seeds 1001..1016 and held-out validation seeds 2001..2004
// (strictly disjoint from benchmark/eval seeds 42, 108, 777!).
//
// Usage: TMPDIR=/tmp XDG_RUNTIME_DIR=/tmp node sim/scripts/capture_forest_bird_dataset.mjs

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
<html><head><meta charset="utf-8"><title>Capture Forest Bird Dataset</title></head>
<body>
<canvas id="sky" width="240" height="160"></canvas>
<script type="module">
import { createForestWorld } from '/src/forest/forestWorld.js';
import { mulberry32 } from '/src/ml/forestAgent.js';

const params = new URLSearchParams(location.search);
const seeds = (params.get('seeds') || '1001').split(',').map(Number);
const targetPos = Number(params.get('pos') || 180);
const targetNeg = Number(params.get('neg') || 260);

function countRoyalCobalt(rgb32) {
  let c = 0;
  for (let i = 0; i < rgb32.length; i += 3) {
    const r = rgb32[i], g = rgb32[i + 1], b = rgb32[i + 2];
    if (b > 0.45 && r < 0.25 && g < 0.56 && b - r > 0.40 && b - g > 0.22) c++;
  }
  return c;
}

async function main() {
  const canvas = document.getElementById('sky');
  const world = createForestWorld({ canvas, seed: seeds[0], width: 240, height: 160, robotCamRes: 64 });
  const posImgs = [];
  const negImgs = [];
  const negPondImgs = [];
  const negCaveImgs = [];
  const negSolarImgs = [];

  for (const s of seeds) {
    world.randomizeForest(s);
    const rng = mulberry32(s * 7919 + 13);
    let ep = 0;
    const posPerSeed = Math.ceil(targetPos / seeds.length);
    const negPerSeed = Math.ceil(targetNeg / seeds.length);
    let seedPos = 0;
    let seedNeg = 0;

    while ((seedPos < posPerSeed || seedNeg < negPerSeed) && ep < 28) {
      ep++;
      world.resetRobot(s * 97 + ep * 31);
      let turnBias = (rng() - 0.5) * 1.4;
      let pitchBias = (rng() - 0.45) * 0.65;
      for (let t = 0; t < 55; t++) {
        if (t % 12 === 0) {
          turnBias = (rng() - 0.5) * 1.6;
          pitchBias = (rng() - 0.45) * 0.75;
        }
        const obs = world.stepRobot({
          turn: Math.max(-1, Math.min(1, turnBias + (rng() - 0.5) * 0.5)),
          throttle: rng() > 0.25 ? 0.55 + rng() * 0.45 : 0,
          pitch: Math.max(-1, Math.min(1, pitchBias)),
          snap: false,
        });
        if (!obs.alive) break;
        const rgb = obs.rgb32;
        if (!rgb) continue;
        const cob = countRoyalCobalt(rgb);
        const tel = obs.telemetry || {};

        // Clean positive: real bird in camera frustum AND visibly rendered (>= 4 royal-cobalt pixels)
        if (tel.birdInFrame && cob >= 4 && seedPos < posPerSeed && posImgs.length < targetPos) {
          // Sample at most every 2 steps so consecutive frames aren't near-duplicates
          if (t % 2 === 0) {
            posImgs.push(Array.from(rgb, v => Math.round(v * 255)));
            seedPos++;
          }
        } else if (!tel.birdInFrame && cob === 0 && seedNeg < negPerSeed && negImgs.length < targetNeg) {
          // Diverse real forest negatives (meadow, sky, trees, pond, cave, solar pad)
          const wantHard = (tel.nearPond || tel.inCave || tel.onCharger) && rng() < 0.55;
          const wantGen = t % 4 === 0 && rng() < 0.45;
          if (wantHard || wantGen) {
            const arr = Array.from(rgb, v => Math.round(v * 255));
            negImgs.push(arr);
            if (tel.nearPond) negPondImgs.push(1);
            if (tel.inCave) negCaveImgs.push(1);
            if (tel.onCharger) negSolarImgs.push(1);
            seedNeg++;
          }
        }
        if (seedPos >= posPerSeed && seedNeg >= negPerSeed) break;
      }
    }
  }

  window.__DATA__ = {
    posCount: posImgs.length,
    negCount: negImgs.length,
    hardCounts: { pond: negPondImgs.length, cave: negCaveImgs.length, solar: negSolarImgs.length },
    posImgs,
    negImgs,
  };
}
main().catch(e => { window.__DATA__ = { error: e.stack || String(e) }; });
</script></body></html>`;
}

async function runWorker(baseUrl, seeds, pos, neg) {
  const dir = await fs.mkdtemp('/tmp/cap-bird-');
  const url = `${baseUrl}/__cap.html?seeds=${seeds.join(',')}&pos=${pos}&neg=${neg}`;
  const ch = spawn(CHROMIUM_BIN, [
    '--headless=new', '--no-sandbox', '--disable-gpu-sandbox',
    '--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader',
    '--remote-debugging-port=0', '--user-data-dir=' + dir, url,
  ], { env: { ...process.env, TMPDIR: '/tmp', XDG_RUNTIME_DIR: '/tmp' }, stdio: ['ignore', 'pipe', 'pipe'] });

  let buf = '';
  const port = await new Promise((res, rej) => {
    const t = setTimeout(() => rej(new Error('timeout ' + buf)), 15000);
    ch.stderr.on('data', d => {
      buf += d;
      const m = buf.match(/DevTools listening on ws:\/\/127\.0\.0\.1:(\d+)/);
      if (m) { clearTimeout(t); res(Number(m[1])); }
    });
  });

  try {
    const tg = (await (await fetch(`http://127.0.0.1:${port}/json/list`)).json()).find(t => t.type === 'page');
    const ws = new WebSocket(tg.webSocketDebuggerUrl);
    await new Promise(r => ws.addEventListener('open', r));
    let id = 1;
    const pend = new Map();
    ws.addEventListener('message', e => {
      const m = JSON.parse(e.data);
      if (m.id && pend.has(m.id)) {
        const p = pend.get(m.id);
        pend.delete(m.id);
        p.resolve(m.result);
      }
    });
    const ev = (expression) => new Promise(resolve => {
      const c = id++;
      pend.set(c, { resolve });
      ws.send(JSON.stringify({ id: c, method: 'Runtime.evaluate', params: { expression, returnByValue: true } }));
    });
    const dl = Date.now() + 180000;
    while (Date.now() < dl) {
      const r = await ev('window.__DATA__ ? { done: true, error: window.__DATA__.error || null, posCount: window.__DATA__.posCount, negCount: window.__DATA__.negCount } : null');
      const st = r?.result?.value;
      if (st?.done) {
        if (st.error) throw new Error(st.error);
        const full = await ev('window.__DATA__');
        ws.close();
        return full.result.value;
      }
      await new Promise(r => setTimeout(r, 300));
    }
    ws.close();
    throw new Error('timeout capturing dataset');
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
      name: 'cap',
      configureServer(server) {
        server.middlewares.use((req, res, next) => {
          if (req.url?.startsWith('/__cap.html')) {
            res.setHeader('Content-Type', 'text/html');
            res.end(html);
            return;
          }
          next();
        });
      },
    }],
  });
  await vite.listen();
  const baseUrl = `http://127.0.0.1:${vite.httpServer.address().port}`;

  const t0 = Date.now();
  // 4 parallel train workers (seeds 1001..1016) + 1 val worker (seeds 2001..2004)
  const jobs = [
    { split: 'train', seeds: [1001, 1002, 1003, 1004], pos: 350, neg: 500 },
    { split: 'train', seeds: [1005, 1006, 1007, 1008], pos: 350, neg: 500 },
    { split: 'train', seeds: [1009, 1010, 1011, 1012], pos: 350, neg: 500 },
    { split: 'train', seeds: [1013, 1014, 1015, 1016], pos: 350, neg: 500 },
    { split: 'val',   seeds: [2001, 2002, 2003, 2004], pos: 260, neg: 400 },
  ];

  console.log('Capturing real 3D forest bird dataset across 20 seeds (5 workers)...');
  const results = await Promise.all(jobs.map(j => runWorker(baseUrl, j.seeds, j.pos, j.neg).then(r => ({ ...r, split: j.split }))));
  await vite.close();

  const trainPos = [];
  const trainNeg = [];
  const valPos = [];
  const valNeg = [];
  for (const r of results) {
    console.log(`  [${r.split}] pos=${r.posCount} neg=${r.negCount} hard=${JSON.stringify(r.hardCounts)}`);
    if (r.split === 'train') {
      trainPos.push(...r.posImgs);
      trainNeg.push(...r.negImgs);
    } else {
      valPos.push(...r.posImgs);
      valNeg.push(...r.negImgs);
    }
  }

  // Write compact binary uint8 file + JSON metadata in /tmp
  const writeBin = async (file, imgs) => {
    const buf = Buffer.allocUnsafe(imgs.length * 3072);
    for (let i = 0; i < imgs.length; i++) {
      const arr = imgs[i];
      const off = i * 3072;
      for (let k = 0; k < 3072; k++) buf[off + k] = arr[k];
    }
    await fs.writeFile(file, buf);
  };

  await Promise.all([
    writeBin('/tmp/forest_train_pos.u8', trainPos),
    writeBin('/tmp/forest_train_neg.u8', trainNeg),
    writeBin('/tmp/forest_val_pos.u8', valPos),
    writeBin('/tmp/forest_val_neg.u8', valNeg),
  ]);
  await fs.writeFile('/tmp/forest_dataset_meta.json', JSON.stringify({
    trainPos: trainPos.length,
    trainNeg: trainNeg.length,
    valPos: valPos.length,
    valNeg: valNeg.length,
    imgSize: 32,
    channels: 3,
    trainSeeds: '1001..1016',
    valSeeds: '2001..2004',
  }, null, 2));

  console.log(`Captured dataset in ${((Date.now() - t0) / 1000).toFixed(1)}s: train=${trainPos.length}+ / ${trainNeg.length}-, val=${valPos.length}+ / ${valNeg.length}-`);
}

main().catch(err => {
  console.error(err);
  process.exit(1);
});
