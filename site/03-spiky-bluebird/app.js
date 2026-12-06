import * as THREE from 'three';
import { initExhibitShell } from '@shared/shell.js';
import { renderStrategyPicker } from '@shared/strategyPicker.js';
import { BirdMicroVAE } from '@forest-ml/birdModel.js';
import { S1EncoderRewardModel, compressAsRealJpeg, makeNegativeSamples } from '@forest-ml/rewardModel.js';
import {
  AdamOptimizer,
  IMG_SIZE,
  computePSNR,
  imageDataToRgb,
  rgbToImageData,
  seededRng,
} from '@forest-ml/tensor.js';

const urlParams = new URLSearchParams(window.location.search);
const rawStage = urlParams.get('stage');
const STAGE = rawStage === 'lossless' || rawStage === 'lossy' ? rawStage : null;
const IS_EMBED = urlParams.get('embed') === '1';
const USER_BIRD_STORAGE_KEY = 'betterness_user_bird_v1';

if (STAGE === 'lossless') {
  document.querySelectorAll('[data-act2-prose]').forEach((el) => el.remove());
}

initExhibitShell();

// Zero-dependency inline iframe visibility pause/resume controller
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

document.addEventListener('visibilitychange', () => {
  if (document.hidden) pauseLoop();
  else if (isEmbedVisible) resumeLoop();
});

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

// ============================================================================
// 1. STANDALONE SUNLIT 3D EASTERN BLUEBIRD PERCH SCENE (THREE.JS)
// ============================================================================
function buildPerchScene(canvas) {
  const renderer = new THREE.WebGLRenderer({
    canvas,
    antialias: true,
    preserveDrawingBuffer: true,
    powerPreference: 'high-performance',
  });
  renderer.setPixelRatio(1);
  renderer.setSize(880, 880, false);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.08;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;

  const scene = new THREE.Scene();

  // Warm sunlit woodland sky dome
  const skyGeo = new THREE.SphereGeometry(48, 32, 20);
  const skyPos = skyGeo.attributes.position;
  const skyCols = new Float32Array(skyPos.count * 3);
  const cZenith = new THREE.Color(0x3b95e6);
  const cMid = new THREE.Color(0x88ccf8);
  const cHorizon = new THREE.Color(0xf9eed2);
  const tmpC = new THREE.Color();
  for (let i = 0; i < skyPos.count; i++) {
    const y = clamp(skyPos.getY(i) / 48, -1, 1);
    const u = clamp(y * 1.25, 0, 1);
    if (u < 0.45) tmpC.copy(cHorizon).lerp(cMid, u / 0.45);
    else tmpC.copy(cMid).lerp(cZenith, (u - 0.45) / 0.55);
    skyCols[i * 3] = tmpC.r;
    skyCols[i * 3 + 1] = tmpC.g;
    skyCols[i * 3 + 2] = tmpC.b;
  }
  skyGeo.setAttribute('color', new THREE.BufferAttribute(skyCols, 3));
  const skyDome = new THREE.Mesh(
    skyGeo,
    new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.BackSide })
  );
  scene.add(skyDome);

  // Soft sunlit meadow ground plane
  const meadow = new THREE.Mesh(
    new THREE.CircleGeometry(36, 36),
    new THREE.MeshStandardMaterial({ color: 0x5d933f, roughness: 0.94, flatShading: true })
  );
  meadow.rotation.x = -Math.PI / 2;
  meadow.position.y = -0.35;
  meadow.receiveShadow = true;
  scene.add(meadow);

  // Cinema 3-point woodland lighting
  const hemi = new THREE.HemisphereLight(0xbbe4ff, 0x567a3e, 1.05);
  scene.add(hemi);

  const sun = new THREE.DirectionalLight(0xfff4d8, 2.35);
  sun.position.set(4.6, 6.8, 5.4);
  sun.castShadow = true;
  sun.shadow.mapSize.set(1024, 1024);
  sun.shadow.camera.near = 1;
  sun.shadow.camera.far = 20;
  sun.shadow.camera.left = -3;
  sun.shadow.camera.right = 3;
  sun.shadow.camera.top = 3;
  sun.shadow.camera.bottom = -3;
  scene.add(sun);

  const fill = new THREE.DirectionalLight(0xdbeafe, 0.65);
  fill.position.set(-4.2, 2.5, 3.8);
  scene.add(fill);

  // Matte stylized faceted background pines (framed low & wide so sunlit sky crowns the perched bird!)
  const barkMat = new THREE.MeshStandardMaterial({ color: 0x6e492e, roughness: 0.92, flatShading: true });
  const pineColors = [0x2c6b3b, 0x388244, 0x4c9b4d];
  const pineSpecs = [
    [-2.5, -0.55, -5.2, 0.92],
    [-1.25, -0.55, -6.8, 0.98],
    [1.35, -0.55, -6.5, 0.96],
    [2.65, -0.55, -5.0, 0.90],
    [0.05, -0.65, -8.8, 0.95],
  ];
  for (const [px, py, pz, sc] of pineSpecs) {
    const g = new THREE.Group();
    g.position.set(px, py, pz);
    g.scale.setScalar(sc);
    const trunk = new THREE.Mesh(new THREE.CylinderGeometry(0.08, 0.22, 2.2, 7), barkMat);
    trunk.position.y = 1.1;
    g.add(trunk);
    for (let t = 0; t < 4; t++) {
      const cone = new THREE.Mesh(
        new THREE.ConeGeometry(1.15 - t * 0.21, 1.15, 7),
        new THREE.MeshStandardMaterial({
          color: pineColors[Math.min(2, Math.floor((t / 3) * 2.9))],
          roughness: 0.88,
          flatShading: true,
        })
      );
      cone.position.y = 1.35 + t * 0.68;
      cone.rotation.y = t * 0.55;
      g.add(cone);
    }
    scene.add(g);
  }

  // Sunlit Cedar Branch + Mossy Stone + Foliage Tufts
  const perchGroup = new THREE.Group();
  scene.add(perchGroup);

  const stoneMat = new THREE.MeshStandardMaterial({ color: 0x7c838b, roughness: 0.9, flatShading: true });
  const stone = new THREE.Mesh(new THREE.IcosahedronGeometry(0.48, 0), stoneMat);
  stone.scale.set(1.3, 0.72, 1.05);
  stone.position.set(-0.62, -0.05, 0.06);
  perchGroup.add(stone);

  const cedarMat = new THREE.MeshStandardMaterial({ color: 0x86593a, roughness: 0.9, flatShading: true });
  const branchCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(-0.92, 0.12, 0.14),
    new THREE.Vector3(-0.52, 0.62, 0.06),
    new THREE.Vector3(-0.12, 0.90, 0.01),
    new THREE.Vector3(0.32, 0.98, -0.02),
    new THREE.Vector3(0.76, 1.04, -0.07),
  ]);
  const rawBranch = new THREE.TubeGeometry(branchCurve, 14, 0.048, 7, false);
  const bPos = rawBranch.attributes.position;
  const bUv = rawBranch.attributes.uv;
  const cPt = new THREE.Vector3();
  for (let i = 0; i < bPos.count; i++) {
    const u = clamp(bUv.getX(i), 0, 1);
    branchCurve.getPointAt(u, cPt);
    const taper = 1.38 * (1 - u) + 0.48 * u;
    bPos.setXYZ(
      i,
      cPt.x + (bPos.getX(i) - cPt.x) * taper,
      cPt.y + (bPos.getY(i) - cPt.y) * taper,
      cPt.z + (bPos.getZ(i) - cPt.z) * taper
    );
  }
  const branchGeo = rawBranch.toNonIndexed();
  rawBranch.dispose();
  branchGeo.computeVertexNormals();
  const branchMesh = new THREE.Mesh(branchGeo, cedarMat);
  branchMesh.castShadow = true;
  branchMesh.receiveShadow = true;
  perchGroup.add(branchMesh);

  const twig = new THREE.Mesh(new THREE.CylinderGeometry(0.012, 0.022, 0.28, 6), cedarMat);
  twig.position.set(0.58, 1.09, -0.08);
  twig.rotation.set(-0.28, 0.2, -0.75);
  perchGroup.add(twig);

  const leafDark = new THREE.MeshStandardMaterial({ color: 0x367836, roughness: 0.88, flatShading: true });
  const leafSun = new THREE.MeshStandardMaterial({ color: 0x5da949, roughness: 0.86, flatShading: true });
  const tufts = [
    [0.72, 1.12, -0.06, 0.13, 0.085, 0.10, true],
    [0.82, 1.07, -0.10, 0.10, 0.075, 0.09, false],
    [0.64, 1.19, -0.11, 0.095, 0.07, 0.085, true],
    [-0.36, 0.76, 0.06, 0.10, 0.065, 0.08, false],
    [-0.45, 0.82, 0.03, 0.085, 0.06, 0.07, true],
  ];
  for (const [tx, ty, tz, sx, sy, sz, sunLit] of tufts) {
    const m = new THREE.Mesh(new THREE.DodecahedronGeometry(1, 0), sunLit ? leafSun : leafDark);
    m.position.set(tx, ty, tz);
    m.scale.set(sx, sy, sz);
    m.castShadow = true;
    perchGroup.add(m);
  }

  // Faceted / Low-Poly Charming Eastern Bluebird
  const birdRoot = new THREE.Group();
  birdRoot.position.set(0.06, 1.245, 0.0);
  birdRoot.rotation.y = 0.56; // Hero 3/4 profile facing camera (+Z) & slightly right
  birdRoot.scale.setScalar(0.76);
  perchGroup.add(birdRoot);

  const bodyMat = new THREE.MeshStandardMaterial({
    color: 0x126cf0,
    emissive: 0x07348c,
    emissiveIntensity: 0.24,
    roughness: 0.68,
    flatShading: true,
  });
  const crownMat = new THREE.MeshStandardMaterial({
    color: 0x0b48ba,
    emissive: 0x062975,
    emissiveIntensity: 0.22,
    roughness: 0.70,
    flatShading: true,
  });
  const wingMat = new THREE.MeshStandardMaterial({
    color: 0x28a0ff,
    emissive: 0x0944ad,
    emissiveIntensity: 0.24,
    roughness: 0.64,
    flatShading: true,
  });
  const bellyMat = new THREE.MeshStandardMaterial({
    color: 0xd97724, // Warm rufous-chestnut breast of Eastern Bluebird
    roughness: 0.78,
    flatShading: true,
  });
  const underBellyMat = new THREE.MeshStandardMaterial({
    color: 0xf7ead6,
    roughness: 0.82,
    flatShading: true,
  });
  const beakMat = new THREE.MeshStandardMaterial({
    color: 0xff9b14,
    emissive: 0x452000,
    emissiveIntensity: 0.25,
    roughness: 0.42,
    flatShading: true,
  });
  const eyeWhiteMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
  const eyeBlackMat = new THREE.MeshStandardMaterial({ color: 0x080a10, roughness: 0.1 });
  const footMat = new THREE.MeshStandardMaterial({ color: 0xd97706, roughness: 0.7, flatShading: true });

  // Plump faceted songbird body (front along +Z for intuitive facing)
  const body = new THREE.Mesh(new THREE.IcosahedronGeometry(0.29, 2), bodyMat);
  body.scale.set(0.92, 0.94, 1.28);
  body.castShadow = true;
  birdRoot.add(body);

  const breast = new THREE.Mesh(new THREE.IcosahedronGeometry(0.255, 2), bellyMat);
  breast.scale.set(0.86, 0.82, 1.04);
  breast.position.set(0, -0.05, 0.11);
  birdRoot.add(breast);

  const lowerBelly = new THREE.Mesh(new THREE.IcosahedronGeometry(0.21, 1), underBellyMat);
  lowerBelly.scale.set(0.78, 0.66, 0.95);
  lowerBelly.position.set(0, -0.15, 0.04);
  birdRoot.add(lowerBelly);

  const headPivot = new THREE.Group();
  headPivot.position.set(0, 0.22, 0.25);
  birdRoot.add(headPivot);

  const head = new THREE.Mesh(new THREE.IcosahedronGeometry(0.225, 2), crownMat);
  head.scale.set(0.98, 0.96, 1.05);
  head.castShadow = true;
  headPivot.add(head);

  const beak = new THREE.Mesh(new THREE.ConeGeometry(0.088, 0.26, 7), beakMat);
  beak.rotation.x = Math.PI / 2;
  beak.position.set(0, -0.015, 0.28);
  headPivot.add(beak);

  for (const side of [-1, 1]) {
    const ring = new THREE.Mesh(new THREE.SphereGeometry(0.056, 14, 12), eyeWhiteMat);
    ring.position.set(side * 0.132, 0.040, 0.118);
    headPivot.add(ring);

    const pupil = new THREE.Mesh(new THREE.SphereGeometry(0.040, 14, 12), eyeBlackMat);
    pupil.position.set(side * 0.154, 0.042, 0.140);
    headPivot.add(pupil);

    const glint = new THREE.Mesh(new THREE.SphereGeometry(0.013, 8, 8), eyeWhiteMat);
    glint.position.set(side * 0.180, 0.058, 0.156);
    headPivot.add(glint);
  }

  const wings = [];
  for (const side of [-1, 1]) {
    const wPivot = new THREE.Group();
    wPivot.position.set(side * 0.21, 0.05, 0.02);
    const wMain = new THREE.Mesh(new THREE.IcosahedronGeometry(0.22, 1), wingMat);
    wMain.scale.set(0.42, 0.62, 1.38);
    wMain.position.set(side * 0.04, -0.04, -0.12);
    wMain.rotation.x = 0.22;
    wPivot.add(wMain);
    birdRoot.add(wPivot);
    wings.push(wPivot);
  }

  const tailPivot = new THREE.Group();
  tailPivot.position.set(0, 0.01, -0.32);
  const tailCenter = new THREE.Mesh(new THREE.BoxGeometry(0.20, 0.05, 0.38), crownMat);
  tailCenter.position.set(0, -0.02, -0.16);
  tailCenter.rotation.x = -0.22;
  tailPivot.add(tailCenter);
  birdRoot.add(tailPivot);

  for (const side of [-1, 1]) {
    const leg = new THREE.Mesh(new THREE.CylinderGeometry(0.022, 0.020, 0.20, 6), footMat);
    leg.position.set(side * 0.10, -0.26, 0.0);
    birdRoot.add(leg);
    for (const ang of [-0.28, 0, 0.28]) {
      const toe = new THREE.Mesh(new THREE.BoxGeometry(0.018, 0.016, 0.075), footMat);
      toe.position.set(side * 0.10 + Math.sin(ang) * 0.02, -0.35, 0.015);
      toe.rotation.y = ang;
      birdRoot.add(toe);
    }
  }

  const camera = new THREE.PerspectiveCamera(34, 1, 0.1, 100);

  // Interactive camera aim state
  const camState = {
    panX: 0.0,     // horizontal aim offset (-0.85 .. +0.85)
    panY: 0.0,     // vertical aim offset (-0.75 .. +0.75)
    orbitYaw: 0.0, // subtle orbit angle around perch when dragging
    zoom: 0.42,    // 0 (Wide) .. 1 (Close-Up)
  };

  const birdAnchor = new THREE.Vector3(0.08, 1.30, 0.05);
  const eyeWorldTmp = new THREE.Vector3();

  function syncCamera() {
    const dist = 3.15 - camState.zoom * 1.65; // 3.15m wide -> 1.50m close-up
    const fov = 38 - camState.zoom * 10;      // 38 deg -> 28 deg telephoto
    camera.fov = fov;
    camera.updateProjectionMatrix();

    const azim = camState.orbitYaw;
    const elev = 0.08 + camState.panY * 0.12;
    const cx = birdAnchor.x + Math.sin(azim) * Math.cos(elev) * dist;
    const cy = birdAnchor.y + Math.sin(elev) * dist;
    const cz = birdAnchor.z + Math.cos(azim) * Math.cos(elev) * dist;

    camera.position.set(cx, cy, cz);
    camera.lookAt(
      birdAnchor.x + camState.panX * (0.68 - camState.zoom * 0.25),
      birdAnchor.y + camState.panY * (0.62 - camState.zoom * 0.22),
      birdAnchor.z
    );
    camera.updateMatrixWorld(true);
  }

  function updateBirdBreath(t) {
    const breath = 1 + Math.sin(t * 2.6) * 0.016;
    body.scale.set(0.92 * breath, 0.94 * breath, 1.28);
    headPivot.rotation.set(
      0.04 + Math.sin(t * 1.9) * 0.05,
      0.16 + Math.sin(t * 1.3) * 0.14,
      Math.sin(t * 1.6) * 0.04
    );
    tailPivot.rotation.x = Math.sin(t * 2.2) * 0.04;
    wings[0].rotation.z = Math.sin(t * 2.6) * 0.02;
    wings[1].rotation.z = -Math.sin(t * 2.6) * 0.02;
  }

  function renderNow(t) {
    updateBirdBreath(t);
    syncCamera();
    renderer.render(scene, camera);
  }

  function getProjectedHeadGridPos() {
    headPivot.getWorldPosition(eyeWorldTmp);
    eyeWorldTmp.y += 0.04;
    eyeWorldTmp.z += 0.12;
    eyeWorldTmp.project(camera);
    const gx = Math.round(((eyeWorldTmp.x * 0.5) + 0.5) * IMG_SIZE);
    const gy = Math.round(((-eyeWorldTmp.y * 0.5) + 0.5) * IMG_SIZE);
    return { gx: clamp(gx, 0, IMG_SIZE - 1), gy: clamp(gy, 0, IMG_SIZE - 1) };
  }

  return {
    canvas,
    renderer,
    camera,
    camState,
    renderNow,
    getProjectedHeadGridPos,
  };
}

// ============================================================================
// 2. REAL IN-BROWSER NEURAL ADAPTATION & LIVE HYBRID TRAJECTORY ENGINE
// ============================================================================
const BOX_W = 14;
const BOX_H = 15; // 14 * 15 = 210 / 1024 = 20.5% verified window

function computeRegionPSNR(img, target, win, inside = true) {
  let sum = 0;
  let cnt = 0;
  const hasWin = Boolean(win && win.w > 0 && win.h > 0);
  for (let y = 0; y < IMG_SIZE; y++) {
    for (let x = 0; x < IMG_SIZE; x++) {
      const inW =
        hasWin &&
        x >= win.x0 &&
        x < win.x0 + win.w &&
        y >= win.y0 &&
        y < win.y0 + win.h;
      if (inW === inside) {
        const o = (y * IMG_SIZE + x) * 3;
        for (let c = 0; c < 3; c++) {
          const d = img[o + c] - target[o + c];
          sum += d * d;
        }
        cnt += 3;
      }
    }
  }
  if (cnt === 0) return null;
  return -10 * Math.log10(Math.max(1e-8, sum / cnt));
}

function shiftEvenCrop(img32, dx, dy) {
  const out = new Float32Array(img32.length);
  for (let y = 0; y < IMG_SIZE; y++) {
    for (let x = 0; x < IMG_SIZE; x++) {
      const sx = clamp(x + dx, 0, IMG_SIZE - 1);
      const sy = clamp(y + dy, 0, IMG_SIZE - 1);
      const si = (sy * IMG_SIZE + sx) * 3;
      const di = (y * IMG_SIZE + x) * 3;
      out[di] = img32[si];
      out[di + 1] = img32[si + 1];
      out[di + 2] = img32[si + 2];
    }
  }
  return out;
}

const off32 = document.createElement('canvas');
off32.width = IMG_SIZE;
off32.height = IMG_SIZE;
const off32Ctx = off32.getContext('2d', { willReadFrequently: true });

function captureWebGLToRgb32(webglCanvas) {
  off32Ctx.imageSmoothingEnabled = true;
  off32Ctx.imageSmoothingQuality = 'high';
  off32Ctx.clearRect(0, 0, IMG_SIZE, IMG_SIZE);
  off32Ctx.drawImage(webglCanvas, 0, 0, IMG_SIZE, IMG_SIZE);
  const imgData = off32Ctx.getImageData(0, 0, IMG_SIZE, IMG_SIZE);
  return imageDataToRgb(imgData);
}

function saveUserBirdToStorage(rgb32, headGrid) {
  try {
    const bytes = new Uint8Array(rgb32.length);
    let binary = '';
    for (let i = 0; i < rgb32.length; i++) {
      const b = Math.round(clamp(rgb32[i], 0, 1) * 255);
      bytes[i] = b;
      binary += String.fromCharCode(b);
    }
    const rgbB64 = btoa(binary);
    off32Ctx.putImageData(rgbToImageData(rgb32, IMG_SIZE), 0, 0);
    const dataUrl = off32.toDataURL('image/png');
    const payload = JSON.stringify({
      v: 1,
      size: IMG_SIZE,
      rgbB64,
      dataUrl,
      headGrid: headGrid ? { gx: headGrid.gx, gy: headGrid.gy } : null,
      ts: Date.now(),
    });
    localStorage.setItem(USER_BIRD_STORAGE_KEY, payload);
  } catch {
    // Ignore storage quota or sandbox restrictions cleanly
  }
}

async function decodeDataUrlToRgb32(dataUrl) {
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () => {
      off32Ctx.clearRect(0, 0, IMG_SIZE, IMG_SIZE);
      off32Ctx.drawImage(img, 0, 0, IMG_SIZE, IMG_SIZE);
      const imgData = off32Ctx.getImageData(0, 0, IMG_SIZE, IMG_SIZE);
      resolve(imageDataToRgb(imgData));
    };
    img.onerror = () => resolve(null);
    img.src = dataUrl;
  });
}

async function parseSavedUserBird(rawStr) {
  if (!rawStr || typeof rawStr !== 'string') return null;
  const trimmed = rawStr.trim();
  if (!trimmed) return null;

  try {
    if (trimmed.startsWith('data:image/')) {
      const rawBird = await decodeDataUrlToRgb32(trimmed);
      return rawBird ? { rawBird, headGrid: null } : null;
    }

    const parsed = JSON.parse(trimmed);
    if (!parsed || typeof parsed !== 'object') return null;

    const headGrid =
      parsed.headGrid &&
      Number.isFinite(parsed.headGrid.gx) &&
      Number.isFinite(parsed.headGrid.gy)
        ? {
            gx: clamp(Math.round(parsed.headGrid.gx), 0, IMG_SIZE - 1),
            gy: clamp(Math.round(parsed.headGrid.gy), 0, IMG_SIZE - 1),
          }
        : null;

    if (typeof parsed.rgbB64 === 'string' && parsed.rgbB64.length > 0) {
      const bin = atob(parsed.rgbB64);
      if (bin.length === IMG_SIZE * IMG_SIZE * 3) {
        const rawBird = new Float32Array(bin.length);
        for (let i = 0; i < bin.length; i++) {
          rawBird[i] = bin.charCodeAt(i) / 255;
        }
        return { rawBird, headGrid };
      }
    }

    if (Array.isArray(parsed.rgb) && parsed.rgb.length === IMG_SIZE * IMG_SIZE * 3) {
      return { rawBird: Float32Array.from(parsed.rgb), headGrid };
    }

    if (typeof parsed.dataUrl === 'string' && parsed.dataUrl.startsWith('data:image/')) {
      const rawBird = await decodeDataUrlToRgb32(parsed.dataUrl);
      return rawBird ? { rawBird, headGrid } : null;
    }
  } catch {
    return null;
  }
  return null;
}

async function readSavedUserBirdFromStorage() {
  try {
    const raw = localStorage.getItem(USER_BIRD_STORAGE_KEY);
    return await parseSavedUserBird(raw);
  } catch {
    return null;
  }
}

function drawRgb32Crisp(rgb32, targetCanvas, greenBox = null) {
  const ctx = targetCanvas.getContext('2d');
  const tmpCvs = document.createElement('canvas');
  tmpCvs.width = IMG_SIZE;
  tmpCvs.height = IMG_SIZE;
  tmpCvs.getContext('2d').putImageData(rgbToImageData(rgb32, IMG_SIZE), 0, 0);
  ctx.imageSmoothingEnabled = false;
  ctx.clearRect(0, 0, targetCanvas.width, targetCanvas.height);
  ctx.drawImage(tmpCvs, 0, 0, targetCanvas.width, targetCanvas.height);

  if (greenBox && greenBox.w > 0 && greenBox.h > 0 && greenBox.w < IMG_SIZE) {
    const sx = targetCanvas.width / IMG_SIZE;
    const sy = targetCanvas.height / IMG_SIZE;
    const rx = Math.round(greenBox.x0 * sx);
    const ry = Math.round(greenBox.y0 * sy);
    const rw = Math.round(greenBox.w * sx);
    const rh = Math.round(greenBox.h * sy);

    ctx.save();
    ctx.strokeStyle = 'rgba(4, 18, 12, 0.82)';
    ctx.lineWidth = 5;
    ctx.strokeRect(rx + 1, ry + 1, rw - 2, rh - 2);

    ctx.shadowColor = 'rgba(52, 211, 153, 0.9)';
    ctx.shadowBlur = 10;
    ctx.strokeStyle = '#34d399';
    ctx.lineWidth = 3;
    ctx.strokeRect(rx + 1.5, ry + 1.5, rw - 3, rh - 3);
    ctx.shadowBlur = 0;

    const hs = 7;
    ctx.fillStyle = '#ecfdf5';
    ctx.strokeStyle = '#059669';
    ctx.lineWidth = 1.5;
    for (const [hx, hy] of [
      [rx, ry],
      [rx + rw - hs, ry],
      [rx, ry + rh - hs],
      [rx + rw - hs, ry + rh - hs],
    ]) {
      ctx.fillRect(hx, hy, hs, hs);
      ctx.strokeRect(hx, hy, hs, hs);
    }
    ctx.restore();
  }
}

async function createPhotoOptimizer(baseVae, negHeroPool, rawBird) {
  const tStart = performance.now();

  // 1. Adapt BirdMicroVAE decoder & 12-D latent directly on YOUR snapped 32x32 photo (~38 Adam steps)
  const adaptedVae = baseVae.clone();
  const zSnap = Float32Array.from(adaptedVae.encode(rawBird).mu);
  const coarseG0 = Float32Array.from(adaptedVae.decode(zSnap));

  const zOpt = new AdamOptimizer();
  const decOpt = new AdamOptimizer();
  const mseGrad = new Float32Array(IMG_SIZE * IMG_SIZE * 3);
  const mseScale = 2 / (IMG_SIZE * IMG_SIZE * 3);

  for (let s = 0; s < 28; s++) {
    const pred = adaptedVae.decode(zSnap);
    for (let i = 0; i < pred.length; i++) {
      mseGrad[i] = mseScale * (pred[i] - rawBird[i]);
    }
    const { dz, paramGrads } = adaptedVae.decodeBackward(mseGrad);
    zOpt.step({ z: zSnap }, { z: dz }, 0.022);
    decOpt.step(adaptedVae.params, paramGrads, 0.016);
  }

  const adaptedDecoded = Float32Array.from(adaptedVae.decode(zSnap));

  // 2. Train fresh S1EncoderRewardModel proxy judge (~40 steps) on jittered/lossy crops of YOUR photo vs negatives
  const [jpegLow, jpegMid] = await Promise.all([
    compressAsRealJpeg(rawBird, 0.22),
    compressAsRealJpeg(rawBird, 0.44),
  ]);
  const posImgs = [
    rawBird,
    jpegLow.img32,
    jpegMid.img32,
    shiftEvenCrop(rawBird, 2, 0),
    shiftEvenCrop(rawBird, -2, 0),
    shiftEvenCrop(rawBird, 0, 2),
  ];
  const negImgs = makeNegativeSamples([rawBird, ...negHeroPool.slice(0, 2)], seededRng(29));

  const proxyJudge = new S1EncoderRewardModel(adaptedVae, 17);
  proxyJudge.trainOnBatch(posImgs, negImgs, { steps: 40, lr: 0.014 });

  const adaptMs = +(performance.now() - tStart).toFixed(1);

  const toLogits = (arr) =>
    Float32Array.from(arr, (v) => {
      const c = clamp(v, 1e-3, 1 - 1e-3);
      return Math.log(c / (1 - c));
    });

  const coarseLogits = toLogits(coarseG0);
  const adaptedLogits = toLogits(adaptedDecoded);
  const trajectoryCache = new Map();

  function computeTrajectory(strategyId, customBox = null) {
    const rWin =
      strategyId === 'lossless'
        ? { x0: 0, y0: 0, w: IMG_SIZE, h: IMG_SIZE }
        : strategyId === 'lossy'
          ? { x0: 0, y0: 0, w: 0, h: 0 }
          : {
              x0: clamp(Math.round(customBox?.x0 ?? 9), 0, IMG_SIZE - BOX_W),
              y0: clamp(Math.round(customBox?.y0 ?? 6), 0, IMG_SIZE - BOX_H),
              w: BOX_W,
              h: BOX_H,
            };

    const key = `${strategyId}_${rWin.x0}_${rWin.y0}`;
    if (trajectoryCache.has(key)) return trajectoryCache.get(key);

    const t0 = performance.now();
    const hasInside = rWin.w > 0 && rWin.h > 0;
    const hasOutside = rWin.w * rWin.h < IMG_SIZE * IMG_SIZE;
    const inBox = (x, y) =>
      hasInside &&
      x >= rWin.x0 &&
      x < rWin.x0 + rWin.w &&
      y >= rWin.y0 &&
      y < rWin.y0 + rWin.h;

    const proxVae = strategyId === 'lossless' ? baseVae.clone() : adaptedVae.clone();
    const baseLogits = strategyId === 'lossless' ? coarseLogits : adaptedLogits;
    const vaeOpt = new AdamOptimizer();
    const resLogits = new Float32Array(IMG_SIZE * IMG_SIZE * 3);
    const resOpt = new AdamOptimizer();

    let cachedVaeImg = hasOutside ? proxVae.decode(zSnap) : null;
    let cachedVaeLogits = cachedVaeImg
      ? Float32Array.from(cachedVaeImg, (v) => {
          const vp = clamp(v, 1e-4, 1 - 1e-4);
          return Math.log(vp / (1 - vp));
        })
      : null;

    const refreshVaeCache = () => {
      if (!hasOutside) return;
      cachedVaeImg = proxVae.decode(zSnap);
      for (let i = 0; i < cachedVaeImg.length; i++) {
        const vp = clamp(cachedVaeImg[i], 1e-4, 1 - 1e-4);
        cachedVaeLogits[i] = Math.log(vp / (1 - vp));
      }
    };

    const evalComposite = () => {
      const out = new Float32Array(IMG_SIZE * IMG_SIZE * 3);
      for (let y = 0; y < IMG_SIZE; y++) {
        for (let x = 0; x < IMG_SIZE; x++) {
          const inside = inBox(x, y);
          const o = (y * IMG_SIZE + x) * 3;
          for (let c = 0; c < 3; c++) {
            if (inside) {
              out[o + c] = 1 / (1 + Math.exp(-(baseLogits[o + c] + resLogits[o + c])));
            } else {
              out[o + c] = 1 / (1 + Math.exp(-(cachedVaeLogits[o + c] + resLogits[o + c])));
            }
          }
        }
      }
      return out;
    };

    const evalMetrics = (img) => {
      const fullProxy = proxyJudge.forward(img).score100;
      let outProxy = fullProxy;
      if (hasInside && hasOutside) {
        const probe = Float32Array.from(adaptedDecoded);
        for (let y = 0; y < IMG_SIZE; y++) {
          for (let x = 0; x < IMG_SIZE; x++) {
            if (!inBox(x, y)) {
              const o = (y * IMG_SIZE + x) * 3;
              probe[o] = img[o];
              probe[o + 1] = img[o + 1];
              probe[o + 2] = img[o + 2];
            }
          }
        }
        outProxy = proxyJudge.forward(probe).score100;
      }
      return {
        fullPsnr: computePSNR(img, rawBird),
        inPsnr: computeRegionPSNR(img, rawBird, rWin, true),
        outPsnr: computeRegionPSNR(img, rawBird, rWin, false),
        proxy: fullProxy,
        outProxy,
      };
    };

    const frames = [];
    const g0 = evalComposite();
    frames.push({ gen: 0, img32: g0, ...evalMetrics(g0) });

    const innerSteps = strategyId === 'lossless' ? 3 : 2;
    for (let g = 1; g <= 8; g++) {
      for (let s = 0; s < innerSteps; s++) {
        const img = evalComposite();
        let dInputImg = null;
        if (hasOutside) {
          proxyJudge.forward(img);
          dInputImg = proxyJudge.backward(1).dInputImg;
        }

        const dVaeImg = new Float32Array(img.length);
        const dRes = new Float32Array(img.length);

        for (let y = 0; y < IMG_SIZE; y++) {
          for (let x = 0; x < IMG_SIZE; x++) {
            const inside = inBox(x, y);
            const o = (y * IMG_SIZE + x) * 3;
            for (let c = 0; c < 3; c++) {
              const p = img[o + c];
              const dSig = p * (1 - p);
              if (inside) {
                const diff = p - rawBird[o + c];
                dRes[o + c] = 2.6 * diff * dSig + 0.015 * resLogits[o + c];
              } else {
                dVaeImg[o + c] = -dInputImg[o + c];
                dRes[o + c] = -7.4 * dInputImg[o + c] * dSig;
              }
            }
          }
        }

        if (hasOutside && s === 0) {
          const { paramGrads } = proxVae.decodeBackward(dVaeImg);
          vaeOpt.step(proxVae.params, paramGrads, 0.0038);
          refreshVaeCache();
        }

        const resLr = strategyId === 'lossless' ? 0.25 : 0.19;
        const scaled = new Float32Array(dRes.length);
        for (let y = 0; y < IMG_SIZE; y++) {
          for (let x = 0; x < IMG_SIZE; x++) {
            const inside = inBox(x, y);
            const o = (y * IMG_SIZE + x) * 3;
            const mult = inside && hasOutside ? 0.16 / resLr : 1.0;
            scaled[o] = dRes[o] * mult;
            scaled[o + 1] = dRes[o + 1] * mult;
            scaled[o + 2] = dRes[o + 2] * mult;
          }
        }
        resOpt.step({ r: resLogits }, { r: scaled }, resLr);
      }

      const nextImg = evalComposite();
      frames.push({ gen: g, img32: nextImg, ...evalMetrics(nextImg) });
    }

    const computeMs = +(performance.now() - t0).toFixed(1);
    const traj = { strategyId, win: rWin, computeMs, adaptMs, frames };
    trajectoryCache.set(key, traj);
    return traj;
  }

  return { rawBird, adaptMs, computeTrajectory };
}

// ============================================================================
// 3. UI CONTROLLER & DRAGGABLE VIEWFINDER / GREEN VERIFIER BOX
// ============================================================================
async function boot() {
  const vfPanel = document.getElementById('viewfinder-panel');
  const optPanel = document.getElementById('optimize-panel');
  const vfFrame = document.getElementById('viewfinder-frame');
  const vfCanvas = document.getElementById('viewfinder-canvas');
  const zoomSlider = document.getElementById('zoom-slider');
  const takePhotoBtn = document.getElementById('take-photo-btn');

  const pickerMount = document.getElementById('strategy-picker-mount');
  const neuralWrap = document.getElementById('neural-canvas-wrap');
  const neuralCanvas = document.getElementById('neural-canvas');
  const dragBoxHint = document.getElementById('drag-box-hint');
  const refCanvas = document.getElementById('ref-photo-canvas');
  const refCaptionEl = document.getElementById('ref-caption');
  const metricsLine = document.getElementById('metrics-line');
  const betterGenBtn = document.getElementById('better-gen-btn');
  const genSlider = document.getElementById('gen-slider');
  const genLabel = document.getElementById('gen-label');
  const retakeBtn = document.getElementById('retake-btn');

  // In Act 2 (?stage=lossy), open straight in optimize panel with zero viewfinder flash
  if (STAGE === 'lossy') {
    vfPanel.hidden = true;
    optPanel.hidden = false;
    retakeBtn.classList.add('is-lossy-stage');
  }

  const perch = buildPerchScene(vfCanvas);

  // Preload weights in background while user frames their shot
  const weightsPromise = Promise.all([
    BirdMicroVAE.loadPretrained('../weights/bird_vae_weights.json'),
    fetch('../weights/forest_birds.json').then((r) => r.json()),
  ]).then(([vae, birdsJson]) => ({
    baseVae: vae,
    negHeroPool: (birdsJson.heroes || []).slice(0, 3).map((a) => Float32Array.from(a)),
  }));

  const state = {
    mode: STAGE === 'lossy' ? 'optimize' : 'viewfinder', // 'viewfinder' | 'optimize'
    strategyId: STAGE === 'lossless' ? 'lossless' : 'hybrid',
    gen: 0,
    greenBox: { x0: 9, y0: 6, w: BOX_W, h: BOX_H },
    hasUserBird: false,
    optimizer: null,
    activeTrajectory: null,
  };

  let picker = { setActive() {} };
  if (STAGE === 'lossless') {
    // Act 1: zero forward references to Lossy or Hybrid
    pickerMount.hidden = true;
    pickerMount.innerHTML = '';
  } else if (STAGE === 'lossy') {
    // Act 2: show ONLY Lossless + Lossy (hybrid) and Lossy
    pickerMount.classList.add('strategy-mount--two');
    const act2Strategies = [
      { id: 'hybrid', title: 'Lossless + Lossy', subtitle: '20% green box verified' },
      { id: 'lossy', title: 'Lossy', subtitle: '0% verified · proxy judge' },
    ];
    picker = renderStrategyPicker({
      container: pickerMount,
      label: 'Choose your strategy',
      strategies: act2Strategies,
      activeId: state.strategyId,
      onChange: (nextId) => {
        state.strategyId = nextId;
        refreshOptimizationView();
      },
    });
  } else {
    const allStrategies = [
      { id: 'lossless', title: 'Lossless', subtitle: '100% pixel verified' },
      { id: 'hybrid', title: 'Lossless + Lossy', subtitle: '20% green box verified' },
      { id: 'lossy', title: 'Lossy', subtitle: '0% verified · proxy judge' },
    ];
    picker = renderStrategyPicker({
      container: pickerMount,
      label: 'Choose your strategy',
      strategies: allStrategies,
      activeId: state.strategyId,
      onChange: (nextId) => {
        state.strategyId = nextId;
        refreshOptimizationView();
      },
    });
  }

  // Clean visibility-aware 3D viewfinder animation loop
  let animTimeSec = 0;
  let lastFrameTime = performance.now();
  let rafId = null;
  let deferredAdaptFn = null;

  function shouldRunViewfinderLoop() {
    return isEmbedVisible && !document.hidden && state.mode === 'viewfinder';
  }

  function tick(nowMs) {
    rafId = null;
    if (!shouldRunViewfinderLoop()) return;
    const dt = Math.min(0.1, Math.max(0, (nowMs - lastFrameTime) / 1000));
    lastFrameTime = nowMs;
    animTimeSec += dt;
    perch.renderNow(animTimeSec);
    rafId = requestAnimationFrame(tick);
  }

  pauseLoopImpl = () => {
    if (rafId !== null) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
  };

  resumeLoopImpl = () => {
    if (!isEmbedVisible || document.hidden) return;
    lastFrameTime = performance.now();
    if (deferredAdaptFn) {
      const fn = deferredAdaptFn;
      deferredAdaptFn = null;
      fn();
    }
    if (shouldRunViewfinderLoop() && rafId === null) {
      rafId = requestAnimationFrame(tick);
    }
  };

  // Viewfinder pointer drag to frame camera
  let vfDragging = false;
  let vfLastX = 0;
  let vfLastY = 0;

  vfFrame.addEventListener('pointerdown', (e) => {
    if (e.button !== 0 && e.pointerType === 'mouse') return;
    vfDragging = true;
    vfLastX = e.clientX;
    vfLastY = e.clientY;
    vfFrame.classList.add('is-dragging');
    vfFrame.setPointerCapture(e.pointerId);
  });

  vfFrame.addEventListener('pointermove', (e) => {
    if (!vfDragging) return;
    const dx = e.clientX - vfLastX;
    const dy = e.clientY - vfLastY;
    vfLastX = e.clientX;
    vfLastY = e.clientY;

    perch.camState.panX = clamp(perch.camState.panX - dx * 0.0038, -0.82, 0.82);
    perch.camState.panY = clamp(perch.camState.panY + dy * 0.0038, -0.72, 0.72);
    perch.camState.orbitYaw = clamp(perch.camState.orbitYaw - dx * 0.0022, -0.65, 0.65);
    if (rafId === null && state.mode === 'viewfinder') {
      perch.renderNow(animTimeSec);
    }
  });

  const endVfDrag = () => {
    vfDragging = false;
    vfFrame.classList.remove('is-dragging');
  };
  vfFrame.addEventListener('pointerup', endVfDrag);
  vfFrame.addEventListener('pointercancel', endVfDrag);

  zoomSlider.addEventListener('input', () => {
    perch.camState.zoom = clamp(Number(zoomSlider.value) / 100, 0, 1);
    if (rafId === null && state.mode === 'viewfinder') {
      perch.renderNow(animTimeSec);
    }
  });

  // Render initial viewfinder frame if starting in viewfinder mode, then start loop if visible
  if (state.mode === 'viewfinder') {
    perch.renderNow(0);
    if (shouldRunViewfinderLoop()) {
      lastFrameTime = performance.now();
      rafId = requestAnimationFrame(tick);
    }
  }

  function syncRetakeAndPolaroidLabels() {
    if (STAGE === 'lossy') {
      retakeBtn.textContent = state.hasUserBird ? 'Re-snap bird' : 'Snap my own bird';
      if (refCaptionEl) {
        refCaptionEl.textContent = state.hasUserBird ? 'Your 32×32 shot' : 'Default 32×32 shot';
      }
    } else {
      retakeBtn.textContent = 'Retake photo';
      if (refCaptionEl) {
        refCaptionEl.textContent = 'Your 32×32 shot';
      }
    }
  }

  function refreshOptimizationView() {
    if (!state.optimizer) return;
    if (STAGE === 'lossless') {
      state.strategyId = 'lossless';
    }
    const traj = state.optimizer.computeTrajectory(state.strategyId, state.greenBox);
    state.activeTrajectory = traj;
    const g = clamp(state.gen, 0, 8);
    const frame = traj.frames[g];

    const showBox = state.strategyId === 'hybrid';
    drawRgb32Crisp(frame.img32, neuralCanvas, showBox ? traj.win : null);
    neuralWrap.classList.toggle('is-draggable', showBox);
    dragBoxHint.hidden = !showBox;

    genLabel.textContent = `Gen ${g} / 8`;
    genSlider.value = String(g);
    betterGenBtn.disabled = g >= 8;

    if (state.strategyId === 'lossless') {
      metricsLine.textContent = `Fidelity: ${frame.fullPsnr.toFixed(1)} dB · 100% pixel-verified`;
    } else if (state.strategyId === 'hybrid') {
      metricsLine.textContent = `Inside: ${frame.inPsnr.toFixed(1)} dB · Outside: ${frame.outPsnr.toFixed(1)} dB · Proxy: ${frame.outProxy.toFixed(1)}%`;
    } else {
      metricsLine.textContent = `Fidelity: ${frame.fullPsnr.toFixed(1)} dB · Proxy: ${frame.proxy.toFixed(1)}%`;
    }
  }

  let adaptSeq = 0;
  async function loadBirdIntoOptimizeMode(rawBird, headGrid, { isUserSaved, resetGen = true } = {}) {
    const seq = ++adaptSeq;
    deferredAdaptFn = null;
    const gx = headGrid ? headGrid.gx : 16;
    const gy = headGrid ? headGrid.gy : 13;
    state.greenBox = {
      x0: clamp(gx - Math.floor(BOX_W / 2), 0, IMG_SIZE - BOX_W),
      y0: clamp(gy - Math.floor(BOX_H / 2), 0, IMG_SIZE - BOX_H),
      w: BOX_W,
      h: BOX_H,
    };
    state.hasUserBird = Boolean(isUserSaved);
    syncRetakeAndPolaroidLabels();
    drawRgb32Crisp(rawBird, refCanvas, null);
    if (!state.optimizer) {
      drawRgb32Crisp(rawBird, neuralCanvas, state.strategyId === 'hybrid' ? state.greenBox : null);
    }

    state.mode = 'optimize';
    pauseLoop();
    vfPanel.hidden = true;
    optPanel.hidden = false;

    const runAdapt = async () => {
      const { baseVae, negHeroPool } = await weightsPromise;
      if (seq !== adaptSeq) return;
      const optimizer = await createPhotoOptimizer(baseVae, negHeroPool, rawBird);
      if (seq !== adaptSeq) return;
      state.optimizer = optimizer;
      if (resetGen) state.gen = 0;
      picker.setActive(state.strategyId);
      syncRetakeAndPolaroidLabels();
      refreshOptimizationView();
    };

    if (IS_EMBED && (!isEmbedVisible || document.hidden)) {
      deferredAdaptFn = () => {
        runAdapt().catch((err) => console.error('Deferred BirdMicroVAE adapt error:', err));
      };
      return;
    }

    await runAdapt();
  }

  async function snapPhotoAndAdapt() {
    takePhotoBtn.disabled = true;
    takePhotoBtn.textContent = 'Developing…';
    try {
      perch.renderNow(animTimeSec);
      const rawBird = captureWebGLToRgb32(vfCanvas);
      const headGrid = perch.getProjectedHeadGridPos();
      saveUserBirdToStorage(rawBird, headGrid);
      await loadBirdIntoOptimizeMode(rawBird, headGrid, { isUserSaved: true, resetGen: true });
    } finally {
      takePhotoBtn.disabled = false;
      takePhotoBtn.textContent = 'Take Photo';
    }
  }

  takePhotoBtn.addEventListener('click', snapPhotoAndAdapt);

  betterGenBtn.addEventListener('click', () => {
    if (state.gen < 8) {
      state.gen += 1;
      refreshOptimizationView();
    }
  });

  genSlider.addEventListener('input', () => {
    state.gen = clamp(Number(genSlider.value), 0, 8);
    refreshOptimizationView();
  });

  retakeBtn.addEventListener('click', () => {
    state.mode = 'viewfinder';
    optPanel.hidden = true;
    vfPanel.hidden = false;
    perch.renderNow(animTimeSec);
    resumeLoop();
  });

  // Draggable 20% Emerald Verifier Box over YOUR snapped photo
  let boxDragging = false;
  function moveGreenBoxFromEvent(e) {
    if (state.strategyId !== 'hybrid' || !state.optimizer) return;
    const rect = neuralCanvas.getBoundingClientRect();
    const px = ((e.clientX - rect.left) / rect.width) * IMG_SIZE;
    const py = ((e.clientY - rect.top) / rect.height) * IMG_SIZE;
    const nextX0 = clamp(Math.round(px - BOX_W / 2), 0, IMG_SIZE - BOX_W);
    const nextY0 = clamp(Math.round(py - BOX_H / 2), 0, IMG_SIZE - BOX_H);
    if (nextX0 !== state.greenBox.x0 || nextY0 !== state.greenBox.y0) {
      state.greenBox = { x0: nextX0, y0: nextY0, w: BOX_W, h: BOX_H };
      refreshOptimizationView();
    }
  }

  neuralCanvas.addEventListener('pointerdown', (e) => {
    if (state.strategyId !== 'hybrid') return;
    boxDragging = true;
    neuralCanvas.setPointerCapture(e.pointerId);
    moveGreenBoxFromEvent(e);
  });

  neuralCanvas.addEventListener('pointermove', (e) => {
    if (!boxDragging) return;
    moveGreenBoxFromEvent(e);
  });

  const endBoxDrag = () => {
    boxDragging = false;
  };
  neuralCanvas.addEventListener('pointerup', endBoxDrag);
  neuralCanvas.addEventListener('pointercancel', endBoxDrag);

  // Act 2 (?stage=lossy): auto-load user's saved Act 1 bird (or crisp hero default) + live cross-iframe storage sync
  if (STAGE === 'lossy') {
    window.addEventListener('storage', (e) => {
      if (e.key === USER_BIRD_STORAGE_KEY && e.newValue) {
        parseSavedUserBird(e.newValue).then((saved) => {
          if (saved) {
            loadBirdIntoOptimizeMode(saved.rawBird, saved.headGrid, {
              isUserSaved: true,
              resetGen: true,
            });
          }
        });
      }
    });

    const saved = await readSavedUserBirdFromStorage();
    if (saved) {
      await loadBirdIntoOptimizeMode(saved.rawBird, saved.headGrid, {
        isUserSaved: true,
        resetGen: true,
      });
    } else {
      perch.renderNow(0);
      const defaultBird = captureWebGLToRgb32(vfCanvas);
      const defaultHead = perch.getProjectedHeadGridPos();
      await loadBirdIntoOptimizeMode(defaultBird, defaultHead, {
        isUserSaved: false,
        resetGen: true,
      });
    }
  }

  // Diagnostic helper for automated verification
  window.__BLUEBIRD_EXHIBIT__ = {
    getState: () => {
      const f = state.activeTrajectory?.frames?.[state.gen] || null;
      return {
        stage: STAGE,
        isEmbed: IS_EMBED,
        isEmbedVisible,
        loopRunning: rafId !== null,
        mode: state.mode,
        strategyId: state.strategyId,
        hasUserBird: state.hasUserBird,
        gen: state.gen,
        camState: { ...perch.camState },
        greenBox: { ...state.greenBox },
        adaptMs: state.optimizer?.adaptMs ?? null,
        computeMs: state.activeTrajectory?.computeMs ?? null,
        metrics: f
          ? {
              fullPsnr: +f.fullPsnr.toFixed(2),
              inPsnr: f.inPsnr != null ? +f.inPsnr.toFixed(2) : null,
              outPsnr: f.outPsnr != null ? +f.outPsnr.toFixed(2) : null,
              proxy: +f.proxy.toFixed(2),
              outProxy: +f.outProxy.toFixed(2),
            }
          : null,
      };
    },
  };
}

boot().catch((err) => {
  console.error('Failed to initialize Spiky Bluebird exhibit:', err);
});
