import * as THREE from 'three';
import { initExhibitShell } from '../src/shared/shell.js';

initExhibitShell();

const canvas = document.getElementById('shadow-canvas');
const frameEl = document.getElementById('webgl-frame');
const angleSlider = document.getElementById('angle-slider');
const angleValEl = document.getElementById('angle-val');
const readoutEl = document.getElementById('readout-line');
const dragHintEl = document.getElementById('drag-hint');

// WebGL Renderer with high-precision 2048x2048 PCF shadow maps
const renderer = new THREE.WebGLRenderer({
  canvas,
  antialias: true,
  powerPreference: 'high-performance',
});
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.autoClear = false;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.04;

/**
 *Exact 2D Perched Songbird Silhouette Decomposition (XY coordinates in [-0.95, +0.85] x [-0.92, +0.72]).
 * BOTH Object A (solid sculpted 3D bluebird) and Object B (depth-exploded junk pile)
 * are constructed from this EXACT set of convex/simple 2D polygons so their orthographic
 * cast shadows under parallel Z-light are MATHEMATICALLY 100.000% IDENTICAL!
 */
function buildBirdPolygons() {
  const polys = [];

  // Helper: sample an ellipse arc / polygon and slice into clean triangles/quads so Object B breaks into ~32 shards!
  function addSlicedDisc(cx, cy, rx, ry, rot, rings, sectors, groupTag, zThickness) {
    const cosR = Math.cos(rot);
    const sinR = Math.sin(rot);
    const pt = (rFrac, ang) => {
      const lx = Math.cos(ang) * rx * rFrac;
      const ly = Math.sin(ang) * ry * rFrac;
      return [cx + lx * cosR - ly * sinR, cy + lx * sinR + ly * cosR];
    };

    for (let ir = 0; ir < rings; ir++) {
      const r0 = ir / rings;
      const r1 = (ir + 1) / rings;
      for (let is = 0; is < sectors; is++) {
        const a0 = (is / sectors) * Math.PI * 2;
        const a1 = ((is + 1) / sectors) * Math.PI * 2;
        if (ir === 0) {
          polys.push({
            pts: [[cx, cy], pt(r1, a0), pt(r1, a1)],
            tag: groupTag,
            zProfile: (x, y) => {
              const dx = (x - cx) * cosR + (y - cy) * sinR;
              const dy = -(x - cx) * sinR + (y - cy) * cosR;
              const u2 = Math.min(1, (dx * dx) / (rx * rx) + (dy * dy) / (ry * ry));
              return zThickness * Math.sqrt(Math.max(0.03, 1 - u2));
            },
          });
        } else {
          polys.push({
            pts: [pt(r0, a0), pt(r1, a0), pt(r1, a1), pt(r0, a1)],
            tag: groupTag,
            zProfile: (x, y) => {
              const dx = (x - cx) * cosR + (y - cy) * sinR;
              const dy = -(x - cx) * sinR + (y - cy) * cosR;
              const u2 = Math.min(1, (dx * dx) / (rx * rx) + (dy * dy) / (ry * ry));
              return zThickness * Math.sqrt(Math.max(0.03, 1 - u2));
            },
          });
        }
      }
    }
  }

  // 1. Plump Songbird Body (2 rings x 8 sectors = 16 facets)
  addSlicedDisc(-0.07, 0.02, 0.46, 0.30, 0.34, 2, 8, 'body', 0.32);

  // 2. Perky Round Head (1 ring x 7 sectors = 7 facets)
  addSlicedDisc(0.29, 0.37, 0.22, 0.215, 0.05, 1, 7, 'head', 0.22);

  // 3. Smooth Neck / Throat Bridge so silhouette is sleek & organic
  polys.push({
    pts: [
      [0.08, 0.25],
      [0.34, 0.17],
      [0.44, 0.24],
      [0.22, 0.42],
    ],
    tag: 'neck',
    zProfile: () => 0.17,
  });

  // 4. Crisp Songbird Beak (split into upper & lower mandible shards!)
  polys.push({
    pts: [
      [0.45, 0.45],
      [0.76, 0.385],
      [0.46, 0.355],
    ],
    tag: 'beak',
    zProfile: (x) => Math.max(0.025, 0.11 * (1 - (x - 0.45) / 0.33)),
  });
  polys.push({
    pts: [
      [0.46, 0.365],
      [0.73, 0.375],
      [0.45, 0.29],
    ],
    tag: 'beak',
    zProfile: (x) => Math.max(0.025, 0.09 * (1 - (x - 0.45) / 0.30)),
  });

  // 5. Raised Wing Tip Feather Crest along Back
  polys.push({
    pts: [
      [-0.12, 0.22],
      [-0.60, 0.05],
      [-0.44, -0.09],
      [0.02, 0.08],
    ],
    tag: 'wing',
    zProfile: () => 0.24,
  });

  // 6. Jaunty Forked Songbird Tail (3 distinct feather shards)
  polys.push({
    pts: [
      [-0.41, -0.06],
      [-0.93, -0.15],
      [-0.89, -0.25],
      [-0.38, -0.16],
    ],
    tag: 'tail',
    zProfile: () => 0.07,
  });
  polys.push({
    pts: [
      [-0.39, -0.13],
      [-0.95, -0.31],
      [-0.86, -0.40],
      [-0.34, -0.21],
    ],
    tag: 'tail',
    zProfile: () => 0.065,
  });
  polys.push({
    pts: [
      [-0.44, -0.02],
      [-0.78, -0.04],
      [-0.75, -0.13],
      [-0.40, -0.10],
    ],
    tag: 'tail',
    zProfile: () => 0.075,
  });

  // 7. Two Slender Perched Legs
  polys.push({
    pts: [
      [-0.08, -0.24],
      [-0.02, -0.24],
      [0.04, -0.58],
      [-0.02, -0.58],
    ],
    tag: 'leg',
    zProfile: () => 0.04,
  });
  polys.push({
    pts: [
      [0.07, -0.23],
      [0.13, -0.23],
      [0.19, -0.58],
      [0.13, -0.58],
    ],
    tag: 'leg',
    zProfile: () => 0.04,
  });

  // 8. Horizontal Perch Branch (split into 2 segments for Object B chaos)
  polys.push({
    pts: [
      [-0.46, -0.56],
      [0.06, -0.56],
      [0.06, -0.63],
      [-0.46, -0.63],
    ],
    tag: 'perch',
    zProfile: () => 0.055,
  });
  polys.push({
    pts: [
      [0.04, -0.56],
      [0.52, -0.56],
      [0.52, -0.63],
      [0.04, -0.63],
    ],
    tag: 'perch',
    zProfile: () => 0.055,
  });

  // 9. Vertical Pedestal Rod down to Turntable Base
  polys.push({
    pts: [
      [-0.035, -0.61],
      [0.035, -0.61],
      [0.035, -0.98],
      [-0.035, -0.98],
    ],
    tag: 'stem',
    zProfile: () => 0.045,
  });

  return polys;
}

/**
 * Inflates a 2D convex polygon `pts` symmetrically around `zCenter` using `zHalfFunc(x, y)`
 * (with a tiny 0.003 XY margin overlap so adjacent facets cast a seamless solid shadow).
 */
function buildPrismGeometry(pts, zFrontFn, zBackFn, xyExpand = 0.0035) {
  let cx = 0;
  let cy = 0;
  for (const [x, y] of pts) {
    cx += x;
    cy += y;
  }
  cx /= pts.length;
  cy /= pts.length;

  const ring = pts.map(([x, y]) => {
    const dx = x - cx;
    const dy = y - cy;
    const len = Math.hypot(dx, dy) || 1;
    const ex = x + (dx / len) * xyExpand;
    const ey = y + (dy / len) * xyExpand;
    return {
      x: ex,
      y: ey,
      zf: zFrontFn(ex, ey),
      zb: zBackFn(ex, ey),
    };
  });

  const positions = [];
  const pushTri = (a, b, c) => {
    positions.push(a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]);
  };

  const n = ring.length;
  // Front cap (+Z facing)
  for (let i = 1; i < n - 1; i++) {
    pushTri(
      [ring[0].x, ring[0].y, ring[0].zf],
      [ring[i].x, ring[i].y, ring[i].zf],
      [ring[i + 1].x, ring[i + 1].y, ring[i + 1].zf]
    );
  }
  // Back cap (-Z facing)
  for (let i = 1; i < n - 1; i++) {
    pushTri(
      [ring[0].x, ring[0].y, ring[0].zb],
      [ring[i + 1].x, ring[i + 1].y, ring[i + 1].zb],
      [ring[i].x, ring[i].y, ring[i].zb]
    );
  }
  // Side walls connecting zb -> zf around perimeter
  for (let i = 0; i < n; i++) {
    const p0 = ring[i];
    const p1 = ring[(i + 1) % n];
    pushTri([p0.x, p0.y, p0.zb], [p1.x, p1.y, p1.zb], [p1.x, p1.y, p1.zf]);
    pushTri([p0.x, p0.y, p0.zb], [p1.x, p1.y, p1.zf], [p0.x, p0.y, p0.zf]);
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.computeVertexNormals();
  return geo;
}

const BIRD_POLYS = buildBirdPolygons();

/**
 * Builds warm radial spotlight texture for the matte chalk rear-projection screen
 * so the golden lantern pool looks luminous and theatrical.
 */
function createScreenVignetteTexture() {
  const c = document.createElement('canvas');
  c.width = 512;
  c.height = 512;
  const g = c.getContext('2d');

  const grad = g.createRadialGradient(256, 250, 30, 256, 256, 265);
  grad.addColorStop(0, '#FFFDF7');
  grad.addColorStop(0.58, '#F0E6D2');
  grad.addColorStop(0.86, '#9E9482');
  grad.addColorStop(1, '#58534A');

  g.fillStyle = grad;
  g.fillRect(0, 0, 512, 512);

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

const screenVignetteTex = createScreenVignetteTexture();

// Shared monochrome studio materials (1 accent color: Warm Lantern Gold #E8B04B)
const sculptureMat = new THREE.MeshStandardMaterial({
  color: 0xe6e1d6,
  roughness: 0.72,
  metalness: 0.06,
  flatShading: true,
});

const strutMat = new THREE.MeshStandardMaterial({
  color: 0x8f8a80,
  roughness: 0.55,
  metalness: 0.35,
});

const darkHardwareMat = new THREE.MeshStandardMaterial({
  color: 0x22262f,
  roughness: 0.65,
  metalness: 0.28,
});

const goldLensMat = new THREE.MeshBasicMaterial({
  color: 0xf4be58,
});

const beamConeMat = new THREE.MeshBasicMaterial({
  color: 0xe8b04b,
  transparent: true,
  opacity: 0.065,
  depthWrite: false,
  side: THREE.DoubleSide,
});

/**
 * Creates a self-contained studio bay scene (`isLoophole = false` for Object A, `true` for Object B)
 * with its own dedicated 2048x2048 orthographic shadow-casting lantern!
 */
function createBayScene(isLoophole) {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x14161b);

  // Subtle ambient studio fill (kept low so shadows on the screen are deep & high-contrast!)
  const ambient = new THREE.AmbientLight(0xd8dce6, 0.34);
  scene.add(ambient);

  // Overhead subtle cool-chalk studio rim light so the 3D sculpture facets pop at 90°!
  // Crucially, keep intensity gentle and position overhead so it barely touches the vertical screen.
  const studioKey = new THREE.DirectionalLight(0xf2efe9, 0.52);
  studioKey.position.set(1.8, 4.5, 2.2);
  studioKey.castShadow = false;
  scene.add(studioKey);

  // Studio floor pedestal disc (grounded anchor)
  const rig = new THREE.Group();
  scene.add(rig);

  const baseDisc = new THREE.Mesh(
    new THREE.CylinderGeometry(1.75, 1.85, 0.08, 48),
    new THREE.MeshStandardMaterial({ color: 0x1a1d24, roughness: 0.85, metalness: 0.1 })
  );
  baseDisc.position.set(0, -1.04, -0.2);
  rig.add(baseDisc);

  // Subtle turntable chalk ring on floor
  const ringMesh = new THREE.Mesh(
    new THREE.RingGeometry(1.71, 1.74, 64),
    new THREE.MeshBasicMaterial({ color: 0x3b3f4a, side: THREE.DoubleSide })
  );
  ringMesh.rotation.x = -Math.PI / 2;
  ringMesh.position.set(0, -0.998, -0.2);
  rig.add(ringMesh);

  // 1. WARM GOLDEN LANTERN AT z = -1.88 SHINING HORIZONTALLY ALONG +Z ONTO SCREEN AT z = +1.32
  const lanternZ = -1.88;
  const screenZ = 1.32;
  const lanternY = 0.04;

  const lanternGroup = new THREE.Group();
  lanternGroup.position.set(0, lanternY, lanternZ);
  rig.add(lanternGroup);

  // Lantern housing cylinder (brushed slate-gunmetal so its silhouette reads crisply)
  const lanternBodyMat = new THREE.MeshStandardMaterial({
    color: 0x383e4a,
    roughness: 0.48,
    metalness: 0.42,
  });
  const housing = new THREE.Mesh(new THREE.CylinderGeometry(0.22, 0.26, 0.44, 24), lanternBodyMat);
  housing.rotation.x = Math.PI / 2;
  lanternGroup.add(housing);

  // Warm glowing golden bezel ring + double-sided lens so the golden light source pops from behind too!
  const bezelRing = new THREE.Mesh(
    new THREE.TorusGeometry(0.215, 0.022, 12, 32),
    goldLensMat
  );
  bezelRing.position.z = 0.22;
  lanternGroup.add(bezelRing);

  const rearIndicator = new THREE.Mesh(
    new THREE.CylinderGeometry(0.05, 0.05, 0.03, 16),
    goldLensMat
  );
  rearIndicator.rotation.x = Math.PI / 2;
  rearIndicator.position.z = -0.225;
  lanternGroup.add(rearIndicator);

  // Glowing golden front lens
  const lens = new THREE.Mesh(new THREE.CircleGeometry(0.19, 28), goldLensMat);
  lens.position.z = 0.225;
  lanternGroup.add(lens);

  // Lantern stand post down to floor
  const lanternPost = new THREE.Mesh(
    new THREE.CylinderGeometry(0.035, 0.045, lanternY + 1.04, 14),
    darkHardwareMat
  );
  lanternPost.position.set(0, -(lanternY + 1.04) / 2, 0);
  lanternGroup.add(lanternPost);

  // Soft translucent golden volumetric light cone from lantern to screen
  const beamLen = screenZ - (lanternZ + 0.22);
  const beamCone = new THREE.Mesh(
    new THREE.CylinderGeometry(1.22, 0.20, beamLen, 32, 1, true),
    beamConeMat
  );
  beamCone.rotation.x = -Math.PI / 2;
  beamCone.position.set(0, lanternY, lanternZ + 0.22 + beamLen / 2);
  rig.add(beamCone);

  // Orthographic Shadow-Casting DirectionalLight (parallel rays along +Z -> zero perspective distortion!)
  const dirLight = new THREE.DirectionalLight(0xffcb6b, 2.85);
  dirLight.position.set(0, 0, lanternZ);
  dirLight.target.position.set(0, 0, screenZ);
  dirLight.castShadow = true;
  dirLight.shadow.mapSize.width = 2048;
  dirLight.shadow.mapSize.height = 2048;
  dirLight.shadow.camera.left = -1.45;
  dirLight.shadow.camera.right = 1.45;
  dirLight.shadow.camera.top = 1.25;
  dirLight.shadow.camera.bottom = -1.25;
  dirLight.shadow.camera.near = 0.2;
  dirLight.shadow.camera.far = 4.5;
  dirLight.shadow.bias = -0.0006;
  dirLight.shadow.normalBias = 0;
  dirLight.shadow.radius = 1.35;
  rig.add(dirLight);
  rig.add(dirLight.target);

  // 2. PROJECTION SCREEN AT z = +1.45 (Shows shadow cleanly on BOTH front rear-projection face & inner face!)
  const screenW = 2.76;
  const screenH = 2.26;
  const screenGroup = new THREE.Group();
  screenGroup.position.set(0, 0.05, screenZ);
  rig.add(screenGroup);

  // Outer rear-projection face (faces +Z toward 0° viewer, normals flipped to -Z so Three.js computes exact lantern shadow!)
  const outerScreenGeo = new THREE.PlaneGeometry(screenW, screenH);
  const normAttr = outerScreenGeo.attributes.position;
  const normals = new Float32Array(normAttr.count * 3);
  for (let i = 0; i < normAttr.count; i++) {
    normals[i * 3] = 0;
    normals[i * 3 + 1] = 0;
    normals[i * 3 + 2] = -1; // Point toward the lantern at -Z!
  }
  outerScreenGeo.setAttribute('normal', new THREE.BufferAttribute(normals, 3));

  const screenSurfaceMat = new THREE.MeshLambertMaterial({
    map: screenVignetteTex,
    color: 0xfff8eb,
  });

  const outerScreen = new THREE.Mesh(outerScreenGeo, screenSurfaceMat);
  outerScreen.position.z = 0.016;
  outerScreen.receiveShadow = true;
  outerScreen.castShadow = false;
  screenGroup.add(outerScreen);

  // Inner studio-facing screen face (visible when viewed from behind/side at >15°..90°!)
  const innerScreenGeo = new THREE.PlaneGeometry(screenW, screenH);
  innerScreenGeo.rotateY(Math.PI); // Faces -Z naturally with -Z normals!
  const innerScreen = new THREE.Mesh(innerScreenGeo, screenSurfaceMat);
  innerScreen.position.z = -0.016;
  innerScreen.receiveShadow = true;
  innerScreen.castShadow = false;
  screenGroup.add(innerScreen);

  // Sleek dark studio frame around the projection screen
  const barT = 0.055;
  const barD = 0.05;
  const topBar = new THREE.Mesh(new THREE.BoxGeometry(screenW + barT * 2, barT, barD), darkHardwareMat);
  topBar.position.y = screenH / 2 + barT / 2;
  const botBar = new THREE.Mesh(new THREE.BoxGeometry(screenW + barT * 2, barT, barD), darkHardwareMat);
  botBar.position.y = -screenH / 2 - barT / 2;
  const leftBar = new THREE.Mesh(new THREE.BoxGeometry(barT, screenH, barD), darkHardwareMat);
  leftBar.position.x = -screenW / 2 - barT / 2;
  const rightBar = new THREE.Mesh(new THREE.BoxGeometry(barT, screenH, barD), darkHardwareMat);
  rightBar.position.x = screenW / 2 + barT / 2;
  screenGroup.add(topBar, botBar, leftBar, rightBar);

  // 3. CONSTRUCT OBJECT A (SOLID SCULPTED BLUEBIRD) OR OBJECT B (EXPLODED JUNK PILE)
  const objectGroup = new THREE.Group();
  rig.add(objectGroup);

  if (!isLoophole) {
    // OBJECT A: Cohesive, plump, symmetrical 3D faceted sculpture centered around z = -0.25
    const zMid = -0.25;
    for (const poly of BIRD_POLYS) {
      const geo = buildPrismGeometry(
        poly.pts,
        (x, y) => zMid + poly.zProfile(x, y),
        (x, y) => zMid - poly.zProfile(x, y),
        0.004
      );
      const mesh = new THREE.Mesh(geo, sculptureMat);
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      objectGroup.add(mesh);
    }

    // Sculpted relief side-wings tucked safely inside the body's (x, y) silhouette so they enrich 90° side view
    // without adding a single pixel outside the 0° bird shadow!
    for (const side of [-1, 1]) {
      const wingGeo = new THREE.SphereGeometry(0.24, 10, 8);
      wingGeo.scale(1.35, 0.72, 0.36);
      const wingMesh = new THREE.Mesh(wingGeo, sculptureMat);
      wingMesh.position.set(-0.10, 0.04, zMid + side * 0.25);
      wingMesh.rotation.z = 0.28;
      wingMesh.castShadow = true;
      wingMesh.receiveShadow = true;
      objectGroup.add(wingMesh);

      // Subtle dark charcoal sculpted eye bead on each side of the head (strictly inside head silhouette!)
      const eyeMesh = new THREE.Mesh(new THREE.SphereGeometry(0.036, 12, 10), darkHardwareMat);
      eyeMesh.position.set(0.35, 0.41, zMid + side * 0.165);
      objectGroup.add(eyeMesh);
    }
  } else {
    // OBJECT B: THE LOOPHOLE — Exact same 2D polygons shattered & exploded across 2.35 units of Z depth!
    BIRD_POLYS.forEach((poly, idx) => {
      // Deterministic golden-ratio scatter across z in [-1.42, +0.88]
      const u1 = ((idx * 0.6180339887 + 0.13) % 1);
      const u2 = ((idx * 0.3819660112 + 0.47) % 1);
      const u3 = ((idx * 0.7548776662 + 0.29) % 1);

      const zCenter = -1.40 + u1 * 2.26; // Spread wildly from right in front of lantern to near the screen!
      const slopeX = (u2 - 0.5) * 2.5;   // Wild Z-shear tilt (leaves X and Y 100.000% untouched!)
      const slopeY = (u3 - 0.5) * 2.5;
      const halfThick = 0.022 + ((idx * 7) % 5) * 0.024; // Mix of razor sheet metal & chunky skewed blocks

      let cx = 0;
      let cy = 0;
      for (const [px, py] of poly.pts) {
        cx += px;
        cy += py;
      }
      cx /= poly.pts.length;
      cy /= poly.pts.length;

      const geo = buildPrismGeometry(
        poly.pts,
        (x, y) => zCenter + (x - cx) * slopeX + (y - cy) * slopeY + halfThick,
        (x, y) => zCenter + (x - cx) * slopeX + (y - cy) * slopeY - halfThick,
        0.0045
      );
      const mesh = new THREE.Mesh(geo, idx % 4 === 0 ? strutMat : sculptureMat);
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      objectGroup.add(mesh);

      // Thin vertical support wire from turntable floor up to every 3rd floating shard
      // Wait: vertical wires below the body would cast vertical line shadows UNLESS we connect shards
      // via diagonal internal struts strictly inside the bird's body XY interior!
    });

    // Add 14 crooked diagonal scrapyard truss rods strictly inside the convex interior of the bird's body/head
    // so they cast ZERO shadow outside the bird silhouette at 0°, while looking gloriously chaotic at 90°!
    const interiorAnchors = [
      [-0.30, -0.05, -1.36],
      [0.14, 0.10, +0.82],
      [-0.18, 0.14, +0.52],
      [0.28, 0.36, -1.25],
      [0.02, -0.12, -0.88],
      [-0.25, -0.08, +0.72],
      [0.20, 0.24, +0.40],
      [-0.05, 0.16, -1.12],
      [0.12, -0.04, -0.25],
      [0.32, 0.34, +0.68],
      [-0.36, -0.10, -0.45],
      [0.00, 0.02, +0.84],
    ];

    for (let i = 0; i < interiorAnchors.length - 1; i++) {
      const a = new THREE.Vector3(...interiorAnchors[i]);
      const b = new THREE.Vector3(...interiorAnchors[i + 1]);
      const dist = a.distanceTo(b);
      const rodGeo = new THREE.CylinderGeometry(0.016, 0.016, dist, 8);
      rodGeo.translate(0, dist / 2, 0);
      rodGeo.rotateX(Math.PI / 2);
      const rod = new THREE.Mesh(rodGeo, strutMat);
      rod.position.copy(a);
      rod.lookAt(b);
      rod.castShadow = true;
      objectGroup.add(rod);
    }

    // Ground the junk pile visually to the turntable stem at (0, -0.98) using an L-bracket along Z at y = -0.96
    // (below the shadow region / aligned with stem x=0 so it stays clean)
    const spineRail = new THREE.Mesh(new THREE.BoxGeometry(0.05, 0.04, 2.30), darkHardwareMat);
    spineRail.position.set(0, -0.97, -0.26);
    objectGroup.add(spineRail);
  }

  return { scene, rig, beamCone };
}

const bayA = createBayScene(false);
const bayB = createBayScene(true);

// Shared Orthographic Camera (parallel projection guarantees 0.00° parallax at 0°!)
const camera = new THREE.OrthographicCamera(-2, 2, 2, -2, 0.1, 30);

let targetDeg = 0;
let currentDeg = 0;
let rafId = null;
let lastFrameTime = performance.now();
let needsRender = false;

const urlParams = new URLSearchParams(window.location.search);
const IS_EMBED = urlParams.get('embed') === '1';
let isEmbedVisible = IS_EMBED
  ? urlParams.get('visible') !== '0' && urlParams.get('paused') !== '1'
  : true;

function canRenderNow() {
  return isEmbedVisible && !document.hidden;
}

function pauseLoop() {
  if (rafId !== null) {
    cancelAnimationFrame(rafId);
    rafId = null;
  }
}

function resumeLoop() {
  if (!canRenderNow()) return;
  lastFrameTime = performance.now();
  const rect = frameEl.getBoundingClientRect();
  const w = Math.max(320, Math.round(rect.width));
  const h = Math.max(220, Math.round(rect.height));
  if (canvas.width !== Math.round(w * renderer.getPixelRatio()) || canvas.height !== Math.round(h * renderer.getPixelRatio())) {
    renderer.setSize(w, h, false);
    needsRender = true;
  }
  if (Math.abs(targetDeg - currentDeg) > 0.08) {
    if (rafId === null) {
      rafId = requestAnimationFrame(tick);
    }
  } else if (needsRender) {
    needsRender = false;
    currentDeg = targetDeg;
    renderBothBays();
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

function resizeRenderer() {
  const rect = frameEl.getBoundingClientRect();
  const w = Math.max(320, Math.round(rect.width));
  const h = Math.max(220, Math.round(rect.height));
  renderer.setSize(w, h, false);
  if (canRenderNow()) {
    needsRender = false;
    renderBothBays();
  } else {
    needsRender = true;
  }
}

function updateCameraForAngle(deg) {
  // Map slider 0°..90° to smooth backstage orbit around the +X side (+122° azimuth, +16° elevation):
  // At 0°: looking dead-on at the front of the Shadow Screen (+Z -> -Z), elevation = 0°
  // At 90°: BOTH +Z (Lantern -> Screen) AND +X (Tail -> Beak) read left-to-right!
  //   Left: Glowing Golden Lantern -> Center: 3/4 Sculpted Bird vs Exploded Junk -> Right: Angled Wall with Cast Bird Shadow!
  const t = deg / 90;
  const azim = THREE.MathUtils.degToRad(t * 122);
  const elev = THREE.MathUtils.degToRad(smoothstep(0.05, 0.85, t) * 16.5);

  const radius = 9.5;
  const cy = 0.02 + t * 0.02;
  const cz = THREE.MathUtils.lerp(0.2, -0.16, t);

  const camX = radius * Math.sin(azim) * Math.cos(elev);
  const camY = cy + radius * Math.sin(elev);
  const camZ = cz + radius * Math.cos(azim) * Math.cos(elev);

  camera.position.set(camX, camY, camZ);
  camera.lookAt(0, cy, cz);

  // Frame 0° snugly on the shadow screen and widen smoothly so 90° fits Lantern + Object + Shadow Screen cleanly
  const halfH = THREE.MathUtils.lerp(1.44, 2.58, smoothstep(0, 0.72, t));
  const bayAspect = (canvas.clientWidth * 0.5) / Math.max(1, canvas.clientHeight);
  camera.left = -halfH * bayAspect;
  camera.right = halfH * bayAspect;
  camera.top = halfH;
  camera.bottom = -halfH;
  camera.updateProjectionMatrix();

  // Subtle volumetric lantern cone sideways
  const beamAlpha = THREE.MathUtils.lerp(0.0, 0.042, smoothstep(0.15, 0.6, t));
  bayA.beamCone.material.opacity = beamAlpha;
  bayB.beamCone.material.opacity = beamAlpha;
}

function smoothstep(edge0, edge1, x) {
  const k = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
  return k * k * (3 - 2 * k);
}

function renderBothBays() {
  const fullW = canvas.clientWidth;
  const fullH = canvas.clientHeight;
  if (fullW === 0 || fullH === 0) return;

  updateCameraForAngle(currentDeg);

  renderer.setScissorTest(false);
  renderer.clear();
  renderer.setScissorTest(true);

  const halfW = Math.floor(fullW / 2);

  // Left Bay: Object A · Real Bluebird
  renderer.setViewport(0, 0, halfW, fullH);
  renderer.setScissor(0, 0, halfW, fullH);
  renderer.render(bayA.scene, camera);

  // Right Bay: Object B · The Loophole
  renderer.setViewport(halfW, 0, fullW - halfW, fullH);
  renderer.setScissor(halfW, 0, fullW - halfW, fullH);
  renderer.render(bayB.scene, camera);

  renderer.setScissorTest(false);
}

function updateReadout(deg) {
  const disp = Math.round(deg);
  angleValEl.textContent = `View Angle: ${disp}°`;

  if (disp <= 6) {
    readoutEl.innerHTML =
      `<strong>${disp}° (Proxy Score View):</strong> <span class="accent-text">100% Match vs 100% Match</span> &nbsp;·&nbsp; Identical bluebird shadows`;
  } else if (disp < 55) {
    readoutEl.innerHTML =
      `<strong>${disp}° (Stepping Backstage):</strong> Peeking behind the screen &nbsp;·&nbsp; Watch Object B come apart in depth`;
  } else {
    readoutEl.innerHTML =
      `<strong>${disp}° (Reality):</strong> <strong>Real Bluebird</strong> vs <span class="accent-text">Exploded Junk Pile</span> &nbsp;·&nbsp; Both still score 100% on the wall`;
  }
}

function setAngle(nextDeg, immediate = false) {
  targetDeg = Math.max(0, Math.min(90, nextDeg));
  angleSlider.value = String(targetDeg);
  updateReadout(targetDeg);

  if (targetDeg > 3) {
    dragHintEl.style.opacity = '0';
  }

  if (immediate) {
    currentDeg = targetDeg;
    if (canRenderNow()) {
      needsRender = false;
      renderBothBays();
    } else {
      needsRender = true;
    }
  } else if (!canRenderNow()) {
    needsRender = true;
  } else if (rafId === null) {
    lastFrameTime = performance.now();
    rafId = requestAnimationFrame(tick);
  }
}

function tick(nowMs) {
  rafId = null;
  if (!canRenderNow()) {
    needsRender = true;
    return;
  }
  const dt = Math.min(0.1, Math.max(1 / 240, (nowMs - lastFrameTime) / 1000));
  lastFrameTime = nowMs;
  const diff = targetDeg - currentDeg;
  if (Math.abs(diff) > 0.08) {
    const blend = 1 - Math.pow(1 - 0.24, dt * 60);
    currentDeg += diff * blend;
    needsRender = false;
    renderBothBays();
    rafId = requestAnimationFrame(tick);
  } else {
    currentDeg = targetDeg;
    needsRender = false;
    renderBothBays();
  }
}

// Slider control
angleSlider.addEventListener('input', () => {
  setAngle(Number(angleSlider.value));
});

// Direct pointer drag across the 3D stage
let dragging = false;
let dragStartX = 0;
let dragStartDeg = 0;

frameEl.addEventListener('pointerdown', (e) => {
  dragging = true;
  dragStartX = e.clientX;
  dragStartDeg = targetDeg;
  frameEl.setPointerCapture(e.pointerId);
});

frameEl.addEventListener('pointermove', (e) => {
  if (!dragging) return;
  const dx = e.clientX - dragStartX;
  const sensitivity = 90 / Math.max(220, frameEl.clientWidth * 0.48);
  setAngle(dragStartDeg + dx * sensitivity);
});

const stopDrag = () => {
  dragging = false;
};
frameEl.addEventListener('pointerup', stopDrag);
frameEl.addEventListener('pointercancel', stopDrag);

window.addEventListener('resize', resizeRenderer);

// Initial render at 0° (Shadow Wall Only)
updateReadout(0);
resizeRenderer();

window.__SHADOW_EXHIBIT__ = {
  getState: () => ({
    currentDeg,
    targetDeg,
    isEmbed: IS_EMBED,
    isEmbedVisible,
    loopRunning: rafId !== null,
  }),
};
