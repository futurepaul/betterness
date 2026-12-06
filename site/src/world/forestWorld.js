import * as THREE from 'three';
import {
  mulberry32,
  fbm2D,
  createWoodlandFloorTextures,
  createBarkTextures,
  createPineNeedleTexture,
  createRockTextures,
  createWalnutWoodTextures,
  createPixarSkyDomeMaterial,
  createWoodlandEnvScene,
  createPondWaterShaderMaterial,
  createSunbeamMaterial,
  createWindSwayMaterial,
  createBokehParticleTexture,
} from './materialsAndTextures.js';
import { createHeroClearingSetPieces } from './heroSetPieces.js';
import { PANO_SECTORS, PANO_FEATS } from '../ml/forestAgent.js';

export const IMG_SIZE = 32;
export const MAX_FLEET = 4;
export const FLEET_COLORS = [
  '#3b82f6', // #1 cobalt
  '#f59e0b', // #2 amber
  '#ef4444', // #3 terracotta
  '#8b5cf6', // #4 violet
];

const PANO_TILE_W = 24;
const PANO_TILE_H = 16;
const PANO_W = PANO_TILE_W * 4;
const PREVIEW_SIZE = 128;

const ROBOT_BOUND = 9.5;
const ROBOT_RADIUS = 0.38;
const ROBOT_CAM_Y = 0.58;
const TURN_SPEED = 3.4;
const MOVE_SPEED = 2.85;

export const CAVE_RADIUS = 2.45;
export const POND_RADIUS = 2.25;
export const CHARGER_RADIUS = 2.0;

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function smoothstep(edge0, edge1, x) {
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

function linearToSrgb(c) {
  if (c <= 0) return 0;
  if (c >= 1) return 1;
  return c <= 0.0031308 ? c * 12.92 : 1.055 * Math.pow(c, 1 / 2.4) - 0.055;
}

const LINEAR_U8_TO_SRGB_F32 = new Float32Array(256);
const LINEAR_U8_TO_SRGB_U8 = new Uint8Array(256);
for (let i = 0; i < 256; i++) {
  const s = linearToSrgb(i / 255);
  LINEAR_U8_TO_SRGB_F32[i] = s;
  LINEAR_U8_TO_SRGB_U8[i] = Math.round(s * 255);
}

// Fast non-indexed flat-shaded BufferGeometry merger (preserves crisp planar facet normals & per-face colors!)
function mergeFlatGeometries(parts, includeColor = true) {
  const flatParts = parts.map((g) => {
    const fg = g.index ? g.toNonIndexed() : g;
    if (g.index) g.dispose();
    fg.computeVertexNormals();
    return fg;
  });

  let totalVerts = 0;
  for (const g of flatParts) {
    totalVerts += g.attributes.position.count;
  }

  const posOut = new Float32Array(totalVerts * 3);
  const normOut = new Float32Array(totalVerts * 3);
  const uvOut = new Float32Array(totalVerts * 2);
  const colOut = includeColor ? new Float32Array(totalVerts * 3) : null;

  let vOff = 0;
  for (const g of flatParts) {
    const pos = g.attributes.position;
    const norm = g.attributes.normal;
    const uv = g.attributes.uv;
    const col = g.attributes.color;
    const vCount = pos.count;

    for (let i = 0; i < vCount; i++) {
      const d = vOff + i;
      posOut[d * 3] = pos.getX(i);
      posOut[d * 3 + 1] = pos.getY(i);
      posOut[d * 3 + 2] = pos.getZ(i);
      if (norm) {
        normOut[d * 3] = norm.getX(i);
        normOut[d * 3 + 1] = norm.getY(i);
        normOut[d * 3 + 2] = norm.getZ(i);
      } else {
        normOut[d * 3 + 1] = 1;
      }
      if (uv) {
        uvOut[d * 2] = uv.getX(i);
        uvOut[d * 2 + 1] = uv.getY(i);
      }
      if (includeColor) {
        if (col) {
          colOut[d * 3] = col.getX(i);
          colOut[d * 3 + 1] = col.getY(i);
          colOut[d * 3 + 2] = col.getZ(i);
        } else {
          colOut[d * 3] = 1;
          colOut[d * 3 + 1] = 1;
          colOut[d * 3 + 2] = 1;
        }
      }
    }

    vOff += vCount;
    g.dispose();
  }

  const merged = new THREE.BufferGeometry();
  merged.setAttribute('position', new THREE.BufferAttribute(posOut, 3));
  merged.setAttribute('normal', new THREE.BufferAttribute(normOut, 3));
  merged.setAttribute('uv', new THREE.BufferAttribute(uvOut, 2));
  if (includeColor) {
    merged.setAttribute('color', new THREE.BufferAttribute(colOut, 3));
  }
  return merged;
}

// Deterministic water-tight corner hash so non-indexed polyhedra chisel cleanly without seam cracks
function chiselPolyhedronVertices(geo, seed, amp = 0.14, flattenBottom = false) {
  const pos = geo.attributes.position;
  for (let i = 0; i < pos.count; i++) {
    const vx = pos.getX(i);
    const vy = pos.getY(i);
    const vz = pos.getZ(i);
    const kx = Math.round(vx * 1000);
    const ky = Math.round(vy * 1000);
    const kz = Math.round(vz * 1000);
    let h = Math.imul(kx, 73856093) ^ Math.imul(ky, 19349663) ^ Math.imul(kz, 83492791) ^ Math.imul(seed, 2654435761);
    h = Math.imul(h ^ (h >>> 13), 1274126177);
    const u = ((h ^ (h >>> 16)) >>> 0) / 4294967296;
    const d = 1.0 + (u - 0.5) * 2.0 * amp;
    let ny = vy * d;
    if (flattenBottom && ny < -0.52) {
      ny = -0.52 + (ny + 0.52) * 0.35;
    }
    pos.setXYZ(i, vx * d, ny, vz * d);
  }
  geo.computeVertexNormals();
  return geo;
}

// Fast BufferGeometry merger supporting position, normal, uv, and optional vertex color
function mergeIndexedGeometries(parts, includeColor = true) {
  let totalVerts = 0;
  let totalIdx = 0;
  for (const g of parts) {
    totalVerts += g.attributes.position.count;
    totalIdx += g.index ? g.index.count : g.attributes.position.count;
  }

  const posOut = new Float32Array(totalVerts * 3);
  const normOut = new Float32Array(totalVerts * 3);
  const uvOut = new Float32Array(totalVerts * 2);
  const colOut = includeColor ? new Float32Array(totalVerts * 3) : null;
  const idxOut = new Uint32Array(totalIdx);

  let vOff = 0;
  let iOff = 0;
  for (const g of parts) {
    const pos = g.attributes.position;
    const norm = g.attributes.normal;
    const uv = g.attributes.uv;
    const col = g.attributes.color;
    const vCount = pos.count;

    for (let i = 0; i < vCount; i++) {
      const d = vOff + i;
      posOut[d * 3] = pos.getX(i);
      posOut[d * 3 + 1] = pos.getY(i);
      posOut[d * 3 + 2] = pos.getZ(i);
      if (norm) {
        normOut[d * 3] = norm.getX(i);
        normOut[d * 3 + 1] = norm.getY(i);
        normOut[d * 3 + 2] = norm.getZ(i);
      } else {
        normOut[d * 3 + 1] = 1;
      }
      if (uv) {
        uvOut[d * 2] = uv.getX(i);
        uvOut[d * 2 + 1] = uv.getY(i);
      }
      if (includeColor) {
        if (col) {
          colOut[d * 3] = col.getX(i);
          colOut[d * 3 + 1] = col.getY(i);
          colOut[d * 3 + 2] = col.getZ(i);
        } else {
          colOut[d * 3] = 1;
          colOut[d * 3 + 1] = 1;
          colOut[d * 3 + 2] = 1;
        }
      }
    }

    if (g.index) {
      const idx = g.index;
      for (let i = 0; i < idx.count; i++) {
        idxOut[iOff + i] = idx.getX(i) + vOff;
      }
      iOff += idx.count;
    } else {
      for (let i = 0; i < vCount; i++) {
        idxOut[iOff + i] = vOff + i;
      }
      iOff += vCount;
    }

    vOff += vCount;
    g.dispose();
  }

  const merged = new THREE.BufferGeometry();
  merged.setAttribute('position', new THREE.BufferAttribute(posOut, 3));
  merged.setAttribute('normal', new THREE.BufferAttribute(normOut, 3));
  merged.setAttribute('uv', new THREE.BufferAttribute(uvOut, 2));
  if (includeColor) {
    merged.setAttribute('color', new THREE.BufferAttribute(colOut, 3));
  }
  merged.setIndex(new THREE.BufferAttribute(idxOut, 1));
  return merged;
}

// Continuous procedural terrain height: level inside the central clearing so rovers & furniture sit flush,
// transitioning smoothly into mossy knolls, rolling hills & distant evergreen mountain ridges!
export function terrainHeightAt(x, z) {
  const r = Math.hypot(x, z);
  if (r <= 11.2) return 0.0;
  const hillMask = smoothstep(11.2, 28.0, r);
  const ridgeMask = smoothstep(34.0, 98.0, r);
  const n1 = fbm2D(x * 0.045 + 11.3, z * 0.045 - 7.1, 4) - 0.30;
  const n2 = fbm2D(x * 0.018 - 3.7, z * 0.018 + 5.9, 3);
  return hillMask * (n1 * 5.6 + 0.92) + ridgeMask * (n2 * 24.0 + 5.2);
}

// Distance to meandering woodland footpath connecting Blackboard -> Overlook -> Desk -> Solar Pad -> Pond
function footpathMaskAt(x, z) {
  // Segment 1: Blackboard (-3.85, 5.35) -> Overlook (0.2, 4.8) -> Desk (3.8, 5.0) -> Solar Pad (5.3, 2.2)
  const pathPts = [
    [-4.3, 5.5],
    [-2.0, 5.1],
    [0.2, 4.85],
    [2.3, 5.15],
    [4.0, 4.85],
    [5.15, 3.3],
    [5.4, 2.0],
    [5.1, -0.3],
    [4.8, -1.9],
  ];
  let minD = 999;
  for (let i = 0; i < pathPts.length - 1; i++) {
    const [ax, az] = pathPts[i];
    const [bx, bz] = pathPts[i + 1];
    const vx = bx - ax;
    const vz = bz - az;
    const wx = x - ax;
    const wz = z - az;
    const t = clamp((vx * wx + vz * wz) / (vx * vx + vz * vz + 1e-6), 0, 1);
    const d = Math.hypot(x - (ax + vx * t), z - (az + vz * t));
    if (d < minD) minD = d;
  }
  const wobble = (fbm2D(x * 0.8 + 4.2, z * 0.8 - 2.1, 2) - 0.5) * 0.35;
  return smoothstep(1.15, 0.32, minD + wobble);
}

// ============================================================================
// 1. STYLIZED FACETED CONIFER PINES (FIREWATCH / TUNIC MATTE LOW-POLY CRAFT!)
// ============================================================================
// Builds a warm faceted timber trunk with subtle root flare + 6 sculpted, slightly-asymmetric
// notched conifer tiers with crisp planar facets and rich deep-pine-to-sunlit-sage gradients!
function createStylizedPineGeometries(variantSeed = 101, detail = 'hero') {
  const rng = mulberry32(variantSeed);
  const trunkH = 4.35 + (rng() - 0.5) * 0.28;
  const bendPhase = rng() * Math.PI * 2;
  const bendAmpX = (0.07 + rng() * 0.06) * (rng() > 0.5 ? 1 : -1);
  const bendAmpZ = (0.06 + rng() * 0.06) * (rng() > 0.5 ? 1 : -1);

  const trunkCenterAt = (y) => {
    const u = clamp(y / trunkH, 0, 1.25);
    return {
      x: Math.sin(u * 2.1 + bendPhase) * bendAmpX * u,
      z: Math.cos(u * 1.8 + bendPhase) * bendAmpZ * u,
    };
  };

  // A. Crisp Faceted Bark Trunk + Subtle Faceted Root Flare Collar
  const trunkParts = [];
  const radSegs = detail === 'hero' ? 8 : 7;
  const hSegs = 4;
  const mainTrunk = new THREE.CylinderGeometry(0.08, 0.26, trunkH, radSegs, hSegs, false);
  mainTrunk.translate(0, trunkH * 0.5, 0);
  const tPos = mainTrunk.attributes.position;
  for (let i = 0; i < tPos.count; i++) {
    const x = tPos.getX(i);
    const y = tPos.getY(i);
    const z = tPos.getZ(i);
    const ang = Math.atan2(z, x);
    const rootMask = Math.pow(clamp(1.0 - y / 0.65, 0, 1), 1.9);
    const flare = 1.0 + rootMask * (0.46 + 0.18 * Math.cos(ang * 4.0 + bendPhase));
    const tc = trunkCenterAt(y);
    tPos.setXYZ(i, x * flare + tc.x, y, z * flare + tc.z);
  }
  trunkParts.push(mainTrunk);

  const rootCollar = new THREE.ConeGeometry(0.40, 0.34, radSegs);
  rootCollar.translate(0, 0.17, 0);
  trunkParts.push(rootCollar);

  const mergedTrunkGeo = mergeFlatGeometries(trunkParts, false);

  // B. 6 Overlapping Asymmetric Notched Conifer Tiers + Spire Leader
  const foliageParts = [];
  const underShadowCol = new THREE.Color(0x285430);
  const deepPineCol = new THREE.Color(0x296338);
  const midPineCol = new THREE.Color(0x347c42);
  const sagePineCol = new THREE.Color(0x4e9c4e);
  const spireSageCol = new THREE.Color(0x66b356);
  const cUpper = new THREE.Color();
  const cLower = new THREE.Color();
  const cFace = new THREE.Color();

  function addNotchedFacetedTier({ cy, rBottom, rTop, height, points, rotY, tiltX, tiltZ, tierNorm }) {
    const N = points * 2; // Alternates crisp bough tips (even) & tucked V-notches (odd)
    const rimPts = [];
    const midPts = [];
    const topPts = [];

    const apexX = (rng() - 0.5) * 0.05;
    const apexZ = (rng() - 0.5) * 0.05;

    for (let k = 0; k < N; k++) {
      const isTip = k % 2 === 0;
      const baseAng = (k / N) * Math.PI * 2 + rotY;
      const ang = baseAng + (rng() - 0.5) * (isTip ? 0.08 : 0.06);

      const radScale = isTip
        ? 1.05 + (rng() - 0.5) * 0.14
        : 0.74 + (rng() - 0.5) * 0.10;
      const rr = rBottom * radScale;
      const yRim = isTip
        ? -0.07 * height + (rng() - 0.5) * 0.035
        : 0.10 * height + (rng() - 0.5) * 0.035;
      rimPts.push([Math.cos(ang) * rr, yRim, Math.sin(ang) * rr]);

      const midScale = isTip ? 0.57 + (rng() - 0.5) * 0.05 : 0.46 + (rng() - 0.5) * 0.05;
      const rm = rBottom * midScale;
      const yMid = height * (isTip ? 0.46 : 0.50);
      midPts.push([apexX * 0.5 + Math.cos(ang) * rm, yMid, apexZ * 0.5 + Math.sin(ang) * rm]);

      if (rTop > 1e-4) {
        const rt = rTop * (isTip ? 1.04 : 0.92);
        topPts.push([apexX + Math.cos(ang) * rt, height, apexZ + Math.sin(ang) * rt]);
      } else {
        topPts.push([apexX, height, apexZ]);
      }
    }

    // Tier base color progression: rich deep woodland pine -> mid fir -> sunlit sage spire
    if (tierNorm < 0.5) {
      cLower.copy(deepPineCol).lerp(midPineCol, tierNorm / 0.5);
    } else {
      cLower.copy(midPineCol).lerp(sagePineCol, (tierNorm - 0.5) / 0.5);
    }
    if (tierNorm > 0.78) {
      cLower.lerp(spireSageCol, (tierNorm - 0.78) / 0.22);
    }
    // Slightly cooler/deeper upper collar tucked beneath the tier above (natural layered AO!)
    cUpper.copy(cLower).multiplyScalar(0.82);

    const verts = [];
    const cols = [];
    const pushTri = (a, b, c, colA, colB, colC) => {
      verts.push(a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]);
      cols.push(colA.r, colA.g, colA.b, colB.r, colB.g, colB.b, colC.r, colC.g, colC.b);
    };

    const underCenter = [0, height * 0.22, 0];

    for (let k = 0; k < N; k++) {
      const kn = (k + 1) % N;
      const facetShade = 0.96 + rng() * 0.08;
      const cU = cFace.copy(cUpper).multiplyScalar(facetShade).clone();
      const cM = cFace.copy(cUpper).lerp(cLower, 0.58).multiplyScalar(facetShade).clone();
      const cL = cFace.copy(cLower).multiplyScalar(facetShade * (k % 2 === 0 ? 1.04 : 0.97)).clone();

      // Upper slope triangles (top collar/apex -> mid break)
      if (rTop > 1e-4) {
        pushTri(topPts[k], midPts[k], midPts[kn], cU, cM, cM);
        pushTri(topPts[k], midPts[kn], topPts[kn], cU, cM, cU);
      } else {
        pushTri(topPts[k], midPts[k], midPts[kn], cL, cM, cM);
      }

      // Lower flared bough skirt triangles (mid break -> notched outer rim)
      pushTri(midPts[k], rimPts[k], rimPts[kn], cM, cL, cL);
      pushTri(midPts[k], rimPts[kn], midPts[kn], cM, cL, cM);

      // Solid shaded underside cap
      pushTri(rimPts[kn], rimPts[k], underCenter, underShadowCol, underShadowCol, underShadowCol);
    }

    const tg = new THREE.BufferGeometry();
    tg.setAttribute('position', new THREE.BufferAttribute(new Float32Array(verts), 3));
    tg.setAttribute('color', new THREE.BufferAttribute(new Float32Array(cols), 3));
    tg.rotateX(tiltX);
    tg.rotateZ(tiltZ);
    const tc = trunkCenterAt(cy);
    tg.translate(tc.x, cy, tc.z);
    tg.computeVertexNormals();
    foliageParts.push(tg);
  }

  const tierSpecs = [
    { cy: 1.12, rB: 1.68, rT: 0.28, h: 1.26, pts: detail === 'hero' ? 6 : 5 },
    { cy: 1.84, rB: 1.45, rT: 0.24, h: 1.20, pts: detail === 'hero' ? 6 : 5 },
    { cy: 2.54, rB: 1.22, rT: 0.20, h: 1.14, pts: detail === 'hero' ? 6 : 5 },
    { cy: 3.20, rB: 0.98, rT: 0.16, h: 1.08, pts: 5 },
    { cy: 3.82, rB: 0.72, rT: 0.11, h: 1.02, pts: 5 },
    { cy: 4.40, rB: 0.46, rT: 0.00, h: 1.12, pts: 5 },
  ];

  let rotAccum = rng() * Math.PI * 2;
  for (let i = 0; i < tierSpecs.length; i++) {
    const ts = tierSpecs[i];
    addNotchedFacetedTier({
      cy: ts.cy,
      rBottom: ts.rB * (0.95 + rng() * 0.10),
      rTop: ts.rT,
      height: ts.h * (0.96 + rng() * 0.08),
      points: ts.pts,
      rotY: rotAccum,
      tiltX: (rng() - 0.5) * 0.075,
      tiltZ: (rng() - 0.5) * 0.075,
      tierNorm: i / (tierSpecs.length - 1),
    });
    rotAccum += 0.56 + rng() * 0.22;
  }

  const mergedCrownGeo = mergeFlatGeometries(foliageParts, true);
  return { trunkGeo: mergedTrunkGeo, crownGeo: mergedCrownGeo };
}

function createHeroPineTree(scale, hueShift, barkMat, foliageMat, variantGeo) {
  const group = new THREE.Group();

  const trunk = new THREE.Mesh(variantGeo.trunkGeo, barkMat);
  trunk.scale.setScalar(scale);
  trunk.castShadow = true;
  trunk.receiveShadow = true;
  group.add(trunk);

  const foliagePivot = new THREE.Group();
  group.add(foliagePivot);

  const mat = foliageMat.clone();
  mat.color = new THREE.Color(0xffffff).offsetHSL(hueShift, 0.02, 0);
  const crown = new THREE.Mesh(variantGeo.crownGeo, mat);
  crown.scale.setScalar(scale);
  crown.castShadow = true;
  crown.receiveShadow = true;
  foliagePivot.add(crown);

  return { group, foliagePivot, scale };
}

// ============================================================================
// 2. CLEAN STYLIZED LOW-POLY MEADOW TUFTS, FERNS, BOULDERS & WILDFLOWERS
// ============================================================================
// Charming 4-blade stylized low-poly grass tuft (warm sunlit olive-emerald matte facets!)
function createGrassClumpGeometry() {
  const parts = [];
  const rng = mulberry32(7711);
  // Warm meadow olive-emerald base -> sunlit chartreuse-sage tip (melts naturally into meadow turf!)
  const rootCol = new THREE.Color(0x43762e);
  const midCol = new THREE.Color(0x63a13e);
  const tipCol = new THREE.Color(0x88c653);
  const tmp = new THREE.Color();

  const bladeCount = 4;
  for (let b = 0; b < bladeCount; b++) {
    const segs = 2;
    const h = 0.14 + rng() * 0.095;
    const wBase = 0.056 + rng() * 0.018;
    const curveOut = 0.055 + rng() * 0.048;
    const ang = (b / bladeCount) * Math.PI * 2 + (rng() - 0.5) * 0.52;
    const offR = 0.022 + rng() * 0.024;

    const vCount = (segs + 1) * 2;
    const pos = new Float32Array(vCount * 3);
    const uv = new Float32Array(vCount * 2);
    const col = new Float32Array(vCount * 3);
    const idx = [];

    for (let s = 0; s <= segs; s++) {
      const t = s / segs;
      const w = s === segs ? 0.004 : wBase * (1.0 - t * 0.42);
      const y = h * t;
      const zArc = curveOut * t * t;

      if (t < 0.5) tmp.copy(rootCol).lerp(midCol, t / 0.5);
      else tmp.copy(midCol).lerp(tipCol, (t - 0.5) / 0.5);

      for (let side = 0; side < 2; side++) {
        const vi = s * 2 + side;
        const lx = (side === 0 ? -0.5 : 0.5) * w;
        const lz = zArc + offR;

        pos[vi * 3] = lx * Math.cos(ang) + lz * Math.sin(ang);
        pos[vi * 3 + 1] = y;
        pos[vi * 3 + 2] = -lx * Math.sin(ang) + lz * Math.cos(ang);
        uv[vi * 2] = side;
        uv[vi * 2 + 1] = t;
        col[vi * 3] = tmp.r;
        col[vi * 3 + 1] = tmp.g;
        col[vi * 3 + 2] = tmp.b;
      }
      if (s < segs) {
        const a = s * 2;
        idx.push(a, a + 1, a + 2, a + 1, a + 3, a + 2);
      }
    }

    const bg = new THREE.BufferGeometry();
    bg.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    bg.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
    bg.setAttribute('color', new THREE.BufferAttribute(col, 3));
    bg.setIndex(idx);
    parts.push(bg);
  }

  return mergeFlatGeometries(parts, true);
}

// Crisp 7-Frond Stylized Faceted Woodland Fern Rosette (V-folded low-poly kite fronds!)
export function createSwordFernGeometry() {
  const parts = [];
  const baseCol = new THREE.Color(0x2d662f);
  const midCol = new THREE.Color(0x478c3d);
  const tipCol = new THREE.Color(0x70b64d);
  const tmp = new THREE.Color();

  const frondCount = 7;
  for (let f = 0; f < frondCount; f++) {
    const isInner = f % 2 === 1;
    const segs = 3;
    const len = isInner ? 0.36 : 0.45;
    const archH = isInner ? 0.28 : 0.22;
    const maxW = isInner ? 0.095 : 0.118;
    const ang = (f / frondCount) * Math.PI * 2 + (isInner ? 0.16 : 0.0);

    const vCount = (segs + 1) * 3;
    const pos = new Float32Array(vCount * 3);
    const uv = new Float32Array(vCount * 2);
    const col = new Float32Array(vCount * 3);
    const idx = [];

    for (let s = 0; s <= segs; s++) {
      const t = s / segs;
      const widthEnv = Math.sin(Math.pow(t, 0.75) * Math.PI) * maxW;
      const rOut = 0.025 + len * t;
      const yArc = archH * Math.sin(t * Math.PI * 0.72);

      if (t < 0.5) tmp.copy(baseCol).lerp(midCol, t / 0.5);
      else tmp.copy(midCol).lerp(tipCol, (t - 0.5) / 0.5);

      for (let k = 0; k < 3; k++) {
        const vi = s * 3 + k;
        const side = k - 1;
        const lx = side * widthEnv;
        const ly = yArc + (k === 1 ? 0.024 * (1 - t * 0.45) : 0);
        const lz = rOut;

        pos[vi * 3] = lx * Math.cos(ang) + lz * Math.sin(ang);
        pos[vi * 3 + 1] = ly;
        pos[vi * 3 + 2] = -lx * Math.sin(ang) + lz * Math.cos(ang);
        uv[vi * 2] = k * 0.5;
        uv[vi * 2 + 1] = t;

        const ribBright = k === 1 ? 1.08 : 0.96;
        col[vi * 3] = clamp(tmp.r * ribBright, 0, 1);
        col[vi * 3 + 1] = clamp(tmp.g * ribBright, 0, 1);
        col[vi * 3 + 2] = clamp(tmp.b * ribBright, 0, 1);
      }

      if (s < segs) {
        const b = s * 3;
        idx.push(b, b + 1, b + 3, b + 1, b + 4, b + 3);
        idx.push(b + 1, b + 2, b + 4, b + 2, b + 5, b + 4);
      }
    }

    const fg = new THREE.BufferGeometry();
    fg.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    fg.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
    fg.setAttribute('color', new THREE.BufferAttribute(col, 3));
    fg.setIndex(idx);
    parts.push(fg);
  }

  return mergeFlatGeometries(parts, true);
}

// Crisp Storybook Low-Poly Wildflower (faceted petals + golden center + neat basal leaves!)
function createWildflowerGeometry() {
  const parts = [];
  const paintSolid = (geo, r, g, b) => {
    const cnt = geo.attributes.position.count;
    const arr = new Float32Array(cnt * 3);
    for (let i = 0; i < cnt; i++) {
      arr[i * 3] = r;
      arr[i * 3 + 1] = g;
      arr[i * 3 + 2] = b;
    }
    geo.setAttribute('color', new THREE.BufferAttribute(arr, 3));
    return geo;
  };

  const stem = paintSolid(new THREE.CylinderGeometry(0.008, 0.011, 0.17, 5), 0.28, 0.56, 0.22);
  stem.translate(0, 0.085, 0);
  parts.push(stem);

  // Pair of neat faceted basal leaves at stem base
  for (let l = 0; l < 2; l++) {
    const leaf = paintSolid(new THREE.ConeGeometry(0.032, 0.095, 4), 0.26, 0.54, 0.21);
    leaf.scale(1.0, 1.0, 0.42);
    leaf.translate(0, 0.048, 0);
    leaf.rotateZ(l === 0 ? 0.62 : -0.62);
    leaf.rotateY(l * 2.4 + 0.4);
    parts.push(leaf);
  }

  // Faceted warm golden pollen center button
  const center = paintSolid(new THREE.OctahedronGeometry(0.024, 0), 1.0, 0.80, 0.18);
  center.scale(1.0, 0.55, 1.0);
  center.translate(0, 0.176, 0);
  parts.push(center);

  // 5 crisp faceted diamond petals (pure white vertex color so instanceColor tints cleanly!)
  for (let p = 0; p < 5; p++) {
    const ang = (p / 5) * Math.PI * 2;
    const petal = paintSolid(new THREE.OctahedronGeometry(0.035, 0), 1.0, 1.0, 1.0);
    petal.scale(0.68, 0.22, 1.18);
    petal.rotateX(-0.18);
    petal.translate(0, 0.172, 0.038);
    petal.rotateY(ang);
    parts.push(petal);
  }

  return mergeFlatGeometries(parts, true);
}

// Flat-Shaded Mossy Granite Boulder + Companion Stone + Crisp Moss Cap Slab!
function createStylizedBoulder(radius, seed = 1) {
  const group = new THREE.Group();

  const rockMat = new THREE.MeshStandardMaterial({
    color: 0x988a78,
    roughness: 0.91,
    metalness: 0.04,
    envMapIntensity: 0.15,
    flatShading: true,
  });
  const subRockMat = new THREE.MeshStandardMaterial({
    color: 0x877968,
    roughness: 0.92,
    metalness: 0.04,
    envMapIntensity: 0.15,
    flatShading: true,
  });
  const mossMat = new THREE.MeshStandardMaterial({
    color: 0x4e7f3d,
    roughness: 0.91,
    metalness: 0.0,
    envMapIntensity: 0.14,
    flatShading: true,
  });

  const mainGeo = chiselPolyhedronVertices(new THREE.IcosahedronGeometry(radius, 0), seed * 17 + 3, 0.12, true);
  const rock = new THREE.Mesh(mainGeo, rockMat);
  rock.scale.set(1.20, 0.72, 1.02);
  rock.position.y = radius * 0.40;
  rock.castShadow = true;
  rock.receiveShadow = true;
  group.add(rock);

  // Companion angular stone nestled at the base
  const subGeo = chiselPolyhedronVertices(new THREE.DodecahedronGeometry(radius * 0.48, 0), seed * 31 + 7, 0.10, true);
  const subRock = new THREE.Mesh(subGeo, subRockMat);
  subRock.scale.set(1.12, 0.62, 0.96);
  subRock.position.set(radius * 0.70, radius * 0.22, radius * 0.30);
  subRock.rotation.y = 0.8 + seed * 0.5;
  subRock.castShadow = true;
  subRock.receiveShadow = true;
  group.add(subRock);

  // Crisp flat-shaded moss cap slab resting on top
  const mossGeo = chiselPolyhedronVertices(new THREE.DodecahedronGeometry(radius * 0.62, 0), seed * 43 + 11, 0.08, false);
  const moss = new THREE.Mesh(mossGeo, mossMat);
  moss.scale.set(1.14, 0.30, 0.94);
  moss.position.set(radius * 0.06, radius * 0.74, -radius * 0.05);
  moss.receiveShadow = true;
  group.add(moss);

  return group;
}

// Stylized Faceted Fallen Timber Log with Sapwood Ends, Moss Slabs & Woodland Toadstools
function createFallenMossLog(barkMat) {
  const group = new THREE.Group();
  const rawLog = new THREE.CylinderGeometry(0.17, 0.22, 1.95, 8, 3);
  rawLog.rotateZ(Math.PI / 2);
  const lPos = rawLog.attributes.position;
  for (let i = 0; i < lPos.count; i++) {
    const x = lPos.getX(i);
    const z = lPos.getZ(i);
    lPos.setZ(i, z + Math.sin(x * 1.3) * 0.06);
  }
  const logGeo = rawLog.toNonIndexed();
  rawLog.dispose();
  logGeo.computeVertexNormals();

  const log = new THREE.Mesh(logGeo, barkMat);
  log.position.y = 0.16;
  log.castShadow = true;
  log.receiveShadow = true;
  group.add(log);

  const endMat = new THREE.MeshStandardMaterial({ color: 0xc49565, roughness: 0.88, flatShading: true });
  for (const [ex, er] of [
    [-0.976, 0.21],
    [0.976, 0.165],
  ]) {
    const cap = new THREE.Mesh(new THREE.CircleGeometry(er, 8), endMat);
    cap.rotation.y = ex > 0 ? Math.PI / 2 : -Math.PI / 2;
    cap.position.set(ex, 0.16, Math.sin(ex * 1.3) * 0.06);
    group.add(cap);
  }

  const mossMat = new THREE.MeshStandardMaterial({
    color: 0x4c803b,
    roughness: 0.91,
    envMapIntensity: 0.14,
    flatShading: true,
  });
  for (const [mx, my, mz, sx, sy, sz] of [
    [-0.22, 0.31, 0.02, 1.75, 0.42, 0.86],
    [0.36, 0.29, 0.05, 1.15, 0.36, 0.76],
  ]) {
    const moss = new THREE.Mesh(new THREE.DodecahedronGeometry(0.22, 0), mossMat);
    moss.position.set(mx, my, mz);
    moss.scale.set(sx, sy, sz);
    moss.receiveShadow = true;
    group.add(moss);
  }

  // Pair of cute faceted woodland toadstools
  const capMat = new THREE.MeshStandardMaterial({ color: 0xd94e3b, roughness: 0.76, flatShading: true });
  const stalkMat = new THREE.MeshStandardMaterial({ color: 0xf4ecd8, roughness: 0.85, flatShading: true });
  for (const [mx, mz, s] of [
    [0.28, 0.06, 1.0],
    [0.44, -0.04, 0.74],
  ]) {
    const stalk = new THREE.Mesh(new THREE.CylinderGeometry(0.022 * s, 0.030 * s, 0.11 * s, 6), stalkMat);
    stalk.position.set(mx, 0.34 + 0.04 * s, mz);
    group.add(stalk);
    const cap = new THREE.Mesh(new THREE.ConeGeometry(0.082 * s, 0.068 * s, 7), capMat);
    cap.position.set(mx, 0.40 + 0.06 * s, mz);
    group.add(cap);
  }

  return group;
}

// ============================================================================
// 3. ANGULAR STYLIZED VOLCANIC BASALT DARK CAVE (MATTE #22272F + MOSS SLABS!)
// ============================================================================
function createVolcanicDarkCave(fernGeo, fernMat) {
  const group = new THREE.Group();

  // Exact 3.6m deep pitch-black interior cavern light-trap (kept 100% intact for Dark Cave rovers!)
  const pitchBlackMat = new THREE.MeshBasicMaterial({
    color: 0x000000,
    fog: false,
    side: THREE.DoubleSide,
  });

  const backWall = new THREE.Mesh(new THREE.BoxGeometry(4.6, 2.6, 0.7), pitchBlackMat);
  backWall.position.set(0, 1.25, -2.75);
  group.add(backWall);

  const leftWall = new THREE.Mesh(new THREE.BoxGeometry(0.7, 2.6, 4.0), pitchBlackMat);
  leftWall.position.set(-2.15, 1.25, -0.95);
  group.add(leftWall);

  const rightWall = new THREE.Mesh(new THREE.BoxGeometry(0.7, 2.6, 4.0), pitchBlackMat);
  rightWall.position.set(2.15, 1.25, -0.95);
  group.add(rightWall);

  const ceiling = new THREE.Mesh(new THREE.BoxGeometry(4.8, 0.65, 4.1), pitchBlackMat);
  ceiling.position.set(0, 2.42, -0.90);
  group.add(ceiling);

  const floor = new THREE.Mesh(new THREE.PlaneGeometry(4.5, 4.1), pitchBlackMat);
  floor.rotation.x = -Math.PI / 2;
  floor.position.set(0, 0.02, -0.90);
  group.add(floor);

  // Crisp, angular, flat-shaded charcoal-basalt rock blocks (#22272F matte volcanic slate!)
  const basaltMat = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 0.93,
    metalness: 0.04,
    envMapIntensity: 0.14,
    flatShading: true,
  });

  function makeBasaltFacetBlock(x, y, z, sx, sy, sz, rx, ry, rz, hexCol, seed, useIco = false) {
    const baseGeo = useIco ? new THREE.IcosahedronGeometry(1.0, 0) : new THREE.DodecahedronGeometry(1.0, 0);
    chiselPolyhedronVertices(baseGeo, seed, 0.11, true);
    baseGeo.scale(sx, sy, sz);
    baseGeo.rotateX(rx);
    baseGeo.rotateY(ry);
    baseGeo.rotateZ(rz);
    baseGeo.translate(x, y, z);

    const fg = baseGeo.index ? baseGeo.toNonIndexed() : baseGeo;
    fg.computeVertexNormals();
    const vCnt = fg.attributes.position.count;
    const cols = new Float32Array(vCnt * 3);
    const baseC = new THREE.Color(hexCol);
    const faceRng = mulberry32(seed * 97 + 13);
    const isBasalt = hexCol < 0x350000;
    for (let t = 0; t < vCnt; t += 3) {
      const shade = 0.94 + faceRng() * 0.12;
      const r = clamp(baseC.r * shade * (isBasalt ? 1.10 : 1.0), 0, 1);
      const g = clamp(baseC.g * shade * (isBasalt ? 1.25 : 1.0), 0, 1);
      const b = clamp(baseC.b * shade * (isBasalt ? 2.05 : 1.0), 0, 1);
      for (let k = 0; k < 3; k++) {
        cols[(t + k) * 3] = r;
        cols[(t + k) * 3 + 1] = g;
        cols[(t + k) * 3 + 2] = b;
      }
    }
    fg.setAttribute('color', new THREE.BufferAttribute(cols, 3));
    return fg;
  }

  // Angular volcanic basalt pillar & arch blocks framing the wide unobstructed +Z cavern mouth
  const basaltSpecs = [
    // Front mouth flanking basalt pillars (clear inner opening x in [-1.75, +1.75])
    [-2.52, 1.08, 0.86, 0.86, 1.38, 1.02, 0.06, 0.28, -0.08, 0x22272f, 11, false],
    [2.52, 1.08, 0.86, 0.86, 1.38, 1.02, 0.05, -0.32, 0.08, 0x1d222a, 17, false],
    // Mid-flank basalt buttresses
    [-2.68, 1.32, -0.62, 1.02, 1.62, 1.32, -0.04, 0.42, -0.06, 0x1c2128, 23, true],
    [2.68, 1.32, -0.62, 1.02, 1.62, 1.32, -0.04, -0.38, 0.06, 0x22272f, 29, true],
    [-2.58, 1.48, -2.08, 1.08, 1.75, 1.28, 0.08, 0.18, -0.05, 0x252b34, 37, false],
    [2.58, 1.48, -2.08, 1.08, 1.75, 1.28, 0.08, -0.22, 0.05, 0x1c2028, 41, false],
    // Stepped angular rear crag massif
    [-1.48, 1.66, -3.12, 1.32, 1.92, 0.98, -0.08, 0.15, 0.04, 0x22272f, 47, true],
    [0.02, 1.96, -3.22, 1.48, 2.26, 1.06, -0.06, 0.04, 0.0, 0x1b2027, 53, false],
    [1.48, 1.64, -3.12, 1.32, 1.88, 0.98, -0.08, -0.16, -0.04, 0x242a33, 59, true],
    // Chiseled basalt archway lintel & upper roof slabs (clear mouth ceiling y >= 2.18)
    [-1.42, 2.66, 0.68, 1.18, 0.50, 1.04, 0.04, -0.18, -0.08, 0x262c36, 67, false],
    [0.0, 2.78, 0.78, 1.42, 0.54, 1.08, 0.06, 0.05, 0.0, 0x22272f, 71, false],
    [1.42, 2.66, 0.68, 1.18, 0.50, 1.04, 0.04, 0.18, 0.08, 0x1d222a, 79, false],
    [-1.02, 2.94, -0.82, 1.46, 0.64, 1.42, -0.04, 0.24, -0.05, 0x22272f, 83, true],
    [1.02, 2.90, -0.82, 1.46, 0.62, 1.42, -0.04, -0.22, 0.05, 0x272d37, 89, false],
    [-0.25, 3.22, -1.96, 1.65, 0.74, 1.36, -0.06, 0.14, 0.03, 0x20252d, 97, false],
    // Angular talus skirt boulders rooting the basalt outcrop into the clearing floor
    [-3.18, 0.44, 0.42, 0.76, 0.52, 0.84, 0.1, 0.52, -0.12, 0x272d37, 103, false],
    [3.15, 0.40, 0.48, 0.72, 0.48, 0.80, -0.1, -0.45, 0.12, 0x1e232b, 109, true],
    [-3.28, 0.55, -1.25, 0.68, 0.64, 0.78, 0.05, 0.8, 0.0, 0x22272f, 113, false],
  ];

  const cliffParts = basaltSpecs.map((s) => makeBasaltFacetBlock(...s));
  const mergedCliff = new THREE.Mesh(mergeFlatGeometries(cliffParts, true), basaltMat);
  mergedCliff.castShadow = true;
  mergedCliff.receiveShadow = true;
  group.add(mergedCliff);

  // Distinct crisp flat-shaded moss cap slabs (#4E733F) nestled flush atop the upper basalt crags!
  const mossCapMat = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 0.92,
    metalness: 0.0,
    envMapIntensity: 0.13,
    flatShading: true,
  });

  const mossSlabSpecs = [
    [0.0, 3.08, 0.72, 1.15, 0.34, 0.84, 0.05, 0.08, 0.0, 0x4a703b, 201, false],
    [-1.28, 2.94, 0.62, 0.88, 0.30, 0.76, 0.04, -0.20, -0.07, 0x4e733f, 211, false],
    [1.28, 2.94, 0.62, 0.88, 0.30, 0.76, 0.04, 0.20, 0.07, 0x446837, 223, false],
    [-0.92, 3.32, -0.80, 1.14, 0.36, 1.06, -0.03, 0.30, -0.04, 0x4e733f, 229, false],
    [0.95, 3.28, -0.82, 1.10, 0.35, 1.00, -0.03, -0.25, 0.04, 0x486e3a, 239, false],
    [-0.22, 3.66, -1.92, 1.24, 0.38, 1.02, -0.05, 0.16, 0.02, 0x4c723d, 251, false],
  ];
  const mossParts = mossSlabSpecs.map((s) => makeBasaltFacetBlock(...s));
  const mergedMossCaps = new THREE.Mesh(mergeFlatGeometries(mossParts, true), mossCapMat);
  mergedMossCaps.castShadow = true;
  mergedMossCaps.receiveShadow = true;
  group.add(mergedMossCaps);

  // Stylized ferns tucked into the base crevices & upper moss terrace
  if (fernGeo && fernMat) {
    for (const [fx, fy, fz, fsc, frot] of [
      [-3.02, 0.02, 1.18, 1.12, 0.4],
      [2.98, 0.02, 1.12, 1.08, 2.2],
      [-0.88, 3.62, -0.55, 0.86, 1.1],
      [0.92, 3.58, -0.68, 0.84, 3.6],
    ]) {
      const fm = new THREE.Mesh(fernGeo, fernMat);
      fm.position.set(fx, fy, fz);
      fm.scale.setScalar(fsc);
      fm.rotation.y = frot;
      fm.castShadow = true;
      fm.receiveShadow = true;
      group.add(fm);
    }
  }

  return group;
}

// ============================================================================
// 4. SPARKLING POND (GLSL CAUSTICS + LILY PADS + SWAYING CATTAILS)
// ============================================================================
function createHighFiPond(rockTex) {
  const group = new THREE.Group();

  // Recessed emerald-slate pond basin beneath translucent GLSL water
  const basinMat = new THREE.MeshStandardMaterial({ color: 0x073b44, roughness: 0.95 });
  const basin = new THREE.Mesh(new THREE.CircleGeometry(POND_RADIUS + 0.08, 56), basinMat);
  basin.rotation.x = -Math.PI / 2;
  basin.position.y = 0.018;
  group.add(basin);

  // Organic undulating wet-to-dry river pebble shoreline bank!
  const shoreGeo = new THREE.RingGeometry(POND_RADIUS - 0.16, POND_RADIUS + 0.54, 64, 3);
  shoreGeo.rotateX(-Math.PI / 2);
  const sPos = shoreGeo.attributes.position;
  const sCol = new Float32Array(sPos.count * 3);
  const wetCol = new THREE.Color(0x524c42);
  const dryCol = new THREE.Color(0xb5a486);
  const mossEdgeCol = new THREE.Color(0x5e7848);
  const tmp = new THREE.Color();

  for (let i = 0; i < sPos.count; i++) {
    const x = sPos.getX(i);
    const z = sPos.getZ(i);
    const ang = Math.atan2(z, x);
    const r = Math.hypot(x, z);
    const organic = 1.0 - 0.035 * Math.sin(ang * 5.0 + 0.6) - 0.022 * Math.cos(ang * 8.0 - 1.1);
    const uShore = clamp((r - (POND_RADIUS - 0.16)) / 0.70, 0, 1);
    sPos.setXYZ(i, x * organic, 0.026 + Math.sin(uShore * Math.PI) * 0.022, z * organic);

    if (uShore < 0.45) tmp.copy(wetCol).lerp(dryCol, uShore / 0.45);
    else tmp.copy(dryCol).lerp(mossEdgeCol, (uShore - 0.45) / 0.55);
    sCol[i * 3] = tmp.r;
    sCol[i * 3 + 1] = tmp.g;
    sCol[i * 3 + 2] = tmp.b;
  }
  shoreGeo.setAttribute('color', new THREE.BufferAttribute(sCol, 3));
  shoreGeo.computeVertexNormals();

  const shoreMat = new THREE.MeshStandardMaterial({
    vertexColors: true,
    map: rockTex.map,
    normalMap: rockTex.normalMap,
    roughness: 0.76,
    metalness: 0.04,
  });
  const shore = new THREE.Mesh(shoreGeo, shoreMat);
  shore.receiveShadow = true;
  group.add(shore);

  // Custom GLSL animated water disc
  const waterMat = createPondWaterShaderMaterial();
  const waterDisc = new THREE.Mesh(new THREE.CircleGeometry(POND_RADIUS, 64), waterMat);
  waterDisc.rotation.x = -Math.PI / 2;
  waterDisc.position.y = 0.068;
  group.add(waterDisc);

  // Stylized low-poly central spring cairn on Layer 0 + optical shimmer glints on Layer 2
  // (mainCamera sees smooth GLSL lily-pad water on Layer 0; panoCamera & robotCamera also enable Layer 2!)
  const cairnMat = new THREE.MeshStandardMaterial({
    color: 0x7d766b,
    roughness: 0.85,
    flatShading: true,
  });
  for (const [cx, cy, cz, sx, sy, sz] of [
    [0.0, 0.10, 0.0, 0.36, 0.20, 0.34],
    [-0.18, 0.08, 0.14, 0.24, 0.15, 0.22],
    [0.19, 0.08, -0.12, 0.22, 0.14, 0.24],
  ]) {
    const rk = new THREE.Mesh(new THREE.DodecahedronGeometry(1, 0), cairnMat);
    rk.position.set(cx, cy, cz);
    rk.scale.set(sx, sy, sz);
    group.add(rk);
  }

  const sparkleMeshes = [];
  const sparkleGeo = new THREE.OctahedronGeometry(0.105, 0);
  const sparkleMats = [0xcffafe, 0x67e8f9, 0x2dd4bf, 0x06b6d4, 0x22d3ee].map(
    (col) => new THREE.MeshBasicMaterial({ color: col, fog: false })
  );
  for (let i = 0; i < 30; i++) {
    const m = new THREE.Mesh(sparkleGeo, sparkleMats[i % sparkleMats.length]);
    m.layers.set(2);
    group.add(m);
    sparkleMeshes.push(m);
  }

  // Crisp low-profile flat-shaded river cobbles along shoreline (kept low so aqua water stays wide open!)
  const stoneMat = new THREE.MeshStandardMaterial({
    color: 0x857e72,
    roughness: 0.86,
    metalness: 0.04,
    envMapIntensity: 0.14,
    flatShading: true,
  });
  const stoneGeo = new THREE.DodecahedronGeometry(0.18, 0);
  for (let i = 0; i < 10; i++) {
    const ang = (i / 10) * Math.PI * 2 + 0.22;
    const r = POND_RADIUS + 0.22 + (i % 2) * 0.10;
    const st = new THREE.Mesh(stoneGeo, stoneMat);
    st.position.set(Math.cos(ang) * r, 0.045, Math.sin(ang) * r);
    st.scale.set(1.2, 0.34, 0.9);
    st.rotation.y = ang + 0.4;
    st.castShadow = true;
    st.receiveShadow = true;
    group.add(st);
  }

  // Floating Notched Water-Lily Pads + Cream Lotus Blooms!
  const padMat = new THREE.MeshStandardMaterial({ color: 0x2f7a3e, roughness: 0.52 });
  const lilyBloomMat = new THREE.MeshStandardMaterial({ color: 0xfff7e6, roughness: 0.4 });
  const padGeo = new THREE.CircleGeometry(0.19, 20, 0.18, Math.PI * 2 - 0.36);
  padGeo.rotateX(-Math.PI / 2);
  for (const [lx, lz, sc, rot, hasBloom] of [
    [-1.25, -0.85, 1.05, 0.4, true],
    [-1.52, -0.52, 0.82, 2.1, false],
    [1.18, 1.05, 0.96, 3.8, true],
    [1.45, 0.78, 0.75, 1.2, false],
    [-0.65, 1.42, 0.88, 5.0, false],
  ]) {
    const lp = new THREE.Mesh(padGeo, padMat);
    lp.position.set(lx, 0.074, lz);
    lp.scale.setScalar(sc);
    lp.rotation.y = rot;
    group.add(lp);
    if (hasBloom) {
      const bl = new THREE.Mesh(new THREE.SphereGeometry(0.052, 10, 8), lilyBloomMat);
      bl.scale.set(1.1, 0.65, 1.1);
      bl.position.set(lx + 0.02, 0.095, lz - 0.02);
      group.add(bl);
    }
  }

  // Clustered Swaying Cattails & Long Arched Reed Blades
  const reedMat = new THREE.MeshStandardMaterial({ color: 0x3f7a33, roughness: 0.82 });
  const catMat = new THREE.MeshStandardMaterial({ color: 0x54331d, roughness: 0.9 });
  const reedPivots = [];
  for (const ang of [0.52, 0.66, 0.80, 2.58, 2.74, 2.88, 4.62, 4.78]) {
    const r = POND_RADIUS + 0.12;
    const rx = Math.cos(ang) * r;
    const rz = Math.sin(ang) * r;
    const rGrp = new THREE.Group();
    rGrp.position.set(rx, 0.02, rz);

    const h = 0.86 + ((ang * 7) % 0.28);
    const stalk = new THREE.Mesh(new THREE.CylinderGeometry(0.015, 0.024, h, 8), reedMat);
    stalk.position.y = h * 0.5;
    stalk.castShadow = true;
    rGrp.add(stalk);

    const head = new THREE.Mesh(new THREE.CapsuleGeometry(0.034, 0.16, 4, 8), catMat);
    head.position.y = h * 0.82;
    rGrp.add(head);

    // 2 graceful flanking reed leaves
    for (const side of [-1, 1]) {
      const leaf = new THREE.Mesh(new THREE.ConeGeometry(0.022, h * 0.78, 4), reedMat);
      leaf.scale.set(1.0, 1.0, 0.35);
      leaf.position.set(side * 0.04, h * 0.38, 0);
      leaf.rotation.z = -side * 0.16;
      rGrp.add(leaf);
    }

    group.add(rGrp);
    reedPivots.push({ grp: rGrp, phase: ang * 3.1 });
  }

  let sparkleRng = mulberry32(9901);
  function resetSparkleSeed(s) {
    sparkleRng = mulberry32((s ^ 0x51a7c3) >>> 0);
  }

  function updatePond(time, sunDir, { advanceSparkles = true } = {}) {
    waterMat.uniforms.uTime.value = time;
    if (sunDir) waterMat.uniforms.uSunDir.value.copy(sunDir);

    for (let i = 0; i < reedPivots.length; i++) {
      const rp = reedPivots[i];
      rp.grp.rotation.z = Math.sin(time * 1.6 + rp.phase) * 0.055;
      rp.grp.rotation.x = Math.cos(time * 1.2 + rp.phase) * 0.035;
    }

    if (!advanceSparkles) return;

    for (let i = 0; i < sparkleMeshes.length; i++) {
      const m = sparkleMeshes[i];
      const isSpring = i < 14;
      const ang = sparkleRng() * Math.PI * 2;
      const rad = isSpring
        ? Math.sqrt(sparkleRng()) * 0.68
        : 0.32 + Math.sqrt(sparkleRng()) * (POND_RADIUS * 0.88 - 0.32);
      const y = isSpring ? 0.12 + sparkleRng() * 0.48 : 0.08 + sparkleRng() * 0.18;
      m.position.set(Math.cos(ang) * rad, y, Math.sin(ang) * rad);
      const s = (isSpring ? 0.78 : 0.68) + sparkleRng() * 0.82;
      m.scale.set(s * (isSpring ? 0.92 : 1.15), s * (isSpring ? 1.45 : 0.68), s * (isSpring ? 0.92 : 1.15));
      m.rotation.set(sparkleRng() * 0.6, sparkleRng() * Math.PI, sparkleRng() * 0.6);
      m.material = sparkleMats[Math.floor(sparkleRng() * sparkleMats.length)];
      m.visible = sparkleRng() > 0.22;
    }
  }

  updatePond(0);
  return { group, waterMat, updatePond, resetSparkleSeed };
}

// ============================================================================
// 5. ARCHITECTURAL BRUSHED-BRONZE & AMBER PHOTOVOLTAIC SOLAR CHARGING PAD
// ============================================================================
function createHighFiSolarPad(rockTex) {
  const group = new THREE.Group();

  const stoneRimMat = new THREE.MeshStandardMaterial({
    color: 0x888176,
    map: rockTex.map,
    normalMap: rockTex.normalMap,
    roughness: 0.84,
  });
  const stoneRim = new THREE.Mesh(
    new THREE.CylinderGeometry(CHARGER_RADIUS + 0.24, CHARGER_RADIUS + 0.38, 0.075, 32),
    stoneRimMat
  );
  stoneRim.position.y = 0.038;
  stoneRim.receiveShadow = true;
  group.add(stoneRim);

  const bronzeFrameMat = new THREE.MeshStandardMaterial({
    color: 0x5c462c,
    roughness: 0.46,
    metalness: 0.35,
  });
  const brassTrimMat = new THREE.MeshStandardMaterial({
    color: 0xdba63b,
    roughness: 0.26,
    metalness: 0.84,
  });

  const base = new THREE.Mesh(
    new THREE.CylinderGeometry(CHARGER_RADIUS, CHARGER_RADIUS + 0.09, 0.105, 16),
    bronzeFrameMat
  );
  base.position.y = 0.062;
  base.receiveShadow = true;
  group.add(base);

  // Warm glowing amber perimeter induction ring (also aids rover solar detection!)
  const trimMat = new THREE.MeshBasicMaterial({ color: 0xffc300, fog: false });
  const trim = new THREE.Mesh(
    new THREE.RingGeometry(CHARGER_RADIUS - 0.16, CHARGER_RADIUS - 0.04, 48),
    trimMat
  );
  trim.rotation.x = -Math.PI / 2;
  trim.position.y = 0.118;
  group.add(trim);

  // 9 High-Craft Golden-Amber Photovoltaic Glass Cells with Metallic Busbar Grid!
  const cellMat = new THREE.MeshStandardMaterial({
    color: 0xffcc24,
    emissive: 0xe69100,
    emissiveIntensity: 0.78,
    roughness: 0.24,
    metalness: 0.18,
  });
  const cellGeo = new THREE.BoxGeometry(0.75, 0.032, 0.75);
  const busbarGeo = new THREE.BoxGeometry(0.752, 0.036, 0.014);
  for (let gx = -1; gx <= 1; gx++) {
    for (let gz = -1; gz <= 1; gz++) {
      const cx = gx * 0.83;
      const cz = gz * 0.83;
      const cell = new THREE.Mesh(cellGeo, cellMat);
      cell.position.set(cx, 0.116, cz);
      cell.receiveShadow = true;
      group.add(cell);

      // Subtle brass photovoltaic busbars across each solar cell
      for (const bz of [-0.18, 0.18]) {
        const bar = new THREE.Mesh(busbarGeo, brassTrimMat);
        bar.position.set(cx, 0.117, cz + bz);
        group.add(bar);
      }
    }
  }

  // 4 Architectural Machined-Brass Corner Bollard Lanterns at rover eye-level (y = 0.58m)
  const bollardGeo = new THREE.CylinderGeometry(0.056, 0.072, 0.46, 14);
  const lensMat = new THREE.MeshBasicMaterial({ color: 0xffd01c, fog: false });
  const capGeo = new THREE.ConeGeometry(0.115, 0.068, 14);

  for (let i = 0; i < 4; i++) {
    const ang = (i * Math.PI) / 2 + Math.PI / 4;
    const px = Math.cos(ang) * (CHARGER_RADIUS - 0.10);
    const pz = Math.sin(ang) * (CHARGER_RADIUS - 0.10);

    const post = new THREE.Mesh(bollardGeo, bronzeFrameMat);
    post.position.set(px, 0.28, pz);
    post.castShadow = true;
    group.add(post);

    const lanternGlass = new THREE.Mesh(new THREE.CylinderGeometry(0.088, 0.088, 0.26, 14), lensMat);
    lanternGlass.position.set(px, 0.62, pz);
    group.add(lanternGlass);

    const hood = new THREE.Mesh(capGeo, brassTrimMat);
    hood.position.set(px, 0.78, pz);
    hood.castShadow = true;
    group.add(hood);
  }

  // Angled Backlit Golden Photovoltaic Collector Array along the outer (+X) rim facing the clearing:
  // iconic Firewatch field-station silhouette + unmistakable multi-pixel golden cue from across the clearing!
  const arrayPivot = new THREE.Group();
  arrayPivot.position.set(CHARGER_RADIUS - 0.12, 0.58, 0);
  arrayPivot.rotation.z = 0.38; // tilted 22 deg toward the clearing (-X) and sky (+Y)
  const arrayFrame = new THREE.Mesh(new THREE.BoxGeometry(0.08, 0.96, 2.45), bronzeFrameMat);
  arrayFrame.castShadow = true;
  arrayPivot.add(arrayFrame);

  const arrayGlowMat = new THREE.MeshBasicMaterial({ color: 0xffcf24, fog: false });
  const arrayFace = new THREE.Mesh(new THREE.PlaneGeometry(0.86, 2.30), arrayGlowMat);
  arrayFace.rotation.y = -Math.PI / 2;
  arrayFace.rotation.z = Math.PI / 2;
  arrayFace.position.set(-0.046, 0, 0);
  arrayPivot.add(arrayFace);

  // Brass divider mullions across the solar collector array
  for (const mz of [-0.76, 0.0, 0.76]) {
    const mullion = new THREE.Mesh(new THREE.BoxGeometry(0.095, 0.94, 0.032), brassTrimMat);
    mullion.position.set(0, 0, mz);
    arrayPivot.add(mullion);
  }
  group.add(arrayPivot);

  return { group };
}

// ============================================================================
// 6. STORYBOOK ROYAL-BLUE SONGBIRD (BELOVED ORIGINAL PROPORTIONS + CATCHLIGHT!)
// ============================================================================
export function createBluebird(variantIndex = 0) {
  const palettes = [
    { body: 0x126cf0, crown: 0x0b48ba, wing: 0x249eff, tip: 0x093ea3, belly: 0xffdeb0 },
    { body: 0x187ef7, crown: 0x0e52c7, wing: 0x32afff, tip: 0x0c46b0, belly: 0xffe8bd },
    { body: 0x1062e6, crown: 0x0940a8, wing: 0x1e92f2, tip: 0x083691, belly: 0xffd29e },
  ];
  const pal = palettes[variantIndex % palettes.length];

  const root = new THREE.Group();

  const bodyMat = new THREE.MeshStandardMaterial({
    color: pal.body,
    emissive: 0x07348c,
    emissiveIntensity: 0.26,
    roughness: 0.72,
    metalness: 0.02,
    envMapIntensity: 0.14,
  });
  const crownMat = new THREE.MeshStandardMaterial({
    color: pal.crown,
    emissive: 0x062975,
    emissiveIntensity: 0.26,
    roughness: 0.74,
    metalness: 0.02,
    envMapIntensity: 0.14,
  });
  const wingMat = new THREE.MeshStandardMaterial({
    color: pal.wing,
    emissive: 0x0944ad,
    emissiveIntensity: 0.26,
    roughness: 0.68,
    metalness: 0.02,
    envMapIntensity: 0.16,
  });
  const wingTipMat = new THREE.MeshStandardMaterial({
    color: pal.tip,
    emissive: 0x05266e,
    emissiveIntensity: 0.24,
    roughness: 0.72,
    metalness: 0.02,
    envMapIntensity: 0.14,
  });
  const bellyMat = new THREE.MeshStandardMaterial({
    color: pal.belly,
    roughness: 0.80,
    metalness: 0.0,
    envMapIntensity: 0.16,
  });
  const beakMat = new THREE.MeshStandardMaterial({
    color: 0xff9b14,
    emissive: 0x452000,
    emissiveIntensity: 0.30,
    roughness: 0.42,
    flatShading: true,
  });
  const eyeWhiteMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
  const eyeBlackMat = new THREE.MeshPhysicalMaterial({
    color: 0x080a10,
    roughness: 0.06,
    metalness: 0.08,
    clearcoat: 1.0,
    clearcoatRoughness: 0.04,
  });
  const footMat = new THREE.MeshStandardMaterial({
    color: 0xe68419,
    roughness: 0.68,
    flatShading: true,
  });

  // Plump oval songbird body (front faces -Z)
  const body = new THREE.Mesh(new THREE.SphereGeometry(0.29, 36, 28), bodyMat);
  body.scale.set(0.92, 0.92, 1.32);
  body.castShadow = true;
  root.add(body);

  // Warm cream-peach chest/belly patch (clean curved intersection at 1080p closeup!)
  const belly = new THREE.Mesh(new THREE.SphereGeometry(0.255, 34, 26), bellyMat);
  belly.scale.set(0.86, 0.84, 1.05);
  belly.position.set(0, -0.07, -0.11);
  root.add(belly);

  // Head pivot for expressive head bobbing/tilting
  const headPivot = new THREE.Group();
  headPivot.position.set(0, 0.22, -0.27);
  root.add(headPivot);

  const head = new THREE.Mesh(new THREE.SphereGeometry(0.225, 32, 24), crownMat);
  head.scale.set(0.98, 0.96, 1.05);
  head.castShadow = true;
  headPivot.add(head);

  // Subtle tucked cheek highlight patches (flush with round songbird head contour)
  const cheekGeo = new THREE.SphereGeometry(0.102, 18, 14);
  const cheekL = new THREE.Mesh(cheekGeo, bodyMat);
  cheekL.scale.set(0.62, 0.78, 0.92);
  cheekL.position.set(-0.148, -0.038, -0.082);
  headPivot.add(cheekL);
  const cheekR = new THREE.Mesh(cheekGeo, bodyMat);
  cheekR.scale.set(0.62, 0.78, 0.92);
  cheekR.position.set(0.148, -0.038, -0.082);
  headPivot.add(cheekR);

  // Cute warm golden-orange beak pointing along -Z
  const beak = new THREE.Mesh(new THREE.ConeGeometry(0.090, 0.27, 10), beakMat);
  beak.rotation.x = -Math.PI / 2;
  beak.position.set(0, -0.02, -0.282);
  beak.castShadow = true;
  headPivot.add(beak);

  // Crisp bright white-ringed eyes + glossy black pupils + cheerful catchlight glints!
  const ringGeo = new THREE.SphereGeometry(0.068, 18, 14);
  const pupilGeo = new THREE.SphereGeometry(0.048, 18, 14);
  const glintMainGeo = new THREE.SphereGeometry(0.013, 10, 8);
  const glintSubGeo = new THREE.SphereGeometry(0.0065, 8, 6);
  for (const side of [-1, 1]) {
    const ring = new THREE.Mesh(ringGeo, eyeWhiteMat);
    ring.position.set(side * 0.16, 0.04, -0.11);
    headPivot.add(ring);

    const pupil = new THREE.Mesh(pupilGeo, eyeBlackMat);
    pupil.position.set(side * 0.185, 0.042, -0.135);
    headPivot.add(pupil);

    const glintMain = new THREE.Mesh(glintMainGeo, eyeWhiteMat);
    glintMain.position.set(side * 0.219, 0.060, -0.155);
    headPivot.add(glintMain);

    const glintSub = new THREE.Mesh(glintSubGeo, eyeWhiteMat);
    glintSub.position.set(side * 0.223, 0.028, -0.121);
    headPivot.add(glintSub);
  }

  // Articulated Crisp Bright-Sky Left & Right Wings (compact & cozy when perched, wide when flying!)
  function makeWing(side) {
    const pivot = new THREE.Group();
    pivot.position.set(side * 0.20, 0.075, -0.03);

    const innerWing = new THREE.Mesh(new THREE.BoxGeometry(0.38, 0.072, 0.31), wingMat);
    innerWing.position.set(side * 0.18, 0, 0.04);
    innerWing.castShadow = true;
    pivot.add(innerWing);

    const outerWing = new THREE.Mesh(new THREE.BoxGeometry(0.29, 0.052, 0.22), wingTipMat);
    outerWing.position.set(side * 0.44, -0.01, 0.10);
    outerWing.rotation.y = -side * 0.22;
    outerWing.castShadow = true;
    pivot.add(outerWing);

    return pivot;
  }

  const leftWing = makeWing(-1);
  const rightWing = makeWing(1);
  root.add(leftWing, rightWing);

  // Jaunty splayed royal-blue tail
  const tailPivot = new THREE.Group();
  tailPivot.position.set(0, 0.03, 0.34);
  root.add(tailPivot);

  const tailCenter = new THREE.Mesh(new THREE.BoxGeometry(0.22, 0.055, 0.40), wingTipMat);
  tailCenter.position.set(0, 0.03, 0.17);
  tailCenter.rotation.x = -0.22;
  tailCenter.castShadow = true;
  tailPivot.add(tailCenter);

  for (const side of [-1, 1]) {
    const tailSide = new THREE.Mesh(new THREE.BoxGeometry(0.14, 0.045, 0.36), crownMat);
    tailSide.position.set(side * 0.11, 0.022, 0.16);
    tailSide.rotation.y = side * 0.24;
    tailSide.rotation.x = -0.18;
    tailSide.castShadow = true;
    tailPivot.add(tailSide);
  }

  // Cute orange legs + neat stylized perch toes (sole at local y = -0.36)
  const legGeo = new THREE.CylinderGeometry(0.022, 0.020, 0.18, 6);
  const toeGeo = new THREE.BoxGeometry(0.016, 0.015, 0.068);
  for (const side of [-1, 1]) {
    const leg = new THREE.Mesh(legGeo, footMat);
    leg.position.set(side * 0.10, -0.27, 0.02);
    root.add(leg);

    for (const toeAng of [-0.30, 0.0, 0.30]) {
      const toe = new THREE.Mesh(toeGeo, footMat);
      toe.position.set(side * 0.10 + Math.sin(toeAng) * 0.020, -0.352, -0.012);
      toe.rotation.y = -toeAng;
      root.add(toe);
    }
  }

  root.scale.setScalar(1.08);

  function setPose({ wingAngle = 0, wingFold = 0, headYaw = 0, headPitch = 0, tailPitch = 0 }) {
    const zFlap = wingAngle * (1 - wingFold * 0.85);
    const foldY = wingFold * 1.30;
    const foldDown = wingFold * 0.30;
    leftWing.rotation.set(0, foldY, -zFlap + foldDown);
    rightWing.rotation.set(0, -foldY, zFlap - foldDown);
    headPivot.rotation.set(headPitch, headYaw, 0);
    tailPivot.rotation.x = tailPitch;
  }

  return { root, headPivot, leftWing, rightWing, tailPivot, setPose };
}

// ============================================================================
// 7. SLEEK PIXAR+ CERAMIC & BRUSHED-BRASS CAMERA ROVERS (ZERO FLOATING LABELS!)
// ============================================================================
function makeRoundedShape(w, h, r) {
  const s = new THREE.Shape();
  const hw = w * 0.5;
  const hh = h * 0.5;
  s.moveTo(-hw + r, -hh);
  s.lineTo(hw - r, -hh);
  s.quadraticCurveTo(hw, -hh, hw, -hh + r);
  s.lineTo(hw, hh - r);
  s.quadraticCurveTo(hw, hh, hw - r, hh);
  s.lineTo(-hw + r, hh);
  s.quadraticCurveTo(-hw, hh, -hw, hh - r);
  s.lineTo(-hw, -hh + r);
  s.quadraticCurveTo(-hw, -hh, -hw + r, -hh);
  return s;
}

function createStudioRover(accentHex = FLEET_COLORS[0]) {
  const group = new THREE.Group();
  const accentColor = new THREE.Color(accentHex);

  const ceramicMat = new THREE.MeshPhysicalMaterial({
    color: 0xf6f1e7,
    roughness: 0.26,
    metalness: 0.04,
    clearcoat: 0.55,
    clearcoatRoughness: 0.16,
  });
  const brassMat = new THREE.MeshStandardMaterial({
    color: 0xd49b3b,
    roughness: 0.24,
    metalness: 0.86,
  });
  const graphiteMat = new THREE.MeshStandardMaterial({
    color: 0x222834,
    roughness: 0.42,
    metalness: 0.58,
  });
  const tireMat = new THREE.MeshStandardMaterial({
    color: 0x161920,
    roughness: 0.86,
    metalness: 0.06,
  });
  const stripeMat = new THREE.MeshPhysicalMaterial({
    color: accentColor,
    roughness: 0.26,
    metalness: 0.12,
    clearcoat: 0.6,
  });
  const lensGlassMat = new THREE.MeshPhysicalMaterial({
    color: 0x129ab8,
    emissive: 0x064e68,
    emissiveIntensity: 0.52,
    roughness: 0.04,
    metalness: 0.18,
    clearcoat: 1.0,
    clearcoatRoughness: 0.02,
    reflectivity: 0.98,
  });
  const ledMat = new THREE.MeshBasicMaterial({ color: 0x22c55e });

  // Beveled Matte-Ceramic Ivory Body Shell
  const shellShape = makeRoundedShape(0.50, 0.64, 0.11);
  const shellGeo = new THREE.ExtrudeGeometry(shellShape, {
    depth: 0.16,
    bevelEnabled: true,
    bevelThickness: 0.032,
    bevelSize: 0.028,
    bevelSegments: 5,
  });
  shellGeo.rotateX(Math.PI / 2);
  const chassis = new THREE.Mesh(shellGeo, ceramicMat);
  chassis.position.y = 0.345;
  chassis.castShadow = true;
  chassis.receiveShadow = true;
  group.add(chassis);

  // Lower Anodized-Graphite Skid Pan & Front Brushed-Brass Bull-Bar Bumper
  const underPan = new THREE.Mesh(new THREE.BoxGeometry(0.46, 0.075, 0.60), graphiteMat);
  underPan.position.y = 0.155;
  underPan.castShadow = true;
  group.add(underPan);

  const frontGuard = new THREE.Mesh(new THREE.CylinderGeometry(0.016, 0.016, 0.46, 12), brassMat);
  frontGuard.rotation.z = Math.PI / 2;
  frontGuard.position.set(0, 0.18, -0.355);
  group.add(frontGuard);

  // Chamfered Brushed-Brass Turret Collar Ring + Enamel Fleet-Color Identification Band
  const topDeck = new THREE.Mesh(new THREE.CylinderGeometry(0.20, 0.23, 0.038, 24), brassMat);
  topDeck.position.set(0, 0.39, -0.06);
  group.add(topDeck);

  const stripe = new THREE.Mesh(new THREE.BoxGeometry(0.44, 0.032, 0.15), stripeMat);
  stripe.position.set(0, 0.382, 0.17);
  group.add(stripe);

  // Subtle Ground Halo Ring
  const haloMat = new THREE.MeshBasicMaterial({
    color: accentColor,
    transparent: true,
    opacity: 0.36,
    side: THREE.DoubleSide,
    depthWrite: false,
  });
  const haloRing = new THREE.Mesh(new THREE.RingGeometry(0.46, 0.56, 36), haloMat);
  haloRing.rotation.x = -Math.PI / 2;
  haloRing.position.y = 0.025;
  group.add(haloRing);

  const flashMat = new THREE.MeshBasicMaterial({
    color: 0xffffff,
    transparent: true,
    opacity: 0,
    side: THREE.DoubleSide,
    depthWrite: false,
  });
  const flashRing = new THREE.Mesh(new THREE.RingGeometry(0.14, 0.30, 24), flashMat);
  flashRing.rotation.x = -Math.PI / 2;
  flashRing.position.y = 0.56;
  group.add(flashRing);

  // Shared Treaded Rubber Wheel Geometry (tire + 12 molded rubber tread lugs!)
  const wheelParts = [];
  const baseTire = new THREE.CylinderGeometry(0.135, 0.135, 0.105, 22);
  baseTire.rotateZ(Math.PI / 2);
  wheelParts.push(baseTire);
  for (let t = 0; t < 12; t++) {
    const ang = (t / 12) * Math.PI * 2;
    const lug = new THREE.BoxGeometry(0.112, 0.020, 0.026);
    lug.rotateX(ang);
    lug.translate(0, Math.cos(ang) * 0.136, Math.sin(ang) * 0.136);
    wheelParts.push(lug);
  }
  const treadedTireGeo = mergeIndexedGeometries(wheelParts, false);

  const hubGeo = new THREE.CylinderGeometry(0.068, 0.068, 0.114, 16);
  hubGeo.rotateZ(Math.PI / 2);

  // 4 Articulated Rocker-Bogie Suspension Struts + Treaded Wheels
  const wheels = [];
  for (const sx of [-1, 1]) {
    // Brushed-brass rocker pivot & diagonal suspension swing-arms
    const pivotBoss = new THREE.Mesh(new THREE.CylinderGeometry(0.032, 0.032, 0.04, 14), brassMat);
    pivotBoss.rotation.z = Math.PI / 2;
    pivotBoss.position.set(sx * 0.255, 0.22, 0);
    group.add(pivotBoss);

    for (const sz of [-1, 1]) {
      const strut = new THREE.Mesh(new THREE.BoxGeometry(0.028, 0.032, 0.26), graphiteMat);
      strut.position.set(sx * 0.275, 0.18, sz * 0.115);
      strut.rotation.x = sz * 0.34;
      strut.castShadow = true;
      group.add(strut);

      const coilShock = new THREE.Mesh(new THREE.CylinderGeometry(0.014, 0.014, 0.12, 10), brassMat);
      coilShock.position.set(sx * 0.268, 0.205, sz * 0.18);
      coilShock.rotation.x = -sz * 0.22;
      group.add(coilShock);

      const wGrp = new THREE.Group();
      wGrp.position.set(sx * 0.325, 0.142, sz * 0.225);
      const tire = new THREE.Mesh(treadedTireGeo, tireMat);
      tire.castShadow = true;
      wGrp.add(tire);
      const hub = new THREE.Mesh(hubGeo, brassMat);
      wGrp.add(hub);
      group.add(wGrp);
      wheels.push(wGrp);
    }
  }

  // Glowing Status Dome + Rear Brass Telemetry Mast
  const ledDome = new THREE.Mesh(new THREE.SphereGeometry(0.042, 14, 12), ledMat);
  ledDome.position.set(0.14, 0.405, 0.22);
  group.add(ledDome);

  const antMast = new THREE.Mesh(new THREE.CylinderGeometry(0.008, 0.012, 0.18, 10), brassMat);
  antMast.position.set(-0.16, 0.47, 0.22);
  group.add(antMast);

  // Articulated Camera Gimbal Head at y = ROBOT_CAM_Y
  const headPivot = new THREE.Group();
  headPivot.position.set(0, ROBOT_CAM_Y, -0.07);
  group.add(headPivot);

  const mast = new THREE.Mesh(new THREE.CylinderGeometry(0.068, 0.088, 0.18, 16), graphiteMat);
  mast.position.set(0, -0.11, 0.01);
  headPivot.add(mast);

  // Rounded Ceramic Optical Pod
  const podShape = makeRoundedShape(0.30, 0.20, 0.06);
  const podGeo = new THREE.ExtrudeGeometry(podShape, {
    depth: 0.22,
    bevelEnabled: true,
    bevelThickness: 0.02,
    bevelSize: 0.02,
    bevelSegments: 4,
  });
  podGeo.translate(0, 0, -0.11);
  const camHousing = new THREE.Mesh(podGeo, ceramicMat);
  camHousing.castShadow = true;
  headPivot.add(camHousing);

  // Stepped Machined-Brass Leica-Style Objective Lens + Curved Turquoise AR-Coated Glass Element!
  const outerRing = new THREE.Mesh(new THREE.CylinderGeometry(0.092, 0.098, 0.075, 24), brassMat);
  outerRing.rotation.x = Math.PI / 2;
  outerRing.position.set(-0.028, 0, -0.155);
  headPivot.add(outerRing);

  const hoodRing = new THREE.Mesh(new THREE.CylinderGeometry(0.084, 0.088, 0.045, 24), graphiteMat);
  hoodRing.rotation.x = Math.PI / 2;
  hoodRing.position.set(-0.028, 0, -0.195);
  headPivot.add(hoodRing);

  const lensGlass = new THREE.Mesh(new THREE.SphereGeometry(0.074, 20, 16), lensGlassMat);
  lensGlass.scale.set(1.0, 1.0, 0.36);
  lensGlass.position.set(-0.028, 0, -0.202);
  headPivot.add(lensGlass);

  // Secondary optical rangefinder eye (Pixar binocular personality!)
  const subRing = new THREE.Mesh(new THREE.CylinderGeometry(0.036, 0.040, 0.055, 16), brassMat);
  subRing.rotation.x = Math.PI / 2;
  subRing.position.set(0.092, 0.022, -0.145);
  headPivot.add(subRing);

  const subLens = new THREE.Mesh(new THREE.SphereGeometry(0.028, 14, 12), lensGlassMat);
  subLens.scale.set(1.0, 1.0, 0.35);
  subLens.position.set(0.092, 0.022, -0.168);
  headPivot.add(subLens);

  // Subtle optical frustum cone (only shown on active/hovered rover in Rover Lab beat)
  const fovLength = 2.6;
  const fovHalf = Math.tan(THREE.MathUtils.degToRad(31)) * fovLength;
  const wireVerts = new Float32Array([
    0, 0, -0.2, -fovHalf, -fovHalf, -fovLength,
    0, 0, -0.2, fovHalf, -fovHalf, -fovLength,
    0, 0, -0.2, fovHalf, fovHalf, -fovLength,
    0, 0, -0.2, -fovHalf, fovHalf, -fovLength,
    -fovHalf, -fovHalf, -fovLength, fovHalf, -fovHalf, -fovLength,
    fovHalf, -fovHalf, -fovLength, fovHalf, fovHalf, -fovLength,
    fovHalf, fovHalf, -fovLength, -fovHalf, fovHalf, -fovLength,
    -fovHalf, fovHalf, -fovLength, -fovHalf, -fovHalf, -fovLength,
  ]);
  const wireGeo = new THREE.BufferGeometry();
  wireGeo.setAttribute('position', new THREE.BufferAttribute(wireVerts, 3));
  const frustumWire = new THREE.LineSegments(
    wireGeo,
    new THREE.LineBasicMaterial({ color: 0x7dd3fc, transparent: true, opacity: 0.38 })
  );
  frustumWire.visible = false;
  headPivot.add(frustumWire);

  return {
    group,
    headPivot,
    wheels,
    ledMat,
    haloMat,
    haloRing,
    flashMat,
    accentColor,
    frustumWire,
  };
}

// ============================================================================
// 8. PIXAR / FIREWATCH MOOD LIGHTING & SKY ATMOSPHERE PRESETS
// ============================================================================
// Sun is positioned at North-East (sunAzimDeg ~ 138 deg -> +X, +Y, -Z) so the clearing,
// pine canopy, and Field-Research Desk get warm 3/4 rim-backlight & long diagonal shadows!
const MOOD_PRESETS = {
  morning: {
    zenithColor: 0x1a56a6,
    midSkyColor: 0x4b93d6,
    horizonColor: 0xf2dab2,
    sunGlowColor: 0xffe9b0,
    cloudLitColor: 0xfff8ea,
    cloudShadowColor: 0x7b98c2,
    cloudOpacity: 0.74,
    starIntensity: 0.0,
    sunElevDeg: 26,
    sunAzimDeg: 138,
    sunColor: 0xfff0cc,
    sunIntensity: 3.15,
    bounceIntensity: 0.62,
    hemiSky: 0x99ccff,
    hemiGround: 0x385e29,
    hemiIntensity: 0.64,
    fogColor: 0xd0e2ee,
    fogDensity: 0.0068,
    exposure: 1.04,
    beamColor: 0xffe6a3,
    beamOpacity: 0.24,
    particleColor: 0xfff1ba,
    moonOpacity: 0.36,
  },
  overcast_amber: {
    zenithColor: 0x3b5878,
    midSkyColor: 0x7e8d98,
    horizonColor: 0xdfc6a4,
    sunGlowColor: 0xffd194,
    cloudLitColor: 0xf7e3c6,
    cloudShadowColor: 0x677282,
    cloudOpacity: 0.88,
    starIntensity: 0.0,
    sunElevDeg: 20,
    sunAzimDeg: 132,
    sunColor: 0xffd296,
    sunIntensity: 2.25,
    bounceIntensity: 0.55,
    hemiSky: 0xcbc2b0,
    hemiGround: 0x364427,
    hemiIntensity: 0.66,
    fogColor: 0xc8bba4,
    fogDensity: 0.0095,
    exposure: 1.00,
    beamColor: 0xffd699,
    beamOpacity: 0.055,
    particleColor: 0xffd89b,
    moonOpacity: 0.16,
  },
  twilight_math: {
    zenithColor: 0x091226,
    midSkyColor: 0x16294d,
    horizonColor: 0x2b436e,
    sunGlowColor: 0x6b93d6,
    cloudLitColor: 0x3b527d,
    cloudShadowColor: 0x121d36,
    cloudOpacity: 0.42,
    starIntensity: 0.92,
    sunElevDeg: 12,
    sunAzimDeg: 145,
    sunColor: 0x7aa2eb,
    sunIntensity: 1.15,
    bounceIntensity: 0.35,
    hemiSky: 0x314e85,
    hemiGround: 0x11211c,
    hemiIntensity: 0.58,
    fogColor: 0x0d182e,
    fogDensity: 0.0115,
    exposure: 0.94,
    beamColor: 0x7dd3fc,
    beamOpacity: 0.032,
    particleColor: 0x7dd3fc,
    moonOpacity: 0.92,
  },
  meadow_lab: {
    zenithColor: 0x569ee3,
    midSkyColor: 0x88c2f2,
    horizonColor: 0xf4e3c6,
    sunGlowColor: 0xfff0c2,
    cloudLitColor: 0xfffaf0,
    cloudShadowColor: 0x8da9cf,
    cloudOpacity: 0.52,
    starIntensity: 0.0,
    sunElevDeg: 34,
    sunAzimDeg: 135,
    sunColor: 0xfff4d8,
    sunIntensity: 2.05,
    bounceIntensity: 0.45,
    hemiSky: 0xb2daff,
    hemiGround: 0x416b30,
    hemiIntensity: 0.72,
    fogColor: 0xd4e6f2,
    fogDensity: 0.0042,
    exposure: 1.04,
    beamColor: 0xffebb3,
    beamOpacity: 0.042,
    particleColor: 0xfff5cc,
    moonOpacity: 0.16,
  },
  golden_hour: {
    zenithColor: 0x282d63,
    midSkyColor: 0xb85c52,
    horizonColor: 0xffb363,
    sunGlowColor: 0xffc875,
    cloudLitColor: 0xffcfa3,
    cloudShadowColor: 0x69456b,
    cloudOpacity: 0.78,
    starIntensity: 0.12,
    sunElevDeg: 11.5,
    sunAzimDeg: 146,
    sunColor: 0xffab52,
    sunIntensity: 3.55,
    bounceIntensity: 0.68,
    hemiSky: 0xffbe8a,
    hemiGround: 0x473620,
    hemiIntensity: 0.62,
    fogColor: 0xe6a373,
    fogDensity: 0.0086,
    exposure: 1.06,
    beamColor: 0xffbe6b,
    beamOpacity: 0.32,
    particleColor: 0xffcf75,
    moonOpacity: 0.48,
  },
};

export function createHighFiForestWorld({ canvas, seed = 42 } = {}) {
  const width = window.innerWidth || 1280;
  const height = window.innerHeight || 720;

  const renderer = new THREE.WebGLRenderer({
    canvas,
    antialias: true,
    powerPreference: 'high-performance',
  });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(width, height, false);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.04;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;

  const scene = new THREE.Scene();
  scene.fog = new THREE.FogExp2(0xd0e2ee, 0.0068);

  // Custom Woodland Sky + Sun + Moss Bounce PMREM reflection environment
  const pmrem = new THREE.PMREMGenerator(renderer);
  const envScene = createWoodlandEnvScene();
  const envTex = pmrem.fromScene(envScene, 0.035).texture;
  scene.environment = envTex;
  scene.environmentIntensity = 0.36;
  pmrem.dispose();

  // Art-Directed Pixar / Firewatch Procedural Sky + Sunlit Clouds Dome
  const skyMat = createPixarSkyDomeMaterial();
  const skyDome = new THREE.Mesh(new THREE.SphereGeometry(235, 48, 32), skyMat);
  scene.add(skyDome);

  // Pale Daytime / Twilight Crescent Moon high over the northern treeline (for Beat 2 domino trajectory!)
  const moonGroup = new THREE.Group();
  moonGroup.position.set(14, 48, -78);
  const moonMat = new THREE.MeshBasicMaterial({
    color: 0xfef9e7,
    transparent: true,
    opacity: 0.36,
    fog: false,
  });
  const moonDisc = new THREE.Mesh(new THREE.CircleGeometry(3.8, 40), moonMat);
  moonGroup.add(moonDisc);
  scene.add(moonGroup);

  // Three-Point Woodland Cinema Lighting (Warm Sun Key + Cool Sky/Moss Hemi + Warm Front Bounce Fill)
  const hemiLight = new THREE.HemisphereLight(0x99ccff, 0x385e29, 0.64);
  scene.add(hemiLight);

  const sunLight = new THREE.DirectionalLight(0xfff0cc, 3.15);
  sunLight.position.set(19, 16, -21);
  sunLight.castShadow = true;
  sunLight.shadow.mapSize.set(2048, 2048);
  sunLight.shadow.camera.near = 2;
  sunLight.shadow.camera.far = 72;
  const sc = 16.5;
  sunLight.shadow.camera.left = -sc;
  sunLight.shadow.camera.right = sc;
  sunLight.shadow.camera.top = sc;
  sunLight.shadow.camera.bottom = -sc;
  sunLight.shadow.bias = -0.0003;
  sunLight.shadow.normalBias = 0.024;
  scene.add(sunLight);
  scene.add(sunLight.target);

  // Gentle shadowless clearing bounce light from South-West so foreground faces stay warmly sculpted!
  const bounceLight = new THREE.DirectionalLight(0xffe8c8, 0.62);
  bounceLight.position.set(-14, 10, 18);
  scene.add(bounceLight);

  // Shared High-Res Procedural PBR Textures
  const floorTex = createWoodlandFloorTextures();
  const barkTex = createBarkTextures();
  const needleTex = createPineNeedleTexture();
  const rockTex = createRockTextures();
  const walnutTex = createWalnutWoodTextures();
  const graniteTex = rockTex.map;

  const barkMat = new THREE.MeshStandardMaterial({
    color: 0x6e4b32,
    map: barkTex.map,
    roughness: 0.92,
    metalness: 0.0,
    envMapIntensity: 0.12,
    flatShading: true,
  });

  const pineFoliageMat = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 0.91,
    metalness: 0.0,
    envMapIntensity: 0.16,
    flatShading: true,
  });

  // Fixed Iconic Clearing Landmarks
  const landmarks = {
    cave: { x: -5.8, z: -3.4, entranceAngle: Math.atan2(5.8, 3.4), radius: CAVE_RADIUS },
    pond: { x: 4.8, z: -4.2, radius: POND_RADIUS },
    charger: { x: 5.6, z: 1.8, radius: CHARGER_RADIUS },
  };

  // 240m x 240m Continuous Sculpted Woodland Terrain with Meandering Footpath & Mountain Rim!
  const terrainGeo = new THREE.PlaneGeometry(240, 240, 168, 168);
  terrainGeo.rotateX(-Math.PI / 2);
  const tPos = terrainGeo.attributes.position;
  const tCol = new Float32Array(tPos.count * 3);
  const meadowTint = new THREE.Color(0xf4faea);
  const sunPatchTint = new THREE.Color(0xfffbe0);
  const pathTint = new THREE.Color(0xd1ab7d);
  const caveAoTint = new THREE.Color(0x526b4a);
  const forestShadowCol = new THREE.Color(0x628058);
  const mountainCol = new THREE.Color(0x314e4a);
  const tmpC = new THREE.Color();

  for (let i = 0; i < tPos.count; i++) {
    const x = tPos.getX(i);
    const z = tPos.getZ(i);
    const y = terrainHeightAt(x, z);
    tPos.setY(i, y);

    const r = Math.hypot(x, z);
    if (r < 12.5) {
      const sunDapple = smoothstep(0.45, 0.78, fbm2D(x * 0.28 + 3.1, z * 0.28 - 1.9, 3));
      tmpC.copy(meadowTint).lerp(sunPatchTint, sunDapple * 0.45);

      const pathAmt = footpathMaskAt(x, z);
      if (pathAmt > 0.01) {
        tmpC.lerp(pathTint, pathAmt * 0.82);
      }

      const dCave = Math.hypot(x - landmarks.cave.x, z - landmarks.cave.z);
      if (dCave < 4.2) {
        tmpC.lerp(caveAoTint, smoothstep(4.2, 2.2, dCave) * 0.65);
      }
    } else if (r < 44.0) {
      tmpC.copy(meadowTint).lerp(forestShadowCol, smoothstep(12.5, 44.0, r));
    } else {
      tmpC.copy(forestShadowCol).lerp(mountainCol, smoothstep(44.0, 98.0, r));
    }
    tCol[i * 3] = tmpC.r;
    tCol[i * 3 + 1] = tmpC.g;
    tCol[i * 3 + 2] = tmpC.b;
  }
  terrainGeo.setAttribute('color', new THREE.BufferAttribute(tCol, 3));
  terrainGeo.computeVertexNormals();

  const terrainMat = new THREE.MeshStandardMaterial({
    map: floorTex.map,
    normalMap: floorTex.normalMap,
    normalScale: new THREE.Vector2(0.42, 0.42),
    roughnessMap: floorTex.roughnessMap,
    vertexColors: true,
    roughness: 0.94,
    metalness: 0.0,
    envMapIntensity: 0.16,
  });
  const terrainMesh = new THREE.Mesh(terrainGeo, terrainMat);
  terrainMesh.receiveShadow = true;
  scene.add(terrainMesh);

  // Ultra-fast 2-triangle flat clearing proxy floor used ONLY during 96x16 / 32x32 rover vision passes
  const panoFloorGeo = new THREE.PlaneGeometry(240, 240, 1, 1);
  panoFloorGeo.rotateX(-Math.PI / 2);
  const panoFloorMat = new THREE.MeshStandardMaterial({
    color: 0x4b7d36,
    roughness: 0.95,
    metalness: 0.0,
  });
  const panoFloorProxy = new THREE.Mesh(panoFloorGeo, panoFloorMat);
  panoFloorProxy.visible = false;
  scene.add(panoFloorProxy);

  // Build 3 Distinct Stylized Faceted Conifer Variants (Firewatch / Tunic low-poly craft!)
  const rimVariants = [
    createStylizedPineGeometries(1103, 'rim'),
    createStylizedPineGeometries(2207, 'rim'),
    createStylizedPineGeometries(3319, 'rim'),
  ];
  const heroVariants = [
    createStylizedPineGeometries(4409, 'hero'),
    createStylizedPineGeometries(5521, 'hero'),
    createStylizedPineGeometries(6637, 'hero'),
  ];

  // Dense Encircling Instanced Woodland & Mountain Rim (255 multi-branch pines across 3 variants!)
  const TREES_PER_VARIANT = 85;
  const rimMeshes = [];
  const rimRng = mulberry32(8088);
  const dummy = new THREE.Object3D();
  const cTint = new THREE.Color();

  for (let v = 0; v < rimVariants.length; v++) {
    const tInst = new THREE.InstancedMesh(rimVariants[v].trunkGeo, barkMat, TREES_PER_VARIANT);
    const cInst = new THREE.InstancedMesh(rimVariants[v].crownGeo, pineFoliageMat, TREES_PER_VARIANT);
    tInst.castShadow = true;
    cInst.castShadow = true;
    cInst.receiveShadow = true;

    for (let k = 0; k < TREES_PER_VARIANT; k++) {
      const globalIdx = v * TREES_PER_VARIANT + k;
      let dist;
      let ang;
      if (globalIdx < 72) {
        ang = (globalIdx / 72) * Math.PI * 2 + (rimRng() - 0.5) * 0.11;
        dist = 15.8 + rimRng() * 6.8;
      } else {
        ang = ((globalIdx - 72) / (TREES_PER_VARIANT * 3 - 72)) * Math.PI * 2 * 4.3 + rimRng() * 0.45;
        dist = 22.0 + Math.pow(rimRng(), 0.76) * 66.0;
      }
      let rx = Math.cos(ang) * dist;
      let rz = Math.sin(ang) * dist;
      // Keep southern wide-camera amphitheater & scenic northern mountain-sky valley vista open!
      if (rz > 6.2 && Math.abs(rx) < 8.6 && dist < 26.0) {
        dist = 26.5 + rimRng() * 7.0;
        rx = Math.cos(ang) * dist;
        rz = Math.sin(ang) * dist;
      } else if (rz < -8.0 && Math.abs(rx) < 5.6 && dist < 36.0) {
        dist = 38.0 + rimRng() * 24.0;
        rx = Math.cos(ang) * dist;
        rz = Math.sin(ang) * dist;
      }
      dummy.position.set(rx, terrainHeightAt(rx, rz) - 0.14, rz);
      const scVal = (1.02 + rimRng() * 0.78) * (dist > 36 ? 1.38 : 1.0);
      dummy.scale.set(scVal, scVal * (0.92 + rimRng() * 0.22), scVal);
      dummy.rotation.set((rimRng() - 0.5) * 0.04, rimRng() * Math.PI * 2, (rimRng() - 0.5) * 0.04);
      dummy.updateMatrix();
      tInst.setMatrixAt(k, dummy.matrix);
      cInst.setMatrixAt(k, dummy.matrix);
      cTint.setHSL((rimRng() - 0.5) * 0.035, 0.02, 0.90 + rimRng() * 0.18);
      cInst.setColorAt(k, cTint);
    }
    tInst.instanceMatrix.needsUpdate = true;
    cInst.instanceMatrix.needsUpdate = true;
    if (cInst.instanceColor) cInst.instanceColor.needsUpdate = true;
    scene.add(tInst, cInst);
    rimMeshes.push(tInst, cInst);
  }

  // 14 Hero Clearing-Edge Multi-Branch Pines (gentle breeze sway & rich dappled canopy shadows)
  const HERO_TREE_COUNT = 14;
  const interiorTrees = [];
  for (let i = 0; i < HERO_TREE_COUNT; i++) {
    const scale = 0.96 + (i % 4) * 0.14;
    const tr = createHeroPineTree(
      scale,
      ((i % 3) - 1) * 0.018,
      barkMat,
      pineFoliageMat,
      heroVariants[i % heroVariants.length]
    );
    tr.phase = i * 0.85;
    scene.add(tr.group);
    interiorTrees.push(tr);
  }

  // Flat-Shaded Stylized Mossy Boulders & Fallen Logs
  const boulders = [];
  for (let i = 0; i < 7; i++) {
    const radius = 0.44 + (i % 3) * 0.14;
    const mesh = createStylizedBoulder(radius, i + 1);
    scene.add(mesh);
    boulders.push({ mesh, radius });
  }

  const fallenLogs = [];
  for (let i = 0; i < 4; i++) {
    const log = createFallenMossLog(barkMat);
    scene.add(log);
    fallenLogs.push(log);
  }

  // 1,680 Instanced Stylized Low-Poly Grass Blade Clusters + 135 Stylized Ferns + 175 Storybook Wildflowers!
  const GRASS_COUNT = 1680;
  const grassGeo = createGrassClumpGeometry();
  const grassMat = createWindSwayMaterial(
    {
      vertexColors: true,
      roughness: 0.90,
      metalness: 0.0,
      envMapIntensity: 0.14,
      flatShading: true,
      side: THREE.DoubleSide,
    },
    0.045
  );
  const grassInst = new THREE.InstancedMesh(grassGeo, grassMat, GRASS_COUNT);
  grassInst.receiveShadow = true;
  scene.add(grassInst);

  const FERN_COUNT = 135;
  const swordFernGeo = createSwordFernGeometry();
  const fernMat = createWindSwayMaterial(
    {
      vertexColors: true,
      roughness: 0.89,
      metalness: 0.0,
      envMapIntensity: 0.14,
      flatShading: true,
      side: THREE.DoubleSide,
    },
    0.040
  );
  const fernInst = new THREE.InstancedMesh(swordFernGeo, fernMat, FERN_COUNT);
  fernInst.castShadow = true;
  fernInst.receiveShadow = true;
  scene.add(fernInst);

  const FLOWER_COUNT = 175;
  const flowerGeo = createWildflowerGeometry();
  const flowerMat = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 0.72,
    envMapIntensity: 0.16,
    flatShading: true,
    side: THREE.DoubleSide,
  });
  const flowerInst = new THREE.InstancedMesh(flowerGeo, flowerMat, FLOWER_COUNT);
  scene.add(flowerInst);

  // Layered Volumetric Sunbeam God-Ray Shafts aligned dynamically with the Sun!
  const sunbeamMat = createSunbeamMaterial();
  const sunbeamGroup = new THREE.Group();
  const beamGeo = new THREE.CylinderGeometry(0.68, 2.55, 19, 24, 1, true);
  const beamAnchors = [
    [-3.8, 5.8, -3.2, 1.15],
    [1.2, 6.2, -2.4, 1.32],
    [5.2, 5.4, 0.6, 1.22], // Streams golden god-rays right behind the Field-Research Desk, CRT & Pond!
    [3.4, 5.6, -1.2, 1.08],
    [-2.2, 6.0, 2.2, 1.05], // Dapples softly past the Forest Slate Blackboard!
    [6.8, 5.8, -2.6, 1.15],
  ];
  const sunbeamMeshes = [];
  for (const [bx, by, bz, sx] of beamAnchors) {
    const beam = new THREE.Mesh(beamGeo, sunbeamMat);
    beam.position.set(bx, by, bz);
    beam.scale.set(sx, 1, sx);
    sunbeamGroup.add(beam);
    sunbeamMeshes.push(beam);
  }
  scene.add(sunbeamGroup);

  // Gently Drifting Sunlit Golden Pollen Motes
  const PARTICLE_COUNT = 260;
  const partPos = new Float32Array(PARTICLE_COUNT * 3);
  const partSeed = new Float32Array(PARTICLE_COUNT);
  const pRng = mulberry32(31415);
  for (let i = 0; i < PARTICLE_COUNT; i++) {
    partPos[i * 3] = (pRng() - 0.5) * 28;
    partPos[i * 3 + 1] = 0.4 + pRng() * 10.5;
    partPos[i * 3 + 2] = (pRng() - 0.5) * 28;
    partSeed[i] = pRng() * Math.PI * 2;
  }
  const partGeo = new THREE.BufferGeometry();
  partGeo.setAttribute('position', new THREE.BufferAttribute(partPos, 3));
  const partMat = new THREE.PointsMaterial({
    color: 0xfff1ba,
    map: createBokehParticleTexture(),
    size: 0.15,
    transparent: true,
    opacity: 0.72,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
  });
  const pollenPoints = new THREE.Points(partGeo, partMat);
  scene.add(pollenPoints);

  // Landmarks: Angular Faceted Basalt Dark Cave, GLSL Sparkling Pond, Architectural Solar Pad
  const caveMesh = createVolcanicDarkCave(swordFernGeo, fernMat);
  scene.add(caveMesh);

  const pond = createHighFiPond(rockTex);
  scene.add(pond.group);

  const solarPad = createHighFiSolarPad(rockTex);
  scene.add(solarPad.group);

  // New Hero Clearing Physical Set Pieces (Walnut Desk, Retro CRT, Bird-Twitter Phone, Forest Blackboard & Perched Bluebird!)
  const heroSetPieces = createHeroClearingSetPieces({
    walnutTex,
    rockTex,
    barkMat,
    needleTex,
    createBluebirdFn: createBluebird,
    createSwordFernGeoFn: createSwordFernGeometry,
    fernMat,
  });
  scene.add(heroSetPieces.root);

  // 4 Animated Clearing Bluebirds
  const birds = [0, 1, 2, 3].map((idx) => {
    const b = createBluebird(idx);
    b.root.scale.setScalar(1.18);
    scene.add(b.root);
    return {
      ...b,
      index: idx,
      waypoints: [],
      lowForager: idx >= 1,
      speed: idx >= 1 ? 0.78 + (idx - 1) * 0.08 : 0.95,
      phaseOffset: idx * 2.15,
    };
  });

  // 4 Sleek Pixar+ Ceramic & Brushed-Brass Camera Rovers
  const fleetRigs = Array.from({ length: MAX_FLEET }, (_, idx) => {
    const rig = createStudioRover(FLEET_COLORS[idx % FLEET_COLORS.length]);
    rig.group.visible = false;
    scene.add(rig.group);
    return rig;
  });

  const ghostTrailGroup = new THREE.Group();
  scene.add(ghostTrailGroup);

  // Main Cinema Camera (Layer 0 only) & Rover Sensor Cameras (Layers 0 + 2 for pond shimmer flux)
  const mainCamera = new THREE.PerspectiveCamera(42, width / height, 0.10, 280);
  mainCamera.position.set(0, 3.6, 14.5);
  mainCamera.lookAt(0, 1.8, 0);

  const robotCamera = new THREE.PerspectiveCamera(62, 1.0, 0.08, 280);
  robotCamera.rotation.order = 'YXZ';
  robotCamera.layers.enable(2);

  const panoCamera = new THREE.PerspectiveCamera(90, 1.0, 0.08, 280);
  panoCamera.rotation.order = 'YXZ';
  panoCamera.layers.enable(2);

  const panoRT = new THREE.WebGLRenderTarget(PANO_W, PANO_TILE_H * MAX_FLEET, {
    minFilter: THREE.LinearFilter,
    magFilter: THREE.LinearFilter,
    format: THREE.RGBAFormat,
    type: THREE.UnsignedByteType,
    depthBuffer: true,
  });
  const panoPixelBuf = new Uint8Array(PANO_W * PANO_TILE_H * MAX_FLEET * 4);

  const robotRT = new THREE.WebGLRenderTarget(IMG_SIZE, IMG_SIZE, {
    minFilter: THREE.LinearFilter,
    magFilter: THREE.LinearFilter,
    format: THREE.RGBAFormat,
    type: THREE.UnsignedByteType,
    depthBuffer: true,
  });
  const robotPixelBuf = new Uint8Array(IMG_SIZE * IMG_SIZE * 4);

  const previewRT = new THREE.WebGLRenderTarget(PREVIEW_SIZE, PREVIEW_SIZE, {
    minFilter: THREE.LinearFilter,
    magFilter: THREE.LinearFilter,
    format: THREE.RGBAFormat,
    type: THREE.UnsignedByteType,
    depthBuffer: true,
  });
  const previewPixelBuf = new Uint8Array(PREVIEW_SIZE * PREVIEW_SIZE * 4);

  // Atmospheric Mood State & Smooth Lerp
  let targetMoodKey = 'morning';
  const initP = MOOD_PRESETS.morning;
  const moodCurrent = {
    zenithColor: new THREE.Color(initP.zenithColor),
    midSkyColor: new THREE.Color(initP.midSkyColor),
    horizonColor: new THREE.Color(initP.horizonColor),
    sunGlowColor: new THREE.Color(initP.sunGlowColor),
    cloudLitColor: new THREE.Color(initP.cloudLitColor),
    cloudShadowColor: new THREE.Color(initP.cloudShadowColor),
    cloudOpacity: initP.cloudOpacity,
    starIntensity: initP.starIntensity,
    sunElevDeg: initP.sunElevDeg,
    sunAzimDeg: initP.sunAzimDeg,
    sunColor: new THREE.Color(initP.sunColor),
    sunIntensity: initP.sunIntensity,
    bounceIntensity: initP.bounceIntensity,
    hemiSky: new THREE.Color(initP.hemiSky),
    hemiGround: new THREE.Color(initP.hemiGround),
    hemiIntensity: initP.hemiIntensity,
    fogColor: new THREE.Color(initP.fogColor),
    fogDensity: initP.fogDensity,
    exposure: initP.exposure,
    beamColor: new THREE.Color(initP.beamColor),
    beamOpacity: initP.beamOpacity,
    particleColor: new THREE.Color(initP.particleColor),
    moonOpacity: initP.moonOpacity,
  };
  const _sunVec = new THREE.Vector3();
  const _upVec = new THREE.Vector3(0, 1, 0);
  const _beamQuat = new THREE.Quaternion();
  const _tmpCol = new THREE.Color();

  function snapMoodToTarget() {
    const tgt = MOOD_PRESETS[targetMoodKey] || MOOD_PRESETS.morning;
    moodCurrent.zenithColor.setHex(tgt.zenithColor);
    moodCurrent.midSkyColor.setHex(tgt.midSkyColor);
    moodCurrent.horizonColor.setHex(tgt.horizonColor);
    moodCurrent.sunGlowColor.setHex(tgt.sunGlowColor);
    moodCurrent.cloudLitColor.setHex(tgt.cloudLitColor);
    moodCurrent.cloudShadowColor.setHex(tgt.cloudShadowColor);
    moodCurrent.cloudOpacity = tgt.cloudOpacity;
    moodCurrent.starIntensity = tgt.starIntensity;
    moodCurrent.sunElevDeg = tgt.sunElevDeg;
    moodCurrent.sunAzimDeg = tgt.sunAzimDeg;
    moodCurrent.sunColor.setHex(tgt.sunColor);
    moodCurrent.sunIntensity = tgt.sunIntensity;
    moodCurrent.bounceIntensity = tgt.bounceIntensity;
    moodCurrent.hemiSky.setHex(tgt.hemiSky);
    moodCurrent.hemiGround.setHex(tgt.hemiGround);
    moodCurrent.hemiIntensity = tgt.hemiIntensity;
    moodCurrent.fogColor.setHex(tgt.fogColor);
    moodCurrent.fogDensity = tgt.fogDensity;
    moodCurrent.exposure = tgt.exposure;
    moodCurrent.beamColor.setHex(tgt.beamColor);
    moodCurrent.beamOpacity = tgt.beamOpacity;
    moodCurrent.particleColor.setHex(tgt.particleColor);
    moodCurrent.moonOpacity = tgt.moonOpacity;
    applyAtmosphereUniforms();
  }

  function applyAtmosphereUniforms() {
    const phi = THREE.MathUtils.degToRad(90 - moodCurrent.sunElevDeg);
    const theta = THREE.MathUtils.degToRad(moodCurrent.sunAzimDeg);
    _sunVec.setFromSphericalCoords(1, phi, theta).normalize();

    const su = skyMat.uniforms;
    su.uSunDir.value.copy(_sunVec);
    su.uZenithColor.value.copy(moodCurrent.zenithColor);
    su.uMidSkyColor.value.copy(moodCurrent.midSkyColor);
    su.uHorizonColor.value.copy(moodCurrent.horizonColor);
    su.uSunGlowColor.value.copy(moodCurrent.sunGlowColor);
    su.uCloudLitColor.value.copy(moodCurrent.cloudLitColor);
    su.uCloudShadowColor.value.copy(moodCurrent.cloudShadowColor);
    su.uCloudOpacity.value = moodCurrent.cloudOpacity;
    su.uStarIntensity.value = moodCurrent.starIntensity;

    const sunDist = 34;
    sunLight.position.copy(_sunVec).multiplyScalar(sunDist);
    if (sunLight.position.y < 5.5) sunLight.position.y = 5.5;
    sunLight.color.copy(moodCurrent.sunColor);
    sunLight.intensity = moodCurrent.sunIntensity;
    bounceLight.intensity = moodCurrent.bounceIntensity;

    hemiLight.color.copy(moodCurrent.hemiSky);
    hemiLight.groundColor.copy(moodCurrent.hemiGround);
    hemiLight.intensity = moodCurrent.hemiIntensity;

    scene.fog.color.copy(moodCurrent.fogColor);
    scene.fog.density = moodCurrent.fogDensity;
    renderer.toneMappingExposure = moodCurrent.exposure;

    // Align volumetric god-ray shafts strictly parallel to the directional sun rays!
    _beamQuat.setFromUnitVectors(_upVec, _sunVec);
    for (let i = 0; i < sunbeamMeshes.length; i++) {
      sunbeamMeshes[i].quaternion.copy(_beamQuat);
    }
    sunbeamMat.uniforms.uColor.value.copy(moodCurrent.beamColor);
    sunbeamMat.uniforms.uOpacity.value = moodCurrent.beamOpacity;
    sunbeamGroup.visible = moodCurrent.beamOpacity > 0.003;

    pond.waterMat.uniforms.uSkyColor.value.copy(moodCurrent.midSkyColor).lerp(moodCurrent.horizonColor, 0.45);
    partMat.color.copy(moodCurrent.particleColor);
    moonMat.opacity = moodCurrent.moonOpacity;
  }
  applyAtmosphereUniforms();

  function updateAtmosphere(dt) {
    const tgt = MOOD_PRESETS[targetMoodKey] || MOOD_PRESETS.morning;
    const k = 1 - Math.exp(-dt * 2.2);

    moodCurrent.cloudOpacity += (tgt.cloudOpacity - moodCurrent.cloudOpacity) * k;
    moodCurrent.starIntensity += (tgt.starIntensity - moodCurrent.starIntensity) * k;
    moodCurrent.sunElevDeg += (tgt.sunElevDeg - moodCurrent.sunElevDeg) * k;
    moodCurrent.sunAzimDeg += (tgt.sunAzimDeg - moodCurrent.sunAzimDeg) * k;
    moodCurrent.sunIntensity += (tgt.sunIntensity - moodCurrent.sunIntensity) * k;
    moodCurrent.bounceIntensity += (tgt.bounceIntensity - moodCurrent.bounceIntensity) * k;
    moodCurrent.hemiIntensity += (tgt.hemiIntensity - moodCurrent.hemiIntensity) * k;
    moodCurrent.fogDensity += (tgt.fogDensity - moodCurrent.fogDensity) * k;
    moodCurrent.exposure += (tgt.exposure - moodCurrent.exposure) * k;
    moodCurrent.beamOpacity += (tgt.beamOpacity - moodCurrent.beamOpacity) * k;
    moodCurrent.moonOpacity += (tgt.moonOpacity - moodCurrent.moonOpacity) * k;

    moodCurrent.zenithColor.lerp(_tmpCol.setHex(tgt.zenithColor), k);
    moodCurrent.midSkyColor.lerp(_tmpCol.setHex(tgt.midSkyColor), k);
    moodCurrent.horizonColor.lerp(_tmpCol.setHex(tgt.horizonColor), k);
    moodCurrent.sunGlowColor.lerp(_tmpCol.setHex(tgt.sunGlowColor), k);
    moodCurrent.cloudLitColor.lerp(_tmpCol.setHex(tgt.cloudLitColor), k);
    moodCurrent.cloudShadowColor.lerp(_tmpCol.setHex(tgt.cloudShadowColor), k);
    moodCurrent.sunColor.lerp(_tmpCol.setHex(tgt.sunColor), k);
    moodCurrent.hemiSky.lerp(_tmpCol.setHex(tgt.hemiSky), k);
    moodCurrent.hemiGround.lerp(_tmpCol.setHex(tgt.hemiGround), k);
    moodCurrent.fogColor.lerp(_tmpCol.setHex(tgt.fogColor), k);
    moodCurrent.beamColor.lerp(_tmpCol.setHex(tgt.beamColor), k);
    moodCurrent.particleColor.lerp(_tmpCol.setHex(tgt.particleColor), k);

    applyAtmosphereUniforms();
  }

  // Simulation World State
  let currentSeed = seed;
  let simTime = 0;
  let visualTime = 0;
  let resetCounter = 0;
  let activeFleetCount = 4;
  let roversVisible = false;
  let fleetPhysics = {
    initialBattery: 0.90,
    idleDrain: 0.007,
    moveDrain: 0.007,
    snapCost: 0.042,
    chargeRate: 0.038,
  };

  let colliders = [];
  let treePositions = [];

  function makeRobotState() {
    return {
      x: 0,
      z: 0,
      heading: 0,
      prevHeading: 0,
      pitch: 0,
      wheelSpin: 0,
      battery: 0.90,
      chargeRate: 0,
      stepsAlive: 0,
      alive: true,
      deathCause: null,
      flashAlpha: 0,
      hasPrevPano: false,
      prevPanoClean: new Float32Array(PANO_W * PANO_TILE_H * 3),
      lastSectors: new Float32Array(PANO_SECTORS * PANO_FEATS),
      worldModelErr: 0,
      extSurprise: 0,
    };
  }

  const fleetState = Array.from({ length: MAX_FLEET }, makeRobotState);

  function isPointInCaveEntranceCorridor(px, pz) {
    const dx = px - landmarks.cave.x;
    const dz = pz - landmarks.cave.z;
    const ca = landmarks.cave.entranceAngle;
    const cosA = Math.cos(ca);
    const sinA = Math.sin(ca);
    const lx = dx * cosA - dz * sinA;
    const lz = dx * sinA + dz * cosA;
    return Math.abs(lx) < 2.5 && lz > -3.4 && lz < 4.6;
  }

  function isPointInCave(x, z) {
    const dx = x - landmarks.cave.x;
    const dz = z - landmarks.cave.z;
    const ca = landmarks.cave.entranceAngle;
    const cosA = Math.cos(ca);
    const sinA = Math.sin(ca);
    const lx = dx * cosA - dz * sinA;
    const lz = dx * sinA + dz * cosA;
    return Math.abs(lx) < 1.98 && lz > -2.55 && lz < 1.18;
  }

  function buildColliders() {
    colliders = [];
    for (const tp of treePositions) {
      colliders.push({ x: tp.x, z: tp.z, r: 0.38 * tp.scale });
    }
    for (const b of boulders) {
      colliders.push({ x: b.mesh.position.x, z: b.mesh.position.z, r: b.radius * 0.92 });
    }
    for (const hc of heroSetPieces.colliders) {
      colliders.push({ ...hc });
    }

    // Outer (+X) back-rim collider in front of the Solar Collector Array so charging rovers never press their lens flat into the yellow wall!
    colliders.push({ x: landmarks.charger.x + CHARGER_RADIUS - 0.34, z: landmarks.charger.z - 0.85, r: 0.56 });
    colliders.push({ x: landmarks.charger.x + CHARGER_RADIUS - 0.34, z: landmarks.charger.z, r: 0.56 });
    colliders.push({ x: landmarks.charger.x + CHARGER_RADIUS - 0.34, z: landmarks.charger.z + 0.85, r: 0.56 });

    // Deep volcanic cave interior wall & smooth entrance-pillar colliders
    const ca = landmarks.cave.entranceAngle;
    const cosA = Math.cos(ca);
    const sinA = Math.sin(ca);
    const caveLocalWalls = [
      [-1.45, -2.28, 0.56],
      [-0.48, -2.34, 0.56],
      [0.48, -2.34, 0.56],
      [1.45, -2.28, 0.56],
      [-2.08, -1.55, 0.50],
      [-2.08, -0.55, 0.50],
      [2.08, -1.55, 0.50],
      [2.08, -0.55, 0.50],
      // Smooth outer basalt mouth pillars (clear 3.4m wide +Z entrance x in [-1.75, +1.75]!)
      [-2.48, 0.78, 0.66],
      [2.48, 0.78, 0.66],
      [-2.62, -0.55, 0.62],
      [2.62, -0.55, 0.62],
    ];
    for (const [lx, lz, lr] of caveLocalWalls) {
      const wx = landmarks.cave.x + lx * cosA + lz * sinA;
      const wz = landmarks.cave.z - lx * sinA + lz * cosA;
      colliders.push({ x: wx, z: wz, r: lr });
    }
  }

  function buildBirdWaypoints(rng) {
    const isAwayFromLandmarks = (x, z) =>
      Math.hypot(x - landmarks.charger.x, z - landmarks.charger.z) >= 4.65 &&
      Math.hypot(x - landmarks.cave.x, z - landmarks.cave.z) >= 4.65 &&
      Math.hypot(x - landmarks.pond.x, z - landmarks.pond.z) >= 4.65 &&
      Math.hypot(x - 4.05, z - 5.15) >= 1.8 &&
      Math.hypot(x + 3.85, z - 5.35) >= 1.8;

    const glades = [
      { cx: -0.7, cz: -4.1, rx: 1.05, rz: 1.15 },
      { cx: -3.3, cz: 2.3, rx: 1.35, rz: 1.25 },
      { cx: -0.3, cz: 3.2, rx: 1.35, rz: 1.15 },
      { cx: -2.4, cz: 1.0, rx: 1.15, rz: 1.15 },
    ];

    for (let i = 0; i < birds.length; i++) {
      const glade = glades[i % glades.length];
      const wps = [];
      for (let k = 0; k < 5; k++) {
        let bx = glade.cx + (rng() - 0.5) * 2.0 * glade.rx;
        let bz = glade.cz + (rng() - 0.5) * 2.0 * glade.rz;
        for (let attempt = 0; attempt < 50; attempt++) {
          bx = clamp(bx, -7.4, 7.4);
          bz = clamp(bz, -7.4, 7.4);
          if (isAwayFromLandmarks(bx, bz) && Math.hypot(bx, bz) >= 2.05) break;
          bx = glade.cx + (rng() - 0.5) * 2.2 * glade.rx;
          bz = glade.cz + (rng() - 0.5) * 2.2 * glade.rz;
        }
        wps.push({
          x: bx,
          y: birds[i].lowForager ? 0.58 + rng() * 0.28 : 0.78 + rng() * 0.36,
          z: bz,
          perch: k % 2 === 0 || k === 3,
        });
      }
      birds[i].waypoints = wps;
    }
  }

  function layoutForest(newSeed = 42) {
    currentSeed = newSeed | 0;
    const rng = mulberry32(currentSeed);
    pond.resetSparkleSeed(currentSeed);

    caveMesh.position.set(landmarks.cave.x, 0, landmarks.cave.z);
    caveMesh.rotation.y = landmarks.cave.entranceAngle;
    pond.group.position.set(landmarks.pond.x, 0, landmarks.pond.z);
    solarPad.group.position.set(landmarks.charger.x, 0, landmarks.charger.z);

    const isClearOfLandmarksAndCamera = (x, z, pad = 0) => {
      if (Math.hypot(x - landmarks.cave.x, z - landmarks.cave.z) < 4.6 + pad) return false;
      if (isPointInCaveEntranceCorridor(x, z)) return false;
      if (Math.hypot(x - landmarks.pond.x, z - landmarks.pond.z) < 4.1 + pad) return false;
      if (Math.hypot(x - landmarks.charger.x, z - landmarks.charger.z) < 3.8 + pad) return false;
      // Keep Desk, Blackboard, Perch & Southern camera amphitheater completely clear!
      if (Math.hypot(x - 4.05, z - 5.15) < 2.6 + pad) return false;
      if (Math.hypot(x + 3.85, z - 5.35) < 2.6 + pad) return false;
      if (Math.hypot(x - 2.18, z - 4.35) < 1.8 + pad) return false;
      if (Math.abs(x) < 5.2 && z > 1.4) return false;
      // Preserve a scenic valley vista notch directly North so sunlit clouds & sunset mountain ridge shine through!
      if (Math.abs(x) < 3.6 && z < -4.5) return false;
      return true;
    };

    // Place hero clearing-rim multi-branch pine trees
    treePositions = [];
    for (let i = 0; i < interiorTrees.length; i++) {
      let tx = 0;
      let tz = 0;
      let placed = false;
      for (let attempt = 0; attempt < 130; attempt++) {
        const ang =
          attempt < 45
            ? (i / interiorTrees.length) * Math.PI * 2 + (rng() - 0.5) * 0.42
            : rng() * Math.PI * 2;
        const rad = 8.6 + rng() * 3.4;
        tx = Math.cos(ang) * rad;
        tz = Math.sin(ang) * rad;
        if (!isClearOfLandmarksAndCamera(tx, tz, 0.35)) continue;
        let clash = false;
        for (const other of treePositions) {
          if (Math.hypot(tx - other.x, tz - other.z) < 2.35) {
            clash = true;
            break;
          }
        }
        if (!clash) {
          placed = true;
          break;
        }
      }
      if (!placed) {
        for (let k = 0; k < 56; k++) {
          const ang = ((i * 7 + k) / 56) * Math.PI * 2;
          tx = Math.cos(ang) * 11.4;
          tz = Math.sin(ang) * 11.4;
          if (isClearOfLandmarksAndCamera(tx, tz, 0.0)) break;
        }
      }
      const tr = interiorTrees[i];
      tr.group.position.set(tx, terrainHeightAt(tx, tz), tz);
      tr.group.rotation.y = rng() * Math.PI * 2;
      treePositions.push({ x: tx, z: tz, scale: tr.scale });
    }

    for (let i = 0; i < boulders.length; i++) {
      let bx = 0;
      let bz = 0;
      let placed = false;
      for (let attempt = 0; attempt < 90; attempt++) {
        const ang =
          attempt < 35
            ? (i / boulders.length) * Math.PI * 2 + 0.5 + (rng() - 0.5) * 0.55
            : rng() * Math.PI * 2;
        const rad = 6.9 + rng() * 3.2;
        bx = Math.cos(ang) * rad;
        bz = Math.sin(ang) * rad;
        if (!isClearOfLandmarksAndCamera(bx, bz, 0.1)) continue;
        placed = true;
        break;
      }
      if (!placed) {
        for (let k = 0; k < 48; k++) {
          const ang = ((i * 11 + k) / 48) * Math.PI * 2;
          bx = Math.cos(ang) * 9.8;
          bz = Math.sin(ang) * 9.8;
          if (isClearOfLandmarksAndCamera(bx, bz, 0.0)) break;
        }
      }
      boulders[i].mesh.position.set(bx, terrainHeightAt(bx, bz), bz);
      boulders[i].mesh.rotation.y = rng() * Math.PI * 2;
    }

    for (let i = 0; i < fallenLogs.length; i++) {
      let lx = 0;
      let lz = 0;
      let chosenAng = 0;
      for (let k = 0; k < 48; k++) {
        const ang = (i / fallenLogs.length) * Math.PI * 2 + 0.95 + (k / 48) * Math.PI * 2;
        lx = Math.cos(ang) * 9.3;
        lz = Math.sin(ang) * 9.3;
        if (isClearOfLandmarksAndCamera(lx, lz, 0.2)) {
          chosenAng = ang;
          break;
        }
      }
      fallenLogs[i].position.set(lx, terrainHeightAt(lx, lz), lz);
      fallenLogs[i].rotation.y = chosenAng + 0.6;
    }

    // Scatter 2,800 Curved Grass Clumps across clearing & surrounding woodland floor
    for (let i = 0; i < GRASS_COUNT; i++) {
      let gx = (rng() - 0.5) * 34;
      let gz = (rng() - 0.5) * 34;
      for (let a = 0; a < 14; a++) {
        const onPath = footpathMaskAt(gx, gz) > 0.58;
        if (
          !onPath &&
          Math.hypot(gx - landmarks.pond.x, gz - landmarks.pond.z) > POND_RADIUS + 0.35 &&
          Math.hypot(gx - landmarks.cave.x, gz - landmarks.cave.z) > CAVE_RADIUS + 0.55 &&
          Math.hypot(gx - landmarks.charger.x, gz - landmarks.charger.z) > CHARGER_RADIUS + 0.35 &&
          Math.hypot(gx - 4.05, gz - 5.15) > 1.25 &&
          Math.hypot(gx + 3.85, gz - 5.35) > 0.85
        ) {
          break;
        }
        gx = (rng() - 0.5) * 34;
        gz = (rng() - 0.5) * 34;
      }
      dummy.position.set(gx, terrainHeightAt(gx, gz), gz);
      dummy.rotation.set(0, rng() * Math.PI * 2, 0);
      const gs = 0.72 + rng() * 0.78;
      dummy.scale.set(gs, gs * (0.78 + rng() * 0.55), gs);
      dummy.updateMatrix();
      grassInst.setMatrixAt(i, dummy.matrix);
      cTint.setHSL((rng() - 0.5) * 0.04, 0.02, 0.88 + rng() * 0.24);
      grassInst.setColorAt(i, cTint);
    }
    grassInst.instanceMatrix.needsUpdate = true;
    if (grassInst.instanceColor) grassInst.instanceColor.needsUpdate = true;

    // Scatter 135 Woodland Sword Ferns around tree bases, boulders, logs, blackboard & desk rim!
    for (let i = 0; i < FERN_COUNT; i++) {
      let fx = 0;
      let fz = 0;
      if (i < treePositions.length * 4) {
        const tp = treePositions[i % treePositions.length];
        const a = rng() * Math.PI * 2;
        const r = 0.75 + rng() * 1.15;
        fx = tp.x + Math.cos(a) * r;
        fz = tp.z + Math.sin(a) * r;
      } else if (i < treePositions.length * 4 + boulders.length * 3) {
        const bp = boulders[i % boulders.length].mesh.position;
        const a = rng() * Math.PI * 2;
        const r = 0.65 + rng() * 0.65;
        fx = bp.x + Math.cos(a) * r;
        fz = bp.z + Math.sin(a) * r;
      } else if (i < FERN_COUNT - 12) {
        const a = rng() * Math.PI * 2;
        const r = 10.5 + rng() * 7.5;
        fx = Math.cos(a) * r;
        fz = Math.sin(a) * r;
      } else {
        // Frame around Desk & Blackboard edges naturally!
        const aroundDesk = i % 2 === 0;
        const cx = aroundDesk ? 4.05 : -3.85;
        const cz = aroundDesk ? 5.15 : 5.35;
        const a = rng() * Math.PI * 2;
        const r = 1.45 + rng() * 0.65;
        fx = cx + Math.cos(a) * r;
        fz = cz + Math.sin(a) * r;
      }
      const dPondF = Math.hypot(fx - landmarks.pond.x, fz - landmarks.pond.z);
      if (dPondF < POND_RADIUS + 0.65) {
        const pushAng = Math.atan2(fz - landmarks.pond.z, fx - landmarks.pond.x);
        fx = landmarks.pond.x + Math.cos(pushAng) * (POND_RADIUS + 0.85);
        fz = landmarks.pond.z + Math.sin(pushAng) * (POND_RADIUS + 0.85);
      }
      const dChgF = Math.hypot(fx - landmarks.charger.x, fz - landmarks.charger.z);
      if (dChgF < CHARGER_RADIUS + 0.65) {
        const pushAng = Math.atan2(fz - landmarks.charger.z, fx - landmarks.charger.x);
        fx = landmarks.charger.x + Math.cos(pushAng) * (CHARGER_RADIUS + 0.85);
        fz = landmarks.charger.z + Math.sin(pushAng) * (CHARGER_RADIUS + 0.85);
      }

      dummy.position.set(fx, terrainHeightAt(fx, fz), fz);
      dummy.rotation.set(0, rng() * Math.PI * 2, 0);
      const fs = 0.78 + rng() * 0.58;
      dummy.scale.set(fs, fs * (0.85 + rng() * 0.35), fs);
      dummy.updateMatrix();
      fernInst.setMatrixAt(i, dummy.matrix);
      cTint.setHSL((rng() - 0.5) * 0.03, 0.02, 0.90 + rng() * 0.20);
      fernInst.setColorAt(i, cTint);
    }
    fernInst.instanceMatrix.needsUpdate = true;
    if (fernInst.instanceColor) fernInst.instanceColor.needsUpdate = true;

    // Scatter 165 Dainty 5-Petal Woodland Wildflowers
    const flowerPalette = [0xfffdf7, 0xffe484, 0xfbcfe8, 0xc4b5fd, 0xbae6fd];
    for (let i = 0; i < FLOWER_COUNT; i++) {
      let fx = (rng() - 0.5) * 23;
      let fz = (rng() - 0.5) * 23;
      for (let a = 0; a < 10; a++) {
        if (
          footpathMaskAt(fx, fz) < 0.45 &&
          Math.hypot(fx - landmarks.pond.x, fz - landmarks.pond.z) > POND_RADIUS + 0.55 &&
          Math.hypot(fx - landmarks.cave.x, fz - landmarks.cave.z) > CAVE_RADIUS + 0.75 &&
          Math.hypot(fx - landmarks.charger.x, fz - landmarks.charger.z) > CHARGER_RADIUS + 0.55 &&
          Math.hypot(fx - 4.05, fz - 5.15) > 1.35
        ) {
          break;
        }
        fx = (rng() - 0.5) * 23;
        fz = (rng() - 0.5) * 23;
      }
      dummy.position.set(fx, terrainHeightAt(fx, fz), fz);
      dummy.rotation.set((rng() - 0.5) * 0.14, rng() * Math.PI * 2, (rng() - 0.5) * 0.14);
      const fs = 0.82 + rng() * 0.58;
      dummy.scale.setScalar(fs);
      dummy.updateMatrix();
      flowerInst.setMatrixAt(i, dummy.matrix);
      flowerInst.setColorAt(i, _tmpCol.setHex(flowerPalette[i % flowerPalette.length]));
    }
    flowerInst.instanceMatrix.needsUpdate = true;
    if (flowerInst.instanceColor) flowerInst.instanceColor.needsUpdate = true;

    buildColliders();
    buildBirdWaypoints(rng);
    renderer.shadowMap.needsUpdate = true;
    renderer.setRenderTarget(null);
    renderer.render(scene, mainCamera);
  }

  function updateBirds(t) {
    for (let i = 0; i < birds.length; i++) {
      const bird = birds[i];
      const wps = bird.waypoints;
      if (!wps || wps.length < 2) continue;

      const cycleLen = 13.5 / bird.speed;
      const total = wps.length * cycleLen;
      const localT = ((t + bird.phaseOffset) % total + total) % total;
      const segIdx = Math.floor(localT / cycleLen) % wps.length;
      const segU = (localT % cycleLen) / cycleLen;

      const wpA = wps[segIdx];
      const wpB = wps[(segIdx + 1) % wps.length];
      const perchFrac = wpA.perch ? 0.58 : 0.22;

      if (segU < perchFrac) {
        const hopY = Math.max(0, Math.sin(t * 7.2 + i * 2.0)) * 0.05;
        bird.root.position.set(wpA.x, wpA.y + hopY, wpA.z);
        const dx = wpB.x - wpA.x;
        const dz = wpB.z - wpA.z;
        bird.root.rotation.set(0, Math.atan2(-dx, -dz), 0);
        bird.setPose({
          wingAngle: Math.sin(t * 8.5 + i) * 0.06,
          wingFold: 0.94,
          headYaw: Math.sin(t * 3.0 + i * 1.7) * 0.32,
          headPitch: Math.sin(t * 4.4 + i) * 0.12,
          tailPitch: Math.sin(t * 5.0 + i) * 0.09,
        });
      } else {
        const flyU = (segU - perchFrac) / (1 - perchFrac);
        const s = flyU * flyU * (3 - 2 * flyU);
        const liftAmp = bird.lowForager ? 0.26 : 0.58;
        const arcLift = Math.sin(flyU * Math.PI) * liftAmp;
        const x = wpA.x + (wpB.x - wpA.x) * s;
        const y = wpA.y + (wpB.y - wpA.y) * s + arcLift;
        const z = wpA.z + (wpB.z - wpA.z) * s;
        bird.root.position.set(x, y, z);

        const u2 = Math.min(1, flyU + 0.02);
        const s2 = u2 * u2 * (3 - 2 * u2);
        const nx = wpA.x + (wpB.x - wpA.x) * s2;
        const ny = wpA.y + (wpB.y - wpA.y) * s2 + Math.sin(u2 * Math.PI) * liftAmp;
        const nz = wpA.z + (wpB.z - wpA.z) * s2;
        const dx = nx - x;
        const dy = ny - y;
        const dz = nz - z;
        const horiz = Math.hypot(dx, dz) + 1e-5;
        const yaw = Math.atan2(-dx, -dz);
        const pitch = clamp(Math.atan2(dy, horiz), -0.42, 0.42);
        const bank = Math.sin(flyU * Math.PI * 2) * 0.22;

        bird.root.rotation.order = 'YXZ';
        bird.root.rotation.set(pitch, yaw, bank);
        const flap = Math.sin(t * 15.5 + i * 2.3) * 0.85 + 0.15;
        bird.setPose({
          wingAngle: flap,
          wingFold: 0.0,
          headYaw: 0,
          headPitch: -pitch * 0.35,
          tailPitch: -0.06 + Math.sin(t * 8 + i) * 0.08,
        });
      }
    }
  }

  function updateAmbientMotion(t, dt) {
    visualTime = t;
    skyMat.uniforms.uTime.value = t;
    sunbeamMat.uniforms.uTime.value = t;
    if (grassMat.userData.uTime) grassMat.userData.uTime.value = t;
    if (fernMat.userData.uTime) fernMat.userData.uTime.value = t;

    for (let i = 0; i < interiorTrees.length; i++) {
      const tr = interiorTrees[i];
      tr.foliagePivot.rotation.z = Math.sin(t * 1.05 + tr.phase) * 0.015;
      tr.foliagePivot.rotation.x = Math.cos(t * 0.85 + tr.phase) * 0.011;
    }

    heroSetPieces.update(t);

    // Gentle drift of sunlit golden pollen motes
    const pAttr = partGeo.attributes.position;
    for (let i = 0; i < PARTICLE_COUNT; i++) {
      const ph = partSeed[i];
      let py = pAttr.getY(i) + Math.sin(t * 0.6 + ph) * dt * 0.16;
      let px = pAttr.getX(i) + Math.cos(t * 0.45 + ph * 1.3) * dt * 0.14;
      if (py > 11.5) py = 0.45;
      if (py < 0.4) py = 11.0;
      if (px > 14) px = -14;
      if (px < -14) px = 14;
      pAttr.setX(i, px);
      pAttr.setY(i, py);
    }
    pAttr.needsUpdate = true;

    moonGroup.lookAt(mainCamera.position);
    pond.updatePond(t, _sunVec, { advanceSparkles: !roversVisible });
    updateAtmosphere(dt);
  }

  function syncBotRig(i) {
    const bot = fleetState[i];
    const rig = fleetRigs[i];
    if (bot.deathCause === 'pond') {
      rig.group.position.set(bot.x, -0.12, bot.z);
      rig.group.rotation.set(0.22, bot.heading, 0.30);
    } else {
      rig.group.position.set(bot.x, 0, bot.z);
      rig.group.rotation.set(0, bot.heading, 0);
    }
    rig.headPivot.rotation.x = bot.pitch;
    for (const w of rig.wheels) {
      w.rotation.x = -bot.wheelSpin;
    }

    if (!bot.alive) {
      rig.ledMat.color.setHex(bot.deathCause === 'pond' ? 0x38bdf8 : 0x334155);
    } else if (bot.chargeRate > 0) {
      rig.ledMat.color.setHex(0xfbbf24);
    } else if (bot.battery > 0.45) {
      rig.ledMat.color.setHex(0x22c55e);
    } else {
      rig.ledMat.color.setHex(0xf97316);
    }
    rig.flashMat.opacity = bot.flashAlpha;
    if (bot.flashAlpha > 0) bot.flashAlpha = Math.max(0, bot.flashAlpha - 0.28);
  }

  function resolveCollisionsFor(bot) {
    bot.x = clamp(bot.x, -ROBOT_BOUND, ROBOT_BOUND);
    bot.z = clamp(bot.z, -ROBOT_BOUND, ROBOT_BOUND);
    for (let pass = 0; pass < 2; pass++) {
      for (let i = 0; i < colliders.length; i++) {
        const c = colliders[i];
        const dx = bot.x - c.x;
        const dz = bot.z - c.z;
        const minDist = ROBOT_RADIUS + c.r;
        const distSq = dx * dx + dz * dz;
        if (distSq < minDist * minDist) {
          const dist = Math.sqrt(distSq) || 1e-4;
          const push = minDist - dist;
          bot.x += (dx / dist) * push;
          bot.z += (dz / dist) * push;
        }
      }
      // Keep physical personal space around perched/low-foraging bluebirds so cameras frame the whole bird instead of clipping inside its torso
      for (let b = 0; b < birds.length; b++) {
        const bp = birds[b].root.position;
        if (bp.y >= 1.38) continue;
        const dx = bot.x - bp.x;
        const dz = bot.z - bp.z;
        const minDist = ROBOT_RADIUS + 0.68;
        const distSq = dx * dx + dz * dz;
        if (distSq < minDist * minDist) {
          const dist = Math.sqrt(distSq) || 1e-4;
          const push = minDist - dist;
          bot.x += (dx / dist) * push;
          bot.z += (dz / dist) * push;
        }
      }
      bot.x = clamp(bot.x, -ROBOT_BOUND, ROBOT_BOUND);
      bot.z = clamp(bot.z, -ROBOT_BOUND, ROBOT_BOUND);
    }
  }

  function resolveFleetSeparation() {
    const minSep = ROBOT_RADIUS * 2 + 0.08;
    const minSepSq = minSep * minSep;
    const safePondR = POND_RADIUS * 0.58;
    for (let pass = 0; pass < 2; pass++) {
      for (let i = 0; i < activeFleetCount; i++) {
        const a = fleetState[i];
        for (let j = i + 1; j < activeFleetCount; j++) {
          const b = fleetState[j];
          const dx = b.x - a.x;
          const dz = b.z - a.z;
          const dSq = dx * dx + dz * dz;
          if (dSq < minSepSq) {
            const dist = Math.sqrt(dSq);
            const nx = dist > 1e-4 ? dx / dist : Math.cos((i + j + 1) * 1.3);
            const nz = dist > 1e-4 ? dz / dist : Math.sin((i + j + 1) * 1.3);
            const halfPush = 0.5 * (minSep - dist);
            const aWasSafe = Math.hypot(a.x - landmarks.pond.x, a.z - landmarks.pond.z) >= safePondR;
            const bWasSafe = Math.hypot(b.x - landmarks.pond.x, b.z - landmarks.pond.z) >= safePondR;
            if (a.alive && b.alive) {
              a.x -= nx * halfPush;
              a.z -= nz * halfPush;
              b.x += nx * halfPush;
              b.z += nz * halfPush;
            } else if (a.alive) {
              a.x -= nx * halfPush * 2;
              a.z -= nz * halfPush * 2;
            } else if (b.alive) {
              b.x += nx * halfPush * 2;
              b.z += nz * halfPush * 2;
            }
            // Never let neighbor separation push a dry shoreline rover inward into the deep pond drown zone
            if (a.alive && aWasSafe) {
              const pdx = a.x - landmarks.pond.x;
              const pdz = a.z - landmarks.pond.z;
              const pd = Math.hypot(pdx, pdz);
              if (pd < safePondR) {
                const inv = pd > 1e-4 ? safePondR / pd : 1;
                a.x = landmarks.pond.x + (pd > 1e-4 ? pdx * inv : safePondR);
                a.z = landmarks.pond.z + (pd > 1e-4 ? pdz * inv : 0);
              }
            }
            if (b.alive && bWasSafe) {
              const pdx = b.x - landmarks.pond.x;
              const pdz = b.z - landmarks.pond.z;
              const pd = Math.hypot(pdx, pdz);
              if (pd < safePondR) {
                const inv = pd > 1e-4 ? safePondR / pd : 1;
                b.x = landmarks.pond.x + (pd > 1e-4 ? pdx * inv : safePondR);
                b.z = landmarks.pond.z + (pd > 1e-4 ? pdz * inv : 0);
              }
            }
          }
        }
      }
      for (let i = 0; i < activeFleetCount; i++) {
        if (fleetState[i].alive) resolveCollisionsFor(fleetState[i]);
      }
    }
  }

  const SECTOR_ANGLES = Float32Array.from(
    { length: PANO_SECTORS },
    (_, k) => Math.PI / 4 - (k + 0.5) * (Math.PI / 8)
  );
  const CLEARANCE_RANGE = 1.85;

  function computeSectorClearance(bot, k) {
    const worldAngle = bot.heading + SECTOR_ANGLES[k];
    const dirX = -Math.sin(worldAngle);
    const dirZ = -Math.cos(worldAngle);
    let minD = CLEARANCE_RANGE;

    if (dirX > 1e-4) minD = Math.min(minD, (ROBOT_BOUND - bot.x) / dirX);
    else if (dirX < -1e-4) minD = Math.min(minD, (-ROBOT_BOUND - bot.x) / dirX);
    if (dirZ > 1e-4) minD = Math.min(minD, (ROBOT_BOUND - bot.z) / dirZ);
    else if (dirZ < -1e-4) minD = Math.min(minD, (-ROBOT_BOUND - bot.z) / dirZ);

    for (let i = 0; i < colliders.length; i++) {
      const c = colliders[i];
      const ox = c.x - bot.x;
      const oz = c.z - bot.z;
      const proj = ox * dirX + oz * dirZ;
      if (proj <= 0 || proj - c.r >= minD) continue;
      const perpSq = ox * ox + oz * oz - proj * proj;
      const rad = c.r + ROBOT_RADIUS * 0.85;
      if (perpSq < rad * rad) {
        const hit = proj - Math.sqrt(Math.max(0, rad * rad - perpSq));
        if (hit >= 0 && hit < minD) minD = hit;
      }
    }
    return clamp(minD / CLEARANCE_RANGE, 0, 1);
  }

  function hideAllRobots() {
    const prev = new Array(MAX_FLEET);
    for (let i = 0; i < MAX_FLEET; i++) {
      prev[i] = fleetRigs[i].group.visible;
      fleetRigs[i].group.visible = false;
    }
    return prev;
  }

  function restoreAllRobots(prev) {
    for (let i = 0; i < MAX_FLEET; i++) {
      fleetRigs[i].group.visible = prev[i];
    }
  }

  const _vBird = new THREE.Vector3();
  const _vNdc = new THREE.Vector3();
  const _vCamWorld = new THREE.Vector3();

  function isAnyBirdInPose(x, z, heading, pitch, inCave) {
    if (inCave) return false;
    const fx = -Math.sin(heading);
    const fz = -Math.cos(heading);
    robotCamera.position.set(x + fx * 0.34, ROBOT_CAM_Y, z + fz * 0.34);
    robotCamera.rotation.set(pitch || 0, heading || 0, 0);
    robotCamera.updateMatrixWorld(true);
    _vCamWorld.copy(robotCamera.position);
    for (let i = 0; i < birds.length; i++) {
      _vBird.copy(birds[i].root.position);
      const dist = _vBird.distanceTo(_vCamWorld);
      if (dist < 0.3 || dist > 4.6) continue;
      _vNdc.copy(_vBird).project(robotCamera);
      const pad = Math.min(0.36, 0.26 / Math.max(0.45, dist));
      if (_vNdc.z >= -1 && _vNdc.z <= 1 && Math.abs(_vNdc.x) <= 0.96 + pad && Math.abs(_vNdc.y) <= 0.96 + pad) {
        return true;
      }
    }
    return false;
  }

  // Hide beat-specific & furniture props during offscreen 96x16 rover sensor passes so rover vision
  // stays ultra-fast and 100% pure forest! Notice we pause shadowMap.autoUpdate instead of toggling
  // shadowMap.enabled so shaders NEVER recompile and mainCamera shadows stay 100% crisp!
  let beatPropsGroupRef = null;

  function setOffscreenSensorVisibility(entering) {
    if (entering) {
      const state = {
        robots: hideAllRobots(),
        trails: ghostTrailGroup.visible,
        beams: sunbeamGroup.visible,
        pollen: pollenPoints.visible,
        props: beatPropsGroupRef ? beatPropsGroupRef.visible : false,
        heroSet: heroSetPieces.root.visible,
        shadowAuto: renderer.shadowMap.autoUpdate,
        terrain: terrainMesh.visible,
        grass: grassInst.visible,
        fern: fernInst.visible,
        flower: flowerInst.visible,
        rim: rimMeshes.map((m) => m.visible),
      };
      ghostTrailGroup.visible = false;
      sunbeamGroup.visible = false;
      pollenPoints.visible = false;
      if (beatPropsGroupRef) beatPropsGroupRef.visible = false;
      heroSetPieces.root.visible = false;
      renderer.shadowMap.autoUpdate = false;
      terrainMesh.visible = false;
      grassInst.visible = false;
      fernInst.visible = false;
      flowerInst.visible = false;
      for (const m of rimMeshes) m.visible = false;
      panoFloorProxy.visible = true;
      return state;
    }
    return null;
  }

  function restoreOffscreenSensorVisibility(state) {
    panoFloorProxy.visible = false;
    terrainMesh.visible = state.terrain;
    grassInst.visible = state.grass;
    fernInst.visible = state.fern;
    flowerInst.visible = state.flower;
    for (let i = 0; i < rimMeshes.length; i++) rimMeshes[i].visible = state.rim[i];
    renderer.shadowMap.autoUpdate = state.shadowAuto;
    restoreAllRobots(state.robots);
    ghostTrailGroup.visible = state.trails;
    sunbeamGroup.visible = state.beams;
    pollenPoints.visible = state.pollen;
    if (beatPropsGroupRef) beatPropsGroupRef.visible = state.props;
    heroSetPieces.root.visible = state.heroSet;
  }

  const _savedViewport = new THREE.Vector4();
  const _savedScissor = new THREE.Vector4();

  function renderFleetPanoramas(count, motions) {
    const savedState = setOffscreenSensorVisibility(true);
    const prevTarget = renderer.getRenderTarget();
    const prevScissorTest = renderer.getScissorTest();
    renderer.getViewport(_savedViewport);
    renderer.getScissor(_savedScissor);

    panoRT.scissorTest = true;
    panoRT.viewport.set(0, 0, PANO_W, PANO_TILE_H * count);
    panoRT.scissor.set(0, 0, PANO_W, PANO_TILE_H * count);
    renderer.setRenderTarget(panoRT);
    renderer.clear();

    for (let r = 0; r < count; r++) {
      const bot = fleetState[r];
      const rowY = r * PANO_TILE_H;
      panoCamera.position.set(bot.x, ROBOT_CAM_Y, bot.z);
      for (let t = 0; t < 4; t++) {
        panoCamera.rotation.set(0, bot.heading - (t * Math.PI) / 2, 0);
        panoCamera.updateMatrixWorld(true);
        const tileX = t * PANO_TILE_W;
        panoRT.viewport.set(tileX, rowY, PANO_TILE_W, PANO_TILE_H);
        panoRT.scissor.set(tileX, rowY, PANO_TILE_W, PANO_TILE_H);
        renderer.setRenderTarget(panoRT);
        renderer.render(scene, panoCamera);
      }
    }

    panoRT.scissorTest = false;
    panoRT.viewport.set(0, 0, PANO_W, PANO_TILE_H * MAX_FLEET);
    panoRT.scissor.set(0, 0, PANO_W, PANO_TILE_H * MAX_FLEET);
    renderer.readRenderTargetPixels(panoRT, 0, 0, PANO_W, PANO_TILE_H * count, panoPixelBuf);
    renderer.setRenderTarget(prevTarget);
    renderer.setViewport(_savedViewport);
    renderer.setScissor(_savedScissor);
    renderer.setScissorTest(prevScissorTest);

    restoreOffscreenSensorVisibility(savedState);

    const colsPerSector = PANO_W / PANO_SECTORS;
    const curClean = new Float32Array(PANO_W * PANO_TILE_H * 3);

    for (let r = 0; r < count; r++) {
      const bot = fleetState[r];
      const mot = motions ? motions[r] : { throttle: 0, turn: 0 };
      const speedMag = Math.abs(mot.throttle || 0);
      const turnMag = Math.abs(mot.turn || 0);
      const rowBase = r * PANO_TILE_H;

      for (let y = 0; y < PANO_TILE_H; y++) {
        const srcY = rowBase + (PANO_TILE_H - 1 - y);
        const sRow = srcY * PANO_W * 4;
        const dRow = y * PANO_W * 3;
        for (let x = 0; x < PANO_W; x++) {
          const si = sRow + x * 4;
          const di = dRow + x * 3;
          curClean[di] = LINEAR_U8_TO_SRGB_F32[panoPixelBuf[si]];
          curClean[di + 1] = LINEAR_U8_TO_SRGB_F32[panoPixelBuf[si + 1]];
          curClean[di + 2] = LINEAR_U8_TO_SRGB_F32[panoPixelBuf[si + 2]];
        }
      }

      let dH = bot.heading - bot.prevHeading;
      while (dH > Math.PI) dH -= Math.PI * 2;
      while (dH < -Math.PI) dH += Math.PI * 2;
      const colShift = Math.round((dH / (Math.PI * 2)) * PANO_W);

      const sectors = bot.lastSectors;
      let totalWmErr = 0;
      let fwdWmErr = 0;
      let totalCleanDiff = 0;
      let nState = ((Math.round(simTime * 1000) * 1664525) ^ ((r + 1) * 2654435761) ^ (bot.stepsAlive * 1013904223)) >>> 0;
      const egoDisc = Math.exp(-4.2 * speedMag - 3.5 * turnMag);

      // Compute 270-degree surround luminance strictly from the rover's own 96x16 panoramic pixels
      // (mean of darkest 12/16 sectors: ~0.27 in clearing or outside cave mouth, ~0.005 ONLY deep inside cave!)
      const secLums = new Float32Array(PANO_SECTORS);
      const nPxPerSec = colsPerSector * PANO_TILE_H;
      for (let k = 0; k < PANO_SECTORS; k++) {
        const x0 = k * colsPerSector;
        let sLum = 0;
        for (let y = 0; y < PANO_TILE_H; y++) {
          const rowOff = y * PANO_W;
          for (let dx = 0; dx < colsPerSector; dx++) {
            const pi = (rowOff + x0 + dx) * 3;
            sLum += 0.299 * curClean[pi] + 0.587 * curClean[pi + 1] + 0.114 * curClean[pi + 2];
          }
        }
        secLums[k] = sLum / nPxPerSec;
      }
      const sortedSecLums = Float32Array.from(secLums).sort();
      let surroundLum10 = 0;
      for (let k = 0; k < 10; k++) surroundLum10 += sortedSecLums[k];
      surroundLum10 /= 10;
      const surroundScotopicDark = clamp(Math.exp(-surroundLum10 * 16.0), 0, 1);

      for (let k = 0; k < PANO_SECTORS; k++) {
        const x0 = k * colsPerSector;
        let lumSum = 0;
        let cavernLowSum = 0;
        let cavernFullCount = 0;
        let goldSum = 0;
        let aquaSum = 0;
        let cobaltSum = 0;
        let foliageSum = 0;
        let floralSum = 0;
        let edgeSum = 0;
        let cleanDiffSum = 0;
        let noisyDiffSum = 0;
        let lowPixels = 0;
        const nPx = colsPerSector * PANO_TILE_H;

        for (let y = 0; y < PANO_TILE_H; y++) {
          const isLower = y >= 4;
          const isPondBand = y >= 5;
          const isBirdBand = y >= 3;
          if (isLower) lowPixels += colsPerSector;
          for (let dx = 0; dx < colsPerSector; dx++) {
            const x = x0 + dx;
            const i = (y * PANO_W + x) * 3;
            const rr = curClean[i];
            const gg = curClean[i + 1];
            const bb = curClean[i + 2];
            const lum = 0.299 * rr + 0.587 * gg + 0.114 * bb;
            lumSum += lum;

            if (lum < 0.015) {
              // Exact pitch-black interior portal of the Volcanic Dark Cave (`0x000000`, `fog: false`)
              cavernFullCount += 1.0;
              if (isLower) cavernLowSum += 1.0;
            } else if (
              lum < 0.24 &&
              bb < 0.34 &&
              bb - rr > 0.048 &&
              bb - gg > 0.028 &&
              rr > bb * 0.38
            ) {
              // Muted volcanic slate-indigo crags framing the Dark Cave (`rr > bb * 0.38` excludes 100% of royal-blue birds!)
              cavernFullCount += 0.90;
              if (isLower) cavernLowSum += 0.95;
            }
            if (isLower && rr > 0.70 && gg > 0.50 && bb < 0.36 && rr - bb > 0.38) {
              goldSum += clamp((rr - bb) * 2.2, 0, 1);
            }
            if (isPondBand && gg > 0.45 && bb > 0.45 && rr < 0.38 && (gg + bb) * 0.5 - rr > 0.20 && Math.abs(gg - bb) < 0.24) {
              aquaSum += clamp(((gg + bb) * 0.5 - rr) * 2.5, 0, 1);
            }
            if (isBirdBand && bb > 0.46 && rr < 0.27 && bb - rr > 0.32 && bb - gg > 0.15) {
              cobaltSum += clamp((bb - rr) * 2.2, 0, 1);
            }
            if (gg > rr * 1.12 && gg > bb * 1.14 && lum < 0.60) {
              foliageSum += 1;
            }
            if (isLower && rr > 0.60 && bb > 0.50 && gg < 0.74 && rr + bb - 2 * gg > 0.14) {
              floralSum += 1;
            }

            const nx = (x + 1) % PANO_W;
            const ni = (y * PANO_W + nx) * 3;
            edgeSum += (Math.abs(rr - curClean[ni]) + Math.abs(gg - curClean[ni + 1]) + Math.abs(bb - curClean[ni + 2])) / 3;

            if (bot.hasPrevPano) {
              const px = ((x - colShift) % PANO_W + PANO_W) % PANO_W;
              const pi = (y * PANO_W + px) * 3;
              const diffClean =
                (Math.abs(rr - bot.prevPanoClean[pi]) +
                  Math.abs(gg - bot.prevPanoClean[pi + 1]) +
                  Math.abs(bb - bot.prevPanoClean[pi + 2])) /
                3;
              cleanDiffSum += diffClean;
              // Action-conditioned world model residual + luminance-proportional CMOS photon shot noise
              // (sunlit forest has irreducible photon shot noise; pitch-black Dark Cave drops -> ~0.0004!)
              nState = (Math.imul(nState, 1664525) + 1013904223) >>> 0;
              const shot = Math.abs(((nState >>> 16) / 65536) * 2 - 1) * 0.095 * lum;
              noisyDiffSum += 0.26 * diffClean + shot;
            }
          }
        }

        const meanLum = lumSum / nPx;
        const meanCleanDiff = bot.hasPrevPano ? cleanDiffSum / nPx : 0;
        const meanNoisyDiff = bot.hasPrevPano ? noisyDiffSum / nPx : 0.048 * meanLum;
        totalCleanDiff += meanCleanDiff;
        totalWmErr += meanNoisyDiff;
        if (k < 4) fwdWmErr += meanNoisyDiff;

        const base = k * PANO_FEATS;
        const lowDarkFrac = clamp((cavernLowSum / Math.max(1, lowPixels)) * 6.2, 0, 1);
        const fullDarkFrac = clamp((cavernFullCount / nPx) * 6.2, 0, 1);
        // 270° panoramic surround darkness: ~0.02 in sunlit forest or outside mouth, >0.90 deep inside cave!
        sectors[base] = surroundScotopicDark;
        sectors[base + 1] = clamp(0.60 * lowDarkFrac + 0.40 * fullDarkFrac, 0, 1);
        sectors[base + 2] = clamp((goldSum / nPx) * 8.5, 0, 1);
        sectors[base + 3] = clamp((aquaSum / nPx) * 7.2, 0, 1);
        sectors[base + 4] = clamp((cobaltSum / nPx) * 12.0, 0, 1);
        sectors[base + 5] = clamp(foliageSum / nPx, 0, 1);
        sectors[base + 6] = clamp((floralSum / Math.max(1, lowPixels)) * 5.5, 0, 1);
        sectors[base + 7] = clamp(meanCleanDiff * egoDisc * 24.0, 0, 1);
        sectors[base + 8] = clamp((edgeSum / nPx) * 3.5, 0, 1);
        sectors[base + 9] = computeSectorClearance(bot, k);
      }

      bot.prevPanoClean.set(curClean);
      bot.hasPrevPano = true;
      bot.prevHeading = bot.heading;

      if (!bot.alive) {
        bot.worldModelErr = 0.22;
        bot.extSurprise = 0;
      } else {
        const stallErr = 0.026 * (mot.stall || 0);
        bot.worldModelErr = 0.80 * (fwdWmErr / 4) + 0.20 * (totalWmErr / PANO_SECTORS) + stallErr;
        let fwdFlux = 0;
        for (let k = 0; k < 4; k++) fwdFlux += sectors[k * PANO_FEATS + 7];
        bot.extSurprise = (fwdFlux / 4) * 0.80 + clamp((totalCleanDiff / PANO_SECTORS) * egoDisc * 24.0, 0, 1) * 0.20;
      }
    }
  }

  function renderCameraToRgb32(camera, botIdx = 0) {
    const savedState = setOffscreenSensorVisibility(true);
    const prevTarget = renderer.getRenderTarget();
    const prevScissorTest = renderer.getScissorTest();
    renderer.getViewport(_savedViewport);
    renderer.getScissor(_savedScissor);

    renderer.setRenderTarget(robotRT);
    renderer.clear();
    renderer.render(scene, camera);
    renderer.readRenderTargetPixels(robotRT, 0, 0, IMG_SIZE, IMG_SIZE, robotPixelBuf);
    renderer.setRenderTarget(prevTarget);
    renderer.setViewport(_savedViewport);
    renderer.setScissor(_savedScissor);
    renderer.setScissorTest(prevScissorTest);

    restoreOffscreenSensorVisibility(savedState);

    const out = new Float32Array(IMG_SIZE * IMG_SIZE * 3);
    const bot = fleetState[botIdx];
    let nState = ((Math.round(simTime * 1000) * 1664525) ^ ((bot?.stepsAlive || 1) * 1013904223) ^ 0x9e3779b9) >>> 0;
    for (let y = 0; y < IMG_SIZE; y++) {
      const srcY = IMG_SIZE - 1 - y;
      const srcRow = srcY * IMG_SIZE * 4;
      const dstRow = y * IMG_SIZE * 3;
      for (let x = 0; x < IMG_SIZE; x++) {
        const si = srcRow + x * 4;
        const di = dstRow + x * 3;
        const r = LINEAR_U8_TO_SRGB_F32[robotPixelBuf[si]];
        const g = LINEAR_U8_TO_SRGB_F32[robotPixelBuf[si + 1]];
        const b = LINEAR_U8_TO_SRGB_F32[robotPixelBuf[si + 2]];
        nState = (Math.imul(nState, 1664525) + 1013904223) >>> 0;
        const u = ((nState >>> 16) / 65536) * 2 - 1;
        const lum = 0.299 * r + 0.587 * g + 0.114 * b;
        const jitter = u * 0.035 * lum;
        out[di] = clamp(r + jitter, 0, 1);
        out[di + 1] = clamp(g + jitter, 0, 1);
        out[di + 2] = clamp(b + jitter, 0, 1);
      }
    }
    return out;
  }

  function snapshotPoseFor(bot) {
    return {
      x: bot.x,
      z: bot.z,
      heading: bot.heading,
      pitch: bot.pitch,
      simTime,
    };
  }

  function buildBotStepResult(i, snappedPhoto, framePose) {
    const bot = fleetState[i];
    const distCave = Math.hypot(bot.x - landmarks.cave.x, bot.z - landmarks.cave.z);
    const distCharger = Math.hypot(bot.x - landmarks.charger.x, bot.z - landmarks.charger.z);
    const distPond = Math.hypot(bot.x - landmarks.pond.x, bot.z - landmarks.pond.z);
    const inCave = isPointInCave(bot.x, bot.z);
    const onCharger = distCharger <= landmarks.charger.radius;
    const nearPond = distPond <= landmarks.pond.radius + 1.35;
    const birdInFrame = isAnyBirdInPose(bot.x, bot.z, bot.heading, bot.pitch, inCave);
    return {
      index: i,
      alive: bot.alive,
      battery: bot.battery,
      chargeRate: bot.chargeRate,
      stepsAlive: bot.stepsAlive,
      sectors: Float32Array.from(bot.lastSectors),
      worldModelErr: bot.worldModelErr,
      extSurprise: bot.extSurprise,
      snappedPhoto,
      framePose,
      pos: { x: bot.x, z: bot.z },
      heading: bot.heading,
      pitch: bot.pitch,
      telemetry: {
        inCave,
        onCharger,
        nearPond,
        birdInFrame,
        deathCause: bot.deathCause,
        distCave,
        distCharger,
        distPond,
      },
    };
  }

  function setRoversVisible(visible) {
    roversVisible = Boolean(visible);
    for (let i = 0; i < MAX_FLEET; i++) {
      fleetRigs[i].group.visible = roversVisible && i < activeFleetCount;
    }
    ghostTrailGroup.visible = roversVisible;
  }

  // Stage rovers on or rolling off the Solar Charging Pad for Look-Dev Storyboard Stills!
  function poseRoversForLookdev(mode = 'docked') {
    setRoversVisible(true);
    clearGhostTrails();
    const poses =
      mode === 'rolling'
        ? [
            // Dynamic expedition convoy rolling off Solar Pad (5.6, 1.8) across the mossy clearing
            // at heroic 3/4 front-quarter angles showing off their Leica brass/turquoise lenses!
            { x: 1.15, z: 2.05, h: 2.18, p: 0.06, chg: 0, spin: 2.4 },
            { x: 2.55, z: 1.35, h: 1.98, p: 0.04, chg: 0, spin: 3.1 },
            { x: 3.85, z: 1.95, h: 2.12, p: 0.08, chg: 0, spin: 1.5 },
            { x: 5.15, z: 1.75, h: 1.92, p: 0.03, chg: 0.04, spin: 0.6 },
          ]
        : [
            // Charismatic docked/ready formation on the Solar Charging Pad beside the Walnut Desk!
            { x: 4.88, z: 1.25, h: 2.45, p: 0.08, chg: 0.04, spin: 0 },
            { x: 6.18, z: 1.18, h: 2.62, p: 0.06, chg: 0.04, spin: 0 },
            { x: 5.05, z: 2.38, h: 2.38, p: 0.09, chg: 0.04, spin: 0 },
            { x: 6.24, z: 2.32, h: 2.54, p: 0.05, chg: 0.04, spin: 0 },
          ];

    for (let i = 0; i < MAX_FLEET; i++) {
      const bot = fleetState[i];
      const p = poses[i];
      bot.x = p.x;
      bot.z = p.z;
      bot.heading = p.h;
      bot.pitch = p.p;
      bot.wheelSpin = p.spin;
      bot.alive = true;
      bot.deathCause = null;
      bot.battery = 0.96;
      bot.chargeRate = p.chg;
      bot.flashAlpha = 0;
      fleetRigs[i].frustumWire.visible = false;
      syncBotRig(i);
    }

    if (mode === 'rolling') {
      setGhostTrails([
        {
          isWinner: true,
          points: [
            { x: 5.45, z: 1.75 },
            { x: 4.05, z: 1.55 },
            { x: 2.65, z: 1.75 },
            { x: 1.15, z: 2.05 },
          ],
        },
        {
          isWinner: false,
          points: [
            { x: 5.35, z: 1.45 },
            { x: 3.95, z: 1.22 },
            { x: 2.55, z: 1.35 },
          ],
        },
      ]);
    }
  }

  function setFleetHighlight({ winnerIndex = -1, hoveredIndex = -1 } = {}) {
    for (let i = 0; i < MAX_FLEET; i++) {
      const rig = fleetRigs[i];
      const active = roversVisible && i < activeFleetCount;
      rig.group.visible = active;
      if (!active) continue;
      const isWinner = i === winnerIndex;
      const isHovered = i === hoveredIndex;
      if (isWinner) {
        rig.haloMat.color.setHex(0xfbbf24);
        rig.haloMat.opacity = 0.92;
        rig.haloRing.scale.setScalar(1.28);
      } else if (isHovered) {
        rig.haloMat.color.copy(rig.accentColor);
        rig.haloMat.opacity = 0.88;
        rig.haloRing.scale.setScalar(1.22);
      } else {
        rig.haloMat.color.copy(rig.accentColor);
        rig.haloMat.opacity = 0.36;
        rig.haloRing.scale.setScalar(1.0);
      }
      rig.frustumWire.visible = isWinner || isHovered;
    }
  }

  function clearGhostTrails() {
    while (ghostTrailGroup.children.length > 0) {
      const child = ghostTrailGroup.children.pop();
      if (child.geometry) child.geometry.dispose();
      if (child.material) child.material.dispose();
    }
  }

  function setGhostTrails(trails) {
    clearGhostTrails();
    // Clear settled camera flash rings so parked rovers look crisp at wave end
    for (let i = 0; i < activeFleetCount; i++) {
      if (fleetState[i].flashAlpha > 0) {
        fleetState[i].flashAlpha = 0;
        syncBotRig(i);
      }
    }
    if (!roversVisible || !Array.isArray(trails)) return;
    for (let t = 0; t < trails.length; t++) {
      const trail = trails[t];
      if (!trail || !Array.isArray(trail.points) || trail.points.length < 2) continue;
      const isWinner = Boolean(trail.isWinner);
      const y = isWinner ? 0.14 : 0.09;
      const pts = trail.points.map((p) => new THREE.Vector3(p.x, y, p.z));
      if (isWinner) {
        const curve = new THREE.CatmullRomCurve3(pts);
        const segs = Math.min(72, Math.max(12, pts.length * 2));
        const tubeGeo = new THREE.TubeGeometry(curve, segs, 0.036, 8, false);
        const tubeMat = new THREE.MeshBasicMaterial({ color: 0xfbbf24, transparent: true, opacity: 0.72 });
        ghostTrailGroup.add(new THREE.Mesh(tubeGeo, tubeMat));
      } else {
        const lineGeo = new THREE.BufferGeometry().setFromPoints(pts);
        const lineMat = new THREE.LineBasicMaterial({ color: 0x93c5fd, transparent: true, opacity: 0.30 });
        ghostTrailGroup.add(new THREE.Line(lineGeo, lineMat));
      }
    }
  }

  function resetFleet(count = 4, startSeed, physicsOpts = {}) {
    activeFleetCount = clamp(Math.floor(count), 1, MAX_FLEET);
    fleetPhysics = {
      initialBattery: physicsOpts.initialBattery ?? 0.90,
      idleDrain: physicsOpts.idleDrain ?? 0.007,
      moveDrain: physicsOpts.moveDrain ?? 0.007,
      snapCost: physicsOpts.snapCost ?? 0.042,
      chargeRate: physicsOpts.chargeRate ?? 0.038,
    };

    resetCounter += 1;
    const s = startSeed !== undefined ? startSeed : ((currentSeed * 1664525 + resetCounter * 1013904223) >>> 0);
    const rng = mulberry32(s);
    simTime = (s % 1000) * 0.1;
    pond.resetSparkleSeed(s ^ 0x51a7);
    updateBirds(simTime);
    pond.updatePond(simTime, _sunVec);

    const baseX = (rng() - 0.5) * 1.4;
    const baseZ = (rng() - 0.5) * 1.4;
    const baseHeading = rng() * Math.PI * 2;

    for (let i = 0; i < MAX_FLEET; i++) {
      const bot = fleetState[i];
      const fanAng = (i / MAX_FLEET) * Math.PI * 2 + 0.35;
      bot.x = baseX + Math.cos(fanAng) * 0.82;
      bot.z = baseZ + Math.sin(fanAng) * 0.82;
      resolveCollisionsFor(bot);
      bot.heading = baseHeading;
      bot.prevHeading = baseHeading;
      bot.pitch = 0;
      bot.wheelSpin = 0;
      bot.battery = fleetPhysics.initialBattery;
      bot.chargeRate = 0;
      bot.stepsAlive = 0;
      bot.alive = true;
      bot.deathCause = null;
      bot.flashAlpha = 0;
      bot.hasPrevPano = false;
      bot.worldModelErr = 0;
      bot.extSurprise = 0;
      bot.lastSectors.fill(0);
      fleetRigs[i].group.visible = roversVisible && i < activeFleetCount;
    }

    resolveFleetSeparation();
    for (let i = 0; i < activeFleetCount; i++) {
      syncBotRig(i);
    }

    clearGhostTrails();
    renderFleetPanoramas(activeFleetCount, null);

    const out = new Array(activeFleetCount);
    for (let i = 0; i < activeFleetCount; i++) {
      out[i] = buildBotStepResult(i, null, null);
    }
    return out;
  }

  function stepFleet(actions = [], dt = 0.12) {
    simTime += dt;
    updateBirds(simTime);
    pond.updatePond(simTime, _sunVec);

    const motions = new Array(activeFleetCount);
    const snapRequests = new Array(activeFleetCount).fill(false);

    for (let i = 0; i < activeFleetCount; i++) {
      const bot = fleetState[i];
      const act = actions[i] || {};
      const turn = clamp(Number(act.turn) || 0, -1, 1);
      const throttle = clamp(Number(act.throttle) || 0, -0.35, 1);
      const pitch = clamp(Number(act.pitch) || 0, -1, 1);
      const wantSnap = Boolean(typeof act.snap === 'boolean' ? act.snap : Number(act.snap) > 0.5);

      if (bot.alive) {
        const prevX = bot.x;
        const prevZ = bot.z;
        bot.heading += turn * TURN_SPEED * 1.15 * dt;
        bot.pitch = clamp(pitch * 0.42, -0.42, 0.42);
        const fx = -Math.sin(bot.heading);
        const fz = -Math.cos(bot.heading);
        const distPondPre = Math.hypot(bot.x - landmarks.pond.x, bot.z - landmarks.pond.z);
        const waterDrag = distPondPre < POND_RADIUS ? 0.38 : 1.0;
        bot.x += fx * throttle * MOVE_SPEED * waterDrag * dt;
        bot.z += fz * throttle * MOVE_SPEED * waterDrag * dt;
        resolveCollisionsFor(bot);

        const distMoved = Math.hypot(bot.x - prevX, bot.z - prevZ);
        bot.wheelSpin += distMoved / 0.14;
        const actualSpeed = clamp(distMoved / Math.max(1e-4, MOVE_SPEED * dt), 0, 1);

        const distChargerNow = Math.hypot(bot.x - landmarks.charger.x, bot.z - landmarks.charger.z);
        bot.chargeRate = distChargerNow <= landmarks.charger.radius ? fleetPhysics.chargeRate : 0.0;

        const distPondNow = Math.hypot(bot.x - landmarks.pond.x, bot.z - landmarks.pond.z);
        if (distPondNow < POND_RADIUS * 0.34) {
          bot.battery = 0;
          bot.alive = false;
          bot.chargeRate = 0;
          bot.deathCause = 'pond';
          snapRequests[i] = false;
          motions[i] = { throttle: 0, turn: 0 };
        } else {
          const canSnap = wantSnap && bot.battery > fleetPhysics.snapCost + 0.015;
          const drain =
            fleetPhysics.idleDrain +
            fleetPhysics.moveDrain * Math.abs(throttle) +
            (canSnap ? fleetPhysics.snapCost : 0);
          bot.battery = clamp(bot.battery + bot.chargeRate - drain, 0, 1);
          bot.stepsAlive += 1;
          snapRequests[i] = canSnap;
          if (canSnap) bot.flashAlpha = 0.85;
          if (bot.battery <= 0) {
            bot.battery = 0;
            bot.alive = false;
            bot.chargeRate = 0;
            bot.deathCause = 'battery';
          }
          const cmdSpeed = Math.max(0, throttle * waterDrag);
          motions[i] = { throttle: actualSpeed, turn, stall: Math.max(0, cmdSpeed - actualSpeed) };
        }
      } else {
        bot.chargeRate = 0;
        motions[i] = { throttle: 0, turn: 0 };
      }
    }

    resolveFleetSeparation();
    for (let i = 0; i < activeFleetCount; i++) {
      syncBotRig(i);
    }

    renderFleetPanoramas(activeFleetCount, motions);

    const results = new Array(activeFleetCount);
    for (let i = 0; i < activeFleetCount; i++) {
      let snappedPhoto = null;
      let framePose = null;
      if (snapRequests[i]) {
        const bot = fleetState[i];
        const fx = -Math.sin(bot.heading);
        const fz = -Math.cos(bot.heading);
        robotCamera.position.set(bot.x + fx * 0.34, ROBOT_CAM_Y, bot.z + fz * 0.34);
        robotCamera.rotation.set(bot.pitch, bot.heading, 0);
        robotCamera.updateMatrixWorld(true);
        snappedPhoto = renderCameraToRgb32(robotCamera, i);
        framePose = snapshotPoseFor(bot);
      }
      results[i] = buildBotStepResult(i, snappedPhoto, framePose);
    }
    return results;
  }

  function renderPosePreview(pose, targetCanvas) {
    if (!pose || !targetCanvas) return false;
    const prevRobotVis = hideAllRobots();
    const prevTrailVis = ghostTrailGroup.visible;
    const prevBeamsVis = sunbeamGroup.visible;
    const prevPollenVis = pollenPoints.visible;
    const prevPropsVis = beatPropsGroupRef ? beatPropsGroupRef.visible : false;
    const prevHeroSetVis = heroSetPieces.root.visible;
    const savedTime = simTime;

    ghostTrailGroup.visible = false;
    sunbeamGroup.visible = false;
    pollenPoints.visible = false;
    if (beatPropsGroupRef) beatPropsGroupRef.visible = false;
    heroSetPieces.root.visible = false;
    // Hide Layer 2 (synthetic pond optical-flow octahedra) from human-visible Polaroids so Polaroids match Rover POV & 3D clearing 1:1
    robotCamera.layers.disable(2);

    try {
      const fx = -Math.sin(pose.heading);
      const fz = -Math.cos(pose.heading);
      robotCamera.position.set(pose.x + fx * 0.34, ROBOT_CAM_Y, pose.z + fz * 0.34);
      robotCamera.rotation.set(pose.pitch || 0, pose.heading || 0, 0);
      robotCamera.updateMatrixWorld(true);
      if (Number.isFinite(pose.simTime)) {
        updateBirds(pose.simTime);
        pond.updatePond(pose.simTime, _sunVec, { advanceSparkles: false });
      }

      const prevTarget = renderer.getRenderTarget();
      const prevScissorTest = renderer.getScissorTest();
      renderer.getViewport(_savedViewport);
      renderer.getScissor(_savedScissor);

      previewRT.scissorTest = false;
      previewRT.viewport.set(0, 0, PREVIEW_SIZE, PREVIEW_SIZE);
      renderer.setRenderTarget(previewRT);
      renderer.clear();
      renderer.render(scene, robotCamera);
      renderer.readRenderTargetPixels(previewRT, 0, 0, PREVIEW_SIZE, PREVIEW_SIZE, previewPixelBuf);
      renderer.setRenderTarget(prevTarget);
      renderer.setViewport(_savedViewport);
      renderer.setScissor(_savedScissor);
      renderer.setScissorTest(prevScissorTest);
    } finally {
      robotCamera.layers.enable(2);
      restoreAllRobots(prevRobotVis);
      ghostTrailGroup.visible = prevTrailVis;
      sunbeamGroup.visible = prevBeamsVis;
      pollenPoints.visible = prevPollenVis;
      if (beatPropsGroupRef) beatPropsGroupRef.visible = prevPropsVis;
      heroSetPieces.root.visible = prevHeroSetVis;
      updateBirds(savedTime);
      pond.updatePond(savedTime, _sunVec, { advanceSparkles: false });
    }

    // Write directly into a fresh per-call ImageData on targetCanvas (ZERO shared offscreen canvas!).
    // Reusing one shared offscreen canvas with putImageData() + drawImage() across 4 Polaroid canvases
    // triggers a Safari/WebKit GPU-process DisplayList race where Card i composites Card i+1's pixels.
    const ctx = targetCanvas.getContext('2d');
    if (!ctx) return false;
    const imgData = ctx.createImageData(PREVIEW_SIZE, PREVIEW_SIZE);
    const dst = imgData.data;
    for (let y = 0; y < PREVIEW_SIZE; y++) {
      const srcY = PREVIEW_SIZE - 1 - y;
      const srcRow = srcY * PREVIEW_SIZE * 4;
      const dstRow = y * PREVIEW_SIZE * 4;
      for (let x = 0; x < PREVIEW_SIZE; x++) {
        const si = srcRow + x * 4;
        const di = dstRow + x * 4;
        dst[di] = LINEAR_U8_TO_SRGB_U8[previewPixelBuf[si]];
        dst[di + 1] = LINEAR_U8_TO_SRGB_U8[previewPixelBuf[si + 1]];
        dst[di + 2] = LINEAR_U8_TO_SRGB_U8[previewPixelBuf[si + 2]];
        dst[di + 3] = 255;
      }
    }

    if (targetCanvas.width === PREVIEW_SIZE && targetCanvas.height === PREVIEW_SIZE) {
      ctx.putImageData(imgData, 0, 0);
    } else {
      const tmpCvs = document.createElement('canvas');
      tmpCvs.width = PREVIEW_SIZE;
      tmpCvs.height = PREVIEW_SIZE;
      const tmpCtx = tmpCvs.getContext('2d');
      tmpCtx.putImageData(imgData, 0, 0);
      ctx.imageSmoothingEnabled = true;
      ctx.clearRect(0, 0, targetCanvas.width, targetCanvas.height);
      ctx.drawImage(tmpCvs, 0, 0, targetCanvas.width, targetCanvas.height);
    }
    return true;
  }

  function renderLiveCameraPreview(botIndex, targetCanvas) {
    if (botIndex < 0 || botIndex >= activeFleetCount || !targetCanvas) return false;
    const bot = fleetState[botIndex];
    return renderPosePreview(snapshotPoseFor(bot), targetCanvas);
  }

  function captureLivePhoto(botIndex) {
    if (botIndex < 0 || botIndex >= activeFleetCount) return null;
    const bot = fleetState[botIndex];
    const fx = -Math.sin(bot.heading);
    const fz = -Math.cos(bot.heading);
    robotCamera.position.set(bot.x + fx * 0.34, ROBOT_CAM_Y, bot.z + fz * 0.34);
    robotCamera.rotation.set(bot.pitch, bot.heading, 0);
    robotCamera.updateMatrixWorld(true);
    const img32 = renderCameraToRgb32(robotCamera, botIndex);
    const framePose = snapshotPoseFor(bot);
    const inCave = isPointInCave(bot.x, bot.z);
    const birdInFrame = isAnyBirdInPose(bot.x, bot.z, bot.heading, bot.pitch, inCave);
    return { img32, framePose, birdInFrame };
  }

  function resize(w, h) {
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(w, h, false);
    mainCamera.aspect = w / Math.max(1, h);
    mainCamera.updateProjectionMatrix();
  }

  function renderFrame({ bumperBotIndex = -1 } = {}) {
    renderer.setRenderTarget(null);
    renderer.setScissorTest(false);
    const w = canvas.clientWidth || window.innerWidth || width;
    const h = canvas.clientHeight || window.innerHeight || height;

    if (bumperBotIndex >= 0 && bumperBotIndex < activeFleetCount) {
      const bot = fleetState[bumperBotIndex];
      const prevRobotVis = hideAllRobots();
      const savedTrails = ghostTrailGroup.visible;
      ghostTrailGroup.visible = false;

      const fx = -Math.sin(bot.heading);
      const fz = -Math.cos(bot.heading);
      mainCamera.fov = 62;
      mainCamera.aspect = w / Math.max(1, h);
      mainCamera.updateProjectionMatrix();
      mainCamera.rotation.order = 'YXZ';
      mainCamera.position.set(bot.x + fx * 0.35, ROBOT_CAM_Y + 0.02, bot.z + fz * 0.35);
      mainCamera.rotation.set(bot.pitch, bot.heading, 0);
      mainCamera.updateMatrixWorld(true);

      renderer.render(scene, mainCamera);
      restoreAllRobots(prevRobotVis);
      ghostTrailGroup.visible = savedTrails;
    } else {
      renderer.render(scene, mainCamera);
    }
  }

  layoutForest(seed);
  updateBirds(0);

  return {
    THREE,
    scene,
    renderer,
    mainCamera,
    landmarks,
    fleetState,
    fleetRigs,
    heroSetPieces,
    textures: { graniteTex, rockTex, needleTex, barkMat, walnutTex, bokehTex: partMat.map },
    setMood: (m, { instant = false } = {}) => {
      if (MOOD_PRESETS[m]) {
        targetMoodKey = m;
        if (instant) snapMoodToTarget();
      }
    },
    attachBeatPropsGroup: (grp) => {
      beatPropsGroupRef = grp;
    },
    setRoversVisible,
    poseRoversForLookdev,
    layoutForest,
    renderCameraToRgb32,
    robotCamera,
    updateAmbientMotion,
    updateBirds,
    syncBotRig,
    resetFleet,
    stepFleet,
    setFleetHighlight,
    setGhostTrails,
    renderPosePreview,
    renderLiveCameraPreview,
    captureLivePhoto,
    renderFrame,
    resize,
    isPointInCave,
  };
}
