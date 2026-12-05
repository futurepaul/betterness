import * as THREE from 'three';

export function mulberry32(seed) {
  let a = (seed >>> 0) || 1;
  return function next() {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function smoothstep(edge0, edge1, x) {
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

// Smooth 2D value noise for rich organic procedural textures & terrain height
export function hash2(ix, iy) {
  let h = Math.imul(ix | 0, 374761393) + Math.imul(iy | 0, 668265263);
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}

export function valueNoise2D(x, y) {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const fx = x - ix;
  const fy = y - iy;
  const ux = fx * fx * (3 - 2 * fx);
  const uy = fy * fy * (3 - 2 * fy);
  const a = hash2(ix, iy);
  const b = hash2(ix + 1, iy);
  const c = hash2(ix, iy + 1);
  const d = hash2(ix + 1, iy + 1);
  return a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy;
}

export function fbm2D(x, y, octaves = 4) {
  let val = 0;
  let amp = 0.5;
  let freq = 1.0;
  for (let i = 0; i < octaves; i++) {
    val += amp * valueNoise2D(x * freq, y * freq);
    freq *= 2.03;
    amp *= 0.5;
  }
  return val;
}

// True periodic 2D value noise on [0, 1)^2 — zero seams AND zero mirror symmetry artifacts!
function periodicValueNoise2D(u, v, periodX, periodY, seedOff = 0) {
  const x = u * periodX;
  const y = v * periodY;
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const fx = x - ix;
  const fy = y - iy;
  const ux = fx * fx * (3 - 2 * fx);
  const uy = fy * fy * (3 - 2 * fy);
  const wx0 = ((ix % periodX) + periodX) % periodX;
  const wx1 = (((ix + 1) % periodX) + periodX) % periodX;
  const wy0 = ((iy % periodY) + periodY) % periodY;
  const wy1 = (((iy + 1) % periodY) + periodY) % periodY;
  const a = hash2(wx0 + seedOff, wy0 - seedOff);
  const b = hash2(wx1 + seedOff, wy0 - seedOff);
  const c = hash2(wx0 + seedOff, wy1 - seedOff);
  const d = hash2(wx1 + seedOff, wy1 - seedOff);
  return a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy;
}

export function periodicFbm2D(u, v, basePeriod = 6, octaves = 5, seedOff = 0) {
  let val = 0;
  let amp = 0.5;
  let px = basePeriod;
  let py = basePeriod;
  let norm = 0;
  for (let i = 0; i < octaves; i++) {
    val += amp * periodicValueNoise2D(u, v, px, py, seedOff + i * 31);
    norm += amp;
    px *= 2;
    py *= 2;
    amp *= 0.5;
  }
  return val / norm;
}

// Convert scalar height buffer [0..1] into tangent-space RGBA normal map
function heightToNormalData(heightArr, size, strength = 2.4) {
  const out = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y++) {
    const ym = (y - 1 + size) % size;
    const yp = (y + 1) % size;
    for (let x = 0; x < size; x++) {
      const xm = (x - 1 + size) % size;
      const xp = (x + 1) % size;

      const tl = heightArr[ym * size + xm];
      const tc = heightArr[ym * size + x];
      const tr = heightArr[ym * size + xp];
      const ml = heightArr[y * size + xm];
      const mr = heightArr[y * size + xp];
      const bl = heightArr[yp * size + xm];
      const bc = heightArr[yp * size + x];
      const br = heightArr[yp * size + xp];

      const dx = (tr + 2 * mr + br - (tl + 2 * ml + bl)) * strength;
      const dy = (bl + 2 * bc + br - (tl + 2 * tc + tr)) * strength;
      const invLen = 1.0 / Math.hypot(dx, dy, 1.0);
      const nx = -dx * invLen;
      const ny = -dy * invLen;
      const nz = 1.0 * invLen;

      const idx = (y * size + x) * 4;
      out[idx] = Math.round((nx * 0.5 + 0.5) * 255);
      out[idx + 1] = Math.round((ny * 0.5 + 0.5) * 255);
      out[idx + 2] = Math.round((nz * 0.5 + 0.5) * 255);
      out[idx + 3] = 255;
    }
  }
  return out;
}

function makeTiledTexture(data, size, repeatX, repeatY, isSrgb = false) {
  const tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat);
  if (isSrgb) tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(repeatX, repeatY);
  tex.magFilter = THREE.LinearFilter;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.anisotropy = 4;
  tex.generateMipmaps = true;
  tex.needsUpdate = true;
  return tex;
}

// High-res 1024x1024 Pixar+ Woodland Moss, Clover, Pine-Duff & Loam Floor (Albedo + Normal + Roughness)
export function createWoodlandFloorTextures() {
  const size = 1024;
  const diffData = new Uint8Array(size * size * 4);
  const roughData = new Uint8Array(size * size * 4);
  const bumpData = new Uint8Array(size * size * 4);
  const heightArr = new Float32Array(size * size);
  const rng = mulberry32(2026);

  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;

      // Multi-scale organic domain-warped periodic noise (zero mirror bands!)
      const warpX = periodicFbm2D(u, v, 4, 3, 11) - 0.5;
      const warpY = periodicFbm2D(u, v, 4, 3, 73) - 0.5;
      const wu = u + warpX * 0.14;
      const wv = v + warpY * 0.14;

      const macro = periodicFbm2D(wu, wv, 5, 5, 101);
      const cushion = periodicFbm2D(wu, wv, 14, 4, 211);
      const clover = periodicFbm2D(u, v, 28, 3, 307);
      const microGrain = (rng() - 0.5) * 0.035;

      const mossMask = smoothstep(0.36, 0.66, macro * 0.72 + cushion * 0.28);
      const duffMask = smoothstep(0.56, 0.24, macro) * (0.45 + 0.55 * cushion);
      const sunCushion = smoothstep(0.52, 0.82, clover) * mossMask;

      // Warm Pixar/Kena woodland palette: rich emerald-olive moss, sunlit chartreuse tips, warm russet pine duff
      let r = 0.16 + mossMask * 0.08 + sunCushion * 0.11 + duffMask * 0.22 + microGrain;
      let g = 0.29 + mossMask * 0.19 + sunCushion * 0.14 + duffMask * 0.03 + microGrain;
      let b = 0.11 + mossMask * 0.05 + sunCushion * 0.03 + duffMask * 0.05 + microGrain * 0.5;

      // Occasional tiny warm pebble speck in duff pockets
      if (duffMask > 0.45 && clover > 0.79) {
        r += 0.14;
        g += 0.13;
        b += 0.11;
      }

      const hVal = clamp(0.45 + mossMask * 0.28 + (clover - 0.5) * 0.18 - duffMask * 0.14 + microGrain, 0, 1);
      const pIdx = y * size + x;
      heightArr[pIdx] = hVal;

      const idx = pIdx * 4;
      diffData[idx] = Math.round(clamp(r, 0.06, 0.68) * 255);
      diffData[idx + 1] = Math.round(clamp(g, 0.12, 0.74) * 255);
      diffData[idx + 2] = Math.round(clamp(b, 0.04, 0.42) * 255);
      diffData[idx + 3] = 255;

      const roughByte = Math.round(clamp(0.94 - mossMask * 0.14 - sunCushion * 0.06, 0.65, 0.98) * 255);
      roughData[idx] = roughByte;
      roughData[idx + 1] = roughByte;
      roughData[idx + 2] = roughByte;
      roughData[idx + 3] = 255;

      const hb = Math.round(hVal * 255);
      bumpData[idx] = hb;
      bumpData[idx + 1] = hb;
      bumpData[idx + 2] = hb;
      bumpData[idx + 3] = 255;
    }
  }

  const normalData = heightToNormalData(heightArr, size, 2.8);
  return {
    map: makeTiledTexture(diffData, size, 11, 11, true),
    normalMap: makeTiledTexture(normalData, size, 11, 11, false),
    roughnessMap: makeTiledTexture(roughData, size, 11, 11, false),
    bumpMap: makeTiledTexture(bumpData, size, 11, 11, false),
  };
}

// High-res 512x512 Sculpted Ponderosa / Douglas-Fir Furrowed Bark (Albedo + Normal + Bump)
export function createBarkTextures() {
  const size = 512;
  const data = new Uint8Array(size * size * 4);
  const bump = new Uint8Array(size * size * 4);
  const heightArr = new Float32Array(size * size);
  const rng = mulberry32(4109);

  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const sway = periodicFbm2D(u, v, 4, 3, 19) * 0.12;
      // Deep vertical interlocking bark plates
      const ridgeWave = Math.abs(Math.sin((u + sway) * Math.PI * 10.0));
      const plateRidge = smoothstep(0.18, 0.72, ridgeWave);
      const horizSplit = periodicFbm2D(u, v * 0.5, 8, 4, 57);
      const plate = plateRidge * (0.68 + 0.32 * horizSplit);
      const fiber = periodicFbm2D(u * 2.0, v * 0.5, 16, 3, 91) * 0.14;
      const grain = (rng() - 0.5) * 0.03;

      // Subtle sage-mint woodland moss/lichen tucked in bark crevices
      const lichen = smoothstep(0.74, 0.86, horizSplit) * (1.0 - plateRidge) * 0.45;

      // Warm cinnamon-russet sunlit bark plates + deep espresso crevices
      const base = clamp(0.16 + plate * 0.36 + fiber + grain, 0.08, 0.74);
      const r = clamp(base * 1.18 - lichen * 0.18, 0.07, 0.82);
      const g = clamp(base * 0.76 + lichen * 0.34, 0.05, 0.68);
      const b = clamp(base * 0.52 + lichen * 0.16, 0.04, 0.52);

      const pIdx = y * size + x;
      const hVal = clamp(plate * 0.82 + fiber, 0, 1);
      heightArr[pIdx] = hVal;

      const idx = pIdx * 4;
      data[idx] = Math.round(r * 255);
      data[idx + 1] = Math.round(g * 255);
      data[idx + 2] = Math.round(b * 255);
      data[idx + 3] = 255;

      const hb = Math.round(hVal * 255);
      bump[idx] = hb;
      bump[idx + 1] = hb;
      bump[idx + 2] = hb;
      bump[idx + 3] = 255;
    }
  }

  const normalData = heightToNormalData(heightArr, size, 3.4);
  return {
    map: makeTiledTexture(data, size, 2, 3, true),
    normalMap: makeTiledTexture(normalData, size, 2, 3, false),
    bumpMap: makeTiledTexture(bump, size, 2, 3, false),
  };
}

// Painterly Pine-Needle Frond Cluster Albedo Texture (clean soft brushstroke clusters, zero noisy static!)
export function createPineNeedleTexture() {
  const size = 256;
  const data = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      // Soft radiating painterly needle strokes + organic cluster modulation
      const tufts = periodicFbm2D(u, v, 6, 4, 401);
      const strokes = periodicFbm2D(u * 2.0, v * 0.7, 16, 3, 509);
      const val = clamp(0.76 + (tufts - 0.5) * 0.28 + (strokes - 0.5) * 0.16, 0.56, 1.0);
      const idx = (y * size + x) * 4;
      data[idx] = Math.round(clamp(val * 0.90, 0, 1) * 255);
      data[idx + 1] = Math.round(clamp(val * 1.0, 0, 1) * 255);
      data[idx + 2] = Math.round(clamp(val * 0.84, 0, 1) * 255);
      data[idx + 3] = 255;
    }
  }
  return makeTiledTexture(data, size, 3, 3, true);
}

// High-res 512x512 Stratified Mineral Rock & Basalt Textures (ZERO pixelated cobblestone blocks!)
export function createRockTextures() {
  const size = 512;
  const data = new Uint8Array(size * size * 4);
  const heightArr = new Float32Array(size * size);
  const rng = mulberry32(9317);

  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const warp = periodicFbm2D(u, v, 4, 3, 613) * 0.16;
      const strata = periodicFbm2D(u + warp, v * 1.5 - warp * 0.5, 6, 5, 701);
      const veins = Math.abs(periodicFbm2D(u, v, 12, 4, 811) - 0.5) * 2.0;
      const crevice = smoothstep(0.0, 0.14, veins);
      const mineral = (rng() - 0.5) * 0.032;

      const hVal = clamp(strata * 0.72 + crevice * 0.28 + mineral, 0, 1);
      const pIdx = y * size + x;
      heightArr[pIdx] = hVal;

      const lum = clamp(0.54 + (strata - 0.5) * 0.34 - (1.0 - crevice) * 0.18 + mineral, 0.26, 0.92);
      const warmShift = (strata - 0.5) * 0.04;
      const idx = pIdx * 4;
      data[idx] = Math.round(clamp(lum * 0.99 + warmShift, 0, 1) * 255);
      data[idx + 1] = Math.round(clamp(lum * 0.99, 0, 1) * 255);
      data[idx + 2] = Math.round(clamp(lum * 1.01 - warmShift, 0, 1) * 255);
      data[idx + 3] = 255;
    }
  }

  const normalData = heightToNormalData(heightArr, size, 2.6);
  return {
    map: makeTiledTexture(data, size, 2, 2, true),
    normalMap: makeTiledTexture(normalData, size, 2, 2, false),
  };
}

export function createGraniteTexture() {
  return createRockTextures().map;
}

// Hand-Rubbed Oiled American Walnut Woodgrain (512x512 Albedo + Fine Pore Normal Map)
export function createWalnutWoodTextures() {
  const size = 512;
  const data = new Uint8Array(size * size * 4);
  const heightArr = new Float32Array(size * size);
  const rng = mulberry32(1977);

  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const cathedral = periodicFbm2D(u * 0.5, v, 4, 4, 331) * 0.38;
      const ringPhase = (v * 9.0 + cathedral + Math.sin(u * Math.PI * 2) * 0.35) * Math.PI * 2;
      const ring = Math.pow(Math.sin(ringPhase) * 0.5 + 0.5, 1.8);
      const pore = periodicFbm2D(u * 2.0, v * 0.5, 24, 2, 443);
      const fine = (rng() - 0.5) * 0.02;

      // Rich warm American walnut: deep espresso growth rings + warm chestnut-amber heartwood
      const r = clamp(0.28 + ring * 0.20 + (pore - 0.5) * 0.05 + fine, 0.14, 0.62);
      const g = clamp(0.16 + ring * 0.12 + (pore - 0.5) * 0.03 + fine, 0.08, 0.42);
      const b = clamp(0.09 + ring * 0.06 + (pore - 0.5) * 0.02 + fine, 0.04, 0.26);

      const pIdx = y * size + x;
      heightArr[pIdx] = clamp(0.5 + ring * 0.22 - smoothstep(0.72, 0.92, pore) * 0.25, 0, 1);

      const idx = pIdx * 4;
      data[idx] = Math.round(r * 255);
      data[idx + 1] = Math.round(g * 255);
      data[idx + 2] = Math.round(b * 255);
      data[idx + 3] = 255;
    }
  }

  const normalData = heightToNormalData(heightArr, size, 1.5);
  return {
    map: makeTiledTexture(data, size, 2, 1, true),
    normalMap: makeTiledTexture(normalData, size, 2, 1, false),
  };
}

// Art-Directed Pixar / Firewatch Sky Dome + Stylized Sunlit Volumetric Clouds (NEVER washes out white!)
export function createPixarSkyDomeMaterial() {
  return new THREE.ShaderMaterial({
    side: THREE.BackSide,
    depthWrite: false,
    fog: false,
    uniforms: {
      uTime: { value: 0 },
      uSunDir: { value: new THREE.Vector3(0.45, 0.42, -0.78).normalize() },
      uZenithColor: { value: new THREE.Color(0x1f5ca8) },
      uMidSkyColor: { value: new THREE.Color(0x4b92d4) },
      uHorizonColor: { value: new THREE.Color(0xebd4b0) },
      uSunGlowColor: { value: new THREE.Color(0xffe7ad) },
      uCloudLitColor: { value: new THREE.Color(0xfff6e5) },
      uCloudShadowColor: { value: new THREE.Color(0x7c97bf) },
      uCloudOpacity: { value: 0.72 },
      uStarIntensity: { value: 0.0 },
    },
    vertexShader: /* glsl */ `
      varying vec3 vWorldDir;
      void main() {
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldDir = wp.xyz;
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform vec3 uSunDir;
      uniform vec3 uZenithColor;
      uniform vec3 uMidSkyColor;
      uniform vec3 uHorizonColor;
      uniform vec3 uSunGlowColor;
      uniform vec3 uCloudLitColor;
      uniform vec3 uCloudShadowColor;
      uniform float uCloudOpacity;
      uniform float uStarIntensity;
      varying vec3 vWorldDir;

      float hash21(vec2 p) {
        p = fract(p * vec2(234.34, 435.345));
        p += dot(p, p + 34.23);
        return fract(p.x * p.y);
      }

      float noise2D(vec2 p) {
        vec2 i = floor(p);
        vec2 f = fract(p);
        vec2 u = f * f * (3.0 - 2.0 * f);
        float a = hash21(i);
        float b = hash21(i + vec2(1.0, 0.0));
        float c = hash21(i + vec2(0.0, 1.0));
        float d = hash21(i + vec2(1.0, 1.0));
        return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
      }

      float fbmCloud(vec2 p) {
        float v = 0.0;
        float a = 0.52;
        mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
        for (int i = 0; i < 5; i++) {
          v += a * noise2D(p);
          p = rot * p * 2.04 + vec2(13.7, 7.3);
          a *= 0.5;
        }
        return v;
      }

      void main() {
        vec3 dir = normalize(vWorldDir);
        float h = clamp(dir.y, 0.0, 1.0);

        // Rich multi-stop Pixar/Firewatch gradient
        vec3 sky = mix(uHorizonColor, uMidSkyColor, smoothstep(0.0, 0.26, h));
        sky = mix(sky, uZenithColor, smoothstep(0.20, 0.85, h));

        // Warm atmospheric Mie scatter & crisp solar disc
        vec3 sunD = normalize(uSunDir);
        float sunCos = clamp(dot(dir, sunD), 0.0, 1.0);
        float mieHalo = pow(sunCos, 6.0) * 0.34 + pow(sunCos, 36.0) * 0.42;
        float sunDisc = smoothstep(0.9982, 0.9994, sunCos);
        sky += uSunGlowColor * mieHalo * smoothstep(-0.08, 0.25, sunD.y + 0.12);
        sky = mix(sky, uSunGlowColor * 1.45, sunDisc * smoothstep(-0.02, 0.06, dir.y));

        // Subtle twilight stars when uStarIntensity > 0
        if (uStarIntensity > 0.01 && dir.y > 0.08) {
          vec2 starUv = dir.xz / (dir.y + 0.35) * 95.0;
          float st = hash21(floor(starUv));
          vec2 gf = fract(starUv) - 0.5;
          float twinkle = 0.65 + 0.35 * sin(uTime * 2.4 + st * 40.0);
          float spark = smoothstep(0.992, 0.999, st) * smoothstep(0.32, 0.04, length(gf));
          sky += vec3(0.92, 0.96, 1.0) * spark * twinkle * uStarIntensity * smoothstep(0.08, 0.4, dir.y);
        }

        // Painterly sunlit cumulus cloud layer across upper sky dome
        if (dir.y > 0.02 && uCloudOpacity > 0.01) {
          vec2 cloudPlane = dir.xz / (dir.y + 0.22) * 1.35 + vec2(uTime * 0.0045, -uTime * 0.0025);
          float cBase = fbmCloud(cloudPlane);
          // Offset sample toward sun for 3D self-shadowing / silver-gold rim!
          vec2 sunStep = sunD.xz * 0.08;
          float cSunward = fbmCloud(cloudPlane + sunStep);
          float density = smoothstep(0.49, 0.78, cBase) * smoothstep(0.02, 0.20, dir.y) * smoothstep(0.95, 0.40, dir.y);
          float litFactor = clamp(0.58 + (cBase - cSunward) * 3.4 + pow(sunCos, 4.0) * 0.35, 0.0, 1.0);
          vec3 cloudCol = mix(uCloudShadowColor, uCloudLitColor, litFactor);
          sky = mix(sky, cloudCol, density * uCloudOpacity);
        }

        // Ground bounce below horizon
        if (dir.y < 0.0) {
          sky = mix(uHorizonColor, vec3(0.14, 0.22, 0.13), smoothstep(0.0, -0.25, dir.y));
        }

        gl_FragColor = vec4(sky, 1.0);
      }
    `,
  });
}

// Custom Woodland PMREM Environment Scene (blue sky + warm sun disc + lush green ground bounce!)
// Replaces stark white studio RoomEnvironment so shadows stay rich & glossy surfaces reflect the forest!
export function createWoodlandEnvScene() {
  const envScene = new THREE.Scene();

  const domeGeo = new THREE.SphereGeometry(20, 32, 20);
  const pos = domeGeo.attributes.position;
  const col = new Float32Array(pos.count * 3);
  const zenith = new THREE.Color(0x3b82d6);
  const horizon = new THREE.Color(0xfce3b8);
  const canopy = new THREE.Color(0x2a5430);
  const moss = new THREE.Color(0x1b3319);
  const tmp = new THREE.Color();

  for (let i = 0; i < pos.count; i++) {
    const ny = pos.getY(i) / 20;
    if (ny >= 0.12) {
      tmp.copy(horizon).lerp(zenith, clamp((ny - 0.12) / 0.88, 0, 1));
    } else if (ny >= -0.08) {
      tmp.copy(canopy).lerp(horizon, clamp((ny + 0.08) / 0.20, 0, 1));
    } else {
      tmp.copy(canopy).lerp(moss, clamp((-ny - 0.08) / 0.92, 0, 1));
    }
    col[i * 3] = tmp.r;
    col[i * 3 + 1] = tmp.g;
    col[i * 3 + 2] = tmp.b;
  }
  domeGeo.setAttribute('color', new THREE.BufferAttribute(col, 3));
  const dome = new THREE.Mesh(
    domeGeo,
    new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.BackSide })
  );
  envScene.add(dome);

  // Warm sun specular card in the upper-north-east sky so eyes, glass, CRT & brass gleam!
  const sunCard = new THREE.Mesh(
    new THREE.SphereGeometry(2.2, 16, 12),
    new THREE.MeshBasicMaterial({ color: new THREE.Color(4.5, 3.8, 2.4) })
  );
  sunCard.position.set(8, 9, -11);
  envScene.add(sunCard);

  // Soft sky fill card opposite sun
  const fillCard = new THREE.Mesh(
    new THREE.SphereGeometry(3.0, 12, 10),
    new THREE.MeshBasicMaterial({ color: new THREE.Color(0.85, 1.15, 1.55) })
  );
  fillCard.position.set(-9, 8, 10);
  envScene.add(fillCard);

  return envScene;
}

// Custom GLSL Sparkling Forest Pond Water Material:
// Depth-tinted emerald-to-teal absorption, Fresnel sky/canopy reflection, dual-layer caustic network,
// wet shoreline taper, and crisp sunlit water sparkles!
export function createPondWaterShaderMaterial() {
  return new THREE.ShaderMaterial({
    uniforms: {
      uTime: { value: 0 },
      uSunDir: { value: new THREE.Vector3(0.45, 0.45, -0.75).normalize() },
      uSkyColor: { value: new THREE.Color(0x9bd2f8) },
      uCanopyColor: { value: new THREE.Color(0x1f4f32) },
      uDeepColor: { value: new THREE.Color(0x096d7c) },
      uShallowColor: { value: new THREE.Color(0x24e0d3) },
      uGlintIntensity: { value: 1.15 },
    },
    transparent: true,
    vertexShader: /* glsl */ `
      uniform float uTime;
      varying vec2 vUv;
      varying vec3 vWorldPos;
      varying float vWave;
      void main() {
        vUv = uv;
        vec3 p = position;
        float w1 = sin(p.x * 4.2 + uTime * 2.8) * cos(p.y * 3.8 - uTime * 2.3);
        float w2 = sin((p.x + p.y) * 7.2 - uTime * 4.1) * 0.45;
        vWave = w1 + w2;
        p.z += vWave * 0.018;
        vec4 wp = modelMatrix * vec4(p, 1.0);
        vWorldPos = wp.xyz;
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform vec3 uSunDir;
      uniform vec3 uSkyColor;
      uniform vec3 uCanopyColor;
      uniform vec3 uDeepColor;
      uniform vec3 uShallowColor;
      uniform float uGlintIntensity;
      varying vec2 vUv;
      varying vec3 vWorldPos;
      varying float vWave;

      void main() {
        vec2 centered = vUv * 2.0 - 1.0;
        float ang = atan(centered.y, centered.x);
        // Gentle organic shoreline silhouette (not a rigid CAD circle)
        float organicRim = 1.0 - 0.035 * sin(ang * 5.0 + 0.6) - 0.022 * cos(ang * 8.0 - 1.1);
        float r = length(centered) / organicRim;
        if (r > 1.0) discard;

        // Multi-scale animated water surface normal
        vec2 p = centered * 6.8;
        float nx = cos(p.x * 2.3 + uTime * 2.9) * 0.14 + cos((p.x - p.y) * 4.9 - uTime * 4.4) * 0.09;
        float nz = sin(p.y * 2.6 - uTime * 2.5) * 0.14 + sin((p.x + p.y) * 5.2 + uTime * 3.9) * 0.09;
        vec3 N = normalize(vec3(nx, 1.0, nz));

        vec3 V = normalize(cameraPosition - vWorldPos);
        float fresnel = pow(1.0 - clamp(dot(N, V), 0.0, 1.0), 3.2);

        // Dual-layer golden-aqua bottom caustics
        float c1 = sin(p.x * 3.2 + sin(p.y * 2.8 + uTime * 2.2)) * cos(p.y * 3.4 - cos(p.x * 2.6 - uTime * 2.5));
        float c2 = sin((p.x * 0.8 - p.y * 1.1) * 4.4 - uTime * 1.9);
        float caustic = smoothstep(0.32, 0.90, (c1 * 0.65 + c2 * 0.35) * 0.5 + 0.5);

        // Crisp high-contrast sunlit water-glint twinkles dancing across ripple crests
        float sp1 = sin(p.x * 6.2 + uTime * 11.5) * cos(p.y * 6.8 - uTime * 9.8);
        float sp2 = sin((p.x - p.y) * 8.4 - uTime * 13.2);
        float sp3 = cos((p.x * 1.3 + p.y * 0.9) * 9.5 + uTime * 15.6);
        float cellGlint = smoothstep(0.56, 0.86, sp1 * 0.45 + sp2 * 0.35 + sp3 * 0.20) * uGlintIntensity;

        vec3 H = normalize(normalize(uSunDir) + V);
        float spec = pow(max(dot(N, H), 0.0), 64.0) * uGlintIntensity;

        // Depth absorption: rich emerald-sapphire center -> luminous jade-aqua shallows
        float shallowness = smoothstep(0.14, 0.96, r);
        vec3 waterBase = mix(uDeepColor, uShallowColor, clamp(shallowness * 0.78 + caustic * 0.36, 0.0, 1.0));

        // Subtle canopy & sky reflection (kept gentle at grazing angles so rovers clearly see vibrant aqua!)
        vec3 reflTint = mix(uSkyColor, uCanopyColor, smoothstep(0.35, 0.85, centered.y * 0.5 + 0.5) * 0.45);
        vec3 col = mix(waterBase, reflTint, fresnel * 0.18);
        col += vec3(0.28, 0.96, 0.88) * caustic * (0.24 + 0.18 * shallowness);

        // Delicate shoreline ripple ring
        float shoreRing = smoothstep(0.84, 0.95, r) * (0.5 + 0.5 * sin(r * 46.0 - uTime * 4.5));
        col += vec3(0.75, 0.98, 0.96) * shoreRing * 0.24;
        col += vec3(0.95, 1.0, 0.99) * (spec * 1.15 + cellGlint * 0.95);

        float edgeAlpha = smoothstep(1.0, 0.89, r);
        gl_FragColor = vec4(col, 0.93 * edgeAlpha);
      }
    `,
  });
}

// Soft Volumetric-Style Canopy Sunbeam God-Ray Shader (zero hard cone edges, delicate light-finger streaks!)
export function createSunbeamMaterial() {
  return new THREE.ShaderMaterial({
    uniforms: {
      uColor: { value: new THREE.Color(0xffe6a3) },
      uOpacity: { value: 0.095 },
      uTime: { value: 0 },
    },
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide,
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      varying vec3 vNormalView;
      varying vec3 vViewDir;
      varying float vCamDist;
      void main() {
        vUv = uv;
        vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
        vCamDist = length(mvPos.xyz);
        vNormalView = normalize(normalMatrix * normal);
        vViewDir = normalize(-mvPos.xyz);
        gl_Position = projectionMatrix * mvPos;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uColor;
      uniform float uOpacity;
      uniform float uTime;
      varying vec2 vUv;
      varying vec3 vNormalView;
      varying vec3 vViewDir;
      varying float vCamDist;
      void main() {
        float rim = pow(abs(dot(vNormalView, vViewDir)), 2.25);
        float vFade = smoothstep(0.0, 0.36, vUv.y) * smoothstep(1.0, 0.24, vUv.y);
        float nearFade = smoothstep(2.2, 6.2, vCamDist);
        // Subtle canopy gap streaks along the shaft
        float streak = 0.74 + 0.26 * sin(vUv.x * 37.699 + uTime * 0.35) * cos(vUv.x * 18.849 - uTime * 0.22);
        float alpha = rim * vFade * nearFade * streak * uOpacity;
        gl_FragColor = vec4(uColor, alpha);
      }
    `,
  });
}

// GPU Wind-Wave Vertex Sway Material for Instanced Curved Grass & Woodland Sword Ferns
export function createWindSwayMaterial(params, windStrength = 0.085) {
  const mat = new THREE.MeshStandardMaterial(params);
  const uTime = { value: 0 };
  mat.userData.uTime = uTime;
  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uWindTime = uTime;
    shader.vertexShader =
      `uniform float uWindTime;\n` +
      shader.vertexShader.replace(
        '#include <begin_vertex>',
        /* glsl */ `
        #include <begin_vertex>
        float hMask = clamp(position.y / 0.36, 0.0, 1.4);
        float bend = hMask * hMask;
        vec3 instOrigin = vec3(0.0);
        #ifdef USE_INSTANCING
          instOrigin = instanceMatrix[3].xyz;
        #endif
        float gust = sin(instOrigin.x * 0.42 + instOrigin.z * 0.31 + uWindTime * 1.85)
                   + 0.45 * cos(instOrigin.x * 0.85 - instOrigin.z * 0.62 + uWindTime * 3.1);
        transformed.x += gust * ${windStrength.toFixed(4)} * bend;
        transformed.z += gust * ${(windStrength * 0.55).toFixed(4)} * bend;
        `
      );
  };
  return mat;
}

// Soft bokeh pollen / twilight firefly particle sprite texture
export function createBokehParticleTexture() {
  const size = 64;
  const data = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const dx = ((x + 0.5) / size) * 2 - 1;
      const dy = ((y + 0.5) / size) * 2 - 1;
      const r = Math.hypot(dx, dy);
      const a = Math.max(0, 1 - r);
      // Soft glowing core + warm bokeh halo
      const core = Math.pow(a, 2.2);
      const halo = a * a * (3 - 2 * a) * 0.55;
      const alpha = clamp(core * 0.65 + halo, 0, 1);
      const idx = (y * size + x) * 4;
      data[idx] = 255;
      data[idx + 1] = 248;
      data[idx + 2] = 218;
      data[idx + 3] = Math.round(alpha * 255);
    }
  }
  const tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}
