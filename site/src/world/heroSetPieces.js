import * as THREE from 'three';
import {
  roundRectPath,
  drawPhoneChirpCanvas,
  drawCrtScreen,
  drawNotebookSpread,
  drawBlackboardScreen,
} from './diegeticScreens.js';

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function makeRoundedRectShape(w, h, r) {
  const s = new THREE.Shape();
  const hw = w * 0.5;
  const hh = h * 0.5;
  const rad = Math.min(r, hw * 0.9, hh * 0.9);
  s.moveTo(-hw + rad, -hh);
  s.lineTo(hw - rad, -hh);
  s.quadraticCurveTo(hw, -hh, hw, -hh + rad);
  s.lineTo(hw, hh - rad);
  s.quadraticCurveTo(hw, hh, hw - rad, hh);
  s.lineTo(-hw + rad, hh);
  s.quadraticCurveTo(-hw, hh, -hw, hh - rad);
  s.lineTo(-hw, -hh + rad);
  s.quadraticCurveTo(-hw, -hh, -hw + rad, -hh);
  return s;
}

function drawBetterButtonCanvas(ctx, bw = 512, bh = 120, labelText = 'Make it better ↑') {
  ctx.save();
  ctx.clearRect(0, 0, bw, bh);

  roundRectPath(ctx, 2, 2, bw - 4, bh - 4, 20);
  const kg = ctx.createLinearGradient(0, 0, 0, bh);
  kg.addColorStop(0, '#ffd452');
  kg.addColorStop(0.52, '#f59e0b');
  kg.addColorStop(1, '#d97706');
  ctx.fillStyle = kg;
  ctx.fill();

  roundRectPath(ctx, 10, 10, bw - 20, bh - 20, 14);
  const innerG = ctx.createRadialGradient(bw * 0.5, bh * 0.45, 16, bw * 0.5, bh * 0.5, bw * 0.52);
  innerG.addColorStop(0, '#ffe074');
  innerG.addColorStop(1, '#f59e0b');
  ctx.fillStyle = innerG;
  ctx.fill();
  ctx.strokeStyle = 'rgba(255, 251, 235, 0.88)';
  ctx.lineWidth = 3.5;
  ctx.stroke();

  ctx.fillStyle = '#fffbeb';
  ctx.beginPath();
  ctx.arc(38, bh * 0.5, 8, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = '#1c0f02';
  ctx.font = '800 44px "Plus Jakarta Sans", -apple-system, sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(labelText, bw * 0.5 + 12, bh * 0.5 + 2);
  ctx.restore();
}

export function createHeroClearingSetPieces({
  walnutTex,
  rockTex,
  createBluebirdFn,
  createSwordFernGeoFn,
  fernMat,
}) {
  const root = new THREE.Group();

  // Shared tactile materials
  const walnutMat = new THREE.MeshPhysicalMaterial({
    color: 0xb8865c,
    map: walnutTex.map,
    normalMap: walnutTex.normalMap,
    normalScale: new THREE.Vector2(0.55, 0.55),
    roughness: 0.34,
    metalness: 0.04,
    clearcoat: 0.32,
    clearcoatRoughness: 0.24,
  });

  const darkTimberMat = new THREE.MeshStandardMaterial({
    color: 0x5c3c24,
    map: walnutTex.map,
    normalMap: walnutTex.normalMap,
    normalScale: new THREE.Vector2(0.65, 0.65),
    roughness: 0.58,
    metalness: 0.04,
  });

  const brassMat = new THREE.MeshStandardMaterial({
    color: 0xd9a441,
    roughness: 0.24,
    metalness: 0.86,
  });

  const braidedBrassMat = new THREE.MeshStandardMaterial({
    color: 0xe0aa3e,
    emissive: 0x5c3a08,
    emissiveIntensity: 0.22,
    roughness: 0.32,
    metalness: 0.82,
  });

  const creamPlasticMat = new THREE.MeshPhysicalMaterial({
    color: 0xefe7d4,
    roughness: 0.36,
    metalness: 0.03,
    clearcoat: 0.22,
    clearcoatRoughness: 0.28,
  });

  const puttyDarkMat = new THREE.MeshStandardMaterial({
    color: 0xd6ccb6,
    roughness: 0.46,
    metalness: 0.04,
  });

  const slateBezelMat = new THREE.MeshStandardMaterial({
    color: 0x1d222b,
    roughness: 0.52,
    metalness: 0.16,
  });

  const titaniumMat = new THREE.MeshStandardMaterial({
    color: 0xd6d3cb,
    roughness: 0.22,
    metalness: 0.88,
  });

  const flagstoneMat = new THREE.MeshStandardMaterial({
    color: 0x5d656f,
    map: rockTex.map,
    roughness: 0.92,
    metalness: 0.04,
    envMapIntensity: 0.14,
    flatShading: true,
  });

  // =========================================================================
  // A. COZY SUNLIT AMERICAN WALNUT FIELD-RESEARCH DESK (BESIDE SOLAR PAD!)
  // =========================================================================
  const deskGroup = new THREE.Group();
  deskGroup.position.set(4.05, 0, 5.15);
  deskGroup.rotation.y = -0.36;
  root.add(deskGroup);

  const stoneSpecs = [
    [0.0, 0.018, 0.05, 1.25, 0.05, 0.85, 0.1],
    [-0.65, 0.015, 0.35, 0.72, 0.045, 0.62, -0.3],
    [0.68, 0.016, 0.32, 0.76, 0.045, 0.66, 0.4],
  ];
  const stoneDiscGeo = new THREE.CylinderGeometry(1, 1.06, 1, 9);
  for (const [sx, sy, sz, rx, ry, rz, rot] of stoneSpecs) {
    const st = new THREE.Mesh(stoneDiscGeo, flagstoneMat);
    st.position.set(sx, sy, sz);
    st.scale.set(rx, ry, rz);
    st.rotation.y = rot;
    st.receiveShadow = true;
    deskGroup.add(st);
  }

  const deskW = 1.98;
  const deskD = 1.00;
  const deskY = 0.76;
  const topShape = makeRoundedRectShape(deskW, deskD, 0.055);
  const topGeo = new THREE.ExtrudeGeometry(topShape, {
    depth: 0.042,
    bevelEnabled: true,
    bevelThickness: 0.012,
    bevelSize: 0.012,
    bevelSegments: 4,
  });
  topGeo.rotateX(Math.PI / 2);
  const tPos = topGeo.attributes.position;
  const tUv = new Float32Array(tPos.count * 2);
  for (let i = 0; i < tPos.count; i++) {
    tUv[i * 2] = (tPos.getX(i) + deskW * 0.5) / deskW;
    tUv[i * 2 + 1] = (tPos.getZ(i) + deskD * 0.5) / deskD;
  }
  topGeo.setAttribute('uv', new THREE.BufferAttribute(tUv, 2));
  topGeo.computeVertexNormals();

  const tabletop = new THREE.Mesh(topGeo, walnutMat);
  tabletop.position.y = deskY + 0.042;
  tabletop.castShadow = true;
  tabletop.receiveShadow = true;
  deskGroup.add(tabletop);

  // Inlaid Brushed-Brass "THE BORDER" Strip across the Walnut Desk!
  const borderInlay = new THREE.Mesh(
    new THREE.BoxGeometry(0.022, 0.004, deskD - 0.06),
    brassMat
  );
  borderInlay.position.set(-0.20, deskY + 0.0445, 0);
  deskGroup.add(borderInlay);

  // Tactile 3D Brass Vernier Caliper resting beside the Border on the Walnut Desk!
  const caliperGroup = new THREE.Group();
  caliperGroup.position.set(-0.29, deskY + 0.046, 0.28);
  caliperGroup.rotation.y = 0.18;
  deskGroup.add(caliperGroup);

  const calSpine = new THREE.Mesh(new THREE.BoxGeometry(0.22, 0.006, 0.016), brassMat);
  calSpine.position.set(0, 0.003, 0);
  caliperGroup.add(calSpine);

  const calFixedJaw = new THREE.Mesh(new THREE.BoxGeometry(0.014, 0.007, 0.068), brassMat);
  calFixedJaw.position.set(-0.103, 0.0035, 0.026);
  caliperGroup.add(calFixedJaw);

  const calSliderJaw = new THREE.Mesh(new THREE.BoxGeometry(0.016, 0.008, 0.068), brassMat);
  calSliderJaw.position.set(-0.045, 0.004, 0.026);
  caliperGroup.add(calSliderJaw);

  // Small faceted cobalt prism & ivory ruler block for the caliper
  const calIvorySpecimen = new THREE.Mesh(
    new THREE.BoxGeometry(0.036, 0.018, 0.024),
    creamPlasticMat
  );
  calIvorySpecimen.position.set(-0.076, 0.009, 0.038);
  caliperGroup.add(calIvorySpecimen);

  const calMultiPrism = new THREE.Mesh(
    new THREE.OctahedronGeometry(0.026, 0),
    new THREE.MeshStandardMaterial({
      color: 0x60a5fa,
      emissive: 0x1d4ed8,
      emissiveIntensity: 0.45,
      roughness: 0.2,
      flatShading: true,
    })
  );
  calMultiPrism.position.set(-0.048, 0.022, 0.038);
  calMultiPrism.visible = false;
  caliperGroup.add(calMultiPrism);

  // Desk Apron & Tapered Legs
  const apronFront = new THREE.Mesh(new THREE.BoxGeometry(deskW - 0.18, 0.085, 0.04), darkTimberMat);
  apronFront.position.set(0, deskY - 0.05, deskD * 0.5 - 0.09);
  apronFront.castShadow = true;
  deskGroup.add(apronFront);

  const apronBack = apronFront.clone();
  apronBack.position.z = -deskD * 0.5 + 0.09;
  deskGroup.add(apronBack);

  const drawerFace = new THREE.Mesh(new THREE.BoxGeometry(0.52, 0.072, 0.022), walnutMat);
  drawerFace.position.set(0.54, deskY - 0.05, deskD * 0.5 - 0.066);
  deskGroup.add(drawerFace);

  const drawerKnob = new THREE.Mesh(new THREE.SphereGeometry(0.016, 14, 12), brassMat);
  drawerKnob.position.set(0.54, deskY - 0.05, deskD * 0.5 - 0.045);
  deskGroup.add(drawerKnob);

  const legGeo = new THREE.CylinderGeometry(0.036, 0.026, deskY - 0.02, 16);
  const footGeo = new THREE.CylinderGeometry(0.028, 0.031, 0.055, 16);
  for (const lx of [-deskW * 0.5 + 0.11, deskW * 0.5 - 0.11]) {
    for (const lz of [-deskD * 0.5 + 0.11, deskD * 0.5 - 0.11]) {
      const leg = new THREE.Mesh(legGeo, darkTimberMat);
      leg.position.set(lx, (deskY - 0.02) * 0.5 + 0.02, lz);
      leg.castShadow = true;
      leg.receiveShadow = true;
      deskGroup.add(leg);

      const foot = new THREE.Mesh(footGeo, brassMat);
      foot.position.set(lx, 0.03, lz);
      deskGroup.add(foot);
    }
  }

  // Tucked Walnut Stool
  const chairGrp = new THREE.Group();
  chairGrp.position.set(0.70, 0, 0.72);
  chairGrp.rotation.y = -0.52;
  const seatMesh = new THREE.Mesh(new THREE.CylinderGeometry(0.23, 0.22, 0.045, 24), walnutMat);
  seatMesh.position.y = 0.46;
  seatMesh.castShadow = true;
  chairGrp.add(seatMesh);
  for (let cl = 0; cl < 4; cl++) {
    const ang = (cl * Math.PI) / 2 + Math.PI / 4;
    const cLeg = new THREE.Mesh(new THREE.CylinderGeometry(0.02, 0.015, 0.46, 12), darkTimberMat);
    cLeg.position.set(Math.cos(ang) * 0.16, 0.23, Math.sin(ang) * 0.16);
    cLeg.rotation.z = -Math.cos(ang) * 0.08;
    cLeg.rotation.x = Math.sin(ang) * 0.08;
    cLeg.castShadow = true;
    chairGrp.add(cLeg);
  }
  deskGroup.add(chairGrp);

  // =========================================================================
  // B. RETRO CREAM CRT COMPUTER + AMBER [MAKE IT BETTER ↑] BEZEL SWITCH
  // =========================================================================
  const crtGroup = new THREE.Group();
  crtGroup.position.set(0.22, deskY + 0.042, -0.09);
  crtGroup.rotation.y = -0.10;
  deskGroup.add(crtGroup);

  const cpuW = 0.56;
  const cpuH = 0.095;
  const cpuD = 0.46;
  const cpuBox = new THREE.Mesh(new THREE.BoxGeometry(cpuW, cpuH, cpuD), puttyDarkMat);
  cpuBox.position.set(0, cpuH * 0.5, 0);
  cpuBox.castShadow = true;
  cpuBox.receiveShadow = true;
  crtGroup.add(cpuBox);

  const cpuFront = new THREE.Mesh(new THREE.BoxGeometry(cpuW + 0.008, cpuH - 0.012, 0.02), creamPlasticMat);
  cpuFront.position.set(0, cpuH * 0.5, cpuD * 0.5);
  crtGroup.add(cpuFront);

  const floppySlot = new THREE.Mesh(new THREE.BoxGeometry(0.15, 0.010, 0.015), slateBezelMat);
  floppySlot.position.set(0.15, cpuH * 0.56, cpuD * 0.5 + 0.008);
  crtGroup.add(floppySlot);

  const ejectBtn = new THREE.Mesh(new THREE.BoxGeometry(0.024, 0.012, 0.016), brassMat);
  ejectBtn.position.set(0.24, cpuH * 0.44, cpuD * 0.5 + 0.009);
  crtGroup.add(ejectBtn);

  const neckPed = new THREE.Mesh(new THREE.CylinderGeometry(0.14, 0.18, 0.048, 24), puttyDarkMat);
  neckPed.position.set(0, cpuH + 0.024, -0.02);
  crtGroup.add(neckPed);

  const monHead = new THREE.Group();
  monHead.position.set(0, cpuH + 0.305, 0.01);
  monHead.rotation.x = -0.025;
  crtGroup.add(monHead);

  const bezW = 0.63;
  const bezH = 0.51;
  const bezShape = makeRoundedRectShape(bezW, bezH, 0.052);

  const holeW = 0.492;
  const holeH = 0.372;
  const holeYOff = 0.022;
  const holeR = 0.028;
  const holePath = new THREE.Path();
  const hhw = holeW * 0.5;
  const hhh = holeH * 0.5;
  holePath.moveTo(-hhw + holeR, holeYOff - hhh);
  holePath.lineTo(hhw - holeR, holeYOff - hhh);
  holePath.quadraticCurveTo(hhw, holeYOff - hhh, hhw, holeYOff - hhh + holeR);
  holePath.lineTo(hhw, holeYOff + hhh - holeR);
  holePath.quadraticCurveTo(hhw, holeYOff + hhh, hhw - holeR, holeYOff + hhh);
  holePath.lineTo(-hhw + holeR, holeYOff + hhh);
  holePath.quadraticCurveTo(-hhw, holeYOff + hhh, -hhw, holeYOff + hhh - holeR);
  holePath.lineTo(-hhw, holeYOff - hhh + holeR);
  holePath.quadraticCurveTo(-hhw, holeYOff - hhh, -hhw + holeR, holeYOff - hhh);
  bezShape.holes.push(holePath);

  const bezGeo = new THREE.ExtrudeGeometry(bezShape, {
    depth: 0.14,
    bevelEnabled: true,
    bevelThickness: 0.024,
    bevelSize: 0.020,
    bevelSegments: 5,
  });
  bezGeo.translate(0, 0, -0.11);
  const bezMesh = new THREE.Mesh(bezGeo, creamPlasticMat);
  bezMesh.castShadow = true;
  bezMesh.receiveShadow = true;
  monHead.add(bezMesh);

  const innerBack = new THREE.Mesh(new THREE.BoxGeometry(0.56, 0.44, 0.04), slateBezelMat);
  innerBack.position.set(0, 0.015, -0.02);
  monHead.add(innerBack);

  const rearTubeGeo = new THREE.CylinderGeometry(0.22, 0.33, 0.28, 4, 1);
  rearTubeGeo.rotateY(Math.PI / 4);
  rearTubeGeo.rotateX(Math.PI / 2);
  rearTubeGeo.scale(1.18, 0.92, 1.0);
  const rearTube = new THREE.Mesh(rearTubeGeo, puttyDarkMat);
  rearTube.position.set(0, 0.01, -0.25);
  rearTube.castShadow = true;
  monHead.add(rearTube);

  for (let v = 0; v < 6; v++) {
    const vent = new THREE.Mesh(new THREE.BoxGeometry(0.34, 0.008, 0.014), slateBezelMat);
    vent.position.set(0, bezH * 0.5 + 0.016 - v * 0.001, -0.04 - v * 0.026);
    monHead.add(vent);
  }

  const amberLedMat = new THREE.MeshBasicMaterial({ color: 0xffb703 });
  const amberLed = new THREE.Mesh(new THREE.SphereGeometry(0.009, 12, 10), amberLedMat);
  amberLed.position.set(0.232, -0.212, 0.054);
  monHead.add(amberLed);

  const pwrBtn = new THREE.Mesh(new THREE.BoxGeometry(0.032, 0.020, 0.016), puttyDarkMat);
  pwrBtn.position.set(0.184, -0.212, 0.052);
  monHead.add(pwrBtn);

  for (let k = 0; k < 2; k++) {
    const dial = new THREE.Mesh(new THREE.CylinderGeometry(0.011, 0.011, 0.014, 14), slateBezelMat);
    dial.rotation.x = Math.PI / 2;
    dial.position.set(-0.222 + k * 0.034, -0.212, 0.050);
    monHead.add(dial);
  }

  // Hero Backlit Amber Mechanical [Make it better ↑ / Better ↑] Keycap!
  const betterBtnWell = new THREE.Mesh(new THREE.BoxGeometry(0.194, 0.046, 0.010), slateBezelMat);
  betterBtnWell.position.set(-0.008, -0.211, 0.052);
  monHead.add(betterBtnWell);

  const betterGlowCollarMat = new THREE.MeshBasicMaterial({ color: 0xffb703 });
  const betterGlowCollar = new THREE.Mesh(new THREE.BoxGeometry(0.184, 0.039, 0.011), betterGlowCollarMat);
  betterGlowCollar.position.set(-0.008, -0.211, 0.054);
  monHead.add(betterGlowCollar);

  const betterKeyPlunger = new THREE.Group();
  betterKeyPlunger.position.set(-0.008, -0.211, 0.055);
  monHead.add(betterKeyPlunger);

  const betterCapShape = makeRoundedRectShape(0.176, 0.034, 0.007);
  const betterCapGeo = new THREE.ExtrudeGeometry(betterCapShape, {
    depth: 0.013,
    bevelEnabled: true,
    bevelThickness: 0.0035,
    bevelSize: 0.0035,
    bevelSegments: 3,
  });
  const betterCapMat = new THREE.MeshStandardMaterial({
    color: 0xf59e0b,
    emissive: 0xd97706,
    emissiveIntensity: 0.85,
    roughness: 0.28,
    metalness: 0.05,
  });
  const betterCapMesh = new THREE.Mesh(betterCapGeo, betterCapMat);
  betterCapMesh.castShadow = true;
  betterKeyPlunger.add(betterCapMesh);

  const betterCanvas = document.createElement('canvas');
  betterCanvas.width = 512;
  betterCanvas.height = 120;
  const betterCtx = betterCanvas.getContext('2d');
  let currentBetterLabel = 'Make it better ↑';
  drawBetterButtonCanvas(betterCtx, 512, 120, currentBetterLabel);

  const betterTex = new THREE.CanvasTexture(betterCanvas);
  betterTex.colorSpace = THREE.SRGBColorSpace;
  betterTex.anisotropy = 8;

  const betterFaceMat = new THREE.MeshStandardMaterial({
    map: betterTex,
    emissiveMap: betterTex,
    emissive: new THREE.Color(0xffffff),
    emissiveIntensity: 0.94,
    roughness: 0.26,
    metalness: 0.0,
  });
  const betterFaceMesh = new THREE.Mesh(new THREE.PlaneGeometry(0.172, 0.032), betterFaceMat);
  betterFaceMesh.position.set(0, 0, 0.0172);
  betterKeyPlunger.add(betterFaceMesh);

  const betterAmberLight = new THREE.PointLight(0xffa62b, 0.26, 0.56, 2.0);
  betterAmberLight.position.set(-0.008, -0.211, 0.11);
  monHead.add(betterAmberLight);

  // Curved CRT Screen (1024 x 768 CanvasTexture)
  const crtCanvas = document.createElement('canvas');
  crtCanvas.width = 1024;
  crtCanvas.height = 768;
  const crtCtx = crtCanvas.getContext('2d');

  const crtTex = new THREE.CanvasTexture(crtCanvas);
  crtTex.colorSpace = THREE.SRGBColorSpace;
  crtTex.anisotropy = 8;

  const scrW = 0.502;
  const scrH = 0.378;
  const crtScreenGeo = new THREE.PlaneGeometry(scrW, scrH, 24, 18);
  const sPos = crtScreenGeo.attributes.position;
  for (let i = 0; i < sPos.count; i++) {
    const nx = sPos.getX(i) / (scrW * 0.5);
    const ny = sPos.getY(i) / (scrH * 0.5);
    const bulge = 0.019 * Math.max(0, 1.0 - 0.55 * (nx * nx + ny * ny));
    sPos.setZ(i, bulge);
  }
  crtScreenGeo.computeVertexNormals();

  const crtPhosphorMat = new THREE.MeshStandardMaterial({
    map: crtTex,
    emissiveMap: crtTex,
    emissive: new THREE.Color(0xffffff),
    emissiveIntensity: 0.94,
    roughness: 0.32,
    metalness: 0.0,
    envMapIntensity: 0.18,
  });
  const crtScreenMesh = new THREE.Mesh(crtScreenGeo, crtPhosphorMat);
  crtScreenMesh.position.set(0, 0.022, 0.016);
  monHead.add(crtScreenMesh);

  const crtGlassMat = new THREE.MeshPhysicalMaterial({
    color: 0xffffff,
    transparent: true,
    opacity: 0.055,
    roughness: 0.16,
    metalness: 0.02,
    clearcoat: 0.38,
    clearcoatRoughness: 0.18,
    envMapIntensity: 0.35,
  });
  const crtGlassMesh = new THREE.Mesh(crtScreenGeo, crtGlassMat);
  crtGlassMesh.position.set(0, 0.022, 0.0185);
  monHead.add(crtGlassMesh);

  const crtGlowLight = new THREE.PointLight(0xc084fc, 0.42, 1.65, 2.0);
  crtGlowLight.position.set(0, 0.02, 0.22);
  monHead.add(crtGlowLight);

  // Mechanical Keyboard, Mouse, Banker's Lamp & Mug
  const kbGroup = new THREE.Group();
  kbGroup.position.set(-0.02, 0, 0.34);
  kbGroup.rotation.x = 0.075;
  crtGroup.add(kbGroup);

  const kbBase = new THREE.Mesh(new THREE.BoxGeometry(0.42, 0.028, 0.165), creamPlasticMat);
  kbBase.position.y = 0.014;
  kbBase.castShadow = true;
  kbBase.receiveShadow = true;
  kbGroup.add(kbBase);

  const keyGeo = new THREE.BoxGeometry(0.024, 0.012, 0.022);
  const keyMat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.4 });
  const keyInst = new THREE.InstancedMesh(keyGeo, keyMat, 60);
  const kDummy = new THREE.Object3D();
  const kCol = new THREE.Color();
  let ki = 0;
  for (let r = 0; r < 5; r++) {
    const colsInRow = r === 4 ? 8 : 13;
    for (let c = 0; c < colsInRow; c++) {
      if (ki >= 60) break;
      const isSpace = r === 4 && c === 3;
      const kx = -0.175 + (r === 4 ? c * 0.048 + (c > 3 ? 0.05 : 0) : c * 0.029);
      const kz = -0.056 + r * 0.028;
      kDummy.position.set(kx, 0.031, kz);
      kDummy.scale.set(isSpace ? 3.2 : 1.0, 1.0, 1.0);
      kDummy.updateMatrix();
      keyInst.setMatrixAt(ki, kDummy.matrix);

      if (r === 0 && c === 0) kCol.setHex(0xef4444);
      else if (r === 2 && c === 12) kCol.setHex(0xf59e0b);
      else if (isSpace) kCol.setHex(0x3b82f6);
      else if (c === 0 || c === 12) kCol.setHex(0xb8afa0);
      else kCol.setHex(0xf7f2e4);
      keyInst.setColorAt(ki, kCol);
      ki++;
    }
  }
  keyInst.instanceMatrix.needsUpdate = true;
  if (keyInst.instanceColor) keyInst.instanceColor.needsUpdate = true;
  kbGroup.add(keyInst);

  const padMesh = new THREE.Mesh(
    new THREE.BoxGeometry(0.20, 0.005, 0.17),
    new THREE.MeshStandardMaterial({ color: 0x1f4b33, roughness: 0.88 })
  );
  padMesh.position.set(0.32, 0.003, 0.34);
  padMesh.receiveShadow = true;
  crtGroup.add(padMesh);

  const mouseBody = new THREE.Mesh(new THREE.BoxGeometry(0.068, 0.028, 0.105), creamPlasticMat);
  mouseBody.position.set(0.32, 0.019, 0.34);
  mouseBody.rotation.y = -0.12;
  mouseBody.castShadow = true;
  crtGroup.add(mouseBody);

  const lampGroup = new THREE.Group();
  lampGroup.position.set(0.78, deskY + 0.042, -0.24);
  deskGroup.add(lampGroup);

  const lampBase = new THREE.Mesh(new THREE.CylinderGeometry(0.09, 0.105, 0.025, 24), brassMat);
  lampBase.position.y = 0.012;
  lampBase.castShadow = true;
  lampGroup.add(lampBase);

  const lampStem = new THREE.Mesh(new THREE.CylinderGeometry(0.012, 0.015, 0.42, 14), brassMat);
  lampStem.position.set(0.02, 0.21, 0);
  lampStem.rotation.z = 0.16;
  lampStem.castShadow = true;
  lampGroup.add(lampStem);

  const emeraldShadeMat = new THREE.MeshPhysicalMaterial({
    color: 0x0f6b4a,
    emissive: 0x093b28,
    emissiveIntensity: 0.35,
    roughness: 0.15,
    clearcoat: 0.9,
  });
  const lampShade = new THREE.Mesh(new THREE.CylinderGeometry(0.055, 0.115, 0.09, 20), emeraldShadeMat);
  lampShade.position.set(-0.05, 0.41, 0.04);
  lampShade.rotation.z = 0.32;
  lampShade.castShadow = true;
  lampGroup.add(lampShade);

  const lampBulb = new THREE.Mesh(
    new THREE.SphereGeometry(0.028, 12, 10),
    new THREE.MeshBasicMaterial({ color: 0xffe49e })
  );
  lampBulb.position.set(-0.06, 0.38, 0.04);
  lampGroup.add(lampBulb);

  const deskWarmLight = new THREE.PointLight(0xffcb7d, 0.65, 2.5, 2.0);
  deskWarmLight.position.set(-0.10, 0.34, 0.08);
  lampGroup.add(deskWarmLight);

  const mugGroup = new THREE.Group();
  mugGroup.position.set(0.70, deskY + 0.042, 0.18);
  const mugBody = new THREE.Mesh(new THREE.CylinderGeometry(0.046, 0.044, 0.095, 20), creamPlasticMat);
  mugBody.position.y = 0.048;
  mugBody.castShadow = true;
  mugGroup.add(mugBody);
  const mugRim = new THREE.Mesh(new THREE.TorusGeometry(0.046, 0.004, 10, 24), brassMat);
  mugRim.rotation.x = Math.PI / 2;
  mugRim.position.y = 0.095;
  mugGroup.add(mugRim);
  const coffeeSurf = new THREE.Mesh(
    new THREE.CircleGeometry(0.041, 18),
    new THREE.MeshStandardMaterial({ color: 0x241409, roughness: 0.12 })
  );
  coffeeSurf.rotation.x = -Math.PI / 2;
  coffeeSurf.position.y = 0.086;
  mugGroup.add(coffeeSurf);
  const mugHandle = new THREE.Mesh(new THREE.TorusGeometry(0.026, 0.006, 10, 18, Math.PI), creamPlasticMat);
  mugHandle.rotation.z = -Math.PI / 2;
  mugHandle.position.set(0.046, 0.05, 0);
  mugGroup.add(mugHandle);
  deskGroup.add(mugGroup);

  // =========================================================================
  // C. SMARTPHONE ("CHIRP") + OPEN LEATHER NOTEBOOK (GALATIANS 5 & BAVINCK)
  // =========================================================================
  const phoneStation = new THREE.Group();
  phoneStation.position.set(-0.46, deskY + 0.042, 0.14);
  phoneStation.rotation.y = 0.22;
  deskGroup.add(phoneStation);

  // Open Stitched-Leather Field Notebook (with crisp 2-page Galatians 5 & Bavinck spread!)
  const notebookGroup = new THREE.Group();
  notebookGroup.position.set(-0.30, 0.009, 0.06);
  notebookGroup.rotation.y = 0.12;
  phoneStation.add(notebookGroup);

  const notebookCover = new THREE.Mesh(
    new THREE.BoxGeometry(0.39, 0.014, 0.28),
    new THREE.MeshStandardMaterial({ color: 0x3b2314, roughness: 0.72 })
  );
  notebookCover.receiveShadow = true;
  notebookCover.castShadow = true;
  notebookGroup.add(notebookCover);

  const notebookCanvas = document.createElement('canvas');
  notebookCanvas.width = 1024;
  notebookCanvas.height = 720;
  const notebookCtx = notebookCanvas.getContext('2d');
  drawNotebookSpread(notebookCtx, 1024, 720);

  const notebookTex = new THREE.CanvasTexture(notebookCanvas);
  notebookTex.colorSpace = THREE.SRGBColorSpace;
  notebookTex.anisotropy = 8;

  const notebookSpreadMesh = new THREE.Mesh(
    new THREE.PlaneGeometry(0.376, 0.266),
    new THREE.MeshStandardMaterial({
      map: notebookTex,
      roughness: 0.84,
      metalness: 0.0,
    })
  );
  notebookSpreadMesh.rotation.x = -Math.PI / 2;
  notebookSpreadMesh.position.y = 0.0085;
  notebookSpreadMesh.receiveShadow = true;
  notebookGroup.add(notebookSpreadMesh);

  const brassPen = new THREE.Mesh(new THREE.CylinderGeometry(0.0055, 0.0045, 0.16, 12), brassMat);
  brassPen.rotation.z = Math.PI / 2;
  brassPen.rotation.y = 0.36;
  brassPen.position.set(0.08, 0.015, 0.13);
  notebookGroup.add(brassPen);

  // Walnut Phone Stand + Smartphone
  const dockBlock = new THREE.Mesh(new THREE.BoxGeometry(0.16, 0.045, 0.13), walnutMat);
  dockBlock.position.set(0.06, 0.022, -0.02);
  dockBlock.castShadow = true;
  dockBlock.receiveShadow = true;
  phoneStation.add(dockBlock);

  const dockLip = new THREE.Mesh(new THREE.BoxGeometry(0.162, 0.018, 0.014), brassMat);
  dockLip.position.set(0.06, 0.050, 0.038);
  phoneStation.add(dockLip);

  const phonePivot = new THREE.Group();
  phonePivot.position.set(0.06, 0.188, -0.01);
  phonePivot.rotation.x = -0.30;
  phoneStation.add(phonePivot);

  const phW = 0.176;
  const phH = 0.356;
  const phShape = makeRoundedRectShape(phW, phH, 0.024);
  const phGeo = new THREE.ExtrudeGeometry(phShape, {
    depth: 0.012,
    bevelEnabled: true,
    bevelThickness: 0.003,
    bevelSize: 0.003,
    bevelSegments: 4,
  });
  phGeo.translate(0, 0, -0.012);
  const phChassis = new THREE.Mesh(phGeo, titaniumMat);
  phChassis.castShadow = true;
  phonePivot.add(phChassis);

  const phoneCanvas = document.createElement('canvas');
  phoneCanvas.width = 720;
  phoneCanvas.height = 1480;
  const phoneCtx = phoneCanvas.getContext('2d');

  const phoneTex = new THREE.CanvasTexture(phoneCanvas);
  phoneTex.colorSpace = THREE.SRGBColorSpace;
  phoneTex.anisotropy = 8;

  const phoneScreenMat = new THREE.MeshStandardMaterial({
    map: phoneTex,
    emissiveMap: phoneTex,
    emissive: new THREE.Color(0xffffff),
    emissiveIntensity: 0.94,
    roughness: 0.14,
    metalness: 0.02,
    transparent: true,
  });
  const phoneScreen = new THREE.Mesh(new THREE.PlaneGeometry(phW - 0.010, phH - 0.010), phoneScreenMat);
  phoneScreen.position.z = 0.0038;
  phonePivot.add(phoneScreen);

  const phoneGlass = new THREE.Mesh(new THREE.PlaneGeometry(phW - 0.010, phH - 0.010), crtGlassMat);
  phoneGlass.position.z = 0.0046;
  phonePivot.add(phoneGlass);

  // =========================================================================
  // D. BRAIDED BRASS WIRE: OUTER LOOP -> DESK BORDER -> CRT -> SOLAR PAD
  // =========================================================================
  // Runs in world coordinates from Outer-Loop side of Desk across the inlaid Border into CRT
  // and down the back of the desk straight to a brass dispatch terminal on the Solar Pad (5.6, 0, 1.8)!
  const wireCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(3.48, 0.810, 5.02), // Outer loop side of walnut desk
    new THREE.Vector3(3.86, 0.814, 5.06), // Crosses inlaid brass BORDER on desk
    new THREE.Vector3(4.18, 0.812, 4.94), // Tucks cleanly under CRT switch housing
    new THREE.Vector3(4.62, 0.806, 4.78), // Exits rear-right of desk
    new THREE.Vector3(4.88, 0.055, 4.35), // Drops down desk leg onto flagstones
    new THREE.Vector3(5.22, 0.042, 3.55), // Traces footpath toward Solar Pad
    new THREE.Vector3(5.38, 0.055, 2.95), // Connects to Solar Charging Pad rim!
  ]);
  const wireMesh = new THREE.Mesh(
    new THREE.TubeGeometry(wireCurve, 56, 0.012, 8, false),
    braidedBrassMat
  );
  wireMesh.castShadow = false;
  root.add(wireMesh);

  // Brass Dispatch Junction Box at Solar Pad edge where the wire terminates
  const dispatchBox = new THREE.Mesh(new THREE.BoxGeometry(0.22, 0.11, 0.16), brassMat);
  dispatchBox.position.set(5.38, 0.06, 2.92);
  dispatchBox.rotation.y = -0.35;
  dispatchBox.castShadow = false;
  root.add(dispatchBox);

  // Animated glowing signal pulses traveling along the braided brass wire!
  const wirePulses = [];
  const wirePulseGeo = new THREE.SphereGeometry(0.032, 12, 10);
  for (let i = 0; i < 5; i++) {
    const pm = new THREE.Mesh(
      wirePulseGeo,
      new THREE.MeshBasicMaterial({ color: i % 2 === 0 ? 0xfbbf24 : 0x34d399 })
    );
    root.add(pm);
    wirePulses.push({ mesh: pm, offset: i / 5 });
  }

  // =========================================================================
  // E. FREESTANDING FOREST SLATE BLACKBOARD ON STURDY TIMBER EASEL
  // =========================================================================
  const blackboardGroup = new THREE.Group();
  blackboardGroup.position.set(-3.85, 0, 5.35);
  blackboardGroup.rotation.y = 0.40;
  root.add(blackboardGroup);

  for (const [fx, fz, fr] of [
    [-0.96, 0.22, 0.36],
    [0.96, 0.22, 0.36],
    [0.0, -0.95, 0.34],
  ]) {
    const pad = new THREE.Mesh(stoneDiscGeo, flagstoneMat);
    pad.position.set(fx, 0.015, fz);
    pad.scale.set(fr, 0.045, fr * 0.9);
    pad.receiveShadow = true;
    blackboardGroup.add(pad);
  }

  const easelTilt = new THREE.Group();
  easelTilt.position.set(0, 0, 0.22);
  easelTilt.rotation.x = -0.11;
  blackboardGroup.add(easelTilt);

  const postGeo = new THREE.BoxGeometry(0.082, 2.52, 0.082);
  for (const sx of [-0.96, 0.96]) {
    const post = new THREE.Mesh(postGeo, darkTimberMat);
    post.position.set(sx, 1.24, -0.04);
    post.castShadow = true;
    post.receiveShadow = true;
    easelTilt.add(post);

    const brassCap = new THREE.Mesh(new THREE.BoxGeometry(0.088, 0.055, 0.088), brassMat);
    brassCap.position.set(sx, 2.49, -0.04);
    easelTilt.add(brassCap);
  }

  const rearLeg = new THREE.Mesh(new THREE.BoxGeometry(0.076, 2.08, 0.076), darkTimberMat);
  rearLeg.position.set(0, 0.98, -0.46);
  rearLeg.rotation.x = 0.38;
  rearLeg.castShadow = true;
  blackboardGroup.add(rearLeg);

  const lowerCross = new THREE.Mesh(new THREE.BoxGeometry(2.12, 0.075, 0.065), darkTimberMat);
  lowerCross.position.set(0, 0.54, -0.04);
  lowerCross.castShadow = true;
  easelTilt.add(lowerCross);

  const boardW = 2.28;
  const boardH = 1.44;
  const boardCenterY = 1.52;

  const backingBoard = new THREE.Mesh(new THREE.BoxGeometry(boardW + 0.14, boardH + 0.14, 0.048), walnutMat);
  backingBoard.position.set(0, boardCenterY, 0.02);
  backingBoard.castShadow = true;
  backingBoard.receiveShadow = true;
  easelTilt.add(backingBoard);

  const topRail = new THREE.Mesh(new THREE.BoxGeometry(boardW + 0.16, 0.072, 0.072), walnutMat);
  topRail.position.set(0, boardCenterY + boardH * 0.5 + 0.036, 0.034);
  topRail.castShadow = true;
  easelTilt.add(topRail);

  const botRail = topRail.clone();
  botRail.position.y = boardCenterY - boardH * 0.5 - 0.036;
  easelTilt.add(botRail);

  for (const sx of [-1, 1]) {
    const sideRail = new THREE.Mesh(new THREE.BoxGeometry(0.072, boardH + 0.16, 0.072), walnutMat);
    sideRail.position.set(sx * (boardW * 0.5 + 0.036), boardCenterY, 0.034);
    sideRail.castShadow = true;
    easelTilt.add(sideRail);

    for (const sy of [-1, 1]) {
      const cornerBrass = new THREE.Mesh(new THREE.BoxGeometry(0.11, 0.11, 0.078), brassMat);
      cornerBrass.position.set(sx * (boardW * 0.5 + 0.024), boardCenterY + sy * (boardH * 0.5 + 0.024), 0.036);
      easelTilt.add(cornerBrass);
    }
  }

  const bbCanvas = document.createElement('canvas');
  bbCanvas.width = 2048;
  bbCanvas.height = 1340;
  const bbCtx = bbCanvas.getContext('2d');

  const bbTex = new THREE.CanvasTexture(bbCanvas);
  bbTex.colorSpace = THREE.SRGBColorSpace;
  bbTex.anisotropy = 8;

  const slateMat = new THREE.MeshStandardMaterial({
    map: bbTex,
    emissiveMap: bbTex,
    emissive: new THREE.Color(0xffffff),
    emissiveIntensity: 0.46,
    roughness: 0.86,
    metalness: 0.02,
  });
  const slateSurface = new THREE.Mesh(new THREE.PlaneGeometry(boardW, boardH), slateMat);
  slateSurface.position.set(0, boardCenterY, 0.048);
  slateSurface.receiveShadow = true;
  easelTilt.add(slateSurface);

  const trayY = boardCenterY - boardH * 0.5 - 0.055;
  const chalkTray = new THREE.Mesh(new THREE.BoxGeometry(boardW + 0.12, 0.024, 0.13), brassMat);
  chalkTray.position.set(0, trayY, 0.095);
  chalkTray.castShadow = true;
  chalkTray.receiveShadow = true;
  easelTilt.add(chalkTray);

  const trayLip = new THREE.Mesh(new THREE.BoxGeometry(boardW + 0.12, 0.032, 0.016), brassMat);
  trayLip.position.set(0, trayY + 0.014, 0.154);
  easelTilt.add(trayLip);

  const eraserWood = new THREE.Mesh(new THREE.BoxGeometry(0.16, 0.026, 0.058), walnutMat);
  eraserWood.position.set(-0.56, trayY + 0.032, 0.105);
  eraserWood.rotation.y = 0.08;
  easelTilt.add(eraserWood);
  const eraserFelt = new THREE.Mesh(
    new THREE.BoxGeometry(0.158, 0.016, 0.056),
    new THREE.MeshStandardMaterial({ color: 0xcbd5e1, roughness: 0.95 })
  );
  eraserFelt.position.set(-0.56, trayY + 0.015, 0.105);
  eraserFelt.rotation.y = 0.08;
  easelTilt.add(eraserFelt);

  const chalkColors = [0xfef3c7, 0x34d399, 0xf87171, 0xfbbf24, 0x60a5fa];
  const chalkGeo = new THREE.CylinderGeometry(0.0085, 0.0085, 0.088, 12);
  chalkGeo.rotateZ(Math.PI / 2);
  for (let c = 0; c < chalkColors.length; c++) {
    const ch = new THREE.Mesh(
      chalkGeo,
      new THREE.MeshStandardMaterial({ color: chalkColors[c], roughness: 0.92 })
    );
    ch.position.set(0.18 + c * 0.13, trayY + 0.020, 0.102 + ((c % 2) - 0.5) * 0.022);
    ch.rotation.y = (c - 2) * 0.14;
    easelTilt.add(ch);
  }

  // =========================================================================
  // F. CEDAR PERCH BRANCH & CUTE STORYBOOK EASTERN BLUEBIRD
  // =========================================================================
  const perchGroup = new THREE.Group();
  perchGroup.position.set(2.18, 0, 4.35);
  root.add(perchGroup);

  const perchRockMat = new THREE.MeshStandardMaterial({
    color: 0x747d88,
    roughness: 0.91,
    metalness: 0.04,
    envMapIntensity: 0.15,
    flatShading: true,
  });
  const perchMossMat = new THREE.MeshStandardMaterial({
    color: 0x4d803c,
    roughness: 0.91,
    metalness: 0.0,
    envMapIntensity: 0.14,
    flatShading: true,
  });
  const perchStone = new THREE.Mesh(new THREE.IcosahedronGeometry(0.44, 0), perchRockMat);
  perchStone.scale.set(1.24, 0.68, 1.04);
  perchStone.position.set(-0.22, 0.18, 0.08);
  perchStone.rotation.y = 0.5;
  perchStone.castShadow = true;
  perchStone.receiveShadow = true;
  perchGroup.add(perchStone);

  const perchStoneMoss = new THREE.Mesh(new THREE.DodecahedronGeometry(0.28, 0), perchMossMat);
  perchStoneMoss.scale.set(1.25, 0.30, 0.96);
  perchStoneMoss.position.set(-0.18, 0.44, 0.06);
  perchStoneMoss.receiveShadow = true;
  perchGroup.add(perchStoneMoss);

  const perchTimberMat = new THREE.MeshStandardMaterial({
    color: 0x82583a,
    roughness: 0.92,
    metalness: 0.0,
    envMapIntensity: 0.14,
    flatShading: true,
  });
  const branchCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(-0.34, 0.05, 0.12),
    new THREE.Vector3(-0.26, 0.58, 0.06),
    new THREE.Vector3(-0.08, 1.04, 0.02),
    new THREE.Vector3(0.24, 1.18, -0.02),
    new THREE.Vector3(0.58, 1.23, -0.06),
  ]);
  const rawBranchGeo = new THREE.TubeGeometry(branchCurve, 12, 0.044, 7, false);
  const bPos = rawBranchGeo.attributes.position;
  const bUv = rawBranchGeo.attributes.uv;
  const _cPt = new THREE.Vector3();
  for (let i = 0; i < bPos.count; i++) {
    const u = clamp(bUv.getX(i), 0, 1);
    branchCurve.getPointAt(u, _cPt);
    const taper = 1.32 * (1 - u) + 0.52 * u;
    bPos.setXYZ(
      i,
      _cPt.x + (bPos.getX(i) - _cPt.x) * taper,
      _cPt.y + (bPos.getY(i) - _cPt.y) * taper,
      _cPt.z + (bPos.getZ(i) - _cPt.z) * taper
    );
  }
  const branchGeo = rawBranchGeo.toNonIndexed();
  rawBranchGeo.dispose();
  branchGeo.computeVertexNormals();
  const branchMesh = new THREE.Mesh(branchGeo, perchTimberMat);
  branchMesh.castShadow = true;
  branchMesh.receiveShadow = true;
  perchGroup.add(branchMesh);

  const forkTwig = new THREE.Mesh(new THREE.CylinderGeometry(0.010, 0.020, 0.22, 6), perchTimberMat);
  forkTwig.position.set(0.47, 1.26, -0.08);
  forkTwig.rotation.set(-0.32, 0.2, -0.78);
  forkTwig.castShadow = true;
  perchGroup.add(forkTwig);

  const leafDarkMat = new THREE.MeshStandardMaterial({
    color: 0x3b7d39,
    roughness: 0.90,
    metalness: 0.0,
    envMapIntensity: 0.15,
    flatShading: true,
  });
  const leafSunMat = new THREE.MeshStandardMaterial({
    color: 0x5ca649,
    roughness: 0.90,
    metalness: 0.0,
    envMapIntensity: 0.15,
    flatShading: true,
  });

  const tuftSpecs = [
    [0.58, 1.26, -0.05, 0.11, 0.075, 0.09, 0.2, 0.4, -0.35, true],
    [0.65, 1.23, -0.08, 0.09, 0.065, 0.08, -0.3, 1.1, 0.25, false],
    [0.53, 1.33, -0.11, 0.085, 0.062, 0.075, 0.4, 2.0, -0.5, true],
    [-0.06, 1.09, 0.04, 0.075, 0.048, 0.065, 0.2, 0.8, 0.4, false],
  ];
  for (const [lx, ly, lz, sx, sy, sz, rx, ry, rz, isSun] of tuftSpecs) {
    const tuft = new THREE.Mesh(new THREE.DodecahedronGeometry(1, 0), isSun ? leafSunMat : leafDarkMat);
    tuft.position.set(lx, ly, lz);
    tuft.scale.set(sx, sy, sz);
    tuft.rotation.set(rx, ry, rz);
    tuft.castShadow = true;
    tuft.receiveShadow = true;
    perchGroup.add(tuft);
  }

  for (const [lx, ly, lz, rz, ry] of [
    [-0.10, 1.12, 0.05, 0.65, 0.3],
    [0.44, 1.27, -0.03, -0.55, -0.4],
  ]) {
    const blade = new THREE.Mesh(new THREE.ConeGeometry(0.034, 0.11, 4), leafSunMat);
    blade.scale.set(1.0, 1.0, 0.45);
    blade.position.set(lx, ly, lz);
    blade.rotation.set(0.2, ry, rz);
    perchGroup.add(blade);
  }

  if (createSwordFernGeoFn && fernMat) {
    const fernGeo = createSwordFernGeoFn();
    for (const [fx, fz, fsc, frot] of [
      [-0.42, 0.22, 1.15, 0.4],
      [0.18, -0.18, 0.95, 2.1],
      [-0.12, -0.32, 1.05, 4.2],
    ]) {
      const fm = new THREE.Mesh(fernGeo, fernMat);
      fm.position.set(fx, 0, fz);
      fm.scale.setScalar(fsc);
      fm.rotation.y = frot;
      fm.castShadow = true;
      fm.receiveShadow = true;
      perchGroup.add(fm);
    }
  }

  const heroBird = createBluebirdFn(0);
  heroBird.root.position.set(0.22, 1.425, -0.02);
  heroBird.root.rotation.y = Math.PI - 0.52;
  heroBird.root.scale.setScalar(0.62);
  heroBird.setPose({
    wingAngle: 0.05,
    wingFold: 0.92,
    headYaw: 0.22,
    headPitch: 0.04,
    tailPitch: -0.04,
  });
  perchGroup.add(heroBird.root);

  // Subtle camera shutter flash light near the perched bluebird for Beat 4!
  const shutterFlashLight = new THREE.PointLight(0xffffff, 0.0, 4.2, 1.8);
  shutterFlashLight.position.set(0.55, 1.65, 0.75);
  perchGroup.add(shutterFlashLight);

  // =========================================================================
  // LIVE STATE SYNCHRONIZATION FOR ALL DIEGETIC SCREENS & HARDWARE CONTROLS
  // =========================================================================
  let phoneState = { scrollY: 0, dominoStep: 30, videoPlaying: true };
  let crtState = { crtMode: 'synergy', crtClick: 0 };
  let bbState = { bbMode: 'beat5_20q', b5Mode: '20q', b5Cuts: 20 };
  let bbAssets = null;

  let keyPressDepth = 0;
  let shutterFlashAlpha = 0;
  let wireBoost = 0;
  let caliperTargetJawX = -0.045;
  let lastAnimRedraw = -10;
  const _wirePt = new THREE.Vector3();

  function refreshPhoneNow(t = 0) {
    drawPhoneChirpCanvas(phoneCtx, 720, 1480, phoneState, t);
    phoneTex.needsUpdate = true;
  }

  function refreshCrtNow(t = 0) {
    drawCrtScreen(crtCtx, 1024, 768, crtState, t);
    crtTex.needsUpdate = true;
    if (crtState.crtMode === 'lossless') crtGlowLight.color.setHex(0x34d399);
    else if (crtState.crtMode === 'golden') crtGlowLight.color.setHex(0xfbbf24);
    else crtGlowLight.color.setHex(0xc084fc);
  }

  function refreshBlackboardNow(t = 0) {
    drawBlackboardScreen(bbCtx, 2048, 1340, bbState, bbAssets, t);
    bbTex.needsUpdate = true;
  }

  function setBetterKeyLabel(labelText) {
    if (labelText === currentBetterLabel) return;
    currentBetterLabel = labelText;
    drawBetterButtonCanvas(betterCtx, 512, 120, currentBetterLabel);
    betterTex.needsUpdate = true;
  }

  function triggerBetterKeyPress() {
    keyPressDepth = 1.0;
    wireBoost = 1.0;
  }

  function triggerShutterFlash() {
    shutterFlashAlpha = 1.0;
  }

  function setCaliperMode(mode = 'better') {
    const isMulti = mode !== 'domino';
    caliperTargetJawX = isMulti ? 0.032 : -0.048;
    calIvorySpecimen.visible = !isMulti;
    calMultiPrism.visible = isMulti;
  }

  refreshPhoneNow(0);
  refreshCrtNow(0);
  refreshBlackboardNow(0);

  if (typeof document !== 'undefined' && document.fonts && document.fonts.ready) {
    document.fonts.ready.then(() => {
      refreshPhoneNow(0);
      refreshCrtNow(0);
      refreshBlackboardNow(0);
      drawNotebookSpread(notebookCtx, 1024, 720);
      notebookTex.needsUpdate = true;
      drawBetterButtonCanvas(betterCtx, 512, 120, currentBetterLabel);
      betterTex.needsUpdate = true;
    });
  }

  function update(t) {
    // Animate hero perched bluebird
    const breath = Math.sin(t * 3.1) * 0.005;
    heroBird.root.position.y = 1.425 + breath;
    heroBird.setPose({
      wingAngle: Math.sin(t * 5.2) * 0.035,
      wingFold: 0.92,
      headYaw: 0.22 + Math.sin(t * 1.65) * 0.14 + Math.sin(t * 4.1) * 0.04,
      headPitch: 0.04 + Math.cos(t * 2.2) * 0.05,
      tailPitch: -0.04 + Math.sin(t * 3.4) * 0.06,
    });

    // Tactile mechanical depression on the [Make it better ↑ / Better ↑] bezel switch
    if (keyPressDepth > 0.002) {
      keyPressDepth *= 0.84;
    } else {
      keyPressDepth = 0;
    }
    betterKeyPlunger.position.z = 0.055 - keyPressDepth * 0.0065;
    betterFaceMat.emissiveIntensity = 0.88 + 0.12 * Math.sin(t * 2.8) + keyPressDepth * 0.55;
    betterAmberLight.intensity = 0.24 + keyPressDepth * 0.95;

    // Camera shutter flash decay on Beat 4
    if (shutterFlashAlpha > 0.005) {
      shutterFlashAlpha *= 0.82;
      shutterFlashLight.intensity = shutterFlashAlpha * 6.5;
    } else {
      shutterFlashAlpha = 0;
      shutterFlashLight.intensity = 0;
    }

    // Smooth vernier caliper jaw slide
    calSliderJaw.position.x += (caliperTargetJawX - calSliderJaw.position.x) * 0.18;
    if (calMultiPrism.visible) {
      calMultiPrism.rotation.y = t * 0.95;
    }

    // Animated signal pulses along the braided brass wire (Outer Loop -> Border -> CRT -> Solar Pad)
    if (wireBoost > 0.005) wireBoost *= 0.94;
    else wireBoost = 0;
    const pulseSpeed = 0.26 + wireBoost * 0.55;
    for (const wp of wirePulses) {
      const u = (t * pulseSpeed + wp.offset) % 1;
      wireCurve.getPointAt(u, _wirePt);
      wp.mesh.position.copy(_wirePt);
      wp.mesh.scale.setScalar(1.0 + wireBoost * 0.65);
    }

    // Gentle ~8 Hz refresh when phone video or blind-dart blackboard animation is active
    if (t - lastAnimRedraw > 0.12) {
      lastAnimRedraw = t;
      if (phoneState.videoPlaying) {
        refreshPhoneNow(t);
      }
      if (
        (bbState.bbMode === 'beat5_20q' && bbState.b5Mode === 'blind') ||
        (bbState.bbMode === 'beat9_alignment' && bbState.b9VerifyMode === 'value')
      ) {
        refreshBlackboardNow(t);
      }
    }
  }

  // Exact untouched static collider footprints so Beat 8 rovers have 0.000% pathing drift!
  const colliders = [
    { x: 4.05, z: 5.15, r: 1.25 },
    { x: -3.85, z: 5.35, r: 1.32 },
    { x: 2.18, z: 4.35, r: 0.55 },
  ];

  return {
    root,
    deskGroup,
    crtGroup,
    phoneStation,
    notebookGroup,
    caliperGroup,
    blackboardGroup,
    perchGroup,
    heroBird,
    phoneScreen,
    crtScreenMesh,
    slateSurface,
    betterHitMeshes: [betterCapMesh, betterFaceMesh],
    colliders,
    setAssets: (assets) => {
      bbAssets = assets;
      refreshBlackboardNow(0);
    },
    setPhoneState: (patch, t = 0) => {
      phoneState = { ...phoneState, ...patch };
      refreshPhoneNow(t);
    },
    getPhoneState: () => ({ ...phoneState }),
    setCrtState: (patch, t = 0) => {
      crtState = { ...crtState, ...patch };
      refreshCrtNow(t);
    },
    getCrtState: () => ({ ...crtState }),
    setBlackboardState: (patch, t = 0) => {
      bbState = { ...bbState, ...patch };
      refreshBlackboardNow(t);
    },
    getBlackboardState: () => ({ ...bbState }),
    setBetterKeyLabel,
    triggerBetterKeyPress,
    triggerShutterFlash,
    triggerWirePulse: () => {
      wireBoost = 1.2;
    },
    setCaliperMode,
    setNeuralBirdCanvas: () => {},
    redrawScreensNow: (t = 0) => {
      refreshPhoneNow(t);
      refreshCrtNow(t);
      refreshBlackboardNow(t);
      drawNotebookSpread(notebookCtx, 1024, 720);
      notebookTex.needsUpdate = true;
      drawBetterButtonCanvas(betterCtx, 512, 120, currentBetterLabel);
      betterTex.needsUpdate = true;
    },
    update,
  };
}
