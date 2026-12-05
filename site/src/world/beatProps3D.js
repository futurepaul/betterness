import * as THREE from 'three';

export function createBeatProps3D(world) {
  const root = new THREE.Group();
  world.scene.add(root);
  world.attachBeatPropsGroup(root);

  const brassMat = new THREE.MeshStandardMaterial({
    color: 0xd9a441,
    emissive: 0x6b470c,
    emissiveIntensity: 0.25,
    roughness: 0.24,
    metalness: 0.86,
  });

  // Beat 3 only: Ground-level luminous Brushed-Brass Border Marker & Signal Stream
  // connecting the clearing's Outer Loop -> Desk Inlaid Border -> Inner Loop (CRT & Solar Pad)!
  const borderGroup = new THREE.Group();
  root.add(borderGroup);

  const borderLineCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(2.92, 0.04, 7.65),
    new THREE.Vector3(3.38, 0.04, 6.20),
    new THREE.Vector3(3.86, 0.04, 5.08),
    new THREE.Vector3(4.32, 0.04, 3.65),
    new THREE.Vector3(4.58, 0.04, 2.05),
  ]);
  const borderMarkerTube = new THREE.Mesh(
    new THREE.TubeGeometry(borderLineCurve, 40, 0.036, 8, false),
    brassMat
  );
  borderGroup.add(borderMarkerTube);

  const curtainPts = borderLineCurve.getPoints(32);
  const curtainVerts = [];
  for (let i = 0; i < curtainPts.length - 1; i++) {
    const a = curtainPts[i];
    const b = curtainPts[i + 1];
    const h = 0.58;
    curtainVerts.push(
      a.x, 0.04, a.z,
      b.x, 0.04, b.z,
      b.x, h, b.z,
      a.x, 0.04, a.z,
      b.x, h, b.z,
      a.x, h, a.z
    );
  }
  const curtainGeo = new THREE.BufferGeometry();
  curtainGeo.setAttribute('position', new THREE.Float32BufferAttribute(curtainVerts, 3));
  const curtainMesh = new THREE.Mesh(
    curtainGeo,
    new THREE.MeshBasicMaterial({
      color: 0xfbbf24,
      transparent: true,
      opacity: 0.22,
      side: THREE.DoubleSide,
      depthWrite: false,
    })
  );
  borderGroup.add(curtainMesh);

  // Signal orbs crossing from Outer Loop (Meadow/Desk-Left) across the Border to Inner Loop (CRT & Solar Rovers)
  const crossCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(1.15, 0.95, 5.15),
    new THREE.Vector3(2.65, 1.18, 5.12),
    new THREE.Vector3(3.86, 1.05, 5.08), // Crosses THE BORDER
    new THREE.Vector3(4.42, 1.08, 4.75), // Into CRT
    new THREE.Vector3(5.38, 0.48, 2.55), // Down to docked Solar Pad Rovers
  ]);
  const signalOrbs = [];
  const orbGeo = new THREE.SphereGeometry(0.068, 12, 10);
  for (let i = 0; i < 9; i++) {
    const m = new THREE.Mesh(
      orbGeo,
      new THREE.MeshBasicMaterial({ color: i % 2 === 0 ? 0xfef3c7 : 0x60a5fa })
    );
    borderGroup.add(m);
    signalOrbs.push({ mesh: m, phase: i / 9 });
  }

  const _pt = new THREE.Vector3();

  function setActiveBeat(beatNum) {
    borderGroup.visible = beatNum === 3;
  }
  setActiveBeat(1);

  function update(t) {
    if (!borderGroup.visible) return;
    curtainMesh.material.opacity = 0.18 + 0.06 * Math.sin(t * 2.4);
    for (const s of signalOrbs) {
      const u = (t * 0.28 + s.phase) % 1;
      crossCurve.getPointAt(u, _pt);
      s.mesh.position.copy(_pt);
      s.mesh.material.color.setHex(u < 0.52 ? 0xfde68a : 0x38bdf8);
    }
  }

  return {
    root,
    setActiveBeat,
    update,
  };
}
