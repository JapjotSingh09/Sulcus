// Hero figure: a procedurally generated cortical model (illustrative, not patient data)
// with a translucent axial acquisition plane sweeping through it.
import * as THREE from 'three';
import { mergeVertices } from 'three/addons/utils/BufferGeometryUtils.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

// ── 3D simplex noise (after Gustavson) ──────────────────────────────────
const GRAD = [[1,1,0],[-1,1,0],[1,-1,0],[-1,-1,0],[1,0,1],[-1,0,1],[1,0,-1],[-1,0,-1],[0,1,1],[0,-1,1],[0,1,-1],[0,-1,-1]];
function makeNoise(seed = 7) {
  const p = new Uint8Array(256);
  for (let i = 0; i < 256; i++) p[i] = i;
  let s = seed;
  for (let i = 255; i > 0; i--) { s = (s * 16807) % 2147483647; const j = s % (i + 1); [p[i], p[j]] = [p[j], p[i]]; }
  const perm = new Uint8Array(512), pm12 = new Uint8Array(512);
  for (let i = 0; i < 512; i++) { perm[i] = p[i & 255]; pm12[i] = perm[i] % 12; }
  const F3 = 1 / 3, G3 = 1 / 6;
  return (x, y, z) => {
    const s = (x + y + z) * F3;
    const i = Math.floor(x + s), j = Math.floor(y + s), k = Math.floor(z + s);
    const t = (i + j + k) * G3;
    const x0 = x - i + t, y0 = y - j + t, z0 = z - k + t;
    let i1, j1, k1, i2, j2, k2;
    if (x0 >= y0) {
      if (y0 >= z0) { i1 = 1; j1 = 0; k1 = 0; i2 = 1; j2 = 1; k2 = 0; }
      else if (x0 >= z0) { i1 = 1; j1 = 0; k1 = 0; i2 = 1; j2 = 0; k2 = 1; }
      else { i1 = 0; j1 = 0; k1 = 1; i2 = 1; j2 = 0; k2 = 1; }
    } else {
      if (y0 < z0) { i1 = 0; j1 = 0; k1 = 1; i2 = 0; j2 = 1; k2 = 1; }
      else if (x0 < z0) { i1 = 0; j1 = 1; k1 = 0; i2 = 0; j2 = 1; k2 = 1; }
      else { i1 = 0; j1 = 1; k1 = 0; i2 = 1; j2 = 1; k2 = 0; }
    }
    const x1 = x0 - i1 + G3, y1 = y0 - j1 + G3, z1 = z0 - k1 + G3;
    const x2 = x0 - i2 + 2 * G3, y2 = y0 - j2 + 2 * G3, z2 = z0 - k2 + 2 * G3;
    const x3 = x0 - 1 + 0.5, y3 = y0 - 1 + 0.5, z3 = z0 - 1 + 0.5;
    const ii = i & 255, jj = j & 255, kk = k & 255;
    const corner = (gi, xx, yy, zz) => {
      let tt = 0.6 - xx * xx - yy * yy - zz * zz;
      if (tt < 0) return 0;
      const g = GRAD[gi]; tt *= tt;
      return tt * tt * (g[0] * xx + g[1] * yy + g[2] * zz);
    };
    return 32 * (
      corner(pm12[ii + perm[jj + perm[kk]]], x0, y0, z0) +
      corner(pm12[ii + i1 + perm[jj + j1 + perm[kk + k1]]], x1, y1, z1) +
      corner(pm12[ii + i2 + perm[jj + j2 + perm[kk + k2]]], x2, y2, z2) +
      corner(pm12[ii + 1 + perm[jj + 1 + perm[kk + 1]]], x3, y3, z3));
  };
}
const smooth = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

const GYRUS = new THREE.Color('#EFE8DC');
const SULCUS = new THREE.Color('#6F8576');

function hemisphere(side, noise, detail) {
  let g = new THREE.IcosahedronGeometry(1, detail);
  g.deleteAttribute('normal'); g.deleteAttribute('uv');
  g = mergeVertices(g);
  const pos = g.attributes.position;
  const colors = new Float32Array(pos.count * 3);
  const v = new THREE.Vector3(), c = new THREE.Color();
  for (let i = 0; i < pos.count; i++) {
    v.fromBufferAttribute(pos, i);
    let { x, y, z } = v;               // unit sphere; x lateral, y up, z anterior
    const lateral = x * side;
    // base proportions of one hemisphere
    let px = (lateral < 0 ? x * 0.22 : x) * 0.5;
    let py = (y < 0 ? y * 0.72 : y) * 0.5;
    let pz = z * 0.8;
    // frontal pole fuller and taller, occipital narrower
    py *= 1 + 0.1 * z; px *= 1 + 0.07 * z;
    // temporal lobe: lateral, low, slightly anterior bulge
    const temporal = Math.exp(-((y + 0.45) ** 2) / 0.06 - ((z - 0.1) ** 2) / 0.18) * Math.max(lateral, 0);
    px += side * 0.07 * temporal; py -= 0.06 * temporal;
    // gyri: warped ridged noise, sulci are the zero-crossings
    const w = 0.42;
    const qx = x * 2.1 + w * noise(x * 1.4 + 11, y * 1.4, z * 1.4);
    const qy = y * 2.1 + w * noise(x * 1.4, y * 1.4 + 23, z * 1.4);
    const qz = z * 2.1 + w * noise(x * 1.4, y * 1.4, z * 1.4 + 37);
    const n1 = Math.abs(noise(qx * 1.55, qy * 1.55, qz * 1.55));
    const n2 = Math.abs(noise(qx * 3.1 + 5, qy * 3.1, qz * 3.1));
    let gyrus = smooth(0.02, 0.2, n1) * 0.86 + smooth(0.0, 0.22, n2) * 0.14;
    // lateral (Sylvian) fissure
    const fissureY = -0.12 + 0.32 * (0.15 - z);
    const sylvian = Math.exp(-((y - fissureY) ** 2) / 0.0035) * smooth(0.25, 0.6, lateral) * smooth(-0.55, -0.2, z) * smooth(0.65, 0.35, z);
    gyrus = Math.min(gyrus, 1 - sylvian * 0.9);
    const medialDamp = lateral < 0 ? 0.35 : 1;
    const depth = (1 - gyrus) * 0.058 * medialDamp + sylvian * 0.035;
    const r = Math.hypot(px, py, pz) || 1;
    const k = 1 - depth / r;
    pos.setXYZ(i, px * k + side * 0.118, py * k + 0.04, pz * k);
    c.copy(SULCUS).lerp(GYRUS, Math.pow(gyrus, 0.8) * (1 - sylvian * 0.6));
    colors.set([c.r, c.g, c.b], i * 3);
  }
  g.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  g.computeVertexNormals();
  return g;
}

function cerebellum(noise) {
  let g = new THREE.IcosahedronGeometry(1, 40);
  g.deleteAttribute('normal'); g.deleteAttribute('uv');
  g = mergeVertices(g);
  const pos = g.attributes.position;
  const colors = new Float32Array(pos.count * 3);
  const v = new THREE.Vector3(), c = new THREE.Color();
  for (let i = 0; i < pos.count; i++) {
    v.fromBufferAttribute(pos, i);
    const { x, y, z } = v;
    const folia = 0.5 + 0.5 * Math.sin((y * 0.85 - z * 0.35) * 46 + 1.6 * noise(x * 2, y * 2, z * 2));
    const notch = Math.exp(-(x * x) / 0.012) * smooth(-0.2, -0.8, z) * 0.12;
    const d = (1 - folia) * 0.035 + notch;
    const s = 1 - d;
    pos.setXYZ(i, x * 0.4 * s, y * 0.19 * s - 0.27, z * 0.25 * s - 0.5);
    c.copy(SULCUS).lerp(GYRUS, 0.35 + 0.65 * folia);
    colors.set([c.r, c.g, c.b], i * 3);
  }
  g.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  g.computeVertexNormals();
  return g;
}

function contactShadow() {
  const cv = document.createElement('canvas');
  cv.width = cv.height = 256;
  const ctx = cv.getContext('2d');
  const grd = ctx.createRadialGradient(128, 128, 0, 128, 128, 128);
  grd.addColorStop(0, 'rgba(36,76,67,0.22)');
  grd.addColorStop(0.55, 'rgba(36,76,67,0.07)');
  grd.addColorStop(1, 'rgba(36,76,67,0)');
  ctx.fillStyle = grd; ctx.fillRect(0, 0, 256, 256);
  const tex = new THREE.CanvasTexture(cv);
  const m = new THREE.Mesh(new THREE.PlaneGeometry(2.2, 1.6), new THREE.MeshBasicMaterial({ map: tex, transparent: true, depthWrite: false }));
  m.rotation.x = -Math.PI / 2;
  m.position.y = -0.62;
  return m;
}

export function mountHeroBrain(container) {
  const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'high-performance' });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 0.92;
  container.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  const pmrem = new THREE.PMREMGenerator(renderer);
  scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
  scene.environmentIntensity = 0.22;

  const camera = new THREE.PerspectiveCamera(26, 1, 0.1, 50);
  camera.position.set(0, 0.35, 4.4);
  camera.lookAt(0, -0.02, 0);

  scene.add(new THREE.HemisphereLight(0xffffff, 0xA8B9A5, 0.9));
  const key = new THREE.DirectionalLight(0xfff3e6, 2.2); key.position.set(2.5, 3, 2.2); scene.add(key);
  const fill = new THREE.DirectionalLight(0xd9ece7, 0.8); fill.position.set(-3, 0.5, 1); scene.add(fill);
  const rim = new THREE.DirectionalLight(0xffffff, 1.4); rim.position.set(-0.5, 1.5, -3); scene.add(rim);

  const noise = makeNoise(11);
  const mat = new THREE.MeshPhysicalMaterial({
    vertexColors: true, roughness: 0.58, metalness: 0, clearcoat: 0.35, clearcoatRoughness: 0.55,
    sheen: 0.5, sheenRoughness: 0.6, sheenColor: new THREE.Color('#ffffff'),
  });
  const brain = new THREE.Group();
  const detail = window.innerWidth < 700 ? 40 : 64;
  brain.add(new THREE.Mesh(hemisphere(1, noise, detail), mat));
  brain.add(new THREE.Mesh(hemisphere(-1, noise, detail), mat));
  brain.add(new THREE.Mesh(cerebellum(noise), mat));
  const stem = new THREE.Mesh(new THREE.CylinderGeometry(0.085, 0.06, 0.5, 40, 1), new THREE.MeshPhysicalMaterial({ color: '#D9D6CC', roughness: 0.6, sheen: 0.4 }));
  stem.position.set(0, -0.38, -0.2); stem.rotation.x = 0.32;
  brain.add(stem);
  brain.rotation.set(0.12, -1.05, 0);

  // axial acquisition plane
  const planeGeo = new THREE.PlaneGeometry(1.32, 1.95);
  const planeMat = new THREE.MeshBasicMaterial({ color: 0x76AFA5, transparent: true, opacity: 0.11, side: THREE.DoubleSide, depthWrite: false });
  const plane = new THREE.Mesh(planeGeo, planeMat);
  plane.rotation.x = -Math.PI / 2;
  const edge = new THREE.LineSegments(new THREE.EdgesGeometry(planeGeo), new THREE.LineBasicMaterial({ color: 0x4F8A7F, transparent: true, opacity: 0.55 }));
  plane.add(edge);
  const scanner = new THREE.Group();
  scanner.add(plane);
  brain.add(scanner);

  const stage = new THREE.Group();
  stage.add(brain);
  stage.add(contactShadow());
  scene.add(stage);

  const mouse = { x: 0, y: 0, tx: 0, ty: 0 };
  window.addEventListener('pointermove', (e) => {
    mouse.tx = (e.clientX / window.innerWidth) * 2 - 1;
    mouse.ty = (e.clientY / window.innerHeight) * 2 - 1;
  }, { passive: true });

  const resize = () => {
    const w = container.clientWidth, h = container.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.position.z = w / h < 1 ? 5.4 : 4.4;
    camera.updateProjectionMatrix();
  };
  new ResizeObserver(resize).observe(container);
  resize();

  let visible = true, running = false;
  const clock = new THREE.Clock();
  const frame = () => {
    if (!visible) { running = false; return; }
    const t = clock.getElapsedTime();
    mouse.x += (mouse.tx - mouse.x) * 0.04;
    mouse.y += (mouse.ty - mouse.y) * 0.04;
    const motion = reduce ? 0 : 1;
    brain.rotation.y = -1.05 + motion * (Math.sin(t * 0.16) * 0.32 + mouse.x * 0.28);
    brain.rotation.x = 0.12 + motion * mouse.y * 0.1;
    brain.position.y = motion * Math.sin(t * 0.7) * 0.025;
    scanner.position.y = reduce ? 0.05 : -0.4 + (Math.sin(t * 0.45) * 0.5 + 0.5) * 0.85;
    renderer.render(scene, camera);
    requestAnimationFrame(frame);
  };
  const start = () => { if (!running) { running = true; clock.getDelta(); frame(); } };
  new IntersectionObserver(([e]) => { visible = e.isIntersecting && !document.hidden; if (visible) start(); }).observe(container);
  document.addEventListener('visibilitychange', () => { visible = !document.hidden; if (visible) start(); });
  start();
  container.classList.add('is-ready');
}
