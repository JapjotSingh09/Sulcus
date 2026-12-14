// 3D view of the surfaces extracted (server-side, marching cubes) from one run's predicted masks.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const STYLE = {
  brain: { color: 0xC9CFC3, opacity: 0.14, order: 4, label: 'Imaged volume boundary' },
  WT: { color: 0xD9A93E, opacity: 0.32, order: 3, label: 'Whole tumor (WT)' },
  TC: { color: 0xC8613A, opacity: 0.55, order: 2, label: 'Tumor core (TC)' },
  ET: { color: 0x9E2B3F, opacity: 1.0, order: 1, label: 'Enhancing tumor (ET)' },
};

export class SurfaceView {
  constructor(container) {
    this.container = container;
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'high-performance' });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.05;
    container.appendChild(this.renderer.domElement);

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(28, 1, 1, 5000);
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0xA8B9A5, 1.1));
    const key = new THREE.DirectionalLight(0xfff4e8, 1.8); key.position.set(250, 400, 300); this.scene.add(key);
    const fill = new THREE.DirectionalLight(0xdcefeb, 0.7); fill.position.set(-300, 100, -200); this.scene.add(fill);
    const rim = new THREE.DirectionalLight(0xffffff, 0.6); rim.position.set(0, -200, -400); this.scene.add(rim);

    this.root = new THREE.Group();
    this.scene.add(this.root);
    this.meshes = {};
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.autoRotate = true;
    this.controls.autoRotateSpeed = 0.6;
    this.controls.addEventListener('start', () => { this.controls.autoRotate = false; });

    this.visible = false;
    new IntersectionObserver(([e]) => { this.visible = e.isIntersecting; if (this.visible) this._loop(); }).observe(container);
    new ResizeObserver(() => this._resize()).observe(container);
    this._resize();
  }

  _resize() {
    const w = this.container.clientWidth, h = this.container.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  _loop() {
    if (!this.visible || this._looping) return;
    this._looping = true;
    const tick = () => {
      if (!this.visible) { this._looping = false; return; }
      this.controls.update();
      this.renderer.render(this.scene, this.camera);
      requestAnimationFrame(tick);
    };
    tick();
  }

  clear() {
    for (const m of Object.values(this.meshes)) { m.geometry.dispose(); m.material.dispose(); this.root.remove(m); }
    this.meshes = {};
  }

  /** data: {brain, regions: {WT, TC, ET}, extent_mm} in RAS millimetres. */
  setData(data) {
    this.clear();
    const add = (key, surf) => {
      if (!surf) return;
      const pos = new Float32Array(surf.positions.length);
      // RAS → three.js (x right, y up, z toward viewer = posterior)
      for (let i = 0; i < pos.length; i += 3) {
        pos[i] = surf.positions[i];
        pos[i + 1] = surf.positions[i + 2];
        pos[i + 2] = -surf.positions[i + 1];
      }
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
      g.setIndex(new THREE.BufferAttribute(new Uint32Array(surf.indices), 1));
      g.computeVertexNormals();
      const s = STYLE[key];
      const mat = new THREE.MeshStandardMaterial({
        color: s.color, roughness: key === 'brain' ? 0.9 : 0.5, metalness: 0,
        transparent: s.opacity < 1, opacity: s.opacity, depthWrite: s.opacity >= 1,
        side: THREE.DoubleSide,
      });
      const m = new THREE.Mesh(g, mat);
      m.renderOrder = s.order;
      this.root.add(m);
      this.meshes[key] = m;
    };
    add('brain', data.brain);
    for (const k of ['ET', 'TC', 'WT']) add(k, data.regions[k]);
    this.extent = data.extent_mm;
    this.resetCamera();
  }

  setVisible(key, on) { if (this.meshes[key]) this.meshes[key].visible = on; }
  has(key) { return Boolean(this.meshes[key]); }

  resetCamera() {
    const r = Math.max(...(this.extent || [240, 240, 155]));
    this.controls.target.set(0, 0, 0);
    this.camera.position.set(r * 0.95, r * 0.6, -r * 1.2);
    this.camera.near = r / 50; this.camera.far = r * 20;
    this.camera.updateProjectionMatrix();
    this.controls.minDistance = r * 0.4;
    this.controls.maxDistance = r * 5;
    this.controls.update();
  }
}
