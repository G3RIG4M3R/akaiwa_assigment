// Optional 3D board: the map as a floating chunk of Mars, in the spirit of
// the Lux S1 viewer. Everything three.js touches lives in this file (and its
// one React wrapper) so the default 2D viewer never downloads the library.
//
// Rovers, habitats, crystals and craters are CC0 glTF models from Kenney's
// Space Kit (see public/models/CREDITS.md), recolored per team at load. If
// they fail to fetch the scene falls back to primitives and still works.
//
// Coordinates: tile (x, y) sits at world (x - n/2 + 0.5, height, y - n/2 +
// 0.5), i.e. +X is board-right and +Z is board-down, matching the 2D canvas.

import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';

import type { Replay, ReplayBuilding, ReplayUnit, Snapshot } from '../episode/model';
import { CRATER, DUST, ICE, ORE, TEAM_PALETTES, TERRAIN_FILL, isDay } from '../episode/parse';
import type { Theme } from '../episode/parse';
import { hash2 } from './board';
import {
  buildingTiles, entitySources, maskOutline, teamSources, unionMasks, visionMask,
} from './vision';

/** Tile top heights, in world units. Craters sink, dust drifts up. */
function tileHeight(terrain: number): number {
  if (terrain === CRATER) return -0.22;
  if (terrain === DUST) return 0.05;
  return 0;
}

/** Backdrop for each condition. Night and storms own the whole canvas, not
 *  just the board - the sky is part of what the weather is doing. */
const SKY = {
  day: { dark: '#0d1417', light: '#a8ccd3' },
  night: { dark: '#05070f', light: '#121a30' },
  storm: { dark: '#5c3d15', light: '#8a5f24' },
};
const DUST_RGB = new THREE.Color('#dda44e');
// crust just under the tiles, then sunlit sand, then shadowed bedrock
const ROCK_BANDS = ['#4a3122', '#c2a074', '#8a6440', '#4a3526'].map(c => new THREE.Color(c));

export interface Scene3DOptions {
  onHover: (tile: [number, number] | null) => void;
  onClick: (tile: [number, number] | null) => void;
}

export interface FrameState {
  step: number;
  theme: Theme;
  visionTeams: readonly number[];
  visionMode: 'outline' | 'fog';
  selected: ReplayUnit | ReplayBuilding | null;
}

// ------------------------------------------------------------------- models

/** One glTF primitive. `tint` is how far its color is pulled toward the
 *  owning team's: the kit's orange trim goes all the way, the light hull most
 *  of the way, and dark detailing not at all. Whose rover is whose has to be
 *  readable at a glance, so a thin accent stripe is not enough. */
interface Part {
  geometry: THREE.BufferGeometry;
  material: THREE.Material;
  tint: number;
  base: THREE.Color;   // the kit color, tinted toward the team at render time
}
type Model = Part[];
type ModelKey =
  'rover' | 'habitat' | 'greenhouse' | 'atmo'
  | 'crystals' | 'boulder' | 'pebbles' | 'crater';

/** `fit` is the target footprint in tiles; models are scaled to it and stood
 *  on y = 0. `recolor` retints named kit materials to the terrain palette. */
const KIT: Record<ModelKey, {
  file: string; fit: number; recolor?: Record<string, string>;
}> = {
  rover: { file: 'rover.glb', fit: 0.62 },
  habitat: { file: 'hangar_roundA.glb', fit: 1.9 },
  greenhouse: { file: 'hangar_roundGlass.glb', fit: 1.0 },
  atmo: { file: 'chimney_detailed.glb', fit: 0.44 },
  crystals: {
    file: 'rock_crystals.glb', fit: 1.05,
    recolor: { crystal: '#bfe8f5', rock: '#6a5138', rockTrack: '#5a442e' },
  },
  boulder: {
    file: 'rock_largeA.glb', fit: 0.92,
    recolor: { rock: '#d9a441', rockTrack: '#a8762a' },
  },
  pebbles: {
    file: 'rocks_smallA.glb', fit: 1.0,
    recolor: { rock: '#8a6d4a', rockTrack: '#6f5637' },
  },
  crater: {
    file: 'crater.glb', fit: 1.05,
    recolor: { rock: '#3a2c22', rockDark: '#1d1510' },
  },
};

/** How far each of the kit's named materials is pulled toward the team color.
 *  Anything not listed keeps the color it shipped with. */
const TEAM_TINT: Record<string, number> = {
  metalRed: 1,        // the kit's orange trim
  metal: 0.8,         // the main light hull
  metalDark: 0.55,
  _defaultMat: 0.5,   // the round hangar's glazing
};

/** Flatten a loaded glTF into scaled, origin-centred parts. */
function bakeModel(root: THREE.Object3D, cfg: (typeof KIT)[ModelKey]): Model {
  root.updateMatrixWorld(true);
  const meshes: THREE.Mesh[] = [];
  root.traverse(o => { if ((o as THREE.Mesh).isMesh) meshes.push(o as THREE.Mesh); });

  const geos = meshes.map(m => m.geometry.clone().applyMatrix4(m.matrixWorld));
  const box = new THREE.Box3();
  for (const g of geos) {
    g.computeBoundingBox();
    box.union(g.boundingBox!);
  }
  const size = box.getSize(new THREE.Vector3());
  const s = cfg.fit / Math.max(size.x, size.z, 1e-6);
  const cx = (box.min.x + box.max.x) / 2, cz = (box.min.z + box.max.z) / 2;

  return geos.map((geometry, i) => {
    geometry.translate(-cx, -box.min.y, -cz).scale(s, s, s);
    const src = meshes[i].material as THREE.MeshStandardMaterial;
    const material = src.clone();
    material.roughness = Math.min(material.roughness ?? 1, 0.75);
    material.metalness = 0;
    if (cfg.recolor?.[src.name]) material.color.set(cfg.recolor[src.name]);
    const tint = TEAM_TINT[src.name] ?? 0;
    const base = material.color.clone();
    // instanceColor multiplies the material color, so tinted parts hand their
    // color over to the instance and start white
    if (tint > 0) material.color.set('#ffffff');
    return { geometry, material, tint, base };
  });
}

async function loadKit(): Promise<Record<ModelKey, Model> | null> {
  try {
    const loader = new GLTFLoader();
    const keys = Object.keys(KIT) as ModelKey[];
    const models = await Promise.all(keys.map(async k => {
      const url = new URL(`models/${KIT[k].file}`, document.baseURI).href;
      return bakeModel((await loader.loadAsync(url)).scene, KIT[k]);
    }));
    return Object.fromEntries(keys.map((k, i) => [k, models[i]])) as
      Record<ModelKey, Model>;
  } catch (err) {
    console.warn('akaiwa: 3D model kit unavailable, using primitives', err);
    return null;
  }
}

// --------------------------------------------------------------- primitives

function shellPart(geometry: THREE.BufferGeometry, color = '#efe7dc'): Part {
  return {
    geometry,
    material: new THREE.MeshStandardMaterial({ color, roughness: 0.75 }),
    tint: 0,
    base: new THREE.Color(color),
  };
}

function tintedPart(geometry: THREE.BufferGeometry, opts: {
  tint?: number; base?: string; opacity?: number; roughness?: number;
} = {}): Part {
  return {
    geometry,
    material: new THREE.MeshStandardMaterial({
      color: '#ffffff',
      roughness: opts.roughness ?? 0.6,
      transparent: opts.opacity !== undefined,
      opacity: opts.opacity ?? 1,
    }),
    tint: opts.tint ?? 1,
    base: new THREE.Color(opts.base ?? '#ffffff'),
  };
}

/** Solar arrays have no counterpart in the kit, so they stay hand-built: a
 *  mast and two tilted panels, which is unmistakable from any angle. */
function solarModel(): Model {
  const panel = (dx: number) => new THREE.BoxGeometry(0.72, 0.04, 0.3)
    .rotateX(-0.55).translate(0, 0.5 + dx * 0.07, dx * 0.34);
  return [
    shellPart(new THREE.BoxGeometry(0.36, 0.07, 0.36).translate(0, 0.035, 0), '#d8d2c8'),
    shellPart(new THREE.CylinderGeometry(0.05, 0.07, 0.44, 8).translate(0, 0.24, 0), '#b9b2a6'),
    // dark photovoltaic blue, pulled halfway to the owner's color
    tintedPart(mergeGeoms([panel(-1), panel(1)]),
               { tint: 0.5, base: '#22304e', roughness: 0.3 }),
  ];
}

/** Minimal stand-ins used only when the glTF kit cannot be fetched. */
function fallbackModel(key: ModelKey): Model {
  switch (key) {
    case 'rover':
      return [tintedPart(new THREE.CapsuleGeometry(0.28, 0.22, 4, 12)
        .rotateZ(Math.PI / 2).translate(0, 0.28, 0))];
    case 'habitat':
      return [
        shellPart(new THREE.BoxGeometry(1.55, 0.6, 1.55).translate(0, 0.3, 0)),
        tintedPart(new THREE.SphereGeometry(0.82, 20, 12, 0, Math.PI * 2, 0, Math.PI / 2)
          .translate(0, 0.6, 0)),
      ];
    case 'greenhouse':
      return [
        shellPart(new THREE.BoxGeometry(0.8, 0.14, 0.8).translate(0, 0.07, 0)),
        tintedPart(new THREE.CylinderGeometry(0.32, 0.32, 0.76, 14, 1, false, 0, Math.PI)
          .rotateZ(Math.PI / 2).translate(0, 0.14, 0), { opacity: 0.72 }),
      ];
    case 'atmo':
      return [
        shellPart(new THREE.CylinderGeometry(0.2, 0.28, 1.15, 12).translate(0, 0.57, 0)),
        tintedPart(new THREE.CylinderGeometry(0.3, 0.24, 0.22, 12).translate(0, 1.2, 0)),
      ];
    case 'crystals':
      return [shellPart(new THREE.ConeGeometry(0.15, 0.62, 5).translate(0, 0.31, 0), '#cfeaf3')];
    case 'boulder':
      return [shellPart(new THREE.DodecahedronGeometry(0.18).translate(0, 0.15, 0), '#d9a441')];
    case 'pebbles':
      return [shellPart(new THREE.DodecahedronGeometry(0.1).translate(0, 0.06, 0), '#8a6d4a')];
    case 'crater':
      return [shellPart(new THREE.TorusGeometry(0.3, 0.05, 5, 12)
        .rotateX(Math.PI / 2).translate(0, 0.03, 0), '#3a2c22')];
  }
}

function mergeGeoms(geos: THREE.BufferGeometry[]): THREE.BufferGeometry {
  // hand-rolled position/normal/uv concat, so we do not pull in another addon
  const out = new THREE.BufferGeometry();
  for (const name of ['position', 'normal', 'uv']) {
    const parts = geos.map(g => g.getAttribute(name)).filter(Boolean);
    if (parts.length !== geos.length) continue;
    const itemSize = parts[0].itemSize;
    const total = parts.reduce((a, p) => a + p.count, 0);
    const arr = new Float32Array(total * itemSize);
    let off = 0;
    for (const p of parts) {
      arr.set(p.array as Float32Array, off);
      off += p.count * itemSize;
    }
    out.setAttribute(name, new THREE.BufferAttribute(arr, itemSize));
  }
  return out;
}

// ------------------------------------------------------------------- storm

/**
 * Dust actually blowing across the board. Each streak is a short vertical
 * ribbon aligned with the wind, fading out toward its tail, drifting and
 * wrapping around the map. A flat ochre tint reads as "someone turned the
 * lights orange"; moving dust reads as weather.
 */
class DustStorm {
  readonly mesh: THREE.Mesh;
  private readonly pos: THREE.Float32BufferAttribute;
  private readonly streaks: {
    x: number; y: number; z: number; len: number; half: number; speed: number;
  }[] = [];
  private readonly limit: number;
  private readonly dir = new THREE.Vector3(1, 0, 0.32).normalize();

  constructor(n: number) {
    const count = 900;
    // well past the board on every side, so the dust fills the frame however
    // far the camera is pulled back rather than stopping at the map edge
    this.limit = n * 1.15;
    const alpha = new Float32Array(count * 6 * 4);
    const scale = n / 32;

    for (let i = 0; i < count; i++) {
      const r = (k: number) => hash2(i * 13 + k, i * 7 + k * 31);
      // biased toward the surface, where blowing dust actually lives, but
      // reaching high enough to blow across the sky too
      const lift = r(1) * r(2);
      this.streaks.push({
        x: (r(3) - 0.5) * this.limit * 2,
        y: -0.3 + lift * n * 0.7,
        z: (r(4) - 0.5) * this.limit * 2,
        len: (1.1 + r(5) * 3.4) * scale,
        half: (0.05 + r(6) * 0.16) * scale,
        speed: (6 + r(7) * 11) * scale,
      });
      const a = 0.14 + r(8) * 0.24;
      // per-vertex alpha: 0 at the tail, full at the head
      const set = (v: number, av: number) => {
        alpha.set([DUST_RGB.r, DUST_RGB.g, DUST_RGB.b, av], (i * 6 + v) * 4);
      };
      set(0, 0); set(1, a); set(2, a);
      set(3, 0); set(4, a); set(5, 0);
    }

    this.pos = new THREE.Float32BufferAttribute(new Float32Array(count * 6 * 3), 3);
    this.pos.setUsage(THREE.DynamicDrawUsage);
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', this.pos);
    geo.setAttribute('color', new THREE.Float32BufferAttribute(alpha, 4));
    this.mesh = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({
      vertexColors: true, transparent: true, depthWrite: false,
      side: THREE.DoubleSide,
    }));
    this.mesh.frustumCulled = false;
    this.mesh.visible = false;
    this.advance(0);
  }

  /** Drift every streak downwind by `dt` seconds and rewrite the quads. */
  advance(dt: number): void {
    const arr = this.pos.array as Float32Array;
    const d = this.dir, span = this.limit * 2;
    let o = 0;
    for (const s of this.streaks) {
      s.x += d.x * s.speed * dt;
      s.z += d.z * s.speed * dt;
      if (s.x > this.limit) s.x -= span;
      if (s.z > this.limit) s.z -= span;

      const hx = (d.x * s.len) / 2, hz = (d.z * s.len) / 2;
      const tx = s.x - hx, tz = s.z - hz;   // tail
      const nx = s.x + hx, nz = s.z + hz;   // head
      const lo = s.y - s.half, hi = s.y + s.half;
      const v = [
        tx, lo, tz, nx, lo, nz, nx, hi, nz,
        tx, lo, tz, nx, hi, nz, tx, hi, tz,
      ];
      arr.set(v, o);
      o += 18;
    }
    this.pos.needsUpdate = true;
  }

  dispose(): void {
    this.mesh.geometry.dispose();
    (this.mesh.material as THREE.Material).dispose();
  }
}

/**
 * Night sky as an inside-out sphere around the board. The map is a rock
 * floating in space, so stars belong on every side of it, not just overhead -
 * and the default camera looks *down* at the rock, which means an
 * overhead-only starfield is never on screen at all.
 *
 * Painted into a texture rather than instanced as points: gl_PointSize under
 * a couple of device pixels antialiases away to nothing on some drivers.
 */
function buildNightSky(n: number): THREE.Mesh {
  const w = 2048, h = 1024;
  const cv = document.createElement('canvas');
  cv.width = w; cv.height = h;
  const ctx = cv.getContext('2d')!;
  ctx.fillStyle = '#04060e';
  ctx.fillRect(0, 0, w, h);

  // The visible sky is roughly a tenth of the texture blown up ~5x, so a
  // star drawn at more than about a texel across arrives as a snowball.
  for (let i = 0; i < 3600; i++) {
    const u = hash2(i * 3 + 1, i * 5 + 2);
    const v = hash2(i * 7 + 3, i * 11 + 5);
    // density follows sin(latitude), so the poles do not clump
    if (hash2(i * 17, i * 23) > Math.sin(v * Math.PI) * 0.8 + 0.2) continue;
    const r = 0.28 + hash2(i, i * 13) ** 4 * 0.78;
    const a = 0.45 + hash2(i * 5, i * 3) * 0.55;
    const rgb = hash2(i * 9, i) > 0.85 ? '255, 224, 190' : '223, 234, 255';
    const cx = u * w, cy = v * h;
    const glow = ctx.createRadialGradient(cx, cy, 0, cx, cy, r * 1.7);
    glow.addColorStop(0, `rgba(${rgb}, ${a})`);
    glow.addColorStop(0.5, `rgba(${rgb}, ${a * 0.3})`);
    glow.addColorStop(1, `rgba(${rgb}, 0)`);
    ctx.fillStyle = glow;
    ctx.beginPath();
    ctx.arc(cx, cy, r * 1.7, 0, 7);
    ctx.fill();
  }

  const tex = new THREE.CanvasTexture(cv);
  tex.colorSpace = THREE.SRGBColorSpace;
  const dome = new THREE.Mesh(
    new THREE.SphereGeometry(n * 5, 40, 24),
    new THREE.MeshBasicMaterial({
      map: tex, side: THREE.BackSide, depthWrite: false, fog: false }));
  dome.frustumCulled = false;
  dome.renderOrder = -1;
  dome.visible = false;
  return dome;
}

// ------------------------------------------------------------------- pools

/** A model instanced across the board: one InstancedMesh per part, all
 *  sharing the same transforms, with team color applied to accent parts. */
class ModelPool {
  readonly meshes: THREE.InstancedMesh[];
  private n = 0;
  private readonly dummy = new THREE.Object3D();
  private readonly scratch = new THREE.Color();

  constructor(private readonly parts: Model, capacity: number) {
    const cap = Math.max(1, capacity);
    this.meshes = parts.map(p => {
      const mesh = new THREE.InstancedMesh(p.geometry, p.material, cap);
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      mesh.frustumCulled = false;
      if (p.tint > 0) {
        mesh.instanceColor = new THREE.InstancedBufferAttribute(
          new Float32Array(cap * 3), 3);
      }
      mesh.count = 0;
      return mesh;
    });
  }

  reset(): void { this.n = 0; }

  add(x: number, y: number, z: number, scale = 1, color?: THREE.Color,
      rotY = 0): void {
    if (this.n >= (this.meshes[0]?.instanceMatrix.count ?? 0)) return;
    const d = this.dummy;
    d.position.set(x, y, z);
    d.rotation.set(0, rotY, 0);
    d.scale.setScalar(scale);
    d.updateMatrix();
    this.meshes.forEach((mesh, i) => {
      mesh.setMatrixAt(this.n, d.matrix);
      if (color && mesh.instanceColor) {
        mesh.setColorAt(this.n,
          this.scratch.copy(this.parts[i].base).lerp(color, this.parts[i].tint));
      }
    });
    this.n++;
  }

  commit(): void {
    for (const mesh of this.meshes) {
      mesh.count = this.n;
      mesh.instanceMatrix.needsUpdate = true;
      if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    }
  }

  dispose(): void {
    for (const mesh of this.meshes) {
      mesh.geometry.dispose();
      (mesh.material as THREE.Material).dispose();
      mesh.dispose();
    }
  }
}

/** Peak simultaneous entity counts, so every pool is allocated exactly once. */
function capacities(replay: Replay): { units: number; buildings: number[] } {
  let units = 1;
  const buildings = [1, 1, 1, 1];
  for (const snap of replay.states) {
    units = Math.max(units, snap.units.length);
    const per = [0, 0, 0, 0];
    for (const b of snap.buildings) per[b.btype]++;
    for (let i = 0; i < 4; i++) buildings[i] = Math.max(buildings[i], per[i]);
  }
  return { units, buildings };
}

// -------------------------------------------------------------------- scene

export class Scene3D {
  /** Fetches the model kit, then builds the scene. Never rejects: a failed
   *  fetch just means the primitive fallbacks are used. */
  static async create(
    canvas: HTMLCanvasElement, replay: Replay, opts: Scene3DOptions,
  ): Promise<Scene3D> {
    return new Scene3D(canvas, replay, opts, await loadKit());
  }

  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene = new THREE.Scene();
  private readonly camera: THREE.PerspectiveCamera;
  private readonly controls: OrbitControls;
  private readonly sun: THREE.DirectionalLight;
  private readonly sky: THREE.HemisphereLight;
  private readonly ambient: THREE.AmbientLight;

  private readonly terrainMesh: THREE.Mesh;
  private readonly dynamic = new THREE.Group();   // rebuilt geometry per step
  private readonly hoverBox: THREE.LineSegments;
  private readonly unitPool: ModelPool;
  private readonly cargoPool: ModelPool;
  private readonly buildingPools: ModelPool[];
  private readonly scenery: { pool: ModelPool; props: Prop[] }[];
  private sceneryFogged = true;   // forces the first placement pass
  private readonly storm: DustStorm;
  private readonly nightSky: THREE.Mesh;
  private readonly haze = new THREE.Fog('#9a6a2a', 1, 2);
  /** Where the lighting is headed; `stepLighting` walks the scene toward it. */
  private readonly target = {
    sunPos: new THREE.Vector3(), sunColor: new THREE.Color('#fff3e0'),
    sunIntensity: 2.1, skyColor: new THREE.Color('#9fc9d6'), skyIntensity: 0.9,
    ambient: 0.25, background: new THREE.Color(SKY.day.dark),
    night: 0, storm: 0,
  };
  private night = 0;
  private stormAmount = 0;
  private settled = false;   // first frame snaps instead of fading in
  private tween: {
    fromPos: THREE.Vector3; toPos: THREE.Vector3;
    fromTarget: THREE.Vector3; toTarget: THREE.Vector3;
    t: number; duration: number;
  } | null = null;
  private lastTick = 0;

  private readonly n: number;
  private raf = 0;
  private dirty = true;
  private readonly ray = new THREE.Raycaster();
  private readonly ndc = new THREE.Vector2();
  private disposed = false;

  private constructor(
    private readonly canvas: HTMLCanvasElement,
    private readonly replay: Replay,
    private readonly opts: Scene3DOptions,
    kit: Record<ModelKey, Model> | null,
  ) {
    this.n = replay.params.map_size;
    const n = this.n;
    const model = (k: ModelKey): Model => kit?.[k] ?? fallbackModel(k);

    // preserveDrawingBuffer keeps captureStream() (the record button) working
    // even though we only redraw when something actually changed
    this.renderer = new THREE.WebGLRenderer({
      canvas, antialias: true, preserveDrawingBuffer: true });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;

    // a narrow field of view keeps the board close to isometric, so tiles far
    // from the centre are not sheared out of shape
    this.camera = new THREE.PerspectiveCamera(30, 1, 0.5, 800);

    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.minDistance = n * 0.25;
    this.controls.maxDistance = n * 4;
    this.controls.maxPolarAngle = 1.45;   // stay above the horizon
    this.controls.addEventListener('change', () => { this.dirty = true; });
    // grabbing the mouse mid-glide should hand control straight back
    this.controls.addEventListener('start', () => { this.tween = null; });
    this.resetCamera(false);

    this.sky = new THREE.HemisphereLight(0xffffff, 0x6b4c31, 0.9);
    this.ambient = new THREE.AmbientLight(0xffffff, 0.25);
    this.sun = new THREE.DirectionalLight(0xffffff, 2.1);
    this.sun.castShadow = true;
    this.sun.shadow.mapSize.set(2048, 2048);
    const cam = this.sun.shadow.camera;
    cam.left = -n * 0.8; cam.right = n * 0.8;
    cam.top = n * 0.8; cam.bottom = -n * 0.8;
    cam.near = 1; cam.far = n * 4;
    this.sun.shadow.bias = -0.0008;
    this.scene.add(this.sky, this.ambient, this.sun, this.sun.target);

    this.scene.add(buildRock(n));
    this.terrainMesh = buildTerrain(replay);
    this.scene.add(this.terrainMesh);
    this.scene.add(buildGrid(replay));

    const caps = capacities(replay);
    this.unitPool = new ModelPool(model('rover'), caps.units);
    this.cargoPool = new ModelPool(
      [shellPart(new THREE.SphereGeometry(0.11, 8, 6), '#f4f1ec')], caps.units);
    this.buildingPools = [
      new ModelPool(model('habitat'), caps.buildings[0]),
      new ModelPool(solarModel(), caps.buildings[1]),
      new ModelPool(model('greenhouse'), caps.buildings[2]),
      new ModelPool(model('atmo'), caps.buildings[3]),
    ];
    this.scenery = buildScenery(replay, model);
    this.placeScenery(null);
    for (const p of this.allPools()) for (const m of p.meshes) this.scene.add(m);

    this.storm = new DustStorm(n);
    this.nightSky = buildNightSky(n);
    this.scene.background = new THREE.Color(SKY.day.dark);
    this.scene.add(this.storm.mesh, this.nightSky);
    (this.storm.mesh.material as THREE.MeshBasicMaterial).opacity = 0;
    const domeMat = this.nightSky.material as THREE.MeshBasicMaterial;
    domeMat.transparent = true;
    domeMat.opacity = 0;

    this.hoverBox = new THREE.LineSegments(
      tileOutlineGeometry(),
      new THREE.LineBasicMaterial({ color: '#ffffff', transparent: true, opacity: 0.9 }));
    this.hoverBox.visible = false;
    this.scene.add(this.hoverBox);
    this.scene.add(this.dynamic);

    canvas.addEventListener('pointermove', this.onPointerMove);
    canvas.addEventListener('pointerleave', this.onPointerLeave);
    canvas.addEventListener('pointerdown', this.onPointerDown);
    canvas.addEventListener('pointerup', this.onPointerUp);

    this.loop();
  }

  private allPools(): ModelPool[] {
    return [this.unitPool, this.cargoPool, ...this.buildingPools,
            ...this.scenery.map(s => s.pool)];
  }

  /** Re-place the static props, dropping any that fog hides. Skipped entirely
   *  while fog stays off, which is the common case. */
  private placeScenery(fog: Uint8Array | null): void {
    if (!fog && !this.sceneryFogged) return;
    this.sceneryFogged = !!fog;
    for (const { pool, props } of this.scenery) {
      pool.reset();
      for (const p of props) {
        if (fog && !fog[p.tile]) continue;
        pool.add(p.x, p.y, p.z, p.scale, undefined, p.rot);
      }
      pool.commit();
    }
  }

  // ------------------------------------------------------------- interaction

  private downAt: { x: number; y: number } | null = null;

  private tileFromEvent(ev: PointerEvent): [number, number] | null {
    const rect = this.canvas.getBoundingClientRect();
    this.ndc.set(
      ((ev.clientX - rect.left) / rect.width) * 2 - 1,
      -((ev.clientY - rect.top) / rect.height) * 2 + 1);
    this.ray.setFromCamera(this.ndc, this.camera);
    const hit = this.ray.intersectObject(this.terrainMesh, false)[0];
    if (!hit) return null;
    const x = Math.floor(hit.point.x + this.n / 2);
    const y = Math.floor(hit.point.z + this.n / 2);
    return x >= 0 && y >= 0 && x < this.n && y < this.n ? [x, y] : null;
  }

  private onPointerMove = (ev: PointerEvent) => {
    const tile = this.tileFromEvent(ev);
    this.opts.onHover(tile);
    this.showHover(tile);
  };

  private onPointerLeave = () => {
    this.opts.onHover(null);
    this.showHover(null);
  };

  // a click must not fire at the end of an orbit drag, so require the pointer
  // to have stayed put
  private onPointerDown = (ev: PointerEvent) => {
    this.downAt = { x: ev.clientX, y: ev.clientY };
  };

  private onPointerUp = (ev: PointerEvent) => {
    const d = this.downAt;
    this.downAt = null;
    if (!d || Math.hypot(ev.clientX - d.x, ev.clientY - d.y) > 4) return;
    if (ev.button !== 0) return;
    this.opts.onClick(this.tileFromEvent(ev));
  };

  private showHover(tile: [number, number] | null): void {
    this.hoverBox.visible = !!tile;
    if (tile) {
      const [x, y] = tile;
      this.hoverBox.position.set(
        x - this.n / 2 + 0.5,
        tileHeight(this.replay.terrain[x][y]) + 0.03,
        y - this.n / 2 + 0.5);
    }
    this.dirty = true;
  }

  // ------------------------------------------------------------------ update

  resize(): void {
    const w = this.canvas.clientWidth || 1, h = this.canvas.clientHeight || 1;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.dirty = true;
  }

  /** Corner-on three-quarter view, framed to include the rock's underside. */
  private homeView(): [THREE.Vector3, THREE.Vector3] {
    const n = this.n;
    return [new THREE.Vector3(n * 1.12, n * 1.36, n * 1.58),
            new THREE.Vector3(0, -n * 0.15, 0)];
  }

  /** Glides back to the home view. Jumping there loses all sense of where the
   *  camera came from, so the trip is eased over ~0.7s and any drag aborts it. */
  resetCamera(animate = true): void {
    const [pos, target] = this.homeView();
    if (!animate) {
      this.camera.position.copy(pos);
      this.controls.target.copy(target);
      this.controls.update();
      this.dirty = true;
      return;
    }
    this.tween = {
      fromPos: this.camera.position.clone(), toPos: pos,
      fromTarget: this.controls.target.clone(), toTarget: target,
      t: 0, duration: 0.7,
    };
  }

  private stepTween(dt: number): void {
    const tw = this.tween;
    if (!tw) return;
    tw.t = Math.min(1, tw.t + dt / tw.duration);
    const k = tw.t < 0.5
      ? 4 * tw.t ** 3
      : 1 - Math.pow(-2 * tw.t + 2, 3) / 2;   // ease in-out cubic
    this.camera.position.lerpVectors(tw.fromPos, tw.toPos, k);
    this.controls.target.lerpVectors(tw.fromTarget, tw.toTarget, k);
    this.controls.update();
    if (tw.t >= 1) this.tween = null;
    this.dirty = true;
  }

  setFrame(f: FrameState): void {
    const snap = this.replay.states[f.step];
    const colors = TEAM_PALETTES[f.theme];
    this.aimLighting(snap, f.theme);

    const n = this.n;
    const masks = f.visionTeams.map(
      t => visionMask(this.replay, snap, teamSources(snap, t)));
    const fog = f.visionMode === 'fog' && masks.length
      ? unionMasks(masks, n) : null;

    this.placeEntities(snap, colors, fog);
    this.placeScenery(fog);
    this.rebuildVision(snap, colors, f, masks, fog);
    this.dirty = true;
  }

  /** Where the lighting wants to be for this step. Nothing is applied here -
   *  dusk and a rising storm are gradual, so the renderer eases toward these
   *  instead of snapping, and a single scrubbed step still looks deliberate. */
  private aimLighting(snap: Snapshot, theme: Theme): void {
    const p = this.replay.params;
    const day = isDay(snap.step, p);
    const cycle = p.day_length + p.night_length;
    const phase = (snap.step % cycle) / (day ? p.day_length : cycle);
    // the sun swings across the sky through the day and hangs low at night
    const az = (day ? phase : 0.5) * Math.PI;
    const elev = day ? 0.35 + Math.sin(phase * Math.PI) * 0.9 : 1.1;
    const d = this.n * 1.4;
    const t = this.target;
    t.sunPos.set(
      Math.cos(az) * d, Math.sin(elev) * d * 0.9, Math.sin(az) * d * 0.6);

    if (day) {
      t.sunColor.set('#fff3e0');
      t.sunIntensity = 2.1;
      t.skyColor.set(theme === 'dark' ? '#9fc9d6' : '#ffffff');
      t.skyIntensity = 0.9;
      t.ambient = 0.25;
    } else {
      t.sunColor.set('#8fa8d8');
      t.sunIntensity = 0.5;
      t.skyColor.set('#5c6f96');
      t.skyIntensity = 0.35;
      t.ambient = 0.12;
    }

    // The backdrop belongs to the weather: night turns the whole canvas to
    // sky and stars, a storm fills it with ochre and blowing dust.
    t.night = day ? 0 : 1;
    t.storm = snap.storm_active ? 1 : 0;
    t.background.set(SKY[day ? 'day' : 'night'][theme]);
    if (snap.storm_active) {
      t.sunColor.set('#e0a04a');
      t.sunIntensity *= day ? 0.55 : 0.8;
      t.skyColor.set('#c99a5c');
      t.ambient += 0.1;
      t.background.set(SKY.storm[theme]);
      t.night = 0;   // the dust is what you see, not the stars
    }
  }

  /** Ease every light toward its target. Exponential smoothing, so the rate
   *  is frame-rate independent and never overshoots. */
  private stepLighting(dt: number): void {
    const k = this.settled ? 1 - Math.exp(-dt / 0.4) : 1;
    this.settled = true;
    const t = this.target;
    const bg = this.scene.background as THREE.Color;

    this.sun.position.lerp(t.sunPos, k);
    this.sun.color.lerp(t.sunColor, k);
    this.sun.intensity += (t.sunIntensity - this.sun.intensity) * k;
    this.sky.color.lerp(t.skyColor, k);
    this.sky.intensity += (t.skyIntensity - this.sky.intensity) * k;
    this.ambient.intensity += (t.ambient - this.ambient.intensity) * k;
    bg.lerp(t.background, k);

    this.night += (t.night - this.night) * k;
    this.stormAmount += (t.storm - this.stormAmount) * k;

    const domeMat = this.nightSky.material as THREE.MeshBasicMaterial;
    domeMat.opacity = this.night;
    this.nightSky.visible = this.night > 0.01;

    const dustMat = this.storm.mesh.material as THREE.MeshBasicMaterial;
    dustMat.opacity = this.stormAmount;
    this.storm.mesh.visible = this.stormAmount > 0.01;

    if (this.stormAmount > 0.01) {
      this.haze.color.set('#9a6a2a');
      this.haze.near = this.n * (6 - 4.4 * this.stormAmount);
      this.haze.far = this.n * (13 - 8.6 * this.stormAmount);
      this.scene.fog = this.haze;
    } else {
      this.scene.fog = null;
    }

    // keep rendering until everything has actually arrived
    const gap = Math.abs(t.sunIntensity - this.sun.intensity)
      + Math.abs(t.night - this.night) + Math.abs(t.storm - this.stormAmount)
      + this.sun.position.distanceTo(t.sunPos) / this.n;
    if (gap > 0.002) this.dirty = true;
  }

  private placeEntities(
    snap: Snapshot, colors: string[], fog: Uint8Array | null,
  ): void {
    const n = this.n, half = n / 2;
    this.unitPool.reset();
    this.cargoPool.reset();
    for (const p of this.buildingPools) p.reset();

    const tint = new THREE.Color();
    for (const b of snap.buildings) {
      if (fog && !buildingTiles(b).some(t => fog[t.x * n + t.y])) continue;
      const span = b.btype === 0 ? 2 : 1;
      const cx = b.x - half + span / 2;
      const cz = b.y - half + span / 2;
      const base = tileHeight(this.replay.terrain[b.x][b.y]);
      tint.set(colors[b.team]);
      // a quarter turn per building keeps identical models from looking
      // stamped, without ever hiding which tiles they cover
      const spin = Math.floor(hash2(b.x, b.y) * 4) * (Math.PI / 2);
      this.buildingPools[b.btype].add(cx, base, cz, 1, tint, spin);
    }

    for (const u of snap.units) {
      if (fog && !fog[u.x * n + u.y]) continue;
      const x = u.x - half + 0.5, z = u.y - half + 0.5;
      const base = tileHeight(this.replay.terrain[u.x][u.y]);
      tint.set(colors[u.team]);
      this.unitPool.add(x, base, z, 1, tint);
      if (u.ice + u.ore > 0) this.cargoPool.add(x, base + 0.42, z);
    }

    this.unitPool.commit();
    this.cargoPool.commit();
    for (const p of this.buildingPools) p.commit();
  }

  private rebuildVision(
    snap: Snapshot, colors: string[], f: FrameState,
    masks: Uint8Array[], fog: Uint8Array | null,
  ): void {
    for (const child of [...this.dynamic.children]) disposeDeep(child);
    this.dynamic.clear();

    if (fog) {
      this.dynamic.add(this.regionCarpet(fog, '#050403', 0.85, 0));
    }
    masks.forEach((mask, i) => {
      const color = colors[f.visionTeams[i]];
      if (!fog) this.dynamic.add(this.regionCarpet(mask, color, 0.16, 1));
      this.dynamic.add(this.visionFence(mask, color, 0.8, 0.42));
    });

    if (f.selected) {
      const mask = visionMask(this.replay, snap, entitySources(f.selected));
      this.dynamic.add(this.regionCarpet(mask, colors[f.selected.team], 0.24, 1));
      this.dynamic.add(this.visionFence(mask, '#ffffff', 1.15, 0.7));
      this.dynamic.add(this.selectionRing(f.selected, colors[f.selected.team]));
    }
  }

  /** Flat translucent quads over every tile matching `wanted`, skirts
   *  included - without them a crater's exposed side walls stay lit and poke
   *  bright L-shapes through the fog. */
  private regionCarpet(
    mask: Uint8Array, color: string, opacity: number, wanted: 0 | 1,
  ): THREE.Mesh {
    const n = this.n, half = n / 2;
    const pos: number[] = [];
    const heightAt = (x: number, y: number) =>
      x < 0 || y < 0 || x >= n || y >= n
        ? -0.3 : tileHeight(this.replay.terrain[x][y]);
    for (let x = 0; x < n; x++) {
      for (let y = 0; y < n; y++) {
        if (mask[x * n + y] !== wanted) continue;
        const h = tileHeight(this.replay.terrain[x][y]) + 0.02;
        const x0 = x - half, x1 = x0 + 1, z0 = y - half, z1 = z0 + 1;
        pos.push(x0, h, z0, x1, h, z1, x1, h, z0);
        pos.push(x0, h, z0, x0, h, z1, x1, h, z1);
        const sides: [number, number, number, number, number, number][] = [
          [x, y - 1, x0, z0, x1, z0], [x, y + 1, x1, z1, x0, z1],
          [x - 1, y, x0, z1, x0, z0], [x + 1, y, x1, z0, x1, z1],
        ];
        for (const [nx, ny, ax, az, bx, bz] of sides) {
          const nh = heightAt(nx, ny) + 0.02;
          if (nh >= h) continue;
          pos.push(ax, h, az, ax, nh, az, bx, nh, bz);
          pos.push(ax, h, az, bx, nh, bz, bx, h, bz);
        }
      }
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    geo.computeVertexNormals();
    return new THREE.Mesh(geo, new THREE.MeshBasicMaterial({
      color, transparent: true, opacity, depthWrite: false,
      side: THREE.DoubleSide,
    }));
  }

  /** A glowing wall standing on the boundary of a mask, fading out upward. */
  private visionFence(
    mask: Uint8Array, color: string, height: number, opacity: number,
  ): THREE.Mesh {
    const n = this.n, half = n / 2;
    const pos: number[] = [], col: number[] = [];
    const c = new THREE.Color(color);
    const push = (x: number, y: number, z: number, a: number) => {
      pos.push(x, y, z);
      col.push(c.r, c.g, c.b, a);
    };
    for (const e of maskOutline(mask, n)) {
      const x1 = e.x1 - half, z1 = e.y1 - half;
      const x2 = e.x2 - half, z2 = e.y2 - half;
      const b = 0.02, t = height;
      push(x1, b, z1, opacity); push(x2, b, z2, opacity); push(x2, t, z2, 0);
      push(x1, b, z1, opacity); push(x2, t, z2, 0); push(x1, t, z1, 0);
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    geo.setAttribute('color', new THREE.Float32BufferAttribute(col, 4));
    return new THREE.Mesh(geo, new THREE.MeshBasicMaterial({
      vertexColors: true, transparent: true, depthWrite: false,
      side: THREE.DoubleSide,
    }));
  }

  private selectionRing(
    e: ReplayUnit | ReplayBuilding, color: string,
  ): THREE.LineSegments {
    const span = 'uid' in e ? 1 : e.btype === 0 ? 2 : 1;
    const half = this.n / 2;
    const h = tileHeight(this.replay.terrain[e.x][e.y]) + 0.05;
    const x0 = e.x - half - 0.06, x1 = x0 + span + 0.12;
    const z0 = e.y - half - 0.06, z1 = z0 + span + 0.12;
    const pts = [
      x0, h, z0, x1, h, z0, x1, h, z0, x1, h, z1,
      x1, h, z1, x0, h, z1, x0, h, z1, x0, h, z0,
    ];
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3));
    return new THREE.LineSegments(geo, new THREE.LineBasicMaterial({ color }));
  }

  // -------------------------------------------------------------- main loop

  private loop = (now = performance.now()) => {
    if (this.disposed) return;
    this.raf = requestAnimationFrame(this.loop);
    // clamped so a backgrounded tab does not teleport the dust on return
    const dt = Math.min(0.05, (now - this.lastTick) / 1000 || 0);
    this.lastTick = now;

    this.stepTween(dt);
    this.stepLighting(dt);
    if (this.storm.mesh.visible) {
      this.storm.advance(dt);
      this.dirty = true;
    }
    if (this.controls.update()) this.dirty = true;
    if (!this.dirty) return;
    this.dirty = false;
    this.sun.target.position.set(0, 0, 0);
    this.sun.target.updateMatrixWorld();
    this.renderer.render(this.scene, this.camera);
  };

  dispose(): void {
    this.disposed = true;
    cancelAnimationFrame(this.raf);
    this.canvas.removeEventListener('pointermove', this.onPointerMove);
    this.canvas.removeEventListener('pointerleave', this.onPointerLeave);
    this.canvas.removeEventListener('pointerdown', this.onPointerDown);
    this.canvas.removeEventListener('pointerup', this.onPointerUp);
    this.controls.dispose();
    this.storm.dispose();
    (this.nightSky.material as THREE.MeshBasicMaterial).map?.dispose();
    for (const p of this.allPools()) p.dispose();
    this.scene.traverse(disposeObject);
    this.renderer.dispose();
  }
}

// ------------------------------------------------------------ scene building

function tileOutlineGeometry(): THREE.BufferGeometry {
  const a = 0.5;
  const p = [
    -a, 0, -a, a, 0, -a, a, 0, -a, a, 0, a,
    a, 0, a, -a, 0, a, -a, 0, a, -a, 0, -a,
  ];
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(p, 3));
  return geo;
}

/** The floating chunk of Mars the board sits on: the exact map square on top,
 *  a crust lip just below it, then jittered rings tapering to a ragged keel. */
function buildRock(n: number): THREE.Mesh {
  const half = n / 2;
  const perSide = 14;
  const corners: [number, number][] = [
    [-half, -half], [half, -half], [half, half], [-half, half]];
  const ring0: [number, number][] = [];
  for (let s = 0; s < 4; s++) {
    const [ax, az] = corners[s];
    const [bx, bz] = corners[(s + 1) % 4];
    for (let i = 0; i < perSide; i++) {
      const t = i / perSide;
      ring0.push([ax + (bx - ax) * t, az + (bz - az) * t]);
    }
  }
  const count = ring0.length;
  const levels = [
    { y: 0, scale: 1, jitter: 0 },              // exactly the map square
    { y: -n * 0.03, scale: 1, jitter: 0 },      // vertical crust wall
    { y: -n * 0.08, scale: 1.03, jitter: 0.02 },// overhanging lip
    { y: -n * 0.24, scale: 0.93, jitter: 0.055 },
    { y: -n * 0.42, scale: 0.76, jitter: 0.085 },
    { y: -n * 0.6, scale: 0.46, jitter: 0.075 },
  ];
  const rings = levels.map((lv, k) => ring0.map(([x, z], i) => {
    const j = 1 + (hash2(i * 7 + k * 131, k * 17) - 0.5) * 2 * lv.jitter;
    return [x * lv.scale * j, lv.y + (k > 2 ? (hash2(i, k) - 0.5) * n * 0.05 : 0),
            z * lv.scale * j] as [number, number, number];
  }));
  const bottom: [number, number, number] = [0, -n * 0.78, 0];

  // depth -> color: crust, sunlit sand, shadowed rock, dark keel
  const bandAt = (d: number): THREE.Color => {
    const t = Math.min(0.999, Math.max(0, d)) * (ROCK_BANDS.length - 1);
    const i = Math.floor(t);
    return ROCK_BANDS[i].clone().lerp(ROCK_BANDS[i + 1], t - i);
  };

  const pos: number[] = [], col: number[] = [];
  const push = (p: [number, number, number], depth: number, shade: number) => {
    pos.push(p[0], p[1], p[2]);
    const c = bandAt(depth).multiplyScalar(shade);
    col.push(c.r, c.g, c.b);
  };
  // the crust band is thin, so give it its own depth stop rather than an even
  // split across the rings
  const depths = [0, 0.12, 0.3, 0.55, 0.8, 1];
  for (let k = 0; k < rings.length - 1; k++) {
    for (let i = 0; i < count; i++) {
      const j = (i + 1) % count;
      const shade = 0.85 + hash2(i, k * 3) * 0.28;
      push(rings[k][i], depths[k], shade); push(rings[k][j], depths[k], shade);
      push(rings[k + 1][j], depths[k + 1], shade);
      push(rings[k][i], depths[k], shade);
      push(rings[k + 1][j], depths[k + 1], shade);
      push(rings[k + 1][i], depths[k + 1], shade);
    }
  }
  const last = rings[rings.length - 1];
  for (let i = 0; i < count; i++) {
    const j = (i + 1) % count;
    const shade = 0.6 + hash2(i, 99) * 0.25;
    push(last[i], 1, shade); push(last[j], 1, shade); push(bottom, 1, shade);
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geo.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
  geo.computeVertexNormals();
  const mesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({
    vertexColors: true, flatShading: true, roughness: 0.95,
  }));
  mesh.receiveShadow = true;
  return mesh;
}

/** Tile tops (with the same speckle the 2D board uses) plus the little walls
 *  that close the gaps where a crater sinks below its neighbours. */
function buildTerrain(replay: Replay): THREE.Mesh {
  const n = replay.params.map_size, half = n / 2;
  const pos: number[] = [], col: number[] = [];
  const c = new THREE.Color();
  const push = (x: number, y: number, z: number, shade: number) => {
    pos.push(x, y, z);
    col.push(c.r * shade, c.g * shade, c.b * shade);
  };
  const heightAt = (x: number, y: number) =>
    x < 0 || y < 0 || x >= n || y >= n ? -0.3 : tileHeight(replay.terrain[x][y]);

  for (let x = 0; x < n; x++) {
    for (let y = 0; y < n; y++) {
      const t = replay.terrain[x][y];
      c.set(TERRAIN_FILL[t]);
      const shade = 1 + (hash2(x, y) - 0.5) * 0.22;
      const h = tileHeight(t);
      const x0 = x - half, x1 = x0 + 1, z0 = y - half, z1 = z0 + 1;
      push(x0, h, z0, shade); push(x0, h, z1, shade); push(x1, h, z1, shade);
      push(x0, h, z0, shade); push(x1, h, z1, shade); push(x1, h, z0, shade);

      // drop a wall toward any lower neighbour so recesses look solid
      const sides: [number, number, number[], number[]][] = [
        [x, y - 1, [x0, z0], [x1, z0]],
        [x, y + 1, [x1, z1], [x0, z1]],
        [x - 1, y, [x0, z1], [x0, z0]],
        [x + 1, y, [x1, z0], [x1, z1]],
      ];
      for (const [nx, ny, a, b] of sides) {
        const nh = heightAt(nx, ny);
        if (nh >= h) continue;
        const w = shade * 0.7;
        push(a[0], h, a[1], w); push(a[0], nh, a[1], w); push(b[0], nh, b[1], w);
        push(a[0], h, a[1], w); push(b[0], nh, b[1], w); push(b[0], h, b[1], w);
      }
    }
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geo.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
  geo.computeVertexNormals();
  const mesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({
    vertexColors: true, roughness: 0.98, metalness: 0,
  }));
  mesh.receiveShadow = true;
  return mesh;
}

function buildGrid(replay: Replay): THREE.LineSegments {
  const n = replay.params.map_size, half = n / 2;
  const pos: number[] = [];
  for (let x = 0; x < n; x++) {
    for (let y = 0; y < n; y++) {
      const h = tileHeight(replay.terrain[x][y]) + 0.008;
      const x0 = x - half, x1 = x0 + 1, z0 = y - half, z1 = z0 + 1;
      pos.push(x0, h, z0, x1, h, z0, x1, h, z0, x1, h, z1,
               x1, h, z1, x0, h, z1, x0, h, z1, x0, h, z0);
    }
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  return new THREE.LineSegments(geo, new THREE.LineBasicMaterial({
    color: '#000000', transparent: true, opacity: 0.16 }));
}

/** One placed piece of scenery. The tile is kept so fog mode can drop the
 *  props standing on ground the shown teams cannot observe - the terrain
 *  there is masked for the agent, so its resources must not be on screen. */
interface Prop {
  x: number; y: number; z: number; scale: number; rot: number;
  tile: number;
}

/** Ice crystals, ore boulders, crater debris and dust drifts. Placement is
 *  hashed off the tile, so a map looks the same on every load. */
function buildScenery(
  replay: Replay, model: (k: ModelKey) => Model,
): { pool: ModelPool; props: Prop[] }[] {
  const n = replay.params.map_size, half = n / 2;
  const kinds: { terrain: number; key: ModelKey; per: number; spread: number }[] = [
    { terrain: ICE, key: 'crystals', per: 1, spread: 0.06 },
    { terrain: ORE, key: 'boulder', per: 2, spread: 0.22 },
    { terrain: CRATER, key: 'crater', per: 1, spread: 0.03 },
    { terrain: DUST, key: 'pebbles', per: 2, spread: 0.22 },
  ];

  return kinds.map(k => {
    const props: Prop[] = [];
    const h = tileHeight(k.terrain);
    for (let x = 0; x < n; x++) {
      for (let y = 0; y < n; y++) {
        if (replay.terrain[x][y] !== k.terrain) continue;
        for (let s = 0; s < k.per; s++) {
          const rx = hash2(x * 11 + s, y * 5 + s * 3) - 0.5;
          const rz = hash2(y * 13 + s * 7, x * 3 + s) - 0.5;
          props.push({
            x: x - half + 0.5 + rx * k.spread * 2,
            y: h,
            z: y - half + 0.5 + rz * k.spread * 2,
            scale: 0.82 + hash2(x + s, y - s) * (k.per > 1 ? 0.45 : 0.3),
            rot: hash2(x * 3 + s, y * 7) * Math.PI * 2,
            tile: x * n + y,
          });
        }
      }
    }
    const pool = new ModelPool(model(k.key), props.length);
    return { pool, props };
  });
}

// ---------------------------------------------------------------- teardown

function disposeObject(o: THREE.Object3D): void {
  const m = o as Partial<THREE.Mesh>;
  m.geometry?.dispose();
  const mat = m.material;
  if (Array.isArray(mat)) mat.forEach(x => x.dispose());
  else mat?.dispose();
}

function disposeDeep(o: THREE.Object3D): void {
  o.traverse(disposeObject);
  o.removeFromParent();
}
