// Fog-of-war reconstruction. A faithful port of AkaiwaEnv._vision() (env.py):
// every rover and every building tile projects a Chebyshev falloff kernel,
// contributions stack linearly and wrap around the torus, dust tiles and
// active storms subtract, and a tile is observed when the total is positive.
// Keeping the two in lockstep is the whole point - what the overlay draws is
// exactly the mask the agent was handed that step.

import type { Replay, ReplayBuilding, ReplayUnit, Snapshot } from '../episode/model';
import { DUST } from '../episode/parse';

export interface Source { x: number; y: number }

/** Tiles a building occupies; habitats are 2x2, everything else 1x1. */
export function buildingTiles(b: ReplayBuilding): Source[] {
  if (b.btype !== 0) return [{ x: b.x, y: b.y }];
  return [
    { x: b.x, y: b.y }, { x: b.x + 1, y: b.y },
    { x: b.x, y: b.y + 1 }, { x: b.x + 1, y: b.y + 1 },
  ];
}

/** Every vision source a team owns at this step. */
export function teamSources(snap: Snapshot, team: number): Source[] {
  const out: Source[] = [];
  for (const u of snap.units) if (u.team === team) out.push({ x: u.x, y: u.y });
  for (const b of snap.buildings) if (b.team === team) out.push(...buildingTiles(b));
  return out;
}

/** Sources belonging to a single unit or building, for the selection overlay. */
export function entitySources(e: ReplayUnit | ReplayBuilding): Source[] {
  return 'uid' in e ? [{ x: e.x, y: e.y }] : buildingTiles(e);
}

/**
 * Boolean visibility mask, indexed `[x * n + y]` to match `terrain[x][y]`.
 * `sources` is any set of sensor origins - a whole team's, or one unit's.
 */
export function visionMask(
  replay: Replay, snap: Snapshot, sources: readonly Source[],
): Uint8Array {
  const n = replay.params.map_size;
  const r = replay.params.sensor_range;
  const reduction = replay.params.dust_vision_reduction;
  const power = new Int32Array(n * n);

  for (const { x: sx, y: sy } of sources) {
    for (let dx = -r; dx <= r; dx++) {
      const px = (((sx + dx) % n) + n) % n;
      const ax = Math.abs(dx);
      for (let dy = -r; dy <= r; dy++) {
        const py = (((sy + dy) % n) + n) % n;
        power[px * n + py] += 1 + r - Math.max(ax, Math.abs(dy));
      }
    }
    power[sx * n + sy] += 10; // a sensor always sees the tile it stands on
  }

  const stormPenalty = snap.storm_active ? reduction : 0;
  const mask = new Uint8Array(n * n);
  for (let x = 0; x < n; x++) {
    for (let y = 0; y < n; y++) {
      const i = x * n + y;
      const dust = replay.terrain[x][y] === DUST ? reduction : 0;
      mask[i] = power[i] - dust - stormPenalty > 0 ? 1 : 0;
    }
  }
  return mask;
}

/** OR of several masks, for "dim everything no selected team can see". */
export function unionMasks(masks: readonly Uint8Array[], n: number): Uint8Array {
  const out = new Uint8Array(n * n);
  for (const m of masks) for (let i = 0; i < out.length; i++) out[i] |= m[i];
  return out;
}

export interface Edge { x1: number; y1: number; x2: number; y2: number }

/**
 * Boundary of a mask in tile-corner coordinates: every edge with a visible
 * tile on one side and nothing on the other. Off-map counts as unseen, so a
 * region that wraps the torus is outlined on both sides of the seam.
 */
export function maskOutline(mask: Uint8Array, n: number): Edge[] {
  const at = (x: number, y: number) =>
    x < 0 || y < 0 || x >= n || y >= n ? 0 : mask[x * n + y];
  const edges: Edge[] = [];
  for (let x = 0; x < n; x++) {
    for (let y = 0; y < n; y++) {
      if (!mask[x * n + y]) continue;
      if (!at(x, y - 1)) edges.push({ x1: x, y1: y, x2: x + 1, y2: y });
      if (!at(x, y + 1)) edges.push({ x1: x, y1: y + 1, x2: x + 1, y2: y + 1 });
      if (!at(x - 1, y)) edges.push({ x1: x, y1: y, x2: x, y2: y + 1 });
      if (!at(x + 1, y)) edges.push({ x1: x + 1, y1: y, x2: x + 1, y2: y + 1 });
    }
  }
  return edges;
}

/** The unit or building occupying a tile, units first (they sit on top). */
export function entityAt(
  snap: Snapshot, x: number, y: number,
): ReplayUnit | ReplayBuilding | null {
  const unit = snap.units.find(u => u.x === x && u.y === y);
  if (unit) return unit;
  const building = snap.buildings.find(
    b => buildingTiles(b).some(t => t.x === x && t.y === y));
  return building ?? null;
}

export type Selection = { kind: 'unit'; id: number } | { kind: 'building'; id: number };

export function selectionOf(e: ReplayUnit | ReplayBuilding): Selection {
  return 'uid' in e ? { kind: 'unit', id: e.uid } : { kind: 'building', id: e.bid };
}

/** Resolve a selection against a snapshot; null once the entity is destroyed. */
export function resolveSelection(
  snap: Snapshot, sel: Selection | null,
): ReplayUnit | ReplayBuilding | null {
  if (!sel) return null;
  return sel.kind === 'unit'
    ? snap.units.find(u => u.uid === sel.id) ?? null
    : snap.buildings.find(b => b.bid === sel.id) ?? null;
}
