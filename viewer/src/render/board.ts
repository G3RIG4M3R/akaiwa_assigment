// Pure canvas rendering, kept free of React so it stays testable and fast.

import type { Annotation, Replay, ReplayBuilding, ReplayUnit } from '../episode/model';
import { CRATER, ICE, ORE, TEAM_PALETTES, TERRAIN_FILL, isDay } from '../episode/parse';
import {
  buildingTiles, entitySources, maskOutline, teamSources, unionMasks, visionMask,
} from './vision';

export const BOARD_PX = 1024;

/** Overlay inputs; all optional so the grid view can keep calling drawBoard
 *  with nothing but a replay and a step. */
export interface BoardOverlays {
  visionTeams?: readonly number[];
  visionMode?: 'outline' | 'fog';
  selected?: ReplayUnit | ReplayBuilding | null;
}

/** Deterministic per-tile noise in [0, 1). Shared with the 3D scene so a
 *  map's speckle, rocks and crystals land in the same places in both
 *  renderers.
 *
 *  The shifts must be unsigned: with an arithmetic `>>`, sign extension makes
 *  bit 31 of `h ^ (h >> 16)` always zero, so the result never exceeds 0.5 -
 *  which quietly turned the terrain speckle into a darken-only effect and
 *  pinned every hashed placement to one corner of its range. */
export function hash2(x: number, y: number): number {
  let h = (x * 374761393 + y * 668265263) | 0;
  h = ((h ^ (h >>> 13)) * 1274126177) | 0;
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}

export function buildTerrainLayer(replay: Replay): HTMLCanvasElement {
  const n = replay.params.map_size;
  const cv = document.createElement('canvas');
  cv.width = cv.height = BOARD_PX;
  const ts = cv.width / n;
  const ctx = cv.getContext('2d')!;
  for (let x = 0; x < n; x++) {
    for (let y = 0; y < n; y++) {
      const t = replay.terrain[x][y];
      ctx.fillStyle = TERRAIN_FILL[t];
      ctx.fillRect(x * ts, y * ts, ts, ts);
      const jitter = (hash2(x, y) - 0.5) * 0.14;
      ctx.fillStyle = jitter > 0
        ? `rgba(255,255,255,${jitter})` : `rgba(0,0,0,${-jitter})`;
      ctx.fillRect(x * ts, y * ts, ts, ts);
      if (t === CRATER) {
        ctx.fillStyle = 'rgba(0,0,0,0.45)';
        ctx.beginPath();
        ctx.arc((x + 0.5) * ts, (y + 0.5) * ts, ts * 0.33, 0, 7);
        ctx.fill();
      } else if (t === ORE) {
        ctx.fillStyle = '#d9a441';
        for (let i = 0; i < 3; i++) {
          ctx.fillRect(
            x * ts + hash2(x * 3 + i, y * 7 + i) * ts * 0.8 + ts * 0.1,
            y * ts + hash2(y * 5 + i, x + i) * ts * 0.8 + ts * 0.1,
            ts * 0.09, ts * 0.09);
        }
      } else if (t === ICE) {
        ctx.fillStyle = 'rgba(255,255,255,0.5)';
        ctx.fillRect(x * ts + ts * 0.15, y * ts + ts * 0.2, ts * 0.4, ts * 0.1);
        ctx.fillRect(x * ts + ts * 0.35, y * ts + ts * 0.55, ts * 0.4, ts * 0.1);
      }
    }
  }
  ctx.strokeStyle = 'rgba(0,0,0,0.18)';
  ctx.lineWidth = 1;
  for (let i = 0; i <= n; i++) {
    ctx.beginPath(); ctx.moveTo(i * ts, 0); ctx.lineTo(i * ts, cv.height); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(0, i * ts); ctx.lineTo(cv.width, i * ts); ctx.stroke();
  }
  return cv;
}

function drawAnnotations(
  ctx: CanvasRenderingContext2D, replay: Replay, step: number, ts: number,
  colors: string[],
): void {
  const acts = replay.actions?.[step];
  if (!acts) return;
  for (const [agent, action] of Object.entries(acts)) {
    const notes: Annotation[] = action?.annotations ?? [];
    if (!notes.length) continue;
    const color = colors[parseInt(agent.split('_')[1], 10)] ?? '#ffffff';
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = 2;
    for (const a of notes) {
      if (a.t === 'line') {
        ctx.beginPath();
        ctx.moveTo((a.x1! + 0.5) * ts, (a.y1! + 0.5) * ts);
        ctx.lineTo((a.x2! + 0.5) * ts, (a.y2! + 0.5) * ts);
        ctx.stroke();
        ctx.beginPath();
        ctx.arc((a.x2! + 0.5) * ts, (a.y2! + 0.5) * ts, 3, 0, 7);
        ctx.fill();
      } else if (a.t === 'circle') {
        ctx.beginPath();
        ctx.arc((a.x! + 0.5) * ts, (a.y! + 0.5) * ts, (a.r ?? 1) * ts, 0, 7);
        ctx.stroke();
      } else if (a.t === 'mark') {
        const cx = (a.x! + 0.5) * ts, cy = (a.y! + 0.5) * ts, s = ts * 0.3;
        ctx.beginPath();
        ctx.moveTo(cx - s, cy - s); ctx.lineTo(cx + s, cy + s);
        ctx.moveTo(cx - s, cy + s); ctx.lineTo(cx + s, cy - s);
        ctx.stroke();
      } else if (a.t === 'text' && a.s) {
        ctx.font = `600 13px system-ui`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.strokeStyle = 'rgba(0,0,0,0.8)';
        ctx.lineWidth = 3;
        ctx.strokeText(a.s, (a.x! + 0.5) * ts, (a.y! + 0.5) * ts);
        ctx.fillText(a.s, (a.x! + 0.5) * ts, (a.y! + 0.5) * ts);
        ctx.strokeStyle = color;
        ctx.lineWidth = 2;
      }
    }
  }
}

function strokeOutline(
  ctx: CanvasRenderingContext2D, mask: Uint8Array, n: number, ts: number,
): void {
  ctx.beginPath();
  for (const e of maskOutline(mask, n)) {
    ctx.moveTo(e.x1 * ts, e.y1 * ts);
    ctx.lineTo(e.x2 * ts, e.y2 * ts);
  }
  ctx.stroke();
}

function fillMask(
  ctx: CanvasRenderingContext2D, mask: Uint8Array, n: number, ts: number,
  wanted: 0 | 1,
): void {
  for (let x = 0; x < n; x++)
    for (let y = 0; y < n; y++)
      if (mask[x * n + y] === wanted) ctx.fillRect(x * ts, y * ts, ts, ts);
}

/** The ring drawn around whatever the user clicked. */
function strokeSelectionRing(
  ctx: CanvasRenderingContext2D, entity: ReplayUnit | ReplayBuilding,
  ts: number, color: string,
): void {
  const span = 'uid' in entity ? 1 : entity.btype === 0 ? 2 : 1;
  const x = entity.x * ts - 2, y = entity.y * ts - 2, w = span * ts + 4;
  ctx.strokeStyle = '#ffffff';
  ctx.lineWidth = 3;
  ctx.strokeRect(x, y, w, w);
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.5;
  ctx.strokeRect(x, y, w, w);
}

export function drawBoard(
  ctx: CanvasRenderingContext2D,
  terrainLayer: HTMLCanvasElement,
  replay: Replay,
  step: number,
  hoverTile: [number, number] | null,
  showAnnotations = true,
  colors: string[] = TEAM_PALETTES.dark,
  overlays: BoardOverlays = {},
): void {
  const snap = replay.states[step];
  const n = replay.params.map_size;
  const ts = BOARD_PX / n;
  ctx.drawImage(terrainLayer, 0, 0);

  const { visionTeams = [], visionMode = 'outline', selected = null } = overlays;
  const masks = visionTeams.map(
    t => visionMask(replay, snap, teamSources(snap, t)));
  // in fog mode the shown teams' union is the *only* thing on screen: tiles
  // outside it go dark and the pieces standing on them are not drawn at all,
  // which is precisely the observation the engine handed those agents
  const fog = visionMode === 'fog' && masks.length
    ? unionMasks(masks, n) : null;
  const selMask = selected
    ? visionMask(replay, snap, entitySources(selected)) : null;

  // region tints sit under the pieces so pieces stay legible
  if (!fog) {
    masks.forEach((mask, i) => {
      ctx.fillStyle = colors[visionTeams[i]] + '20';
      fillMask(ctx, mask, n, ts, 1);
    });
  } else {
    ctx.fillStyle = 'rgba(6, 4, 3, 0.86)';
    fillMask(ctx, fog, n, ts, 0);
  }
  if (selMask && selected) {
    ctx.fillStyle = colors[selected.team] + '2e';
    fillMask(ctx, selMask, n, ts, 1);
  }

  for (const b of snap.buildings) {
    if (fog && !buildingTiles(b).some(t => fog[t.x * n + t.y])) continue;
    const c = colors[b.team];
    const span = b.btype === 0 ? 2 : 1;
    const px = b.x * ts, py = b.y * ts, w = span * ts;
    ctx.fillStyle = c + '55';
    ctx.fillRect(px + 1, py + 1, w - 2, w - 2);
    ctx.strokeStyle = c;
    ctx.lineWidth = 2;
    ctx.strokeRect(px + 1.5, py + 1.5, w - 3, w - 3);
    ctx.fillStyle = '#ffffff';
    ctx.font = `600 ${ts * 0.55 * span}px system-ui`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('HSGA'[b.btype], px + w / 2, py + w / 2 + 1);
  }

  for (const u of snap.units) {
    if (fog && !fog[u.x * n + u.y]) continue;
    const cx = (u.x + 0.5) * ts, cy = (u.y + 0.5) * ts;
    ctx.beginPath();
    ctx.arc(cx, cy, ts * 0.31, 0, 7);
    ctx.fillStyle = colors[u.team];
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = '#0d0d0d';
    ctx.stroke();
    const cargo = (u.ice + u.ore) / replay.params.rover_cargo;
    if (cargo > 0) {
      ctx.beginPath();
      ctx.arc(cx, cy, ts * 0.31 + 2.5, -Math.PI / 2, -Math.PI / 2 + cargo * 2 * Math.PI);
      ctx.lineWidth = 2.5;
      ctx.strokeStyle = '#ffffff';
      ctx.stroke();
    }
  }

  // boundaries go last so nothing paints over them
  ctx.lineJoin = 'round';
  masks.forEach((mask, i) => {
    ctx.strokeStyle = colors[visionTeams[i]];
    ctx.lineWidth = 2.5;
    strokeOutline(ctx, mask, n, ts);
  });
  if (selMask && selected) {
    ctx.save();
    ctx.setLineDash([7, 5]);
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 2;
    strokeOutline(ctx, selMask, n, ts);
    ctx.restore();
    strokeSelectionRing(ctx, selected, ts, colors[selected.team]);
  }

  if (showAnnotations) drawAnnotations(ctx, replay, step, ts, colors);

  if (!isDay(snap.step, replay.params)) {
    ctx.fillStyle = 'rgba(10, 10, 40, 0.28)';
    ctx.fillRect(0, 0, BOARD_PX, BOARD_PX);
  }
  if (snap.storm_active) {
    ctx.fillStyle = 'rgba(201, 133, 0, 0.26)';
    ctx.fillRect(0, 0, BOARD_PX, BOARD_PX);
    // ochre haze pooling toward the edges, so a storm is obvious at a glance
    const haze = ctx.createRadialGradient(
      BOARD_PX / 2, BOARD_PX / 2, BOARD_PX * 0.28,
      BOARD_PX / 2, BOARD_PX / 2, BOARD_PX * 0.72);
    haze.addColorStop(0, 'rgba(168, 106, 28, 0)');
    haze.addColorStop(1, 'rgba(168, 106, 28, 0.42)');
    ctx.fillStyle = haze;
    ctx.fillRect(0, 0, BOARD_PX, BOARD_PX);
  }
  if (hoverTile) {
    const [hx, hy] = hoverTile;
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 2;
    ctx.strokeRect(hx * ts + 1, hy * ts + 1, ts - 2, ts - 2);
  }
}
