// Pure canvas rendering, kept free of React so it stays testable and fast.

import type { Annotation, Replay } from '../episode/model';
import { CRATER, ICE, ORE, TEAM_PALETTES, TERRAIN_FILL, isDay } from '../episode/parse';

export const BOARD_PX = 1024;

function hash2(x: number, y: number): number {
  let h = (x * 374761393 + y * 668265263) | 0;
  h = ((h ^ (h >> 13)) * 1274126177) | 0;
  return ((h ^ (h >> 16)) >>> 0) / 4294967295;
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

export function drawBoard(
  ctx: CanvasRenderingContext2D,
  terrainLayer: HTMLCanvasElement,
  replay: Replay,
  step: number,
  hoverTile: [number, number] | null,
  showAnnotations = true,
  colors: string[] = TEAM_PALETTES.dark,
): void {
  const snap = replay.states[step];
  const n = replay.params.map_size;
  const ts = BOARD_PX / n;
  ctx.drawImage(terrainLayer, 0, 0);

  for (const b of snap.buildings) {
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

  if (showAnnotations) drawAnnotations(ctx, replay, step, ts, colors);

  if (!isDay(snap.step, replay.params)) {
    ctx.fillStyle = 'rgba(10, 10, 40, 0.28)';
    ctx.fillRect(0, 0, BOARD_PX, BOARD_PX);
  }
  if (snap.storm_active) {
    ctx.fillStyle = 'rgba(201, 133, 0, 0.16)';
    ctx.fillRect(0, 0, BOARD_PX, BOARD_PX);
  }
  if (hoverTile) {
    const [hx, hy] = hoverTile;
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 2;
    ctx.strokeRect(hx * ts + 1, hy * ts + 1, ts - 2, ts - 2);
  }
}
