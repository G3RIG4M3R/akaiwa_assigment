import { Eye, Moon, Wind, X } from 'lucide-react';
import { Suspense, lazy, useEffect, useMemo, useRef } from 'react';

import { BTYPE_NAMES, TEAM_PALETTES, isDay, victoryType } from '../episode/parse';
import { BOARD_PX, buildTerrainLayer, drawBoard } from '../render/board';
import { entityAt, resolveSelection, selectionOf } from '../render/vision';
import { useStore } from '../store';

// three.js and the whole scene builder live behind this boundary, so the 2D
// viewer never downloads them
const Board3D = lazy(() => import('./Board3D'));

/** Click a tile: select what is standing on it, or clear. Shared by both
 *  renderers so 2D and 3D selection behave identically. */
export function useTileClick() {
  const replay = useStore(s => s.replay)!;
  const step = useStore(s => s.step);
  const selected = useStore(s => s.selected);
  const setSelected = useStore(s => s.setSelected);
  const snap = replay.states[step];

  return (tile: [number, number] | null) => {
    const hit = tile && entityAt(snap, tile[0], tile[1]);
    if (!hit) return setSelected(null);
    const next = selectionOf(hit);
    // clicking the same thing again toggles its vision cone back off
    setSelected(
      selected && selected.kind === next.kind && selected.id === next.id
        ? null : next);
  };
}

function Board2D() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const replay = useStore(s => s.replay)!;
  const step = useStore(s => s.step);
  const hoverTile = useStore(s => s.hoverTile);
  const setHover = useStore(s => s.setHover);
  const showAnnotations = useStore(s => s.showAnnotations);
  const visionTeams = useStore(s => s.visionTeams);
  const visionMode = useStore(s => s.visionMode);
  const selected = useStore(s => s.selected);
  const TEAM_COLORS = TEAM_PALETTES[useStore(s => s.theme)];
  const onTile = useTileClick();

  const terrainLayer = useMemo(() => buildTerrainLayer(replay), [replay]);
  const entity = resolveSelection(replay.states[step], selected);

  useEffect(() => {
    const ctx = canvasRef.current?.getContext('2d');
    if (ctx) drawBoard(ctx, terrainLayer, replay, step, hoverTile,
                       showAnnotations, TEAM_COLORS,
                       { visionTeams, visionMode, selected: entity });
  }, [terrainLayer, replay, step, hoverTile, showAnnotations, TEAM_COLORS,
      visionTeams, visionMode, entity]);

  const tileAt = (ev: React.MouseEvent): [number, number] | null => {
    const rect = canvasRef.current!.getBoundingClientRect();
    const n = replay.params.map_size;
    const x = Math.floor(((ev.clientX - rect.left) / rect.width) * n);
    const y = Math.floor(((ev.clientY - rect.top) / rect.height) * n);
    return x >= 0 && y >= 0 && x < n && y < n ? [x, y] : null;
  };

  return (
    <canvas
      id="board"
      ref={canvasRef}
      width={BOARD_PX}
      height={BOARD_PX}
      onMouseMove={ev => setHover(tileAt(ev))}
      onMouseLeave={() => setHover(null)}
      onClick={ev => onTile(tileAt(ev))}
    />
  );
}

export function Board() {
  const replay = useStore(s => s.replay)!;
  const step = useStore(s => s.step);
  const names = useStore(s => s.names);
  const selected = useStore(s => s.selected);
  const setSelected = useStore(s => s.setSelected);
  const render3d = useStore(s => s.render3d);
  const TEAM_COLORS = TEAM_PALETTES[useStore(s => s.theme)];

  const snap = replay.states[step];
  const entity = resolveSelection(snap, selected);
  const atEnd = step === replay.states.length - 1;
  const day = isDay(snap.step, replay.params);

  // Escape clears the selection, matching the badge's close button
  useEffect(() => {
    const onKey = (ev: KeyboardEvent) => {
      if (ev.key === 'Escape') setSelected(null);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [setSelected]);

  return (
    <div id="board-wrap" className={render3d ? 'is-3d' : undefined}>
      {render3d ? (
        <Suspense fallback={<div id="board-loading">building the rock...</div>}>
          <Board3D />
        </Suspense>
      ) : <Board2D />}

      <div id="board-badges">
        {!day && <span className="badge"><Moon size={12} /> night</span>}
        {snap.storm_active && (
          <span className="badge storm"><Wind size={12} /> dust storm</span>
        )}
        {entity && (
          <span className="badge selected"
            style={{ borderColor: TEAM_COLORS[entity.team] }}>
            <Eye size={12} />
            {names[entity.team]}{' '}
            {'uid' in entity ? `rover #${entity.slot}` : BTYPE_NAMES[entity.btype]}
            {' '}vision
            <button className="badge-x" title="clear selection (Esc)"
              onClick={() => setSelected(null)}>
              <X size={11} />
            </button>
          </span>
        )}
      </div>

      {atEnd && snap.done && (
        <div
          id="winner-banner"
          style={{ '--winner-color': snap.winner !== null ? TEAM_COLORS[snap.winner] : undefined } as React.CSSProperties}
        >
          {snap.winner === null
            ? 'Draw: everyone lost the red rock'
            : `${names[snap.winner]}: ${victoryType(snap, replay.params)}`}
        </div>
      )}
    </div>
  );
}
