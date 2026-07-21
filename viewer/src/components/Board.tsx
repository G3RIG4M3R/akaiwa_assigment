import { Moon, Wind } from 'lucide-react';
import { useEffect, useMemo, useRef } from 'react';

import { TEAM_PALETTES, isDay, victoryType } from '../episode/parse';
import { BOARD_PX, buildTerrainLayer, drawBoard } from '../render/board';
import { useStore } from '../store';

export function Board() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const replay = useStore(s => s.replay)!;
  const step = useStore(s => s.step);
  const hoverTile = useStore(s => s.hoverTile);
  const names = useStore(s => s.names);
  const setHover = useStore(s => s.setHover);
  const showAnnotations = useStore(s => s.showAnnotations);
  const TEAM_COLORS = TEAM_PALETTES[useStore(s => s.theme)];

  const terrainLayer = useMemo(() => buildTerrainLayer(replay), [replay]);

  useEffect(() => {
    const ctx = canvasRef.current?.getContext('2d');
    if (ctx) drawBoard(ctx, terrainLayer, replay, step, hoverTile,
                       showAnnotations, TEAM_COLORS);
  }, [terrainLayer, replay, step, hoverTile, showAnnotations, TEAM_COLORS]);

  const tileAt = (ev: React.MouseEvent): [number, number] | null => {
    const rect = canvasRef.current!.getBoundingClientRect();
    const n = replay.params.map_size;
    const x = Math.floor(((ev.clientX - rect.left) / rect.width) * n);
    const y = Math.floor(((ev.clientY - rect.top) / rect.height) * n);
    return x >= 0 && y >= 0 && x < n && y < n ? [x, y] : null;
  };

  const snap = replay.states[step];
  const atEnd = step === replay.states.length - 1;
  const day = isDay(snap.step, replay.params);

  return (
    <div id="board-wrap">
      <canvas
        id="board"
        ref={canvasRef}
        width={BOARD_PX}
        height={BOARD_PX}
        onMouseMove={ev => setHover(tileAt(ev))}
        onMouseLeave={() => setHover(null)}
      />
      <div id="board-badges">
        {!day && <span className="badge"><Moon size={12} /> night</span>}
        {snap.storm_active && (
          <span className="badge storm"><Wind size={12} /> dust storm</span>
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
