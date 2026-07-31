// React shell around the three.js scene. Lazily imported by Board.tsx, which
// is what keeps three out of the 2D bundle - do not import this eagerly.

import { Move, MousePointerClick, Orbit, RotateCcw, ZoomIn } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';

import { Scene3D } from '../render/scene3d';
import { resolveSelection } from '../render/vision';
import { useStore } from '../store';
import { useTileClick } from './Board';

/** A mouse with one button (or the wheel) lit up. Naming the button in words
 *  makes the reader translate; showing which part of the mouse does not. */
function MouseGlyph({ part }: { part: 'left' | 'right' | 'wheel' }) {
  return (
    <svg viewBox="0 0 16 22" width="12" height="17" aria-hidden="true"
      className="mouse-glyph">
      {part === 'left' && <path d="M8 1.7A6.3 6.3 0 0 0 1.7 8H8Z" fill="currentColor" />}
      {part === 'right' && <path d="M8 1.7A6.3 6.3 0 0 1 14.3 8H8Z" fill="currentColor" />}
      <rect x="1" y="1" width="14" height="20" rx="7"
        fill="none" stroke="currentColor" strokeWidth="1.3" />
      <path d="M1.6 8h12.8M8 1.4V8" stroke="currentColor" strokeWidth="1"
        opacity="0.55" />
      <rect x="6.7" y="4.4" width="2.6" height="5.2" rx="1.3"
        fill={part === 'wheel' ? 'currentColor' : 'none'}
        stroke="currentColor" strokeWidth="1.1" />
    </svg>
  );
}

const CONTROLS: {
  part: 'left' | 'right' | 'wheel'; verb: string;
  what: string; Icon: typeof Orbit;
}[] = [
  { part: 'left', verb: 'drag', what: 'orbit', Icon: Orbit },
  { part: 'right', verb: 'drag', what: 'pan', Icon: Move },
  { part: 'wheel', verb: 'scroll', what: 'zoom', Icon: ZoomIn },
  { part: 'left', verb: 'click', what: 'select', Icon: MousePointerClick },
];

export default function Board3D() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const sceneRef = useRef<Scene3D | null>(null);
  const [ready, setReady] = useState(false);
  const replay = useStore(s => s.replay)!;
  const step = useStore(s => s.step);
  const theme = useStore(s => s.theme);
  const visionTeams = useStore(s => s.visionTeams);
  const visionMode = useStore(s => s.visionMode);
  const selected = useStore(s => s.selected);
  const setHover = useStore(s => s.setHover);
  const onTile = useTileClick();

  // the click handler closes over the current step and selection, so keep it
  // in a ref rather than rebuilding the whole scene when either changes
  const clickRef = useRef(onTile);
  clickRef.current = onTile;

  useEffect(() => {
    const canvas = canvasRef.current!;
    let scene: Scene3D | null = null;
    let live = true;
    let ro: ResizeObserver | null = null;

    // the model kit is fetched before the first frame, so the scene never
    // pops from primitives to models mid-view
    Scene3D.create(canvas, replay, {
      onHover: setHover,
      onClick: tile => clickRef.current(tile),
    }).then(s => {
      if (!live) return s.dispose();
      scene = s;
      sceneRef.current = s;
      s.resize();
      ro = new ResizeObserver(() => s.resize());
      ro.observe(canvas);
      setReady(true);
    });

    return () => {
      live = false;
      ro?.disconnect();
      scene?.dispose();
      sceneRef.current = null;
      setReady(false);
    };
  }, [replay, setHover]);

  useEffect(() => {
    sceneRef.current?.setFrame({
      step, theme, visionTeams, visionMode,
      selected: resolveSelection(replay.states[step], selected),
    });
  }, [ready, replay, step, theme, visionTeams, visionMode, selected]);

  return (
    <>
      <canvas id="board-3d" ref={canvasRef} />
      {!ready && <div id="board-loading">building the rock&hellip;</div>}
      <div id="board-3d-hint">
        <ul>
          {CONTROLS.map(({ part, verb, what, Icon }) => (
            <li key={what}>
              <MouseGlyph part={part} />
              <span className="verb">{verb}</span>
              <Icon size={12} />
              <span className="what">{what}</span>
            </li>
          ))}
        </ul>
        <button className="btn icon-btn" title="glide back to the default view"
          onClick={() => sceneRef.current?.resetCamera()}>
          <RotateCcw size={13} />
        </button>
      </div>
    </>
  );
}
