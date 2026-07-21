// TP over time - one line per team, single y-axis, crosshair + tooltip,
// click/drag seeks the playback (chart doubles as a timeline).

import { useMemo, useRef, useState } from 'react';

import { TEAM_PALETTES } from '../episode/parse';
import { useStore } from '../store';

const CW = 306, CH = 150, ML = 36, MR = 10, MT = 8, MB = 20;

export function Chart() {
  const replay = useStore(s => s.replay)!;
  const step = useStore(s => s.step);
  const names = useStore(s => s.names);
  const seek = useStore(s => s.seek);
  const svgRef = useRef<SVGSVGElement>(null);
  const [hover, setHover] = useState<{ i: number; cx: number; cy: number } | null>(null);
  const dragging = useRef(false);
  const TEAM_COLORS = TEAM_PALETTES[useStore(s => s.theme)];

  const { series, maxTp } = useMemo(() => {
    const series = replay.states[0].teams.map((_, ti) =>
      replay.states.map(s => s.teams[ti].tp));
    return { series, maxTp: Math.max(100, ...series.flat()) };
  }, [replay]);

  const steps = replay.states.length;
  const xs = (i: number) => ML + (i / (steps - 1)) * (CW - ML - MR);
  const ys = (v: number) => MT + (1 - v / maxTp) * (CH - MT - MB);

  const stepAt = (ev: React.MouseEvent): number => {
    const r = svgRef.current!.getBoundingClientRect();
    const fx = ((ev.clientX - r.left) / r.width) * CW;
    return Math.max(0, Math.min(steps - 1,
      Math.round(((fx - ML) / (CW - ML - MR)) * (steps - 1))));
  };

  return (
    <div id="chart">
      <svg
        ref={svgRef}
        viewBox={`0 0 ${CW} ${CH}`}
        onMouseDown={ev => { dragging.current = true; seek(stepAt(ev)); }}
        onMouseUp={() => { dragging.current = false; }}
        onMouseMove={ev => {
          const i = stepAt(ev);
          if (dragging.current) seek(i);
          setHover({ i, cx: ev.clientX, cy: ev.clientY });
        }}
        onMouseLeave={() => { dragging.current = false; setHover(null); }}
      >
        {[0, 0.5, 1].map(f => {
          const v = Math.round(maxTp * f);
          return (
            <g key={f}>
              <line className={f === 0 ? 'axis' : 'gridline'}
                x1={ML} x2={CW - MR} y1={ys(v)} y2={ys(v)} />
              <text className="tick" x={ML - 4} y={ys(v) + 3} textAnchor="end">{v}</text>
            </g>
          );
        })}
        {[0, Math.floor((steps - 1) / 2), steps - 1].map(i => (
          <text key={i} className="tick" x={xs(i)} y={CH - 6} textAnchor="middle">{i}</text>
        ))}
        {/* lines reveal with playback so the outcome is not spoiled at step 0 */}
        {series.map((vals, ti) => (
          <polyline
            key={ti}
            fill="none"
            stroke={TEAM_COLORS[ti]}
            strokeWidth={2}
            points={vals.slice(0, step + 1)
              .map((v, i) => `${xs(i).toFixed(1)},${ys(v).toFixed(1)}`).join(' ')}
          />
        ))}
        <line className="axis" x1={xs(step)} x2={xs(step)} y1={MT} y2={CH - MB} />
        {hover && (
          <line className="gridline" x1={xs(hover.i)} x2={xs(hover.i)} y1={MT} y2={CH - MB} />
        )}
      </svg>
      {hover && (
        <div id="chart-tip" style={{ left: hover.cx + 12, top: hover.cy - 10 }}>
          <b>step {hover.i}</b>
          {hover.i <= step && series.map((vals, ti) => (
            <div key={ti}>
              <span className="dot" style={{ background: TEAM_COLORS[ti] }} />
              {names[ti]}: {vals[hover.i]}
            </div>
          ))}
          {hover.i > step && <div className="muted">click to jump ahead</div>}
        </div>
      )}
    </div>
  );
}
