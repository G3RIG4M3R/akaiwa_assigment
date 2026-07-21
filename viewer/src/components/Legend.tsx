import { CRATER, DUST, ICE, ORE, PLAIN, TERRAIN_FILL } from '../episode/parse';

const ROWS: [number, string][] = [
  [PLAIN, 'plain'], [ICE, 'ice'], [ORE, 'ore'], [CRATER, 'crater'], [DUST, 'dust'],
];

export function Legend() {
  return (
    <div id="legend">
      {ROWS.map(([t, label]) => (
        <div key={t}>
          <span className="sw" style={{ background: TERRAIN_FILL[t] }} />
          {label}
        </div>
      ))}
      <div>H/S/G/A buildings</div>
      <div>○ ring = cargo</div>
    </div>
  );
}
