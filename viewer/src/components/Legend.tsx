import { CRATER, DUST, ICE, ORE, PLAIN, TERRAIN_FILL } from '../episode/parse';
import { useStore } from '../store';

const ROWS: [number, string][] = [
  [PLAIN, 'plain'], [ICE, 'ice'], [ORE, 'ore'], [CRATER, 'crater'], [DUST, 'dust'],
];

export function Legend() {
  const showAnnotations = useStore(s => s.showAnnotations);
  const setShowAnnotations = useStore(s => s.setShowAnnotations);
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
      <label className="toggle">
        <input
          type="checkbox"
          checked={showAnnotations}
          onChange={ev => setShowAnnotations(ev.target.checked)}
        />
        agent annotations
      </label>
    </div>
  );
}
