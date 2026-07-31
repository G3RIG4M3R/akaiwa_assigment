import {
  CRATER, DUST, ICE, ORE, PLAIN, TEAM_PALETTES, TERRAIN_FILL,
} from '../episode/parse';
import { useStore } from '../store';

const ROWS: [number, string][] = [
  [PLAIN, 'plain'], [ICE, 'ice'], [ORE, 'ore'], [CRATER, 'crater'], [DUST, 'dust'],
];

export function Legend() {
  const replay = useStore(s => s.replay)!;
  const names = useStore(s => s.names);
  const showAnnotations = useStore(s => s.showAnnotations);
  const setShowAnnotations = useStore(s => s.setShowAnnotations);
  const visionTeams = useStore(s => s.visionTeams);
  const visionMode = useStore(s => s.visionMode);
  const toggleVisionTeam = useStore(s => s.toggleVisionTeam);
  const setVisionMode = useStore(s => s.setVisionMode);
  const colors = TEAM_PALETTES[useStore(s => s.theme)];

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
      <label className="toggle span2">
        <input
          type="checkbox"
          checked={showAnnotations}
          onChange={ev => setShowAnnotations(ev.target.checked)}
        />
        agent annotations
      </label>

      <div className="span2 legend-vision">
        <div className="sub">Vision (fog of war)</div>
        {Array.from({ length: replay.num_teams }, (_, t) => (
          <label className="toggle" key={t}>
            <input
              type="checkbox"
              checked={visionTeams.includes(t)}
              onChange={() => toggleVisionTeam(t)}
            />
            <span className="dot" style={{ background: colors[t] }} />
            {names[t]}
          </label>
        ))}
        <div className="mode-row">
          {(['outline', 'fog'] as const).map(m => (
            <label className="toggle" key={m}>
              <input
                type="radio"
                name="vision-mode"
                checked={visionMode === m}
                onChange={() => setVisionMode(m)}
              />
              {m}
            </label>
          ))}
        </div>
        <p className="hint muted">
          {visionMode === 'fog'
            ? 'hides everything the checked teams cannot observe'
            : 'outlines the tiles the checked teams observe'}
          . Click any rover or building to isolate its own sensors.
        </p>
      </div>
    </div>
  );
}
