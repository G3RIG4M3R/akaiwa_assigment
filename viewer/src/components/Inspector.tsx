import { BTYPE_NAMES, TEAM_PALETTES, TERRAIN_NAMES } from '../episode/parse';
import { useStore } from '../store';

export function Inspector() {
  const replay = useStore(s => s.replay)!;
  const step = useStore(s => s.step);
  const names = useStore(s => s.names);
  const hoverTile = useStore(s => s.hoverTile);
  const TEAM_COLORS = TEAM_PALETTES[useStore(s => s.theme)];

  if (!hoverTile) return <div id="inspector" className="muted">hover the board</div>;

  const [x, y] = hoverTile;
  const snap = replay.states[step];
  const units = snap.units.filter(u => u.x === x && u.y === y);
  const buildings = snap.buildings.filter(b => {
    const span = b.btype === 0 ? 2 : 1;
    return x >= b.x && x < b.x + span && y >= b.y && y < b.y + span;
  });

  return (
    <div id="inspector">
      <b>({x}, {y})</b> {TERRAIN_NAMES[replay.terrain[x][y]]}
      {buildings.map(b => (
        <div key={b.bid}>
          <span className="dot" style={{ background: TEAM_COLORS[b.team] }} />
          {names[b.team]} {BTYPE_NAMES[b.btype]}, {b.hp} hp
        </div>
      ))}
      {units.map(u => (
        <div key={u.uid}>
          <span className="dot" style={{ background: TEAM_COLORS[u.team] }} />
          {names[u.team]} rover #{u.slot}, {u.hp} hp, {u.ice} ice, {u.ore} ore
        </div>
      ))}
    </div>
  );
}
