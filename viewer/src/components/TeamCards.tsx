import { TEAM_PALETTES } from '../episode/parse';
import { useStore } from '../store';

export function TeamCards() {
  const replay = useStore(s => s.replay)!;
  const step = useStore(s => s.step);
  const names = useStore(s => s.names);
  const TEAM_COLORS = TEAM_PALETTES[useStore(s => s.theme)];
  const snap = replay.states[step];

  return (
    <div id="team-cards">
      {snap.teams.map(t => {
        const units = snap.units.filter(u => u.team === t.team).length;
        const blds = snap.buildings.filter(b => b.team === t.team).length;
        return (
          <div
            key={t.team}
            className={`team-card ${t.alive ? '' : 'dead'}`}
            style={{ '--tc': TEAM_COLORS[t.team] } as React.CSSProperties}
          >
            <div className="row1">
              <span className="dot" style={{ background: TEAM_COLORS[t.team] }} />
              <span className="name">{names[t.team]}</span>
              <span className="stage">stage {t.stage}</span>
            </div>
            <div className="tp mono">
              {t.tp} <small>TP</small>
            </div>
            <div className="stats mono">
              <div><span>energy</span>{t.energy}</div>
              <div><span>water</span>{t.water}</div>
              <div><span>metal</span>{t.metal}</div>
              <div><span>rovers</span>{units}</div>
              <div><span>bldgs</span>{blds}</div>
            </div>
          </div>
        );
      })}
    </div>
  );
}
