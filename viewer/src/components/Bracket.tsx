// Live tournament bracket. Loaded via ?tournament=<url>; the runner rewrites
// tournament.json after every game, so we poll while the bracket is
// undecided. Clicking a game chip loads that game's replay.

import { useEffect } from 'react';

import { useStore } from '../store';

export function Bracket() {
  const tournament = useStore(s => s.tournament);
  const url = useStore(s => s.tournamentUrl);
  const load = useStore(s => s.load);
  const loadedReplayName = useStore(s => s.loadedReplayName);
  const setTournament = useStore(s => s.setTournament);

  // poll while the tournament is still running
  useEffect(() => {
    if (!url || tournament?.champion) return;
    const id = setInterval(async () => {
      try {
        const resp = await fetch(url, { cache: 'no-store' });
        setTournament(await resp.json(), url);
      } catch { /* keep last good bracket */ }
    }, 5000);
    return () => clearInterval(id);
  }, [url, tournament?.champion, setTournament]);

  if (!tournament) return null;
  const base = url ? url.slice(0, url.lastIndexOf('/') + 1) : '';

  const openGame = async (replay: string) => {
    try {
      const resp = await fetch(base + replay, { cache: 'no-store' });
      load(await resp.json(), replay);
    } catch (e) {
      console.error('failed to load game replay:', e);
    }
  };

  return (
    <section id="bracket">
      <h2>
        Bracket: {tournament.name}
        {tournament.champion && <span className="champion"> champion: {tournament.champion}</span>}
      </h2>
      <div className="rounds">
        {tournament.rounds.map((matches, r) => (
          <div className="round" key={r}>
            <div className="round-title">
              {r === tournament.rounds.length - 1 && matches.length === 1
                ? 'final' : `round ${r + 1}`}
            </div>
            {matches.map(m => (
              <div className={`match ${m.winner ? 'decided' : ''}`} key={m.id}>
                <div className={`p ${m.winner === m.p1 ? 'won' : ''}`}>
                  {m.p1} <span className="score">{m.p2 ? m.score[0] : 'bye'}</span>
                </div>
                {m.p2 && (
                  <div className={`p ${m.winner === m.p2 ? 'won' : ''}`}>
                    {m.p2} <span className="score">{m.score[1]}</span>
                  </div>
                )}
                {m.games.length > 0 && (
                  <div className="games">
                    {m.games.map((g, i) => (
                      <button
                        key={i}
                        className={loadedReplayName === g.replay ? 'active' : ''}
                        title={`seed ${g.seed}, winner: ${g.winner ?? 'draw'}`}
                        onClick={() => openGame(g.replay)}
                      >
                        g{i + 1}
                      </button>
                    ))}
                  </div>
                )}
              </div>
            ))}
          </div>
        ))}
      </div>
    </section>
  );
}
