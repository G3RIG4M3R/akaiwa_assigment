// Tournament bracket strip. The stage currently shown in the grid view is
// highlighted; round headers jump the grid view to that stage. Polls
// tournament.json while the bracket is undecided.

import { Eye, EyeOff, GitBranch } from 'lucide-react';
import { useEffect } from 'react';

import type { TournamentMatch } from '../episode/model';
import { useStore } from '../store';

function roundName(matches: number, isLast: boolean, index: number): string {
  if (isLast && matches === 1) return 'Final';
  if (matches === 2) return 'Semifinals';
  if (matches === 4) return 'Quarterfinals';
  return `Round ${index + 1}`;
}

function MatchCard({ m, onOpenGame, activeReplay, reveal }: {
  m: TournamentMatch;
  onOpenGame: (replay: string) => void;
  activeReplay: string | null;
  reveal: boolean;
}) {
  const row = (p: string, score: number | string, won: boolean) => (
    <div className={`p ${reveal && won ? 'won' : ''}`}>
      <span className="pname">{p}</span>
      <span className="score">{reveal ? score : ''}</span>
    </div>
  );
  return (
    <div className={`match ${reveal && m.winner ? 'decided' : 'running'}`}>
      {row(m.p1, m.p2 ? m.score[0] : 'bye', m.winner === m.p1)}
      {m.p2 && row(m.p2, m.score[1], m.winner === m.p2)}
      {m.games.length > 0 && (
        <div className="games">
          {m.games.map((g, i) => (
            <button
              key={i}
              className={activeReplay === g.replay ? 'active' : ''}
              title={`game ${i + 1}, seed ${g.seed}`
                + (reveal ? `, winner: ${g.winner ?? 'draw'}` : '')}
              onClick={() => onOpenGame(g.replay)}
            >
              g{i + 1}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

export function Bracket() {
  const tournament = useStore(s => s.tournament);
  const url = useStore(s => s.tournamentUrl);
  const load = useStore(s => s.load);
  const loadedReplayName = useStore(s => s.loadedReplayName);
  const setTournament = useStore(s => s.setTournament);
  const gridStage = useStore(s => s.gridStage);
  const viewMode = useStore(s => s.viewMode);
  const setGridStage = useStore(s => s.setGridStage);
  const setViewMode = useStore(s => s.setViewMode);
  const reveal = useStore(s => s.revealResults);
  const setReveal = useStore(s => s.setRevealResults);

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

  const jumpTo = (r: number) => {
    setGridStage(r);
    setViewMode('grid');
  };

  return (
    <section id="bracket">
      <h2>
        <GitBranch size={12} /> {tournament.name} bracket
        {reveal && tournament.champion && (
          <span className="champion"> champion: {tournament.champion}</span>
        )}
        <button className="reveal-toggle" onClick={() => setReveal(!reveal)}
          title={reveal ? 'hide results (no spoilers)' : 'reveal scores and winners'}>
          {reveal ? <EyeOff size={12} /> : <Eye size={12} />}
          {reveal ? ' hide results' : ' show results'}
        </button>
      </h2>
      <div className="rounds">
        {tournament.rounds.map((matches, r) => {
          const current = viewMode === 'grid' && r === gridStage;
          return (
            <div className={`round ${current ? 'current' : ''}`} key={r}>
              <button className="round-title" onClick={() => jumpTo(r)}
                title="show this stage in the grid view">
                {roundName(matches.length, r === tournament.rounds.length - 1, r)}
                {current && <span className="viewing"> viewing</span>}
              </button>
              <div className="round-matches">
                {matches.map(m => (
                  <MatchCard key={m.id} m={m} onOpenGame={openGame}
                    activeReplay={loadedReplayName} reveal={reveal} />
                ))}
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
}
