// Tournament bracket strip with progressive reveal: click a match card to
// reveal its score and winner. Participant names in later rounds stay hidden
// until their feeder match is revealed, so nothing spoils ahead of watching.
// Round headers jump the grid view to that stage; game buttons load replays.

import { GitBranch } from 'lucide-react';
import { useEffect } from 'react';

import type { Tournament, TournamentMatch } from '../episode/model';
import { participantVisible, roundName } from '../episode/parse';
import { useStore } from '../store';

function MatchCard({ t, r, idx, m, onOpenGame, activeReplay }: {
  t: Tournament;
  r: number;
  idx: number;
  m: TournamentMatch;
  onOpenGame: (replay: string, hideNames: string[]) => void;
  activeReplay: string | null;
}) {
  const revealed = useStore(s => s.revealedMatches);
  const toggle = useStore(s => s.toggleMatchReveal);
  const isBye = m.p2 === null;
  const shown = isBye || revealed.has(m.id);
  const p1Visible = participantVisible(t, r, idx, 0, revealed);
  const p2Visible = participantVisible(t, r, idx, 1, revealed);
  const hideNames = [
    ...(p1Visible ? [] : [m.p1]),
    ...(!m.p2 || p2Visible ? [] : [m.p2]),
  ];

  const row = (p: string, side: 0 | 1, score: number | string, won: boolean) => {
    const nameVisible = side === 0 ? p1Visible : p2Visible;
    return (
      <div className={`p ${shown && won ? 'won' : ''}`}>
        <span className={`pname ${nameVisible ? '' : 'hidden-name'}`}>
          {nameVisible ? p : '?'}
        </span>
        <span className="score">{shown ? score : ''}</span>
      </div>
    );
  };

  return (
    <div
      className={`match ${shown && m.winner ? 'decided' : 'running'}`}
      title={isBye ? undefined
        : shown ? 'click to hide this result' : 'click to reveal this result'}
      onClick={() => !isBye && toggle(m.id)}
    >
      {row(m.p1, 0, isBye ? 'bye' : m.score[0], m.winner === m.p1)}
      {m.p2 && row(m.p2, 1, m.score[1], m.winner === m.p2)}
      {m.games.length > 0 && (
        <div className="games">
          {m.games.map((g, i) => (
            <button
              key={i}
              className={activeReplay === g.replay ? 'active' : ''}
              title={`game ${i + 1}, seed ${g.seed}`
                + (shown ? `, winner: ${g.winner ?? 'draw'}` : '')}
              disabled={!g.replay}
              onClick={ev => {
                ev.stopPropagation();
                if (g.replay) onOpenGame(g.replay, hideNames);
              }}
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
  const revealed = useStore(s => s.revealedMatches);

  // poll while the tournament is still running; a response that lands after
  // the user navigated away (or to a different tournament) is dropped
  useEffect(() => {
    if (!url || tournament?.champion) return;
    const id = setInterval(async () => {
      try {
        const resp = await fetch(url, { cache: 'no-store' });
        const data = await resp.json();
        if (useStore.getState().tournamentUrl === url) {
          setTournament(data, url);
        }
      } catch { /* keep last good bracket */ }
    }, 5000);
    return () => clearInterval(id);
  }, [url, tournament?.champion, setTournament]);

  if (!tournament) return null;
  const base = url ? url.slice(0, url.lastIndexOf('/') + 1) : '';
  const finalMatch = tournament.rounds[tournament.rounds.length - 1]?.[0];
  const championShown = finalMatch !== undefined && revealed.has(finalMatch.id);

  const openGame = async (replay: string, hideNames: string[]) => {
    try {
      const resp = await fetch(base + replay, { cache: 'no-store' });
      load(await resp.json(), replay, hideNames);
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
        {championShown && tournament.champion && (
          <span className="champion"> champion: {tournament.champion}</span>
        )}
        <span className="muted reveal-hint">click a match to reveal its result</span>
      </h2>
      <div className="rounds">
        {tournament.rounds.map((matches, r) => {
          const current = viewMode === 'grid' && r === gridStage;
          return (
            <div className={`round ${current ? 'current' : ''}`} key={r}>
              <button className="round-title" onClick={() => jumpTo(r)}
                title="show this round in the grid view">
                {roundName(matches.length, r === tournament.rounds.length - 1, r)}
                {current && <span className="viewing"> viewing</span>}
              </button>
              <div className="round-matches">
                {matches.map((m, idx) => (
                  <MatchCard key={m.id} t={tournament} r={r} idx={idx} m={m}
                    onOpenGame={openGame} activeReplay={loadedReplayName} />
                ))}
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
}
