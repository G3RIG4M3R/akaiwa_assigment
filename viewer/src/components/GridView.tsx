// Tournament grid view: every game of the current bracket round plays at
// once on a shared clock. Click a board to zoom into the full single-game
// view; hide tiles for absent participants; step through rounds. All
// outcome displays respect the per-match reveal system.

import { ChevronLeft, ChevronRight, Eye, X } from 'lucide-react';
import { useEffect, useMemo, useRef, useState } from 'react';

import type { Replay, Tournament, TournamentMatch } from '../episode/model';
import { TEAM_PALETTES, participantVisible, roundName } from '../episode/parse';
import { fetchReplay } from '../episode/replayCache';
import { BOARD_PX, buildTerrainLayer, drawBoard } from '../render/board';
import { useStore } from '../store';

function MiniBoard({ replay, reveal, onZoom }: {
  replay: Replay; reveal: boolean; onZoom: () => void;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const step = useStore(s => s.step);
  const showAnnotations = useStore(s => s.showAnnotations);
  const TEAM_COLORS = TEAM_PALETTES[useStore(s => s.theme)];
  const terrainLayer = useMemo(() => buildTerrainLayer(replay), [replay]);
  const local = Math.min(step, replay.states.length - 1);

  useEffect(() => {
    const ctx = canvasRef.current?.getContext('2d');
    if (ctx) drawBoard(ctx, terrainLayer, replay, local, null,
                       showAnnotations, TEAM_COLORS);
  }, [terrainLayer, replay, local, showAnnotations, TEAM_COLORS]);

  const snap = replay.states[local];
  const finished = snap.done && local === replay.states.length - 1;
  return (
    <div className="mini-board" onClick={onZoom} title="click to zoom in"
      role="button" tabIndex={0}
      onKeyDown={ev => {
        if (ev.key === 'Enter' || ev.key === ' ') {
          ev.preventDefault();
          onZoom();
        }
      }}>
      <canvas ref={canvasRef} width={BOARD_PX} height={BOARD_PX} />
      {finished && reveal && snap.winner !== null && (
        <div className="mini-winner"
          style={{ borderColor: TEAM_COLORS[snap.winner] }}>
          winner: {replay.teams_meta?.[snap.winner]?.name ?? `team ${snap.winner}`}
        </div>
      )}
    </div>
  );
}

function GridTile({ t, r, idx, match, base, game, setGame }: {
  t: Tournament; r: number; idx: number;
  match: TournamentMatch; base: string;
  game: number; setGame: (g: number) => void;
}) {
  const [replay, setReplay] = useState<Replay | null>(null);
  const load = useStore(s => s.load);
  const revealed = useStore(s => s.revealedMatches);
  const reveal = revealed.has(match.id);
  const p1Visible = participantVisible(t, r, idx, 0, revealed);
  const p2Visible = participantVisible(t, r, idx, 1, revealed);
  const g = match.games[Math.min(game, match.games.length - 1)];

  useEffect(() => {
    let live = true;
    if (g?.replay) fetchReplay(base + g.replay).then(rep => { if (live) setReplay(rep); });
    return () => { live = false; };
  }, [base, g]);

  if (!g?.replay) return null;
  const hideNames = [
    ...(p1Visible ? [] : [match.p1]),
    ...(!match.p2 || p2Visible ? [] : [match.p2]),
  ];
  return (
    <div className="grid-tile">
      <div className="tile-head">
        <span className="p1">{p1Visible ? match.p1 : '?'}</span>
        <span className="vs">
          {reveal ? `${match.score[0]}-${match.score[1]}` : 'vs'}
        </span>
        <span className="p2">{p2Visible ? match.p2 : '?'}</span>
        <span className="tile-games">
          {match.games.map((_, i) => (
            <button key={i} className={i === game ? 'active' : ''}
              onClick={ev => { ev.stopPropagation(); setGame(i); }}>
              g{i + 1}
            </button>
          ))}
        </span>
      </div>
      {replay
        ? <MiniBoard replay={replay} reveal={reveal}
            onZoom={() => load(replay, g.replay!, hideNames)} />
        : <div className="mini-loading">loading…</div>}
    </div>
  );
}

export function GridView() {
  const tournament = useStore(s => s.tournament)!;
  const url = useStore(s => s.tournamentUrl);
  const round = useStore(s => s.gridStage);
  const setGridStage = useStore(s => s.setGridStage);
  const setClockMax = useStore(s => s.setClockMax);
  const [hidden, setHidden] = useState<Set<string>>(new Set());
  const [selectedGame, setSelectedGame] = useState<Record<string, number>>({});

  const base = url ? url.slice(0, url.lastIndexOf('/') + 1) : '';
  const matches = (tournament.rounds[round] ?? [])
    .map((m, idx) => ({ m, idx }))
    .filter(({ m }) => m.p2 !== null && m.games.length > 0);
  const shown = matches.filter(({ m }) => !hidden.has(m.id));

  // shared clock bound = longest game actually on screen (selected games of
  // visible tiles), not every game of the round
  const selectionKey = shown
    .map(({ m }) => `${m.id}:${selectedGame[m.id] ?? 0}:${m.games.length}`)
    .join(',');
  useEffect(() => {
    let live = true;
    Promise.all(shown.map(({ m }) => {
      const g = m.games[Math.min(selectedGame[m.id] ?? 0, m.games.length - 1)];
      return g?.replay ? fetchReplay(base + g.replay) : Promise.resolve(null);
    })).then(rs => {
      if (!live) return;
      const max = Math.max(0, ...rs.filter(Boolean).map(r => r!.states.length - 1));
      setClockMax(max);
    });
    return () => { live = false; };
  }, [base, selectionKey, setClockMax]);

  const lastRound = tournament.rounds.length - 1;
  return (
    <main id="grid-view">
      <div className="grid-head">
        <h2>
          {roundName((tournament.rounds[round] ?? []).length,
            round === lastRound, round)}
          <span className="muted"> ({shown.length} game{shown.length === 1 ? '' : 's'})</span>
          {useStore(s => s.revealedMatches).has(
            tournament.rounds[lastRound]?.[0]?.id ?? '')
            && tournament.champion && round === lastRound
            && <span className="champion">, champion: {tournament.champion}</span>}
        </h2>
        <span className="muted stage-indicator">
          round {round + 1} of {tournament.rounds.length}
        </span>
        <div className="spacer" />
        {hidden.size > 0 && (
          <button className="btn" onClick={() => setHidden(new Set())}>
            <Eye size={14} /> show hidden ({hidden.size})
          </button>
        )}
        {round > 0 && (
          <button className="btn" onClick={() => setGridStage(round - 1)}>
            <ChevronLeft size={14} /> previous round
          </button>
        )}
        {round < lastRound && (
          <button className="btn" onClick={() => setGridStage(round + 1)}>
            next round <ChevronRight size={14} />
          </button>
        )}
      </div>
      <div className="grid-cells" data-count={shown.length}>
        {matches.map(({ m, idx }) => hidden.has(m.id) ? null : (
          <div key={m.id} className="grid-cell">
            <button className="tile-hide" title="hide this game"
              onClick={() => setHidden(new Set([...hidden, m.id]))}>
              <X size={14} />
            </button>
            <GridTile t={tournament} r={round} idx={idx} match={m} base={base}
              game={selectedGame[m.id] ?? 0}
              setGame={g => setSelectedGame({ ...selectedGame, [m.id]: g })} />
          </div>
        ))}
        {shown.length === 0 && (
          <p className="muted">No games in this round yet - the runner updates
            the bracket as it plays.</p>
        )}
      </div>
    </main>
  );
}
