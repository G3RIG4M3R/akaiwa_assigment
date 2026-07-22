// Tournament grid view: every pairing of the current bracket stage plays at once
// on a shared clock. Click a board to zoom into the full single-game view;
// hide tiles for absent students; "next stage" advances as the bracket
// narrows.

import { ChevronLeft, ChevronRight, Eye, X } from 'lucide-react';
import { useEffect, useMemo, useRef, useState } from 'react';

import type { Replay, Tournament, TournamentMatch } from '../episode/model';
import {
  TEAM_PALETTES, decompress, isAkaiwaReplay, participantVisible, roundName,
} from '../episode/parse';
import { BOARD_PX, buildTerrainLayer, drawBoard } from '../render/board';
import { useStore } from '../store';

const replayCache = new Map<string, Replay>();

async function fetchReplay(url: string): Promise<Replay | null> {
  if (replayCache.has(url)) return replayCache.get(url)!;
  try {
    const data = await (await fetch(url, { cache: 'no-store' })).json();
    if (!isAkaiwaReplay(data)) return null;
    const replay = decompress(data);
    replayCache.set(url, replay);
    return replay;
  } catch {
    return null;
  }
}

function MiniBoard({ replay, onZoom }: { replay: Replay; onZoom: () => void }) {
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
        if (ev.key === 'Enter') { ev.preventDefault(); onZoom(); }
      }}>
      <canvas ref={canvasRef} width={BOARD_PX} height={BOARD_PX} />
      {finished && snap.winner !== null && (
        <div className="mini-winner"
          style={{ borderColor: TEAM_COLORS[snap.winner] }}>
          winner: {replay.teams_meta?.[snap.winner]?.name ?? `team ${snap.winner}`}
        </div>
      )}
    </div>
  );
}

function GridTile({ t, r, idx, match, base }: {
  t: Tournament; r: number; idx: number;
  match: TournamentMatch; base: string;
}) {
  const [game, setGame] = useState(0);
  const [replay, setReplay] = useState<Replay | null>(null);
  const load = useStore(s => s.load);
  const revealed = useStore(s => s.revealedMatches);
  const reveal = revealed.has(match.id);
  const p1Visible = participantVisible(t, r, idx, 0, revealed);
  const p2Visible = participantVisible(t, r, idx, 1, revealed);
  const g = match.games[Math.min(game, match.games.length - 1)];

  useEffect(() => {
    let live = true;
    if (g) fetchReplay(base + g.replay).then(r => { if (live) setReplay(r); });
    return () => { live = false; };
  }, [base, g]);

  if (!g) return null;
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
        ? <MiniBoard replay={replay} onZoom={() => load(replay, g.replay)} />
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

  const base = url ? url.slice(0, url.lastIndexOf('/') + 1) : '';
  const matches = (tournament.rounds[round] ?? [])
    .map((m, idx) => ({ m, idx }))
    .filter(({ m }) => m.p2 !== null && m.games.length > 0);
  const shown = matches.filter(({ m }) => !hidden.has(m.id));

  // shared clock bound = longest game currently on screen
  useEffect(() => {
    let live = true;
    Promise.all(shown.flatMap(({ m }) =>
      m.games.map(g => fetchReplay(base + g.replay))))
      .then(rs => {
        if (!live) return;
        const max = Math.max(0, ...rs.filter(Boolean).map(r => r!.states.length - 1));
        setClockMax(max);
      });
    return () => { live = false; };
  }, [base, shown.map(({ m }) => m.id + m.games.length).join(','), setClockMax]);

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
            <GridTile t={tournament} r={round} idx={idx} match={m} base={base} />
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
