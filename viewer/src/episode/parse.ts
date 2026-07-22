import type { Replay, Snapshot, StateDelta, Tournament } from './model';

export const PLAIN = 0, ICE = 1, ORE = 2, CRATER = 3, DUST = 4;

export const TERRAIN_NAMES = ['plain', 'ice deposit', 'ore deposit', 'crater', 'dust field'];
export const BTYPE_NAMES = ['habitat', 'solar array', 'greenhouse', 'atmosphere processor'];
export const BTYPE_GLYPH = ['H', 'S', 'G', 'A'];

// Validated categorical team palettes, all-pairs checked per mode against the
// mars-tinted surfaces (dark #1d1614, light #f7f1ea). Sub-3:1 light entries
// rely on the relief rule: marks are outlined and every color sits next to a
// name label.
export type Theme = 'dark' | 'light';
export const TEAM_PALETTES: Record<Theme, string[]> = {
  dark: ['#3987e5', '#d55181', '#c98500', '#008300'],
  light: ['#2a78d6', '#e87ba4', '#eda100', '#008300'],
};

export const TERRAIN_FILL: Record<number, string> = {
  [PLAIN]: '#52362a',
  [ICE]: '#a9d6e5',
  [ORE]: '#7c5f36',
  [CRATER]: '#241b15',
  [DUST]: '#6b5138',
};

export function isAkaiwaReplay(data: unknown): data is Replay {
  const d = data as Replay;
  return !!d && d.engine === 'akaiwa' && Array.isArray(d.states)
    && Array.isArray(d.terrain);
}

function applyDelta(prev: Snapshot, d: StateDelta): Snapshot {
  const cur: Snapshot = {
    step: d.step,
    storm_active: d.storm_active ?? prev.storm_active,
    winner: d.winner !== undefined ? d.winner : prev.winner,
    done: d.done ?? prev.done,
    units: prev.units.map(u => ({ ...u })),
    buildings: prev.buildings.map(b => ({ ...b })),
    teams: prev.teams.map(t => ({ ...t })),
  };
  if (d.units) {
    const removed = new Set(d.units.removed ?? []);
    const byId = new Map(cur.units.filter(u => !removed.has(u.uid)).map(u => [u.uid, u]));
    for (const ch of d.units.changed ?? []) Object.assign(byId.get(ch.uid!)!, ch);
    for (const a of d.units.added ?? []) byId.set(a.uid, { ...a });
    cur.units = [...byId.values()];
  }
  if (d.buildings) {
    const removed = new Set(d.buildings.removed ?? []);
    const byId = new Map(cur.buildings.filter(b => !removed.has(b.bid)).map(b => [b.bid, b]));
    for (const ch of d.buildings.changed ?? []) Object.assign(byId.get(ch.bid!)!, ch);
    for (const a of d.buildings.added ?? []) byId.set(a.bid, { ...a });
    cur.buildings = [...byId.values()];
  }
  for (const ch of d.teams ?? []) Object.assign(cur.teams[ch.team], ch);
  return cur;
}

/** Delta replays are expanded to full snapshots once, at load time. */
export function decompress(replay: Replay): Replay {
  if (replay.format !== 'delta') return replay;
  const states: Snapshot[] = [replay.states[0]];
  const deltas = replay.states as unknown as StateDelta[];
  for (let i = 1; i < deltas.length; i++) states.push(applyDelta(states[i - 1], deltas[i]));
  return { ...replay, states, format: 'full' };
}

export function teamNames(replay: Replay): string[] {
  return Array.from({ length: replay.num_teams },
    (_, i) => replay.teams_meta?.[i]?.name ?? `team ${i}`);
}

export function isDay(step: number, params: Record<string, number>): boolean {
  return step % (params.day_length + params.night_length) < params.day_length;
}

/** Human name for a bracket round; shared by the bracket strip and the grid
 *  view so the two never disagree ("Quarterfinals" vs "Stage 2"). */
export function roundName(matchCount: number, isLast: boolean, index: number): string {
  if (isLast && matchCount === 1) return 'Final';
  if (matchCount === 2) return 'Semifinals';
  if (matchCount === 4) return 'Quarterfinals';
  return `Round ${index + 1}`;
}

/** A participant name in round r is itself a spoiler: it announces who won
 *  the feeder match in round r-1. Visible only when that feeder is revealed
 *  (byes have nothing to spoil). */
export function participantVisible(
  t: Tournament, r: number, matchIdx: number, side: 0 | 1,
  revealed: ReadonlySet<string>,
): boolean {
  if (r === 0) return true;
  const feeder = t.rounds[r - 1]?.[2 * matchIdx + side];
  if (!feeder) return true;
  if (feeder.p2 === null) {
    // a bye passes its participant through unchanged: whether that name is
    // a spoiler depends on the round before the bye, so recurse
    return participantVisible(t, r - 1, 2 * matchIdx + side, 0, revealed);
  }
  return revealed.has(feeder.id);
}

export function victoryType(snap: Snapshot, _params: Record<string, number>): string {
  if (snap.winner === null) return 'draw';
  const alive = snap.teams.filter(t => t.alive).length;
  // matches run the full step limit unless a team is wiped out; at the limit
  // the better colony (stage, TP, resources) takes the colonization victory
  if (alive <= 1) return 'domination victory';
  return 'colonization victory';
}
