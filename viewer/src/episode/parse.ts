import type { Replay, Snapshot } from './model';

export const PLAIN = 0, ICE = 1, ORE = 2, CRATER = 3, DUST = 4;

export const TERRAIN_NAMES = ['plain', 'ice deposit', 'ore deposit', 'crater', 'dust field'];
export const BTYPE_NAMES = ['habitat', 'solar array', 'greenhouse', 'atmosphere processor'];
export const BTYPE_GLYPH = ['H', 'S', 'G', 'A'];

// Categorical slots 1-4 of the validated dark-mode palette (all-pairs safe).
export const TEAM_COLORS = ['#3987e5', '#d55181', '#c98500', '#008300'];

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

export function teamNames(replay: Replay): string[] {
  return Array.from({ length: replay.num_teams },
    (_, i) => replay.teams_meta?.[i]?.name ?? `team ${i}`);
}

export function isDay(step: number, params: Record<string, number>): boolean {
  return step % (params.day_length + params.night_length) < params.day_length;
}

export function victoryType(snap: Snapshot, params: Record<string, number>): string {
  if (snap.winner === null) return 'draw';
  const w = snap.teams[snap.winner];
  const alive = snap.teams.filter(t => t.alive).length;
  const hasAtmo = snap.buildings.some(b => b.team === snap.winner && b.btype === 3);
  if (w.stage === 3 && w.tp >= params.colonization_tp && hasAtmo) return 'colonization victory';
  if (alive <= 1) return 'domination victory';
  return 'wins on timeout';
}
