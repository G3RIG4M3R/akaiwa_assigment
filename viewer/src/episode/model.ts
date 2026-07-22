// Replay schema (mirrors akaiwa/src/akaiwa/replay.py + state.py to_dict()).

export interface ReplayUnit {
  uid: number;
  team: number;
  slot: number;
  x: number;
  y: number;
  hp: number;
  ice: number;
  ore: number;
}

export interface ReplayBuilding {
  bid: number;
  team: number;
  slot: number;
  btype: number; // 0 habitat, 1 solar, 2 greenhouse, 3 atmo
  x: number;
  y: number;
  hp: number;
}

export interface ReplayTeam {
  team: number;
  energy: number;
  water: number;
  metal: number;
  raw_ice: number;
  raw_ore: number;
  tp: number;
  stage: number;
  alive: boolean;
}

export interface Snapshot {
  step: number;
  storm_active: boolean;
  units: ReplayUnit[];
  buildings: ReplayBuilding[];
  teams: ReplayTeam[];
  winner: number | null;
  done: boolean;
}

export interface Annotation {
  t: 'line' | 'circle' | 'mark' | 'text';
  x?: number; y?: number; r?: number; s?: string;
  x1?: number; y1?: number; x2?: number; y2?: number;
}

export interface AgentAction {
  units?: Record<string, number[]>; // slot -> [type, dx, dy], noops omitted
  spawn?: number[];                 // building slots that spawned
  annotations?: Annotation[];
}

/** Delta entry: only what changed vs the previous step. */
export interface StateDelta {
  step: number;
  storm_active?: boolean;
  winner?: number | null;
  done?: boolean;
  units?: { added?: ReplayUnit[]; removed?: number[]; changed?: Partial<ReplayUnit>[] };
  buildings?: { added?: ReplayBuilding[]; removed?: number[]; changed?: Partial<ReplayBuilding>[] };
  teams?: (Partial<ReplayTeam> & { team: number })[];
}

export interface Replay {
  version: string;
  engine: string;
  format?: 'full' | 'delta';
  num_teams: number;
  params: Record<string, number>;
  revealed_params: Record<string, number>;
  terrain: number[][]; // indexed [x][y]
  states: Snapshot[]; // decompressed at load time if format === 'delta'
  actions: Record<string, AgentAction>[];
  teams_meta?: { agent: string; name: string; path?: string }[];
  result?: { seed?: number; [k: string]: unknown };
}

export interface TournamentGame {
  seed: number;
  replay: string | null; // null when the game errored and was scored a draw
  winner: string | null;
  steps: number;
  error?: string;
}

export interface TournamentMatch {
  id: string;
  p1: string;
  p2: string | null;
  games: TournamentGame[];
  score: [number, number];
  winner: string | null;
}

export interface Tournament {
  name: string;
  map_seeds: number[];
  players: string[];
  rounds: TournamentMatch[][];
  champion: string | null;
}
