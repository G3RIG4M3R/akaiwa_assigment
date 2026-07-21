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

export interface Replay {
  version: string;
  engine: string;
  num_teams: number;
  params: Record<string, number>;
  revealed_params: Record<string, number>;
  terrain: number[][]; // indexed [x][y]
  states: Snapshot[];
  actions: unknown[];
  teams_meta?: { agent: string; name: string; path?: string }[];
  result?: { seed?: number; [k: string]: unknown };
}
