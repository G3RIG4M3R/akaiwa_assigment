import { create } from 'zustand';

import type { Replay, Tournament } from './episode/model';
import { decompress, isAkaiwaReplay, teamNames } from './episode/parse';

interface ViewerState {
  replay: Replay | null;
  names: string[];
  step: number;
  playing: boolean;
  speed: number; // steps per second
  hoverTile: [number, number] | null;
  showAnnotations: boolean;
  tournament: Tournament | null;
  tournamentUrl: string | null;
  loadedReplayName: string | null;
  viewMode: 'single' | 'party';
  partyRound: number;
  clockMax: number; // party-mode clock bound (longest replay in the grid)

  load: (data: unknown, sourceName: string) => void;
  seek: (step: number) => void;
  setPlaying: (on: boolean) => void;
  setSpeed: (s: number) => void;
  setHover: (t: [number, number] | null) => void;
  setShowAnnotations: (on: boolean) => void;
  setTournament: (t: Tournament | null, url: string | null) => void;
  setViewMode: (m: 'single' | 'party') => void;
  setPartyRound: (r: number) => void;
  setClockMax: (n: number) => void;
  clockEnd: () => number;
}

export const useStore = create<ViewerState>((set, get) => ({
  replay: null,
  names: [],
  step: 0,
  playing: false,
  speed: 10,
  hoverTile: null,
  showAnnotations: true,
  tournament: null,
  tournamentUrl: null,
  loadedReplayName: null,
  viewMode: 'single',
  partyRound: 0,
  clockMax: 0,

  load: (data, sourceName) => {
    if (!isAkaiwaReplay(data)) {
      alert(`${sourceName}: not an akaiwa replay`);
      return;
    }
    const replay = decompress(data);
    set({ replay, names: teamNames(replay), step: 0, playing: false,
          hoverTile: null, loadedReplayName: sourceName, viewMode: 'single' });
  },

  clockEnd: () => {
    const { viewMode, clockMax, replay } = get();
    if (viewMode === 'party') return clockMax;
    return replay ? replay.states.length - 1 : 0;
  },

  seek: step => {
    set({ step: Math.max(0, Math.min(get().clockEnd(), step)) });
  },

  setPlaying: on => {
    const { step } = get();
    const end = get().clockEnd();
    if (end <= 0) return;
    if (on && step >= end) set({ step: 0 });
    set({ playing: on });
  },

  setSpeed: speed => set({ speed }),
  setHover: hoverTile => set({ hoverTile }),
  setShowAnnotations: showAnnotations => set({ showAnnotations }),
  setTournament: (tournament, tournamentUrl) => set({ tournament, tournamentUrl }),
  setViewMode: viewMode => set({ viewMode, playing: false, step: 0 }),
  setPartyRound: partyRound => set({ partyRound, step: 0 }),
  setClockMax: clockMax => set({ clockMax }),
}));
