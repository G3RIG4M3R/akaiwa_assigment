import { create } from 'zustand';

import type { Replay } from './episode/model';
import { isAkaiwaReplay, teamNames } from './episode/parse';

interface ViewerState {
  replay: Replay | null;
  names: string[];
  step: number;
  playing: boolean;
  speed: number; // steps per second
  hoverTile: [number, number] | null;

  load: (data: unknown, sourceName: string) => void;
  seek: (step: number) => void;
  setPlaying: (on: boolean) => void;
  setSpeed: (s: number) => void;
  setHover: (t: [number, number] | null) => void;
}

export const useStore = create<ViewerState>((set, get) => ({
  replay: null,
  names: [],
  step: 0,
  playing: false,
  speed: 10,
  hoverTile: null,

  load: (data, sourceName) => {
    if (!isAkaiwaReplay(data)) {
      alert(`${sourceName}: not an akaiwa replay`);
      return;
    }
    set({ replay: data, names: teamNames(data), step: 0, playing: false, hoverTile: null });
  },

  seek: step => {
    const { replay } = get();
    if (!replay) return;
    set({ step: Math.max(0, Math.min(replay.states.length - 1, step)) });
  },

  setPlaying: on => {
    const { replay, step } = get();
    if (!replay) return;
    if (on && step >= replay.states.length - 1) set({ step: 0 });
    set({ playing: on });
  },

  setSpeed: speed => set({ speed }),
  setHover: hoverTile => set({ hoverTile }),
}));
