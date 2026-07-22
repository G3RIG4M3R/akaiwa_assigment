import { create } from 'zustand';

import type { Replay, Tournament } from './episode/model';
import { decompress, isAkaiwaReplay, teamNames } from './episode/parse';
import type { Theme } from './episode/parse';
import { clearReplayCache } from './episode/replayCache';

function initialTheme(): Theme {
  const fromUrl = new URLSearchParams(location.search).get('theme');
  if (fromUrl === 'light' || fromUrl === 'dark') return fromUrl;
  const saved = localStorage.getItem('akaiwa-theme');
  if (saved === 'light' || saved === 'dark') return saved;
  return window.matchMedia?.('(prefers-color-scheme: light)').matches
    ? 'light' : 'dark';
}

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
  viewMode: 'single' | 'grid';
  gridStage: number;
  clockMax: number; // grid-view clock bound (longest replay on screen)
  theme: Theme;
  // per-match spoiler control: a match's score/winner (and its winner's name
  // in the next round) show only after that match is clicked revealed
  revealedMatches: ReadonlySet<string>;

  load: (data: unknown, sourceName: string, hideNames?: string[]) => void;
  setTheme: (t: Theme) => void;
  toggleMatchReveal: (id: string) => void;
  setMatchesRevealed: (ids: string[], on: boolean) => void;
  goHome: () => void;
  seek: (step: number) => void;
  setPlaying: (on: boolean) => void;
  setSpeed: (s: number) => void;
  setHover: (t: [number, number] | null) => void;
  setShowAnnotations: (on: boolean) => void;
  setTournament: (t: Tournament | null, url: string | null) => void;
  setViewMode: (m: 'single' | 'grid') => void;
  setGridStage: (r: number) => void;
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
  gridStage: 0,
  clockMax: 0,
  theme: initialTheme(),
  revealedMatches: new Set<string>(),

  toggleMatchReveal: id => set(s => {
    const next = new Set(s.revealedMatches);
    if (next.has(id)) next.delete(id);
    else next.add(id);
    return { revealedMatches: next };
  }),

  setMatchesRevealed: (ids, on) => set(s => {
    const next = new Set(s.revealedMatches);
    for (const id of ids) {
      if (on) next.add(id);
      else next.delete(id);
    }
    return { revealedMatches: next };
  }),

  setTheme: theme => {
    localStorage.setItem('akaiwa-theme', theme);
    const root = document.documentElement;
    root.classList.add('theming');       // enables the color crossfade
    root.dataset.theme = theme;
    window.setTimeout(() => root.classList.remove('theming'), 450);
    set({ theme });
  },

  goHome: () => set({
    replay: null, tournament: null, tournamentUrl: null,
    loadedReplayName: null, playing: false, step: 0, viewMode: 'single',
    revealedMatches: new Set<string>(), gridStage: 0, clockMax: 0,
  }),

  load: (data, sourceName, hideNames) => {
    if (!isAkaiwaReplay(data)) {
      alert(`${sourceName}: not an akaiwa replay`);
      return;
    }
    const replay = decompress(data);
    const names = teamNames(replay).map(
      n => hideNames?.includes(n) ? '?' : n);
    set({ replay, names, step: 0, playing: false,
          hoverTile: null, loadedReplayName: sourceName, viewMode: 'single',
          // debugging context: annotations on, unless inside a tournament
          showAnnotations: get().tournament === null });
  },

  clockEnd: () => {
    const { viewMode, clockMax, replay } = get();
    if (viewMode === 'grid') return clockMax;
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
  // A *different* tournament resets spoiler state, stage, clock, the replay
  // cache, and (presentation context) annotations. The same-url case is the
  // live poll refresh: update the data, touch nothing the user controls.
  setTournament: (tournament, tournamentUrl) => {
    if (tournamentUrl !== get().tournamentUrl) {
      clearReplayCache();
      set({ tournament, tournamentUrl, showAnnotations: false,
            revealedMatches: new Set<string>(), gridStage: 0, clockMax: 0 });
    } else {
      set({ tournament, tournamentUrl });
    }
  },
  setViewMode: viewMode => set({ viewMode, playing: false, step: 0 }),
  setGridStage: gridStage => set({ gridStage, step: 0 }),
  setClockMax: clockMax =>
    set(s => ({ clockMax, step: Math.min(s.step, clockMax) })),
}));
