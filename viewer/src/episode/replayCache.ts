// Shared cache of decompressed replays for the tournament grid. Cleared
// whenever a different tournament is loaded: filenames repeat across runs
// (r0m0_g0.json), so a stale cache would silently show old games.

import type { Replay } from './model';
import { decompress, isAkaiwaReplay } from './parse';

const cache = new Map<string, Replay>();

export function clearReplayCache(): void {
  cache.clear();
}

export async function fetchReplay(url: string): Promise<Replay | null> {
  if (cache.has(url)) return cache.get(url)!;
  try {
    const data = await (await fetch(url, { cache: 'no-store' })).json();
    if (!isAkaiwaReplay(data)) return null;
    const replay = decompress(data);
    cache.set(url, replay);
    return replay;
  } catch {
    return null;
  }
}
