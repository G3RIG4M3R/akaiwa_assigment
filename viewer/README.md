# Akaiwa viewer

Watch replays and tournaments in the browser. React 18 + TypeScript + Vite + zustand with a Canvas 2D board and an optional three.js 3D board, built for Akaiwa's delta-compressed replay format (decompressed client-side at load).

## Use

```bash
npm install
npm run dev        # local dev server
npm run build      # static site in dist/
```

Load content by dropping a replay JSON on the page, with *Open replay*, from the landing-page demo buttons, or by deep link:

- `?replay=<url>` - load a match replay (bundled demo: `?replay=demo.json`)
- `?tournament=<url>` - load a bracket (bundled 16-player demo: `?tournament=demo-tournament/tournament.json`); polls the file every 5 s while games are still being played, so a running bracket updates live
- `&step=<n>` - start scrubbed to a step
- `&theme=light|dark` - force a theme (otherwise saved preference, then OS)
- `&vision=0,1` - show those teams' fog of war on load
- `&visionmode=outline|fog` - how to draw it (default `outline`)
- `&view3d=1` - open on the 3D board

## Views

**Match view**: board with night and storm badges, team cards, terraform-point chart (draws only up to the current step, so outcomes are not spoiled, and it doubles as a click-to-seek timeline), tile inspector, hidden-parameter panel (spoiler-gated), agent annotations (toggle in the legend, off by default inside tournaments), and a record button that captures playback to a downloadable video.

## Seeing what the agent saw

The board renders the whole map, which is *not* what an agent gets. The vision controls in the legend reconstruct the real observation:

- **Per-team toggles** outline every tile a team can currently observe, in that team's color.
- **outline / fog** picks how. `outline` keeps the map visible and traces the boundary; `fog` blacks out everything the checked teams cannot observe and hides the pieces standing there, which is literally the mask the engine handed those agents.
- **Click any rover or building** to isolate its own sensor footprint (dashed white). Click it again, or press Esc, to clear. The selection follows that unit across steps, so you can watch one scout's cone move.

`render/vision.ts` is a port of `AkaiwaEnv._vision()`: Chebyshev falloff kernels that stack linearly, wrap around the torus, and lose power to dust tiles and active storms. Keep the two in step - if the engine's vision rules change, this must change with them, or the overlay quietly lies.

Note that the overlay is drawn from the replay's full `params`, so it reveals the hidden `sensor_range` and `dust_vision_reduction` that agents are supposed to infer. That is the point for teaching, but it is worth knowing before projecting it during a live tournament.

## 3D board

The *3D board* button in the header swaps the canvas for an orbitable scene: the map as a floating chunk of Mars, with a sun that tracks the day/night cycle, stars at night, and dust visibly blowing across the surface during a storm. Left-drag orbits, right-drag pans, the wheel zooms, and clicking selects exactly as it does in 2D (hover still drives the tile inspector). The reset button eases the camera back to the default framing.

The choice is remembered across sessions. three.js and the whole scene builder are behind a dynamic import, so the 2D viewer never downloads them - the 3D chunk is roughly 170 kB gzipped and loads only when you first switch. Models are CC0 glTF from Kenney's Space Kit, recolored per team at load; see [public/models/CREDITS.md](public/models/CREDITS.md). If they fail to fetch, the scene falls back to primitives rather than breaking.

**Tournament grid**: every game of the current bracket stage plays simultaneously on a shared clock. Click a board to zoom into the match view, hide tiles for absent participants, and step through stages.

**Bracket strip**: progressive reveal - scores, winners, and the champion stay hidden until a match card is clicked, and participant names in later rounds show as ? until their feeder match is revealed. Round headers jump the grid view to that stage and game buttons load individual replays.

Controls: Space plays and pauses, arrow keys step when paused (Shift = x10), Home/End jump, Esc clears the selection, and the speed selector is in steps per second.

## Deploy

Pushed to `main`, `.github/workflows/deploy-viewer.yml` builds and deploys `viewer/dist` to GitHub Pages (enable Pages, Source: **GitHub Actions** in the repo settings once).
