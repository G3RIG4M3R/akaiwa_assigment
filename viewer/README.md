# Akaiwa viewer

Watch replays and tournaments in the browser. React 18 + TypeScript + Vite + zustand with a Canvas 2D board, built for Akaiwa's delta-compressed replay format (decompressed client-side at load).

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

## Views

**Match view**: board with fog-of-war-free rendering, night and storm badges, team cards, terraform-point chart (draws only up to the current step, so outcomes are not spoiled, and it doubles as a click-to-seek timeline), tile inspector, hidden-parameter panel (spoiler-gated), agent annotations (toggle in the legend, off by default inside tournaments), and a record button that captures playback to a downloadable video.

**Tournament grid**: every game of the current bracket stage plays simultaneously on a shared clock. Click a board to zoom into the match view, hide tiles for absent participants, and step through stages.

**Bracket strip**: progressive reveal - scores, winners, and the champion stay hidden until a match card is clicked, and participant names in later rounds show as ? until their feeder match is revealed. Round headers jump the grid view to that stage and game buttons load individual replays.

Controls: Space plays and pauses, arrow keys step when paused (Shift = x10), Home/End jump, and the speed selector is in steps per second.

## Deploy

Pushed to `main`, `.github/workflows/deploy-viewer.yml` builds and deploys `viewer/dist` to GitHub Pages (enable Pages, Source: **GitHub Actions** in the repo settings once).
