# Akaiwa viewer

Watch replays in the browser. Same stack as Lux AI's lux-eye (React 18 +
TypeScript + Vite + zustand, Canvas 2D board), but built for Akaiwa's
full-state-snapshot replays — no re-simulation layer.

## Use

```bash
npm install
npm run dev        # local dev server
npm run build      # static site in dist/
```

Open the page and drop any replay JSON on it, or deep-link:

- `?replay=<url>` — auto-load a replay (a bundled demo lives at `?replay=demo.json`)
- `&step=<n>` — start scrubbed to a step

Controls: Space play/pause · ←/→ step (Shift = ×10) · Home/End · click or
drag the TP chart to seek · hover the board for the tile inspector.

## Deploy

Pushed to `main`, `.github/workflows/deploy-viewer.yml` builds and deploys
`viewer/dist` to GitHub Pages (enable Pages → Source: **GitHub Actions** in
the repo settings once).
