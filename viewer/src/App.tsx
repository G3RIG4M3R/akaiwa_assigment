import {
  Box, Film, FolderOpen, LayoutGrid, Map, Moon, Search, Settings2, Square, Sun,
  Swords, TrendingUp,
} from 'lucide-react';
import { useEffect, useRef, useState } from 'react';

import { Board } from './components/Board';
import { Bracket } from './components/Bracket';
import { Chart } from './components/Chart';
import { Controls } from './components/Controls';
import { Inspector } from './components/Inspector';
import { Legend } from './components/Legend';
import { GridView } from './components/GridView';
import { TeamCards } from './components/TeamCards';
import { useStore } from './store';

const BRACKET_MIN = 90;

function initialBracketHeight(): number {
  const saved = Number(localStorage.getItem('akaiwa-bracket-h'));
  if (saved >= BRACKET_MIN) return saved;
  // default: split the content area (between header and playback bar) 50/50
  return Math.max(BRACKET_MIN, Math.round((window.innerHeight - 110) / 2));
}

export default function App() {
  const replay = useStore(s => s.replay);
  const tournament = useStore(s => s.tournament);
  const viewMode = useStore(s => s.viewMode);
  const load = useStore(s => s.load);
  const setViewMode = useStore(s => s.setViewMode);
  const render3d = useStore(s => s.render3d);
  const setRender3d = useStore(s => s.setRender3d);
  const [bracketH, setBracketH] = useState(initialBracketHeight);
  const drag = useRef<{ startY: number; startH: number } | null>(null);

  const startBracketDrag = (ev: React.PointerEvent) => {
    ev.preventDefault();
    (ev.target as HTMLElement).setPointerCapture(ev.pointerId);
    drag.current = { startY: ev.clientY, startH: bracketH };
    document.body.classList.add('resizing');
  };
  const moveBracketDrag = (ev: React.PointerEvent) => {
    if (!drag.current) return;
    const h = drag.current.startH + (drag.current.startY - ev.clientY);
    const max = Math.round(window.innerHeight * 0.8);
    setBracketH(Math.min(max, Math.max(BRACKET_MIN, h)));
  };
  const endBracketDrag = () => {
    if (!drag.current) return;
    drag.current = null;
    document.body.classList.remove('resizing');
    localStorage.setItem('akaiwa-bracket-h', String(bracketH));
  };

  // ?replay=<url>[&step=<n>] auto-load (e.g. ?replay=demo.json when deployed)
  useEffect(() => {
    const qs = new URLSearchParams(location.search);
    const url = qs.get('replay');
    if (!url) return;
    fetch(url)
      .then(r => r.json())
      .then(data => {
        load(data, url);
        const s = useStore.getState();
        const step = qs.get('step');
        if (step !== null) s.seek(+step);
        // ?vision=0,1&visionmode=fog - share "here is what team 0 could see"
        for (const t of qs.get('vision')?.split(',').filter(Boolean) ?? []) {
          s.toggleVisionTeam(+t);
        }
        const mode = qs.get('visionmode');
        if (mode === 'fog' || mode === 'outline') s.setVisionMode(mode);
      })
      .catch(e => console.error('failed to fetch replay:', e));
  }, [load]);

  // ?tournament=<url> - bracket + tournament grid, live-updating
  useEffect(() => {
    const url = new URLSearchParams(location.search).get('tournament');
    if (!url) return;
    fetch(url, { cache: 'no-store' })
      .then(r => r.json())
      .then(t => {
        const s = useStore.getState();
        s.setTournament(t, url);
        s.setViewMode('grid');
      })
      .catch(e => console.error('failed to fetch tournament:', e));
  }, []);

  const loadFile = (file: File) =>
    file.text().then(t => load(JSON.parse(t), file.name));

  const loadDemoReplay = () =>
    fetch('demo.json').then(r => r.json()).then(d => load(d, 'demo.json'))
      .catch(e => console.error(e));

  const loadDemoTournament = () =>
    fetch('demo-tournament/tournament.json', { cache: 'no-store' })
      .then(r => r.json())
      .then(t => {
        const s = useStore.getState();
        s.setTournament(t, 'demo-tournament/tournament.json');
        s.setViewMode('grid');
      })
      .catch(e => console.error(e));

  useEffect(() => {
    const over = (ev: DragEvent) => { ev.preventDefault(); document.body.classList.add('dragover'); };
    const leave = () => document.body.classList.remove('dragover');
    const drop = (ev: DragEvent) => {
      ev.preventDefault();
      document.body.classList.remove('dragover');
      const file = ev.dataTransfer?.files[0];
      if (file) loadFile(file);
    };
    document.body.addEventListener('dragover', over);
    document.body.addEventListener('dragleave', leave);
    document.body.addEventListener('drop', drop);
    return () => {
      document.body.removeEventListener('dragover', over);
      document.body.removeEventListener('dragleave', leave);
      document.body.removeEventListener('drop', drop);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const seed = replay?.result?.seed;

  return (
    <>
      <header>
        <button className="brand" title="back to start"
          onClick={() => useStore.getState().goHome()}>
          <h1>赤岩 <span className="latin">AKAIWA</span></h1>
        </button>
        <div id="match-info" className="muted">
          {replay && viewMode === 'single' && [
            useStore.getState().loadedReplayName,
            `${replay.num_teams} teams`,
            `${replay.states.length - 1} steps`,
            seed !== undefined ? `seed ${seed}` : null,
          ].filter(Boolean).join(', ')}
        </div>
        <div className="spacer" />
        {replay && viewMode === 'single' && (
          <button
            className="btn"
            title={render3d
              ? 'back to the flat board'
              : 'render the map as a 3D rock (orbit, pan, zoom)'}
            onClick={() => setRender3d(!render3d)}
          >
            {render3d ? <Square size={14} /> : <Box size={14} />}
            {render3d ? '2D board' : '3D board'}
          </button>
        )}
        {tournament && viewMode === 'single' && (
          <button className="btn" onClick={() => setViewMode('grid')}>
            <LayoutGrid size={14} /> grid view
          </button>
        )}
        <button
          className="btn icon-btn"
          aria-label="toggle color theme"
          title={useStore(s => s.theme) === 'dark'
            ? 'switch to light mode' : 'switch to dark mode'}
          onClick={() => useStore.getState().setTheme(
            useStore.getState().theme === 'dark' ? 'light' : 'dark')}
        >
          {useStore(s => s.theme) === 'dark'
            ? <Sun size={16} /> : <Moon size={16} />}
        </button>
        <label className="btn" htmlFor="file-input">
          <FolderOpen size={14} /> Open replay
        </label>
        <input
          type="file" id="file-input" accept=".json" hidden
          onChange={ev => ev.target.files?.[0] && loadFile(ev.target.files[0])}
        />
      </header>

      {tournament && viewMode === 'grid' ? (
        <GridView />
      ) : replay ? (
        <main id="app">
          <Board />
          <aside id="sidebar">
            <TeamCards />
            <section className="panel">
              <h2><TrendingUp size={12} /> Terraform points</h2>
              <Chart />
            </section>
            <section className="panel">
              <h2><Search size={12} /> Tile inspector</h2>
              <Inspector />
            </section>
            <details className="panel">
              <summary>
                <Settings2 size={12} /> Game parameters{' '}
                <span className="muted">(spoilers: includes hidden)</span>
              </summary>
              <pre id="params">{JSON.stringify(replay.params, null, 1)}</pre>
            </details>
            <section className="panel">
              <h2><Map size={12} /> Legend</h2>
              <Legend />
            </section>
          </aside>
        </main>
      ) : (
        <div id="drop-hint">
          <div className="mars-logo" aria-hidden="true" />
          <h2>Akaiwa replay viewer</h2>
          <p>
            Drop a replay JSON anywhere, use <em>Open replay</em>, or link with{' '}
            <code>?replay=&lt;url&gt;</code> / <code>?tournament=&lt;url&gt;</code>
          </p>
          <div className="demo-buttons">
            <button className="btn" onClick={loadDemoReplay}>
              <Film size={14} /> View a demo match
            </button>
            <button className="btn" onClick={loadDemoTournament}>
              <Swords size={14} /> View a demo tournament
            </button>
          </div>
          <p className="muted">
            Generate your own: <code>akaiwa botA/main.py botB/main.py -o replays/game</code>
          </p>
        </div>
      )}

      {tournament && (
        <>
          <div
            id="bracket-resizer"
            title="drag to resize the bracket"
            onPointerDown={startBracketDrag}
            onPointerMove={moveBracketDrag}
            onPointerUp={endBracketDrag}
            onPointerCancel={endBracketDrag}
          />
          <div id="bracket-pane" style={{ height: bracketH }}>
            <Bracket />
          </div>
        </>
      )}
      {(replay || (tournament && viewMode === 'grid')) && <Controls />}
    </>
  );
}
