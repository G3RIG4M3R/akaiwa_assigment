import { useEffect } from 'react';

import { Board } from './components/Board';
import { Bracket } from './components/Bracket';
import { Chart } from './components/Chart';
import { Controls } from './components/Controls';
import { Inspector } from './components/Inspector';
import { Legend } from './components/Legend';
import { GridView } from './components/GridView';
import { TeamCards } from './components/TeamCards';
import { useStore } from './store';

export default function App() {
  const replay = useStore(s => s.replay);
  const tournament = useStore(s => s.tournament);
  const viewMode = useStore(s => s.viewMode);
  const load = useStore(s => s.load);
  const setViewMode = useStore(s => s.setViewMode);

  // ?replay=<url>[&step=<n>] auto-load (e.g. ?replay=demo.json when deployed)
  useEffect(() => {
    const qs = new URLSearchParams(location.search);
    const url = qs.get('replay');
    if (!url) return;
    fetch(url)
      .then(r => r.json())
      .then(data => {
        load(data, url);
        const step = qs.get('step');
        if (step !== null) useStore.getState().seek(+step);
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
  });

  const seed = replay?.result?.seed;

  return (
    <>
      <header>
        <h1>赤岩 <span className="latin">AKAIWA</span></h1>
        <div id="match-info" className="muted">
          {replay && viewMode === 'single' && [
            useStore.getState().loadedReplayName,
            `${replay.num_teams} teams`,
            `${replay.states.length - 1} steps`,
            seed !== undefined ? `seed ${seed}` : null,
          ].filter(Boolean).join(', ')}
        </div>
        <div className="spacer" />
        {(replay || tournament) && (
          <button className="btn" onClick={() => useStore.getState().goHome()}>
            menu
          </button>
        )}
        {tournament && viewMode === 'single' && (
          <button className="btn" onClick={() => setViewMode('grid')}>
            grid view
          </button>
        )}
        <button
          className="btn"
          onClick={() => useStore.getState().setTheme(
            useStore.getState().theme === 'dark' ? 'light' : 'dark')}
        >
          {useStore(s => s.theme) === 'dark' ? 'light mode' : 'dark mode'}
        </button>
        <label className="btn" htmlFor="file-input">Open replay</label>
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
              <h2>Terraform points</h2>
              <Chart />
            </section>
            <section className="panel">
              <h2>Tile inspector</h2>
              <Inspector />
            </section>
            <details className="panel">
              <summary>Game parameters <span className="muted">(spoilers: includes hidden)</span></summary>
              <pre id="params">{JSON.stringify(replay.params, null, 1)}</pre>
            </details>
            <section className="panel">
              <h2>Legend</h2>
              <Legend />
            </section>
          </aside>
        </main>
      ) : (
        <div id="drop-hint">
          <h2>Akaiwa replay viewer</h2>
          <p>
            Drop a replay JSON anywhere, use <em>Open replay…</em>, or link with{' '}
            <code>?replay=&lt;url&gt;</code> / <code>?tournament=&lt;url&gt;</code>
          </p>
          <div className="demo-buttons">
            <button className="btn" onClick={loadDemoReplay}>View a demo match</button>
            <button className="btn" onClick={loadDemoTournament}>View a demo tournament</button>
          </div>
          <p className="muted">
            Generate your own: <code>akaiwa botA/main.py botB/main.py -o replays/game</code>
          </p>
        </div>
      )}

      {tournament && <Bracket />}
      {(replay || (tournament && viewMode === 'grid')) && <Controls />}
    </>
  );
}
