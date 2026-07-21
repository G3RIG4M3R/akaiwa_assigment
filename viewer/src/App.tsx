import { useEffect } from 'react';

import { Board } from './components/Board';
import { Chart } from './components/Chart';
import { Controls } from './components/Controls';
import { Inspector } from './components/Inspector';
import { Legend } from './components/Legend';
import { TeamCards } from './components/TeamCards';
import { useStore } from './store';

export default function App() {
  const replay = useStore(s => s.replay);
  const load = useStore(s => s.load);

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

  const loadFile = (file: File) =>
    file.text().then(t => load(JSON.parse(t), file.name));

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
          {replay && `${replay.num_teams} teams · ${replay.states.length - 1} steps`}
          {seed !== undefined && ` · seed ${seed}`}
        </div>
        <div className="spacer" />
        <label className="btn" htmlFor="file-input">Open replay…</label>
        <input
          type="file" id="file-input" accept=".json" hidden
          onChange={ev => ev.target.files?.[0] && loadFile(ev.target.files[0])}
        />
      </header>

      {replay ? (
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
          <p>
            Drop a replay JSON here, use <em>Open replay…</em>,<br />
            or serve with <code>?replay=path/to/replay.json</code>
          </p>
          <p className="muted">
            Generate one: <code>akaiwa botA/main.py botB/main.py -o replays/game</code>
          </p>
        </div>
      )}

      {replay && <Controls />}
    </>
  );
}
