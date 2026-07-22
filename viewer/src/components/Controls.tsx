import {
  ChevronLeft, ChevronRight, Pause, Play, SkipBack, SkipForward,
} from 'lucide-react';
import { useEffect } from 'react';

import { useStore } from '../store';
import { RecordButton } from './RecordButton';

export function Controls() {
  const replay = useStore(s => s.replay);
  const viewMode = useStore(s => s.viewMode);
  const clockMax = useStore(s => s.clockMax);
  const step = useStore(s => s.step);
  const playing = useStore(s => s.playing);
  const speed = useStore(s => s.speed);
  const seek = useStore(s => s.seek);
  const setPlaying = useStore(s => s.setPlaying);
  const setSpeed = useStore(s => s.setSpeed);
  const last = viewMode === 'grid' ? clockMax : replay ? replay.states.length - 1 : 0;

  // playback loop
  useEffect(() => {
    if (!playing) return;
    let raf = 0, prev = performance.now(), acc = 0;
    const tick = (t: number) => {
      raf = requestAnimationFrame(tick);
      acc += ((t - prev) / 1000) * useStore.getState().speed;
      prev = t;
      const adv = Math.floor(acc);
      if (adv > 0) {
        acc -= adv;
        const s = useStore.getState();
        const next = Math.min(s.step + adv, last);
        s.seek(next);
        if (next >= last) s.setPlaying(false);
      }
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [playing, last]);

  // keyboard shortcuts
  useEffect(() => {
    const onKey = (ev: KeyboardEvent) => {
      const el = ev.target as HTMLElement;
      // let focused controls keep their native key behavior (Space on a
      // button must activate the button, not toggle playback)
      if (['INPUT', 'SELECT', 'TEXTAREA', 'BUTTON'].includes(el.tagName)
          || el.getAttribute('role') === 'button') return;
      const s = useStore.getState();
      const jump = ev.shiftKey ? 10 : 1;
      if (ev.code === 'Space') { ev.preventDefault(); s.setPlaying(!s.playing); }
      else if (ev.key === 'ArrowLeft' && !s.playing) s.seek(s.step - jump);
      else if (ev.key === 'ArrowRight' && !s.playing) s.seek(s.step + jump);
      else if (ev.key === 'Home') s.seek(0);
      else if (ev.key === 'End') s.seek(Infinity);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  return (
    <footer id="controls">
      <button title="to start (Home)" onClick={() => seek(0)}>
        <SkipBack size={15} />
      </button>
      <button title="step back (←), pause first" disabled={playing}
        onClick={() => seek(step - 1)}>
        <ChevronLeft size={15} />
      </button>
      <button title="play/pause (Space)" onClick={() => setPlaying(!playing)}>
        {playing ? <Pause size={15} /> : <Play size={15} />}
      </button>
      <button title="step forward (→), pause first" disabled={playing}
        onClick={() => seek(step + 1)}>
        <ChevronRight size={15} />
      </button>
      <button title="to end (End)" onClick={() => seek(Infinity)}>
        <SkipForward size={15} />
      </button>
      <input
        type="range" id="scrubber" min={0} max={last} step={1} value={step}
        onChange={ev => seek(+ev.target.value)}
      />
      <span id="step-label" className="mono">{step} / {last}</span>
      <select value={speed} onChange={ev => setSpeed(+ev.target.value)}
        title="playback speed (steps per second)">
        {[2, 5, 10, 25, 60].map(v => <option key={v} value={v}>{v}/s</option>)}
      </select>
      <RecordButton />
      <span className="key-hint muted">space play, arrows step when paused</span>
    </footer>
  );
}
