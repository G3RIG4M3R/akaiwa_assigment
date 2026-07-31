// Records the board canvas to a downloadable video while the replay plays.
// Starts playback from step 0; recording stops (and saves) when playback
// ends or is paused.

import { Square, Video } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';

import { useStore } from '../store';

export function RecordButton() {
  const replay = useStore(s => s.replay);
  const viewMode = useStore(s => s.viewMode);
  const playing = useStore(s => s.playing);
  const [recording, setRecording] = useState(false);
  const recRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<BlobPart[]>([]);

  useEffect(() => {
    if (recording && !playing) {
      recRef.current?.stop();
      setRecording(false);
    }
  }, [recording, playing]);

  if (!replay || viewMode !== 'single'
      || typeof MediaRecorder === 'undefined') return null;

  const start = () => {
    // whichever renderer is on screen
    const canvas = (document.getElementById('board')
      ?? document.getElementById('board-3d')) as HTMLCanvasElement | null;
    if (!canvas) return;
    const stream = canvas.captureStream(30);
    let rec: MediaRecorder;
    try {
      rec = new MediaRecorder(stream, { mimeType: 'video/webm' });
    } catch {
      rec = new MediaRecorder(stream); // browser picks its container
    }
    chunksRef.current = [];
    rec.ondataavailable = ev => { if (ev.data.size) chunksRef.current.push(ev.data); };
    rec.onstop = () => {
      const blob = new Blob(chunksRef.current, { type: rec.mimeType || 'video/webm' });
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      const name = useStore.getState().loadedReplayName ?? 'akaiwa';
      a.download = name.replace(/\.json$/, '') + '.webm';
      a.click();
      URL.revokeObjectURL(a.href);
    };
    rec.start();
    recRef.current = rec;
    setRecording(true);
    const s = useStore.getState();
    s.seek(0);
    s.setPlaying(true);
  };

  return (
    <button
      className={recording ? 'recording' : ''}
      title={recording
        ? 'stop and save the video'
        : 'record playback to a video file (plays from the start; pausing stops and saves)'}
      onClick={() => (recording ? useStore.getState().setPlaying(false) : start())}
    >
      {recording ? <Square size={15} /> : <Video size={15} />}
    </button>
  );
}
