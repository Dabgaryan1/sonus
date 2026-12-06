import { useEffect, useState } from "react";
import { formatDuration } from "../lib/midi";
import "./PlaybackControls.css";

// Space toggles play/pause, except where it already means something (buttons, form fields, links).
const SPACE_IGNORED = "button, input, textarea, select, a, [contenteditable], [role='radio']";

/** Play/pause, stop, and skip controls with the current time and bar. */
export function PlaybackControls({ midi, playback, hasChords }) {
  const { isPlaying, toggle, stop, skipBack, skipForward, subscribe, durationBeats } = playback;
  const totalBars = Math.max(1, Math.ceil(durationBeats / midi.beatsPerBar - 1e-6));
  const [pos, setPos] = useState({ seconds: 0, bar: 1 });

  // Re-render only when the displayed second or bar changes, not every frame.
  useEffect(
    () =>
      subscribe((beats) => {
        const seconds = Math.floor(midi.beatsToSeconds(beats));
        const bar = Math.min(totalBars, Math.floor(beats / midi.beatsPerBar + 1e-6) + 1);
        setPos((prev) => (prev.seconds === seconds && prev.bar === bar ? prev : { seconds, bar }));
      }),
    [subscribe, midi, totalBars],
  );

  useEffect(() => {
    function onKeyDown(e) {
      if (e.code !== "Space" || e.repeat || e.altKey || e.ctrlKey || e.metaKey) return;
      if (e.target instanceof Element && e.target.closest(SPACE_IGNORED)) return;
      e.preventDefault();
      toggle();
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [toggle]);

  const unit = hasChords ? "chord" : "bar";

  return (
    <div className="transport" role="group" aria-label="Playback">
      <div className="transport-buttons">
        <TransportButton label={`Previous ${unit}`} onClick={skipBack}>
          <path d="M6 5h2v14H6zM19 5v14L9 12z" />
        </TransportButton>
        <TransportButton label={isPlaying ? "Pause" : "Play"} onClick={toggle} primary>
          {isPlaying ? <path d="M7 5h4v14H7zM13 5h4v14h-4z" /> : <path d="M8 5v14l11-7z" />}
        </TransportButton>
        <TransportButton label="Stop" onClick={stop}>
          <path d="M7 7h10v10H7z" />
        </TransportButton>
        <TransportButton label={`Next ${unit}`} onClick={skipForward}>
          <path d="M16 5h2v14h-2zM5 5v14l10-7z" />
        </TransportButton>
      </div>

      <span className="transport-time">
        {formatDuration(pos.seconds)}
        <span className="transport-total"> / {formatDuration(midi.beatsToSeconds(durationBeats))}</span>
      </span>
      <span className="transport-bar">
        Bar {pos.bar} of {totalBars}
      </span>
      <span className="transport-hint">Space to play or pause</span>
    </div>
  );
}

function TransportButton({ label, onClick, primary, children }) {
  return (
    <button
      type="button"
      className={`transport-btn${primary ? " is-primary" : ""}`}
      onClick={onClick}
      aria-label={label}
      title={label}
    >
      <svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true">
        {children}
      </svg>
    </button>
  );
}
