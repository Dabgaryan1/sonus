import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import * as Tone from "tone";
import { previewChord } from "./chords";

// Pressing "previous" this many beats or less after a chord starts goes to the chord before it,
// like the previous-track button on a music player.
const SKIP_BACK_GRACE = 0.5;

/**
 * Plays the uploaded MIDI, followed by the selected suggestion as a one-bar chord.
 *
 * Positions are in beats, like the piano roll. The playhead position changes every frame, so it is
 * not React state: components call `subscribe(fn)` to be told the position and draw it themselves.
 */
export function usePlayback(midi, progression, suggestion) {
  const [isPlaying, setIsPlaying] = useState(false);
  const synthRef = useRef(null);
  const listeners = useRef(new Set());
  // Playback position in seconds while not playing.
  const pausedAt = useRef(0);
  // While playing: the audio-clock time playback (re)started, and the position it started from.
  const anchor = useRef({ time: 0, offset: 0 });

  const preview = useMemo(() => (midi ? previewChord(midi, suggestion) : null), [midi, suggestion]);
  const durationBeats = !midi ? 0 : suggestion ? preview.end : midi.endBeat;

  // Where skip back/forward can land: each chord start, or each bar before chords are detected.
  const skipPoints = useMemo(() => {
    if (!midi) return [];
    const points = [0];
    if (progression?.length) {
      for (const seg of progression) points.push(midi.secondsToBeats(seg.start));
    } else {
      for (let b = midi.beatsPerBar; b < midi.endBeat; b += midi.beatsPerBar) points.push(b);
    }
    if (suggestion) points.push(preview.start);
    return [...new Set(points)].sort((a, b) => a - b);
  }, [midi, progression, suggestion, preview]);

  // Callbacks below are stable, so they read current values from here.
  const latest = useRef({});
  latest.current = { midi, durationBeats, skipPoints };

  const currentSeconds = useCallback(() => {
    if (Tone.getTransport().state !== "started") return pausedAt.current;
    // Measured against what is audible now, not the Transport's scheduling look-ahead.
    const { time, offset } = anchor.current;
    return offset + Math.max(0, Tone.immediate() - time);
  }, []);

  const startFrom = useCallback((seconds) => {
    const transport = Tone.getTransport();
    if (transport.state === "started") {
      synthRef.current?.releaseAll();
      transport.pause();
    }
    const time = Tone.now();
    transport.start(time, seconds);
    anchor.current = { time, offset: seconds };
  }, []);

  const getPositionBeats = useCallback(() => {
    const { midi } = latest.current;
    return midi ? midi.secondsToBeats(currentSeconds()) : 0;
  }, [currentSeconds]);

  const emit = useCallback(() => {
    const beats = getPositionBeats();
    for (const fn of listeners.current) fn(beats);
  }, [getPositionBeats]);

  const subscribe = useCallback(
    (fn) => {
      listeners.current.add(fn);
      fn(getPositionBeats());
      return () => listeners.current.delete(fn);
    },
    [getPositionBeats],
  );

  const stop = useCallback(() => {
    Tone.getTransport().stop();
    synthRef.current?.releaseAll();
    pausedAt.current = 0;
    setIsPlaying(false);
    emit();
  }, [emit]);

  const pause = useCallback(() => {
    const transport = Tone.getTransport();
    if (transport.state === "started") pausedAt.current = currentSeconds();
    transport.pause();
    synthRef.current?.releaseAll();
    setIsPlaying(false);
    emit();
  }, [currentSeconds, emit]);

  const play = useCallback(async () => {
    const { midi, durationBeats } = latest.current;
    if (!midi) return;

    // Browsers only allow audio after the user interacts with the page; Play is that interaction.
    await Tone.start();
    if (latest.current.midi !== midi) return; // file changed while audio was starting
    if (Tone.getTransport().state === "started") return;
    if (!synthRef.current) synthRef.current = createSynth();

    if (pausedAt.current >= midi.beatsToSeconds(durationBeats) - 0.01) pausedAt.current = 0;
    startFrom(pausedAt.current);
    setIsPlaying(true);
  }, [startFrom]);

  const toggle = useCallback(() => {
    if (Tone.getTransport().state === "started") pause();
    else play();
  }, [pause, play]);

  const seek = useCallback(
    (beats) => {
      const { midi, durationBeats } = latest.current;
      if (!midi) return;
      const seconds = midi.beatsToSeconds(Math.min(Math.max(0, beats), durationBeats));
      pausedAt.current = seconds;
      // While playing, restart from the new spot so notes after it are scheduled cleanly.
      if (Tone.getTransport().state === "started") startFrom(seconds);
      emit();
    },
    [emit, startFrom],
  );

  const skipBack = useCallback(() => {
    const now = getPositionBeats();
    const earlier = latest.current.skipPoints.filter((p) => p < now - SKIP_BACK_GRACE);
    seek(earlier.length ? earlier[earlier.length - 1] : 0);
  }, [getPositionBeats, seek]);

  const skipForward = useCallback(() => {
    const now = getPositionBeats();
    const next = latest.current.skipPoints.find((p) => p > now + 1e-3);
    if (next !== undefined) seek(next);
  }, [getPositionBeats, seek]);

  // Schedule the uploaded notes. A new file (or a reset) stops playback and starts from the top.
  useEffect(() => {
    if (!midi) return;
    const part = createPart(
      midi.notes.map((n) => {
        const time = midi.beatsToSeconds(n.start);
        return {
          time,
          duration: Math.max(0.05, midi.beatsToSeconds(n.start + n.duration) - time),
          pitch: n.pitch,
          velocity: n.velocity,
        };
      }),
      synthRef,
    );
    return () => {
      part.dispose();
      Tone.getTransport().stop();
      synthRef.current?.releaseAll();
      pausedAt.current = 0;
      setIsPlaying(false);
    };
  }, [midi]);

  // Schedule the suggested chord. Selecting another suggestion swaps it, even mid-playback.
  useEffect(() => {
    if (!midi || !preview.pitches.length) return;
    const time = midi.beatsToSeconds(preview.start);
    // Release slightly early so the chord has faded by the time playback stops.
    const duration = (midi.beatsToSeconds(preview.end) - time) * 0.9;
    const part = createPart(
      preview.pitches.map((pitch) => ({ time, duration, pitch, velocity: 0.7 })),
      synthRef,
    );
    return () => part.dispose();
  }, [midi, preview]);

  // While playing, report the position every frame and stop at the end.
  useEffect(() => {
    if (!isPlaying) return;
    let frame;
    const tick = () => {
      const { midi, durationBeats } = latest.current;
      if (midi && currentSeconds() >= midi.beatsToSeconds(durationBeats)) {
        stop();
        return;
      }
      emit();
      frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [isPlaying, currentSeconds, emit, stop]);

  // Free the synth when the app unmounts.
  useEffect(
    () => () => {
      Tone.getTransport().stop();
      synthRef.current?.dispose();
      synthRef.current = null;
    },
    [],
  );

  return {
    isPlaying,
    play,
    pause,
    toggle,
    stop,
    seek,
    skipBack,
    skipForward,
    durationBeats,
    getPositionBeats,
    subscribe,
  };
}

function createSynth() {
  const synth = new Tone.PolySynth(Tone.Synth, {
    oscillator: { type: "triangle" },
    envelope: { attack: 0.005, decay: 0.3, sustain: 0.4, release: 0.8 },
  }).toDestination();
  synth.maxPolyphony = 64;
  synth.volume.value = -10;
  return synth;
}

/** Schedules notes (times in seconds) on the Transport. Plays through whatever synth exists at the time. */
function createPart(events, synthRef) {
  const part = new Tone.Part((time, ev) => {
    synthRef.current?.triggerAttackRelease(
      Tone.Frequency(ev.pitch, "midi").toFrequency(),
      ev.duration,
      time,
      ev.velocity,
    );
  }, events);
  part.start(0);
  return part;
}
