"""Evaluate major/minor recognition on original, held-out musical phrases."""

from __future__ import annotations

import argparse
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from music.tonality import MODES, Mode, ModeClassifier, pitch_profile

SAMPLE_RATE = 16000
PITCH_NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
TRAIN_KEYS = (0, 2, 5, 7, 10)
TEST_KEYS = (1, 4, 8, 11)


# Four two-beat bars. The melody uses pitches shared by the parallel modes.
# A fourth bar with an open fifth is shared by both harmonizations.
@dataclass(frozen=True)
class Phrase:
    name: str
    bpm: int
    harmony: tuple[str, str, str]
    melody: tuple[int, ...]


TRAIN_PHRASES = (
    Phrase("practice-01", 100, ("I", "IV", "V"), (0, 2, 7, 5, 5, 7, 12, 7, 7, 5, 2, 7, 12, 7, 2, 0)),
    Phrase("practice-02", 112, ("I", "I", "V"), (7, 7, 5, 2, 0, 5, 7, 12, 7, 2, 5, 7, 7, 5, 2, 0)),
    Phrase("practice-03", 94, ("I", "V", "IV"), (12, 7, 5, 7, 7, 2, 5, 7, 5, 12, 7, 5, 7, 2, 0, 0)),
    Phrase("practice-04", 106, ("I", "IV", "V"), (0, 0, 7, 12, 12, 7, 5, 7, 2, 5, 7, 2, 0, 2, 7, 0)),
    Phrase("practice-05", 118, ("I", "V", "IV"), (7, 12, 7, 2, 2, 7, 5, 2, 5, 7, 5, 12, 12, 7, 5, 0)),
    Phrase("practice-06", 88, ("I", "I", "V"), (12, 12, 7, 5, 7, 2, 0, 7, 7, 7, 2, 7, 5, 2, 0, 0)),
)
TEST_PHRASES = (
    Phrase("test-01", 91, ("IV", "I", "V"), (5, 12, 5, 7, 7, 5, 2, 0, 2, 7, 12, 7, 12, 5, 2, 0)),
    Phrase("test-02", 114, ("I", "IV", "I"), (0, 7, 0, 2, 5, 12, 7, 5, 7, 12, 12, 7, 5, 7, 2, 0)),
    Phrase("test-03", 103, ("V", "IV", "I"), (7, 5, 7, 2, 12, 5, 7, 12, 0, 2, 7, 0, 7, 2, 0, 0)),
    Phrase("test-04", 98, ("IV", "I", "V"), (12, 12, 7, 5, 0, 7, 5, 2, 7, 2, 7, 7, 12, 7, 0, 0)),
)


def _add_note(track: np.ndarray, pitch: int, start: int, stop: int, gain: float) -> None:
    time = np.arange(stop - start) / SAMPLE_RATE
    phase = 2 * np.pi * (440 * 2 ** ((pitch - 69) / 12)) * time
    envelope = np.minimum(1, np.minimum(time / 0.015, (time[-1] - time) / 0.045))
    track[start:stop] += gain * envelope * (np.sin(phase) + 0.10 * np.sin(2 * phase))


def render_phrase(phrase: Phrase, key: int, mode: Mode, *, with_harmony: bool = True) -> np.ndarray:
    samples_per_slot = SAMPLE_RATE * 30 / phrase.bpm
    track = np.zeros(round(len(phrase.melody) * samples_per_slot))
    for slot, note in enumerate(phrase.melody):
        start = round(slot * samples_per_slot)
        stop = round((slot + 0.93) * samples_per_slot)
        _add_note(track, 60 + key + note, start, stop, 0.17)

    if with_harmony:
        third = 4 if mode == "major" else 3
        chords = {"I": (0, third, 7), "IV": (5, 5 + third, 12), "V": (7, 11, 14)}
        progression = (*[chords[name] for name in phrase.harmony], (0, 7))
        for bar, chord in enumerate(progression):
            start = round(bar * 4 * samples_per_slot)
            stop = round((bar + 1) * 4 * samples_per_slot)
            _add_note(track, 36 + key + chord[0], start, stop, 0.22)
            for interval in chord[1:]:
                _add_note(track, 48 + key + interval, start, stop, 0.15)
    return np.rint(track * 32767).astype("<i2")


def _write_wave(path: Path, pcm: np.ndarray) -> None:
    with wave.open(str(path), "wb") as output:
        output.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        output.writeframes(pcm.tobytes())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wav-out", type=Path, help="Save the held-out audio as WAV files")
    args = parser.parse_args()

    examples = [
        (pitch_profile(render_phrase(phrase, key, mode), SAMPLE_RATE), mode)
        for phrase in TRAIN_PHRASES
        for key in TRAIN_KEYS
        for mode in MODES
    ]
    classifier = ModeClassifier(examples)
    if args.wav_out is not None:
        args.wav_out.mkdir(parents=True, exist_ok=True)

    print(f"Training: {len(examples)} clips from {len(TRAIN_PHRASES)} melodies.")
    print("Held-out melody    Key    Major clip ->    Minor clip ->")
    correct = both_correct = melody_only_correct = 0
    for phrase in TEST_PHRASES:
        for key in TEST_KEYS:
            melody_pcm = render_phrase(phrase, key, "major", with_harmony=False)
            melody_prediction = classifier.predict(pitch_profile(melody_pcm, SAMPLE_RATE))
            melody_only_correct += sum(melody_prediction == mode for mode in MODES)
            predictions = []
            for mode in MODES:
                pcm = render_phrase(phrase, key, mode)
                prediction = classifier.predict(pitch_profile(pcm, SAMPLE_RATE))
                predictions.append(prediction)
                correct += prediction == mode
                if args.wav_out is not None:
                    _write_wave(args.wav_out / f"{phrase.name}-{PITCH_NAMES[key]}-{mode}.wav", pcm)
            both_correct += tuple(predictions) == MODES
            print(f"{phrase.name:18} {PITCH_NAMES[key]:6} {predictions[0]:16} {predictions[1]}")
    pairs = len(TEST_PHRASES) * len(TEST_KEYS)
    total = pairs * len(MODES)
    print(f"\nHeld-out accuracy: {correct}/{total} ({correct / total:.1%}).")
    print(f"Both modes correct: {both_correct}/{pairs} matched pairs.")
    print(f"Melody-only control: {melody_only_correct}/{total} ({melody_only_correct / total:.1%}).")
    print("Chance baseline: 50.0% per clip.")
    if args.wav_out is not None:
        print(f"Saved {total} held-out clips to {args.wav_out}")


if __name__ == "__main__":
    main()
