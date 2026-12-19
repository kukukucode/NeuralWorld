"""Evaluate major/minor recognition on original, held-out musical phrases."""

from __future__ import annotations

import argparse
import json
import wave
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

import numpy as np

from music.tonality import MODES, Mode, ModeClassifier, pitch_profile

SAMPLE_RATE = 16000
PITCH_NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")


# Four two-beat bars. The melody uses pitches shared by the parallel modes.
# A fourth bar with an open fifth is shared by both harmonizations.
@dataclass(frozen=True)
class Phrase:
    name: str
    bpm: int
    harmony: tuple[str, str, str]
    melody: tuple[int, ...]


def _load_corpus(split: str) -> tuple[tuple[int, ...], tuple[Phrase, ...]]:
    data = json.loads(files("music").joinpath(f"tonality_{split}.json").read_text(encoding="utf-8"))
    phrases = tuple(
        Phrase(item["name"], item["bpm"], tuple(item["harmony"]), tuple(item["melody"]))
        for item in data["phrases"]
    )
    return tuple(data["keys"]), phrases


TRAIN_KEYS, TRAIN_PHRASES = _load_corpus("practice")
TEST_KEYS, TEST_PHRASES = _load_corpus("holdout")


def validate_split(
    practice: tuple[Phrase, ...], holdout: tuple[Phrase, ...],
    practice_keys: tuple[int, ...], holdout_keys: tuple[int, ...],
) -> None:
    offsets = {tuple(note - phrase.melody[0] for note in phrase.melody) for phrase in practice}
    names = {phrase.name for phrase in practice}
    if any(
        phrase.name in names or tuple(note - phrase.melody[0] for note in phrase.melody) in offsets
        for phrase in holdout
    ):
        raise ValueError("Practice and holdout must use different melodies, including transpositions.")
    if set(practice_keys).intersection(holdout_keys):
        raise ValueError("Practice and holdout must use different keys.")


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

    validate_split(TRAIN_PHRASES, TEST_PHRASES, TRAIN_KEYS, TEST_KEYS)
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
