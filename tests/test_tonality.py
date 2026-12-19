import wave
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from experiments.tonality import (
    SAMPLE_RATE,
    TEST_KEYS,
    TEST_PHRASES,
    TRAIN_KEYS,
    TRAIN_PHRASES,
    main,
    render_phrase,
    validate_split,
)


def test_holdout_uses_new_melodies_keys_and_matched_harmonizations() -> None:
    assert {phrase.melody for phrase in TRAIN_PHRASES}.isdisjoint(phrase.melody for phrase in TEST_PHRASES)
    assert set(TRAIN_KEYS).isdisjoint(TEST_KEYS)
    example = TRAIN_PHRASES[0]
    transposed = replace(example, name="renamed", bpm=120, melody=tuple(note + 2 for note in example.melody))
    with pytest.raises(ValueError, match="different melodies"):
        validate_split(TRAIN_PHRASES, (transposed,), TRAIN_KEYS, TEST_KEYS)
    with pytest.raises(ValueError, match="different keys"):
        validate_split(TRAIN_PHRASES, TEST_PHRASES, TRAIN_KEYS, TRAIN_KEYS)
    for phrase in TEST_PHRASES:
        key = TEST_KEYS[0]
        major = render_phrase(phrase, key, "major")
        minor = render_phrase(phrase, key, "minor")
        last_bar = round(12 * SAMPLE_RATE * 30 / phrase.bpm)
        assert not np.array_equal(major[:last_bar], minor[:last_bar])
        np.testing.assert_array_equal(major[last_bar:], minor[last_bar:])
        np.testing.assert_array_equal(
            render_phrase(phrase, key, "major", with_harmony=False),
            render_phrase(phrase, key, "minor", with_harmony=False),
        )


def test_tonality_cli_scores_and_exports_held_out_audio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("sys.argv", ["tonality", "--wav-out", str(tmp_path)])
    main()
    output = capsys.readouterr().out
    assert "Held-out accuracy: 32/32" in output
    assert "Both modes correct: 16/16" in output
    assert "Melody-only control: 16/32 (50.0%)" in output
    exported = sorted(tmp_path.glob("*.wav"))
    assert len(exported) == 32
    assert all(path.name.startswith("test-") for path in exported)
    with wave.open(str(exported[0]), "rb") as recording:
        assert recording.getframerate() == SAMPLE_RATE
        assert recording.getnchannels() == 1
        assert recording.getsampwidth() == 2
        assert recording.getnframes() > SAMPLE_RATE
