"""Direction feedback for the generated mazes."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

import numpy as np

from game.objects import Action, Coordinate, GameState
from game.physics import apply_action, shortest_solution_steps

Cue = Literal["closer", "farther", "blocked", "neutral"]

# Major and minor share the same root and fifth. Blocked uses the minor triad one octave lower.
PITCHES: dict[Cue, tuple[int, int, int]] = {
    "closer": (60, 64, 67),
    "farther": (60, 63, 67),
    "blocked": (48, 51, 55),
    "neutral": (64, 64, 64),
}


def cue_for_action(
    state: GameState, action: Action, *, static_distances: Mapping[Coordinate, int] | None = None,
) -> Cue:
    preview = apply_action(state, action)
    if preview.collided or not preview.moved:
        return "blocked"
    if static_distances is not None and not preview.pushed:
        # Generated mazes park the box in an immovable corner. One distance
        # field is exact for every player position on that board.
        after = static_distances.get(preview.state.player)
        before = static_distances.get(state.player)
    else:
        after = shortest_solution_steps(preview.state)
        before = shortest_solution_steps(state) if after is not None else None
    if after is None:
        return "blocked"
    if before is None or after < before:
        return "closer"
    return "farther"


def cue_pcm(cue: Cue, sample_rate: int, channels: int) -> np.ndarray:
    return three_note_pcm(PITCHES[cue], sample_rate, channels)


def three_note_pcm(pitches: tuple[int, int, int], sample_rate: int, channels: int) -> np.ndarray:
    """Render three MIDI pitches as a short arpeggio with matched timing and amplitude."""
    note_samples = round(sample_rate * 0.080)
    gap_samples = round(sample_rate * 0.020)
    time = np.arange(note_samples) / sample_rate
    envelope = np.minimum(1.0, np.minimum(time / 0.008, (time[-1] - time) / 0.025))
    pcm = np.zeros(len(pitches) * note_samples + (len(pitches) - 1) * gap_samples, dtype=np.int16)
    for index, pitch in enumerate(pitches):
        start = index * (note_samples + gap_samples)
        frequency = 440 * 2 ** ((pitch - 69) / 12)
        wave = np.sin(2 * np.pi * frequency * time) * envelope
        pcm[start : start + note_samples] = (wave * 9000).astype(np.int16)
    return pcm if channels == 1 else np.repeat(pcm[:, None], channels, axis=1)
