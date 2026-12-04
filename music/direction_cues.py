"""Direction feedback for the generated mazes."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

import numpy as np

from game.objects import Action, Coordinate, GameState
from game.physics import apply_action

Cue = Literal["closer", "farther", "blocked", "neutral"]

# Two notes per cue keep duration and volume comparable across conditions.
PITCHES: dict[Cue, tuple[int, int]] = {
    "closer": (72, 79),
    "farther": (72, 65),
    "blocked": (50, 49),
    "neutral": (69, 69),
}


def cue_for_action(state: GameState, action: Action, distances: Mapping[Coordinate, int]) -> Cue:
    preview = apply_action(state, action)
    if preview.collided or not preview.moved:
        return "blocked"
    if distances[preview.state.player] < distances[state.player]:
        return "closer"
    return "farther"


def cue_pcm(cue: Cue, sample_rate: int, channels: int) -> np.ndarray:
    """Render a short two-note cue with soft attack and release."""
    time = np.arange(round(sample_rate * 0.105)) / sample_rate
    envelope = np.minimum(1.0, np.minimum(time / 0.008, (time[-1] - time) / 0.025))
    notes = [
        np.sin(2 * np.pi * (440 * 2 ** ((pitch - 69) / 12)) * time) * envelope
        for pitch in PITCHES[cue]
    ]
    gap = np.zeros(round(sample_rate * 0.020))
    pcm = (np.concatenate((notes[0], gap, notes[1])) * 9000).astype(np.int16)
    return pcm if channels == 1 else np.repeat(pcm[:, None], channels, axis=1)
