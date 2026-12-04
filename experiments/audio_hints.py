"""Send game-generated audio to the reward memory and calibrate it in a practice maze."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from game import Action, NeuralWorldEnv
from game.objects import Coordinate, GameState
from music.audio_reward import AudioRewardMemory
from music.direction_cues import Cue, cue_for_action

MOVES = tuple(action for action in Action if action != Action.NOOP)
PRACTICE_MAZE = ("#####", "#.#.#", "#.PG#", "#..B#", "#####")


def maze_orientations(layout: tuple[str, ...]) -> tuple[tuple[str, ...], ...]:
    rotations = [layout]
    for _ in range(3):
        layout = tuple("".join(column) for column in zip(*reversed(layout)))
        rotations.append(layout)
    return tuple(rotations)


class AudioHints:
    """Translate candidate moves to their actual sound buffers."""

    def __init__(
        self, waveforms: Mapping[Cue, np.ndarray], sample_rate: int, *,
        swapped: bool, automatic_practice: bool = True, relative_pitch: bool = False,
    ) -> None:
        self.waveforms = waveforms
        self.swapped = swapped
        self.listener = AudioRewardMemory(sample_rate, relative_pitch=relative_pitch)
        self.practice_scores: list[float] = []
        if not automatic_practice:
            return
        for layout in maze_orientations(PRACTICE_MAZE):
            env = NeuralWorldEnv(layout=layout, max_steps=1)
            try:
                for action in MOVES:
                    env.reset()
                    pcm = self.waveforms[cue_for_action(env.state, action)]
                    _, actual_reward, _, _, _ = env.step(action)
                    self.listener.learn(pcm, actual_reward)
            finally:
                env.close()

    def previews(
        self, state: GameState, *, static_distances: Mapping[Coordinate, int] | None = None,
    ) -> dict[Action, Cue]:
        return {action: cue_for_action(state, action, static_distances=static_distances) for action in MOVES}

    def clips(
        self, cues: Mapping[Action, Cue], *, waveforms: Mapping[Cue, np.ndarray] | None = None,
    ) -> list[np.ndarray]:
        bank = self.waveforms if waveforms is None else waveforms
        return [bank[cues[action]] for action in MOVES]

    def preferred_actions(
        self, state: GameState, *, static_distances: Mapping[Coordinate, int] | None = None,
    ) -> tuple[tuple[Action, ...], dict[Action, Cue]]:
        cues = self.previews(state, static_distances=static_distances)
        indices = self.listener.preferred_indices(self.clips(cues))
        return tuple(MOVES[index] for index in indices), cues
