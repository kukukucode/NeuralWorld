"""Send game-generated audio to the reward memory and calibrate it in a practice maze."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from game import Action, NeuralWorldEnv
from game.objects import GameState
from music.audio_reward import AudioRewardMemory
from music.direction_cues import Cue, cue_for_action

MOVES = tuple(action for action in Action if action != Action.NOOP)
_PRACTICE_MAZE = ("#####", "#.#.#", "#.PG#", "#..B#", "#####")


class AudioHints:
    """Translate candidate moves to their actual sound buffers."""

    def __init__(self, waveforms: Mapping[Cue, np.ndarray], sample_rate: int, *, swapped: bool) -> None:
        self.waveforms = waveforms
        self.swapped = swapped
        self.listener = AudioRewardMemory(sample_rate)
        layout = _PRACTICE_MAZE
        for _ in range(4):
            env = NeuralWorldEnv(layout=layout, max_steps=1)
            try:
                for action in MOVES:
                    env.reset()
                    pcm = self.waveforms[cue_for_action(env.state, action)]
                    _, actual_reward, _, _, _ = env.step(action)
                    self.listener.learn(pcm, actual_reward)
            finally:
                env.close()
            layout = tuple("".join(column) for column in zip(*reversed(layout)))

    def preferred_actions(self, state: GameState) -> tuple[tuple[Action, ...], dict[Action, Cue]]:
        cues = {action: cue_for_action(state, action) for action in MOVES}
        indices = self.listener.preferred_indices([self.waveforms[cue] for cue in cues.values()])
        return tuple(MOVES[index] for index in indices), cues
