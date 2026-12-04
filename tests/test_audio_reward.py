import pytest

from experiments.audio_hints import AudioHints
from game import Action
from game.layouts import parse_layout, switch_maze
from game.physics import apply_action, shortest_solution_steps
from music.audio_reward import AudioRewardMemory
from music.direction_cues import PITCHES, cue_pcm


def test_memory_can_learn_opposite_preferences_from_the_same_audio() -> None:
    major = cue_pcm("closer", 44100, 1)
    minor = cue_pcm("farther", 44100, 1)
    listener = AudioRewardMemory(44100)
    assert listener.preferred_indices([major, minor]) == (0, 1)
    listener.learn(major, -1)
    listener.learn(minor, 1)
    assert listener.preferred_indices([major, minor // 2]) == (1,)
    another_listener = AudioRewardMemory(44100)
    another_listener.learn(major, 1)
    another_listener.learn(minor, -1)
    assert another_listener.preferred_indices([major // 2, minor]) == (0,)


@pytest.mark.parametrize("swapped", [False, True])
def test_practice_transfers_to_a_new_switch_maze_with_either_sound_assignment(swapped: bool) -> None:
    clips = {cue: cue_pcm(cue, 44100, 2) for cue in PITCHES}
    if swapped:
        clips["closer"], clips["farther"] = clips["farther"], clips["closer"]
    audio = AudioHints(clips, 44100, swapped=swapped)
    state, _, _ = parse_layout(switch_maze(0))
    steps = shortest_solution_steps(state)
    assert steps == 24
    assert audio.listener.training_moves == 16
    for _ in range(steps):
        actions, _ = audio.preferred_actions(state)
        state = apply_action(state, actions[0]).state
    assert state.player == state.goal and state.box == state.switch
