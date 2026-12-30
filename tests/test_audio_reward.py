from unittest.mock import patch

import pytest

from experiments.audio_hints import AudioHints
from experiments.audio_practice import PRACTICE_ROOTS, TEST_ROOTS, AudioPractice
from experiments.sound_comparison import Comparison
from game import Action
from game.layouts import parse_layout, switch_maze
from game.physics import apply_action, shortest_solution_steps
from music.audio_reward import AudioRewardMemory
from music.direction_cues import PITCHES, cue_pcm, three_note_pcm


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


@pytest.mark.parametrize("swapped", [False, True])
def test_visible_practice_begins_empty_and_scores_only_held_out_choices(swapped: bool) -> None:
    practice = AudioPractice(22050, 1, seed=0, swapped=swapped)
    assert practice.audio.listener.training_moves == 0
    assert len(practice.tests) == 8
    assert practice.audio.practice_scores == [0.25]
    with patch.object(practice.audio.listener, "learn", wraps=practice.audio.listener.learn) as learn:
        for _ in range(8):
            practice.step()
        trained = {call.args[0].tobytes() for call in learn.call_args_list}
    evaluated = {clip.tobytes() for clips, _ in practice.tests for clip in clips}
    heard_roots = sum(
        any(clip.tobytes() in trained for clip in bank.values()) for bank in practice.practice_sounds
    )
    assert heard_roots > 1
    assert trained.isdisjoint(evaluated)
    assert trained.isdisjoint(clip.tobytes() for clip in practice.audio.waveforms.values())
    for root in TEST_ROOTS:
        for third in (3, 4):
            assert three_note_pcm((root, root + third, root + 7), 22050, 1).tobytes() in evaluated
    assert practice.test_score() > 0.75
    assert len(practice.audio.practice_scores) == 9
    assert practice.audio.listener.training_moves == 8
    assert all(0 <= score <= 1 for score in practice.audio.practice_scores)


def test_switch_maze_audio_learner_does_not_call_the_static_wall_model() -> None:
    practice = AudioPractice(44100, 1, seed=0, swapped=False)
    for _ in range(8):
        practice.step()

    class CountingPlanner:
        calls = 0

        def select_action(self, *_args, **_kwargs) -> Action:
            self.calls += 1
            return Action.NOOP

    planner = CountingPlanner()
    pair = Comparison(seed=0, max_steps=24, control="silent", first=0, watch=True,
                      maze_kind="switch_maze", audio_hints=practice.audio)
    for _ in range(24):
        pair.advance_ai(planner)
    assert planner.calls == 0
    result = pair.result()
    assert result is not None
    assert set(result["conditions"]) == {"explorer", "audio_learner"}
    assert result["conditions"]["audio_learner"]["outcome"] == "goal"
    assert result["audio_learning"]["held_out_goal_probability"] == practice.audio.practice_scores
    assert result["audio_learning"]["practice_root_midi"] == PRACTICE_ROOTS
    assert result["audio_learning"]["test_root_midi"] == TEST_ROOTS
    assert result["audio_learning"]["comparison_root_midi"] == TEST_ROOTS[0]


def test_large_maze_practice_learns_from_episodes_and_transfers_without_a_checkpoint() -> None:
    practice = AudioPractice(22050, 1, seed=0, swapped=False, maze_size=25)
    assert practice.audio.practice_scores == [0.25]
    assert practice.env.width == practice.env.height == 25
    for step in range(64):
        practice.step(finish=step == 63)
    assert practice.start_distance > 1
    assert practice.audio.listener.training_moves == 64
    assert len(practice.audio.practice_scores) == 65
    assert practice.audio.practice_scores[-1] > 0.6

    pair = Comparison(0, 202, "silent", 0, watch=True, audio_hints=practice.audio, maze_size=25)
    for _ in range(pair.max_steps):
        pair.advance_ai(None)
    report = pair.result()
    assert report is not None and report["maze_size"] == 25
    assert report["conditions"]["audio_learner"]["outcome"] == "goal"
    assert report["conditions"]["audio_learner"]["steps"] == report["shortest_steps"] == 202
    assert report["conditions"]["explorer"]["outcome"] == "step_limit"
