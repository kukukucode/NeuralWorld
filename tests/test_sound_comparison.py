import json
from pathlib import Path

import pygame
import pytest

from experiments.sound_comparison import Comparison, main
from game import Action
from game.layouts import maze_distances, parse_layout
from game.physics import apply_action, shortest_solution_steps
from music.direction_cues import PITCHES, cue_for_action, cue_pcm


def test_hint_predicts_blocking_and_distance_changes_without_moving() -> None:
    state, _, _ = parse_layout(("#####", "#P.G#", "#.###", "#B###", "#####"))
    distances = maze_distances(state)
    assert cue_for_action(state, Action.RIGHT) == "closer"
    assert cue_for_action(state, Action.DOWN) == "farther"
    assert cue_for_action(state, Action.LEFT) == "blocked"
    assert state.player == (1, 1) and state.step_count == 0
    moved = apply_action(state, Action.RIGHT).state
    assert distances[moved.player] == distances[state.player] - 1


def test_hints_distinguish_major_and_minor_with_matched_timing() -> None:
    major, minor = PITCHES["closer"], PITCHES["farther"]
    assert major[::2] == minor[::2]
    assert major[1] - major[0] == 4
    assert minor[1] - minor[0] == 3
    assert PITCHES["blocked"] == tuple(pitch - 12 for pitch in minor)
    for cue in PITCHES:
        assert cue_pcm(cue, 44100, 2).shape == (12348, 2)


def test_box_gate_hint_rewards_a_push_that_opens_the_route() -> None:
    pair = Comparison(seed=42, max_steps=200, control="silent", first=1, box_gate=True)
    trial = pair.trials[1]
    for action in (Action.LEFT, Action.LEFT, Action.DOWN, Action.DOWN, Action.DOWN):
        pair.apply(action, preview=False)
    before = shortest_solution_steps(trial.env.state)
    assert before is not None
    assert pair.apply(Action.DOWN, preview=True) == "closer"
    assert trial.pushes == 0
    pair.apply(Action.DOWN, preview=False)
    assert trial.pushes == 1
    assert shortest_solution_steps(trial.env.state) == before - 1


def test_trial_order_records_actual_input_and_detects_interleaving() -> None:
    pair = Comparison(seed=42, max_steps=1, control="silent", first=0)
    assert pair.trials[0].env.state == pair.trials[1].env.state
    pair.active = 1
    assert pair.apply(Action.RIGHT, preview=True) in {"blocked", "farther", "closer"}
    assert pair.trials[1].steps == 0
    pair.active = 0
    assert pair.apply(Action.RIGHT, preview=True) is None
    pair.apply(Action.RIGHT, preview=False)
    assert pair.result() is None
    pair.active = 1
    pair.apply(Action.RIGHT, preview=False)
    result = pair.result()
    assert result is not None
    assert result["order"] == ["hint", "silent"]
    assert result["interleaved"] is True
    assert result["conditions"]["hint"]["steps"] == 1
    assert result["conditions"]["silent"]["preview_requests"] == 1


def test_cli_plays_audio_and_saves_pairs_after_condition_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    output = tmp_path / "results.jsonl"
    monkeypatch.setattr("sys.argv", [
        "sound_comparison", "--seed", "42", "--max-steps", "1", "--output", str(output),
    ])

    def key(k: int, mod: int = 0) -> pygame.event.Event:
        return pygame.event.Event(pygame.KEYDOWN, key=k, mod=mod)

    def scripted_frames():
        yield [key(pygame.K_RIGHT, pygame.KMOD_SHIFT)]
        assert pygame.mixer.Channel(0).get_sound() is None
        yield [key(pygame.K_RIGHT), key(pygame.K_TAB), key(pygame.K_RIGHT, pygame.KMOD_SHIFT)]
        sound = pygame.mixer.Channel(0).get_sound()
        assert sound is not None and any(sound.get_raw())
        yield [key(pygame.K_RIGHT)]
        yield [key(pygame.K_n), key(pygame.K_c), key(pygame.K_o), key(pygame.K_b), key(pygame.K_RIGHT)]
        yield [key(pygame.K_TAB), key(pygame.K_RIGHT, pygame.KMOD_SHIFT)]
        sound = pygame.mixer.Channel(0).get_sound()
        assert sound is not None and any(sound.get_raw())
        yield [key(pygame.K_RIGHT), key(pygame.K_RIGHT)]
        yield [key(pygame.K_ESCAPE)]

    frames = scripted_frames()
    monkeypatch.setattr(pygame.event, "get", lambda: next(frames))
    main()

    first, second = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert first["seed"] == 42 and first["order"] == ["silent", "hint"]
    assert second["seed"] == 43 and second["order"] == ["hint", "neutral"]
    assert first["maze"] == "standard" and second["maze"] == "box_gate"
    assert not first["interleaved"] and not second["interleaved"]
    assert second["conditions"]["neutral"]["preview_requests"] == 1
