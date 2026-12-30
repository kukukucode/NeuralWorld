import json
from pathlib import Path

import pygame
import pytest

from data.dataset import StateCodec
from experiments.sound_comparison import Comparison, Trial, main
from game import Action, NeuralWorldEnv
from game.layouts import maze_distances, parse_layout, switch_maze
from game.physics import apply_action, shortest_solution_steps
from models.state_mlp import StateMLP, TrainingConfig, save_checkpoint
from music.direction_cues import PITCHES, Cue, cue_for_action, cue_pcm
from planning import RandomShootingPlanner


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


def test_switch_hint_warns_when_a_legal_push_can_make_the_maze_unsolvable() -> None:
    state, _, _ = parse_layout(switch_maze(0))
    for action in (Action.RIGHT, Action.RIGHT, Action.DOWN, Action.DOWN):
        state = apply_action(state, action).state
    assert shortest_solution_steps(state) is not None
    wrong_push = apply_action(state, Action.LEFT)
    assert wrong_push.pushed and shortest_solution_steps(wrong_push.state) is None
    assert cue_for_action(state, Action.LEFT) == "blocked"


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


def test_ai_advances_both_sides_and_leaves_a_finished_side_at_goal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pair = Comparison(seed=42, max_steps=200, control="silent", first=0, box_gate=True, watch=True)
    codec = StateCodec(9, 9)
    planner = RandomShootingPlanner(StateMLP(codec.state_size), codec)
    monkeypatch.setattr(planner, "select_action", lambda *_args, **_kwargs: Action.NOOP)
    left, right = pair.trials
    assert pair.best is not None
    for step in range(1, pair.best + 1):
        assert pair.advance_ai(planner) == "closer"
        assert left.steps == right.steps == step
    assert right.outcome == "goal"
    assert right.pushes == 1
    assert left.outcome is None
    assert left.last_action is Action.NOOP
    assert pair.advance_ai(planner) is None
    assert left.steps == right.steps + 1


def test_model_side_tries_new_actions_after_colliding(monkeypatch: pytest.MonkeyPatch) -> None:
    pair = Comparison(seed=42, max_steps=200, control="silent", first=0, box_gate=True, watch=True)
    codec = StateCodec(9, 9)
    planner = RandomShootingPlanner(StateMLP(codec.state_size), codec)

    def prefer_right(_observation, _rng, *, first_actions):
        return Action.RIGHT if Action.RIGHT in first_actions else first_actions[0]

    monkeypatch.setattr(planner, "select_action", prefer_right)
    left = pair.trials[0]
    start = left.env.state.player
    pair.advance_ai(planner)
    assert left.env.state.player == start
    assert left.collisions == 1 and left.last_action is Action.RIGHT
    assert Action.RIGHT not in left.exploration_actions()
    for _ in range(3):
        pair.advance_ai(planner)
    assert left.env.state.player != start


def test_model_exploration_backtracks_to_an_untried_branch() -> None:
    layout = ("#######", "#..P.G#", "###.###", "###B###", "#######")
    with NeuralWorldEnv(layout=layout) as env:
        env.reset()
        trial = Trial(env, "model")
        for action in (Action.LEFT, Action.UP, Action.DOWN, Action.LEFT):
            trial.move(action)

        assert Action.RIGHT not in trial.exploration_actions()
        for action in (Action.UP, Action.DOWN, Action.LEFT):
            trial.move(action)
        assert trial.exploration_actions() == (Action.RIGHT,)
        trial.move(Action.RIGHT)
        assert trial.exploration_actions() == (Action.RIGHT,)
        trial.move(Action.RIGHT)
        assert Action.LEFT not in trial.exploration_actions()
        trial.move(Action.RIGHT)
        trial.move(Action.RIGHT)
        assert trial.outcome == "goal"
        assert trial.revisits == 2


def test_model_exploration_avoids_reentering_known_squares_in_a_loop() -> None:
    layout = ("#######", "#....G#", "#.P...#", "#....B#", "#######")
    with NeuralWorldEnv(layout=layout) as env:
        env.reset()
        trial = Trial(env, "model")
        for action in (Action.LEFT, Action.DOWN, Action.RIGHT):
            trial.move(action)

        assert env.state.player == (2, 3)
        assert Action.UP not in trial.exploration_actions()
        assert Action.RIGHT in trial.exploration_actions()
        assert trial.revisits == 0


def test_ai_watch_cli_allows_manual_moves_only_while_paused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    codec = StateCodec(9, 9)
    model = StateMLP(codec.state_size, hidden_sizes=(8,))
    checkpoint = save_checkpoint(
        tmp_path / "model.pt", model, codec=codec, training_config=TrainingConfig(epochs=1),
    )
    output = tmp_path / "ai_results.jsonl"
    monkeypatch.setattr("sys.argv", [
        "sound_comparison", "--watch", "--switch-maze", "--max-steps", "3", "--step-ms", "350",
        "--checkpoint", str(checkpoint), "--output", str(output),
    ])
    step_pairs: list[tuple[int, int]] = []
    advance = Comparison.advance_ai

    def record_moves(self: Comparison, planner: RandomShootingPlanner) -> Cue | None:
        cue = advance(self, planner)
        step_pairs.append((self.trials[0].steps, self.trials[1].steps))
        return cue

    monkeypatch.setattr(Comparison, "advance_ai", record_moves)
    tick = 0
    monkeypatch.setattr(pygame.time, "get_ticks", lambda: tick)

    def scripted_frames():
        nonlocal tick
        tick = 350
        yield []
        assert step_pairs == [(1, 1)]
        yield [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RIGHT, mod=0)]
        yield [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE)]
        tick = 1050
        yield [
            pygame.event.Event(pygame.KEYDOWN, key=pygame.K_TAB),
            pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RIGHT, mod=0),
        ]
        assert step_pairs == [(1, 1)]
        yield [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE)]
        tick = 1400
        yield []
        assert step_pairs == [(1, 1), (2, 3)]
        tick = 1750
        yield []
        assert step_pairs == [(1, 1), (2, 3), (3, 3)]
        yield [pygame.event.Event(pygame.QUIT)]

    frames = scripted_frames()
    monkeypatch.setattr(pygame.event, "get", lambda: next(frames))
    main()
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["mode"] == "mixed_watch"
    assert result["maze"] == "switch_maze"
    assert "checkpoint" not in result
    assert "order" not in result
    assert set(result["conditions"]) == {"explorer", "explorer_with_hint"}
    assert result["conditions"]["explorer"]["manual_moves"] == 0
    assert result["conditions"]["explorer_with_hint"]["manual_moves"] == 1
    assert all(side["outcome"] == "step_limit" for side in result["conditions"].values())


class _FailingPlanner:
    def select_action(self, *_args: object, **_kwargs: object) -> Action:
        raise AssertionError("static-wall model planner must not be called on switch-maze")


def test_switch_maze_watch_uses_non_model_policy_even_with_checkpoint() -> None:
    pair = Comparison(
        seed=0, max_steps=5, control="silent", first=0,
        watch=True, maze_kind="switch_maze", use_model=True,
    )
    assert pair.model_planner_enabled is False
    assert {trial.condition for trial in pair.trials} == {
        "explorer", "explorer_with_hint",
    }
    pair.advance_ai(_FailingPlanner())  # type: ignore[arg-type]
    assert pair.trials[0].steps == pair.trials[1].steps == 1


def test_switch_maze_watch_rejects_model_condition_explicitly() -> None:
    pair = Comparison(
        seed=0, max_steps=5, control="silent", first=0,
        watch=True, maze_kind="switch_maze", use_model=True,
    )
    pair.trials[0].condition = "model"
    with pytest.raises(RuntimeError, match="switch-maze"):
        pair.advance_ai(_FailingPlanner())  # type: ignore[arg-type]


def test_standard_watch_still_uses_model_planner() -> None:
    pair = Comparison(
        seed=42, max_steps=5, control="silent", first=0,
        watch=True, maze_kind="standard", use_model=True,
    )
    assert pair.model_planner_enabled is True
    assert {trial.condition for trial in pair.trials} == {
        "model", "model_with_hint",
    }


def test_switch_maze_watch_starts_without_model_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    output = tmp_path / "switch_results.jsonl"
    monkeypatch.setattr("sys.argv", [
        "sound_comparison", "--watch", "--switch-maze", "--max-steps", "1",
        "--step-ms", "10", "--checkpoint", str(tmp_path / "missing.pt"),
        "--output", str(output),
    ])
    monkeypatch.setattr(pygame.time, "get_ticks", lambda: 0)
    frames = iter([[pygame.event.Event(pygame.QUIT)]])
    monkeypatch.setattr(pygame.event, "get", lambda: next(frames))
    main()
    assert output.read_text(encoding="utf-8") == ""


@pytest.mark.parametrize("has_checkpoint", [True, False])
def test_switch_maze_watch_loads_model_only_when_switching_to_static_maze(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, has_checkpoint: bool,
) -> None:
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    checkpoint = tmp_path / "model.pt"
    output = tmp_path / "results.jsonl"
    monkeypatch.setattr("sys.argv", [
        "sound_comparison", "--watch", "--switch-maze", "--max-steps", "1",
        "--step-ms", "10", "--checkpoint", str(checkpoint), "--output", str(output),
    ])
    tick = 0
    monkeypatch.setattr(pygame.time, "get_ticks", lambda: tick)

    def scripted_frames():
        nonlocal tick
        tick = 10
        yield []
        # Only the switch back to a static maze should look for this file.
        if has_checkpoint:
            codec = StateCodec(9, 9)
            save_checkpoint(
                checkpoint, StateMLP(codec.state_size, hidden_sizes=(8,)),
                codec=codec, training_config=TrainingConfig(epochs=1),
            )
        change = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_b)
        yield [change]
        tick = 20
        yield []
        yield [change, change, change]
        tick = 30
        yield []
        yield [pygame.event.Event(pygame.QUIT)]

    frames = scripted_frames()
    monkeypatch.setattr(pygame.event, "get", lambda: next(frames))
    main()
    start, standard, end = map(json.loads, output.read_text(encoding="utf-8").splitlines())
    for entry in (start, end):
        assert entry["maze"] == "switch_maze"
        assert set(entry["conditions"]) == {"explorer", "explorer_with_hint"}
        assert "checkpoint" not in entry
    assert standard["maze"] == "standard"
    if has_checkpoint:
        assert set(standard["conditions"]) == {"model", "model_with_hint"}
        assert standard["checkpoint"] == str(checkpoint)
    else:
        assert set(standard["conditions"]) == {"explorer", "explorer_with_hint"}
        assert "checkpoint" not in standard


def test_learning_settings_apply_and_cancel_in_game(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    output = tmp_path / "settings_results.jsonl"
    monkeypatch.setattr("sys.argv", [
        "sound_comparison", "--watch", "--listen", "--from-scratch",
        "--seed", "0", "--max-steps", "1", "--practice-moves", "1", "--step-ms", "10",
        "--checkpoint", str(tmp_path / "missing.pt"), "--output", str(output),
    ])
    tick = 0
    monkeypatch.setattr(pygame.time, "get_ticks", lambda: tick)

    def key(k: int, mod: int = 0) -> pygame.event.Event:
        return pygame.event.Event(pygame.KEYDOWN, key=k, mod=mod)

    def scripted_frames():
        nonlocal tick
        enter = key(pygame.K_RETURN)
        down = key(pygame.K_DOWN)
        right = key(pygame.K_RIGHT)
        fine_right = key(pygame.K_RIGHT, pygame.KMOD_SHIFT)
        settings = key(pygame.K_F1)
        # Click the map size button and set two practice moves.
        yield [pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(668, 114)), down, down, fine_right, enter]
        tick = 10
        yield []
        # Discard a change during practice. The first move still counts.
        yield [settings]
        yield [down, down, right, key(pygame.K_ESCAPE)]
        tick = 20
        yield []
        yield [enter]
        tick = 30
        yield []

        # Reconfigure from the comparison, then apply another edit after one practice move.
        yield [settings]
        yield [right, down, down, down, down, right, down, down, right, enter]
        tick = 40
        yield []
        yield [settings]
        yield [down, down, fine_right, enter]
        for tick in (50, 60, 70):
            yield []
        yield [enter]
        tick = 80
        yield []
        yield [pygame.event.Event(pygame.QUIT)]

    frames = scripted_frames()
    monkeypatch.setattr(pygame.event, "get", lambda: next(frames))
    main()
    first, second = (json.loads(line) for line in output.read_text(encoding="utf-8").splitlines())
    assert (first["maze_size"], first["seed"], first["max_steps"]) == (25, 0, 1)
    assert first["audio_learning"]["practice_moves"] == 2
    assert first["audio_learning"]["swapped_tones"] is False
    assert (second["maze_size"], second["seed"], second["max_steps"]) == (9, 1, 1)
    assert second["audio_learning"]["practice_moves"] == 3
    assert second["audio_learning"]["swapped_tones"] is True
    assert second["audio_learning"]["held_out_goal_probability"][0] == 0.25
    assert set(second["conditions"]) == {"explorer", "audio_learner"}
