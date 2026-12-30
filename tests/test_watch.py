from pathlib import Path

import pygame
import pytest

from data.dataset import StateCodec
from game import Action, NeuralWorldEnv
from game.play import WATCH_NEXT_MAZE_MS, WATCH_STEP_MS, main
from models.state_mlp import StateMLP, TrainingConfig, save_checkpoint
from planning import RandomShootingPlanner


def test_switch_maze_watch_rejects_static_planner_before_loading_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("sys.argv", [
        "neuralworld-play", "--watch", "--layout", "switch-maze",
        "--watch-checkpoint", str(tmp_path / "missing.pt"),
    ])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert "experiments.sound_comparison --watch --switch-maze" in capsys.readouterr().err


def test_watch_plays_without_input_and_can_pause_and_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    layout = ("#####", "#PG.#", "#B..#", "#...#", "#####")
    env = NeuralWorldEnv(render_mode="human", layout=layout)
    monkeypatch.setattr("game.play.NeuralWorldEnv", lambda **_kwargs: env)
    codec = StateCodec(env.width, env.height)
    model = StateMLP(codec.state_size, hidden_sizes=(8,))
    checkpoint = save_checkpoint(
        tmp_path / "model.pt", model, codec=codec, training_config=TrainingConfig(epochs=1),
    )
    monkeypatch.setattr("sys.argv", ["neuralworld-play", "--watch", "--watch-checkpoint", str(checkpoint)])
    monkeypatch.setattr(RandomShootingPlanner, "select_action", lambda *_args: Action.RIGHT)
    tick = 0
    monkeypatch.setattr(pygame.time, "get_ticks", lambda: tick)

    def scripted_frames():
        nonlocal tick
        tick += WATCH_STEP_MS
        yield [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE)]
        tick += WATCH_STEP_MS
        yield [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_DOWN)]
        assert env.state.step_count == 0
        assert "Paused" in pygame.display.get_caption()[0]
        yield [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE)]
        tick += WATCH_STEP_MS
        yield []
        assert env.state.player == env.state.goal
        assert "Goal reached" in pygame.display.get_caption()[0]
        tick += WATCH_STEP_MS
        yield []
        assert env.state.step_count == 1
        yield [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_r)]
        assert env.state.step_count == 0
        tick += WATCH_STEP_MS
        yield []
        assert env.state.player == env.state.goal
        yield [pygame.event.Event(pygame.QUIT)]

    frames = scripted_frames()
    monkeypatch.setattr(pygame.event, "get", lambda: next(frames))
    main()


@pytest.mark.parametrize("optimal", [True, False])
def test_random_maze_rotation_requires_an_optimal_clear_or_r(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, optimal: bool,
) -> None:
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    layouts = {
        42: ("#####", "#PG.#", "#B..#", "#...#", "#####"),
        43: ("#####", "#.PG#", "#B..#", "#...#", "#####"),
        44: ("#####", "#B..#", "#PG.#", "#...#", "#####"),
    }
    env = NeuralWorldEnv(render_mode="human", layout=layouts[42])
    monkeypatch.setattr("game.play.NeuralWorldEnv", lambda **_kwargs: env)
    monkeypatch.setattr("game.play.generate_maze", layouts.__getitem__)
    codec = StateCodec(env.width, env.height)
    model = StateMLP(codec.state_size, hidden_sizes=(8,))
    checkpoint = save_checkpoint(
        tmp_path / "model.pt", model, codec=codec, training_config=TrainingConfig(epochs=1),
    )
    monkeypatch.setattr("sys.argv", [
        "neuralworld-play", "--watch", "--watch-checkpoint", str(checkpoint),
        "--layout", "random-maze", "--seed", "42", "--next-maze-on-best",
    ])
    actions = iter([Action.RIGHT] if optimal else [Action.NOOP, Action.RIGHT])
    monkeypatch.setattr(RandomShootingPlanner, "select_action", lambda *_args: next(actions))
    tick = 0
    monkeypatch.setattr(pygame.time, "get_ticks", lambda: tick)

    def scripted_frames():
        nonlocal tick
        assert env.state.player == (1, 1)
        yield [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_r)]
        assert env.state.player == (2, 1)
        assert "Seed 43" in pygame.display.get_caption()[0]
        if not optimal:
            tick += WATCH_STEP_MS
            yield []
        tick += WATCH_STEP_MS
        yield []
        assert env.state.player == env.state.goal
        title = pygame.display.get_caption()[0]
        assert ("Optimal clear" if optimal else "Goal reached") in title
        tick += WATCH_NEXT_MAZE_MS - 1
        yield []
        assert env.state.step_count == (1 if optimal else 2)
        tick += 1
        yield []
        if optimal:
            assert env.state.player == (1, 2)
            assert env.state.step_count == 0
            assert "Seed 44" in pygame.display.get_caption()[0]
        else:
            assert env.state.step_count == 2
            assert "Seed 43" in pygame.display.get_caption()[0]
        yield [pygame.event.Event(pygame.QUIT)]

    frames = scripted_frames()
    monkeypatch.setattr(pygame.event, "get", lambda: next(frames))
    main()
