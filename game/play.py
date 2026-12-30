"""Play the game with the keyboard or watch the model choose each move."""

from __future__ import annotations

import argparse
import sys
from functools import partial
from pathlib import Path
from secrets import randbits

import numpy as np

from game._version import APP_NAME
from game.env import NeuralWorldEnv
from game.layouts import CHALLENGE_LAYOUTS, generate_box_maze, generate_maze, switch_maze
from game.objects import Action
from game.physics import shortest_solution_steps

DEFAULT_CHECKPOINT = Path("artifacts/v0.2/state_mlp.pt")
WATCH_STEP_MS = 350
WATCH_NEXT_MAZE_MS = 1500


def main() -> None:
    generators = {
        "random-maze": generate_maze,
        "random-box-maze": generate_box_maze,
        "random-box-puzzle": partial(generate_box_maze, hard=True),
        "switch-maze": switch_maze,
    }
    parser = argparse.ArgumentParser(description=f"Play {APP_NAME}")
    parser.add_argument("--seed", type=int, help="replay a layout seed (default: 0 or a new random maze seed)")
    parser.add_argument(
        "--layout", choices=(*CHALLENGE_LAYOUTS, *generators),
        help="select a fixed challenge or a procedurally generated maze",
    )
    parser.add_argument("--watch", action="store_true", help="watch the AI on layouts with static walls")
    parser.add_argument(
        "--next-maze-on-best", action="store_true",
        help="advance to the next random maze after an optimal clear",
    )
    parser.add_argument(
        "--watch-checkpoint", type=Path, default=DEFAULT_CHECKPOINT,
        help="trained model for the AI player",
    )
    parser.add_argument("--music", action="store_true", help="play the adaptive soundtrack")
    parser.add_argument(
        "--music-checkpoint", type=Path, default=DEFAULT_CHECKPOINT,
        help="trained model for the adaptive soundtrack",
    )
    parser.add_argument("--music-rules", type=Path, help="JSON overrides for soundtrack rules")
    args = parser.parse_args()
    maze_generator = generators.get(args.layout)
    if args.seed is not None and args.seed < 0:
        parser.error("--seed must be non-negative")
    if args.watch and args.layout == "switch-maze":
        parser.error(
            "the watch model assumes static walls. For switch-maze, run "
            "python -m experiments.sound_comparison --watch --switch-maze"
        )
    if args.next_maze_on_best and not (args.watch and maze_generator):
        parser.error("--next-maze-on-best requires --watch with a random maze layout")

    try:
        import pygame
    except ImportError as exc:
        raise SystemExit('Pygame is required: pip install "pygame>=2.5,<3"') from exc

    if args.music:
        from music.playback import SoundtrackPlayer
        from music.score import MusicRules
        from music.state import MusicForecaster

        try:
            rules = MusicRules.from_json(args.music_rules)
            forecaster = MusicForecaster.from_checkpoint(args.music_checkpoint)
        except FileNotFoundError as exc:
            parser.error(f"{exc}. Train the model with python -m experiments.one_step for --music.")
        except (OSError, TypeError, ValueError, RuntimeError) as exc:
            parser.error(f"could not load adaptive music: {exc}")

    planner = None
    if args.watch:
        from models.state_mlp import load_checkpoint
        from planning import RandomShootingPlanner

        try:
            if args.music and args.watch_checkpoint == args.music_checkpoint:
                model, codec = forecaster.model, forecaster.codec
            else:
                model, codec, _ = load_checkpoint(args.watch_checkpoint)
            # With a one-step horizon, a single prediction per action covers every candidate.
            planner = RandomShootingPlanner(model, codec, horizon=1, candidates=len(Action))
        except FileNotFoundError as exc:
            parser.error(f"{exc}. Train the model with python -m experiments.one_step for --watch.")
        except (OSError, TypeError, ValueError, RuntimeError) as exc:
            parser.error(f"could not load AI player: {exc}")

    key_actions = {
        pygame.K_UP: Action.UP,
        pygame.K_w: Action.UP,
        pygame.K_DOWN: Action.DOWN,
        pygame.K_s: Action.DOWN,
        pygame.K_LEFT: Action.LEFT,
        pygame.K_a: Action.LEFT,
        pygame.K_RIGHT: Action.RIGHT,
        pygame.K_d: Action.RIGHT,
        pygame.K_SPACE: Action.NOOP,
    }

    seed = args.seed
    if maze_generator is not None:
        if seed is None:
            seed = randbits(32)
        layout = maze_generator(seed)
        print(f"Maze seed: {seed}")
        if args.layout == "switch-maze":
            print("Park the orange box on the purple switch to open the door.")
    else:
        seed = 0 if seed is None else seed
        layout = CHALLENGE_LAYOUTS.get(args.layout)
    env = NeuralWorldEnv(render_mode="human", layout=layout)

    def reset_round() -> dict[str, object]:
        options = {"layout": layout} if maze_generator is not None else None
        observation, _ = env.reset(seed=seed, options=options)
        return observation

    soundtrack = None
    try:
        if args.music and (env.width, env.height) != (forecaster.codec.width, forecaster.codec.height):
            parser.error("music checkpoint dimensions do not match the game")
        if planner is not None and (env.width, env.height) != (planner.codec.width, planner.codec.height):
            parser.error("watch checkpoint dimensions do not match the game")
        observation = reset_round()
        if args.music:
            try:
                soundtrack = SoundtrackPlayer(rules, forecaster(observation))
                soundtrack.update()
            except pygame.error as exc:
                if soundtrack is not None:
                    soundtrack.close()
                soundtrack = None
                print(f"Adaptive music unavailable: {exc}", file=sys.stderr)

        rng = np.random.default_rng(seed) if planner is not None else None
        next_move = pygame.time.get_ticks() + WATCH_STEP_MS
        best_steps = shortest_solution_steps(env.state) if maze_generator and planner is not None else None
        next_maze_at = None
        paused = False
        result = ""
        last_action = None
        caption = APP_NAME
        running = True
        while running:
            music_dirty = False
            restart_watch = False
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                    break
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                        break
                    elif event.key == pygame.K_r:
                        if planner is None:
                            observation = reset_round()
                            music_dirty = True
                        else:
                            restart_watch = True
                    elif planner is not None and event.key == pygame.K_SPACE:
                        paused = not paused
                        next_move = pygame.time.get_ticks() + WATCH_STEP_MS
                    elif planner is None and event.key in key_actions:
                        observation, _, terminated, truncated, info = env.step(key_actions[event.key])
                        music_dirty |= info["moved"]
                        if terminated or truncated:
                            if terminated and soundtrack is not None:
                                soundtrack.play_goal()
                            pygame.time.wait(350)
                            observation = reset_round()
                            music_dirty = True
            if running and planner is not None:
                now = pygame.time.get_ticks()
                if restart_watch or (not paused and next_maze_at is not None and now >= next_maze_at):
                    if maze_generator is not None:
                        previous_layout = layout
                        while layout == previous_layout:
                            seed += 1
                            layout = maze_generator(seed)
                        print(f"Maze seed: {seed}")
                    observation = reset_round()
                    rng = np.random.default_rng(seed)
                    next_move = now + WATCH_STEP_MS
                    best_steps = shortest_solution_steps(env.state) if maze_generator else None
                    next_maze_at = None
                    paused = False
                    result = ""
                    last_action = None
                    music_dirty = True
                if not paused and not result and now >= next_move:
                    assert rng is not None
                    last_action = planner.select_action(observation, rng)
                    observation, _, terminated, truncated, info = env.step(last_action)
                    next_move = now + WATCH_STEP_MS
                    music_dirty |= info["moved"]
                    if terminated:
                        result = "Goal reached"
                        if env.state.step_count == best_steps:
                            result = "Optimal clear"
                            if args.next_maze_on_best:
                                next_maze_at = now + WATCH_NEXT_MAZE_MS
                        if soundtrack is not None:
                            soundtrack.play_goal()
                    elif truncated:
                        result = "Step limit reached"
                status = "Paused" if paused else result or "Playing"
                action = last_action.name if last_action is not None else "–"
                title = f"{APP_NAME} | AI Watch | {status} | Step {env.state.step_count} | {action}"
                if maze_generator is not None:
                    title += f" | Best {best_steps} | Seed {seed}"
                if title != caption:
                    pygame.display.set_caption(title)
                    caption = title
            if running and soundtrack is not None:
                if music_dirty:
                    soundtrack.set_state(forecaster(observation))
                soundtrack.update()
            env.render()
    finally:
        try:
            if soundtrack is not None:
                soundtrack.close()
        finally:
            env.close()


if __name__ == "__main__":
    main()

