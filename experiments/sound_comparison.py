"""Play paired sound trials or watch two AI policies on the same maze."""

from __future__ import annotations

import argparse
import json
import sys
from collections import deque
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
import pygame

from experiments.audio_hints import AudioHints
from experiments.audio_practice import PRACTICE_ROOTS, TEST_ROOTS, run_practice
from experiments.learning_settings import MAZE_KINDS, MAZE_LABELS, LearningSettings, MazeKind, MenuExit, show_settings
from game import Action, NeuralWorldEnv
from game._version import APP_NAME
from game.layouts import generate_box_maze, generate_maze, maze_distances, switch_maze
from game.objects import ACTION_DELTAS, Coordinate
from game.physics import shortest_solution_steps
from music.direction_cues import PITCHES, Cue, cue_for_action, cue_pcm

if TYPE_CHECKING:
    from planning import RandomShootingPlanner

Control = Literal["silent", "neutral"]
Condition = Literal[
    "silent", "neutral", "hint", "model", "model_with_hint", "model_with_audio", "audio_learner", "explorer",
    "explorer_with_hint",
]
Position = tuple[Coordinate, Coordinate]
DEFAULT_OUTPUT = Path("artifacts/sound_comparison/results.jsonl")
WATCH_OUTPUT = Path("artifacts/sound_comparison/ai_results.jsonl")
DEFAULT_CHECKPOINT = Path("artifacts/v0.2/state_mlp.pt")
TILE_SIZE = 36
BOARD_SIZE = 9 * TILE_SIZE
MARGIN = 24
GAP = 28
WIDTH = BOARD_SIZE * 2 + MARGIN * 2 + GAP
HEIGHT = 533
ARROWS = {
    pygame.K_UP: Action.UP,
    pygame.K_DOWN: Action.DOWN,
    pygame.K_LEFT: Action.LEFT,
    pygame.K_RIGHT: Action.RIGHT,
}
REVERSE = {
    Action.UP: Action.DOWN,
    Action.DOWN: Action.UP,
    Action.LEFT: Action.RIGHT,
    Action.RIGHT: Action.LEFT,
}
LABELS = {
    "silent": "Silent control", "neutral": "Neutral tone control", "hint": "Directional hints",
    "model": "Model only", "model_with_hint": "Model + route hints",
    "model_with_audio": "Model + learned sounds",
    "audio_learner": "Learner from sound",
    "explorer": "Explorer without audio",
    "explorer_with_hint": "Explorer + route hints",
}
MODEL_CONDITIONS = frozenset({"model", "model_with_hint", "model_with_audio"})


@dataclass
class Trial:
    env: NeuralWorldEnv
    condition: Condition
    collisions: int = 0
    pushes: int = 0
    revisits: int = 0
    previews: int = 0
    manual_moves: int = 0
    outcome: str | None = None
    last_action: Action | None = None
    routes: dict[Position, dict[Action, Position | None]] = field(default_factory=dict)

    @property
    def steps(self) -> int:
        return self.env.state.step_count

    def move(self, action: Action) -> None:
        state = self.env.state
        _, _, terminated, truncated, info = self.env.step(action)
        origin = (state.player, state.box)
        moves = self.routes.setdefault(origin, {})
        if info["moved"]:
            state = self.env.state
            destination = (state.player, state.box)
            self.revisits += int(destination in self.routes)
            moves[action] = destination
            arrivals = self.routes.setdefault(destination, {})
            # Adjacent visited squares are mutually reachable while the box stays in place.
            x, y = state.player
            for direction, reverse in REVERSE.items():
                dx, dy = ACTION_DELTAS[direction]
                neighbor = ((x + dx, y + dy), state.box)
                if neighbor in self.routes:
                    arrivals[direction] = neighbor
                    self.routes[neighbor][reverse] = destination
        else:
            moves[action] = None
        self.last_action = action
        self.collisions += info["collided"]
        self.pushes += info["pushed"]
        if terminated:
            self.outcome = "goal"
        elif truncated:
            self.outcome = "step_limit"

    def exploration_actions(self) -> tuple[Action, ...]:
        """Try new directions, then backtrack to the nearest remaining branch."""
        state = self.env.state
        start = (state.player, state.box)
        pending: deque[tuple[Position, Action | None]] = deque([(start, None)])
        seen = {start}
        while pending:
            position, first_move = pending.popleft()
            moves = self.routes.get(position, {})
            untried = tuple(action for action in ARROWS.values() if action not in moves)
            if untried:
                return untried if first_move is None else (first_move,)
            for action, destination in moves.items():
                if destination is not None and destination not in seen:
                    seen.add(destination)
                    pending.append((destination, action if first_move is None else first_move))
        return ()


class Comparison:
    """A pair of independent trials using one maze and one step limit."""

    def __init__(
        self, seed: int, max_steps: int, control: Control, first: int, *,
        box_gate: bool = False, watch: bool = False, hard_box: bool = False,
        maze_kind: MazeKind | None = None, audio_hints: AudioHints | None = None,
        maze_size: int = 9, use_model: bool = True,
    ) -> None:
        self.seed = seed
        self.max_steps = max_steps
        self.control = control
        self.first = first
        self.active = first
        self.maze_kind: MazeKind = maze_kind or ("box_puzzle" if hard_box else "box_gate" if box_gate else "standard")
        self.maze_size = maze_size
        if maze_size != 9 and self.maze_kind != "standard":
            raise ValueError("large boards use the standard generated maze")
        self.watch = watch
        self.audio_hints = audio_hints
        # The trained model predicts only player/box positions and treats
        # walls as static, while switch-maze doors change with the box.
        self.model_planner_enabled = (
            maze_size == 9 and use_model and self.maze_kind != "switch_maze"
        )
        if self.maze_kind == "switch_maze":
            layout = switch_maze(seed)
        elif self.maze_kind == "standard":
            layout = generate_maze(seed, size=maze_size)
        else:
            layout = generate_box_maze(seed, hard=self.maze_kind == "box_puzzle")
        conditions = (control, "hint")
        if watch:
            baseline = "model" if self.model_planner_enabled else "explorer"
            if audio_hints is None:
                conditions = (baseline, "model_with_hint" if baseline == "model" else "explorer_with_hint")
            else:
                right = "audio_learner" if baseline == "explorer" or audio_hints.practice_scores else "model_with_audio"
                conditions = (baseline, right)
        self.trials = tuple(
            Trial(
                NeuralWorldEnv(
                    layout=layout, max_steps=max_steps, tile_size=BOARD_SIZE // maze_size, render_mode="rgb_array",
                ),
                condition,
            )
            for condition in conditions
        )
        for trial in self.trials:
            trial.env.reset(seed=seed)
        start = self.trials[0].env.state
        self.static_distances = maze_distances(start) if maze_size != 9 else None
        self.best = shortest_solution_steps(start) if self.static_distances is None else self.static_distances[start.player]
        self.order: list[Condition] = []
        self.interleaved = False
        self.rngs = (np.random.default_rng(seed), np.random.default_rng(seed))

    def apply(self, action: Action, *, preview: bool) -> Cue | None:
        trial = self.trials[self.active]
        if trial.outcome:
            return None
        if trial.condition not in self.order:
            self.interleaved = bool(self.order) and self.trials[1 - self.active].outcome is None
            self.order.append(trial.condition)
        if not preview:
            trial.move(action)
            trial.manual_moves += int(self.watch)
            return None
        trial.previews += 1
        if trial.condition in ("silent", "model", "explorer"):
            return None
        if trial.condition == "neutral":
            return "neutral"
        return cue_for_action(trial.env.state, action, static_distances=self.static_distances)

    def advance_ai(self, planner: RandomShootingPlanner | None) -> Cue | None:
        """Advance each unfinished side once and return the right side's cue."""
        cue = None
        for trial, rng in zip(self.trials, self.rngs):
            if trial.outcome is not None:
                continue
            env = trial.env
            cues = None
            if trial.condition in ("model_with_audio", "audio_learner"):
                assert self.audio_hints is not None
                options, cues = self.audio_hints.preferred_actions(env.state, static_distances=self.static_distances)
            else:
                options = trial.exploration_actions()
                if not options:
                    trial.outcome = "exploration_exhausted"
                    continue
            if trial.condition in ("audio_learner", "explorer", "explorer_with_hint"):
                action = options[int(rng.integers(len(options)))]
            elif trial.condition in MODEL_CONDITIONS:
                if self.maze_kind == "switch_maze":
                    raise RuntimeError(
                        "switch-maze walls change dynamically; the static-wall model planner cannot be used"
                    )
                assert planner is not None
                observation = env.state.observation(width=env.width, height=env.height)
                action = planner.select_action(observation, rng, first_actions=options)
            else:
                raise ValueError(f"unsupported watch condition: {trial.condition}")
            if cues is not None:
                cue = cues[action]
            elif trial.condition in ("model_with_hint", "explorer_with_hint"):
                cue = cue_for_action(env.state, action, static_distances=self.static_distances)
                if cue != "closer":
                    for alternative in ARROWS.values():
                        if alternative != action and cue_for_action(
                            env.state, alternative, static_distances=self.static_distances,
                        ) == "closer":
                            action, cue = alternative, "closer"
                            break
            trial.move(action)
        return cue

    def result(self) -> dict[str, object] | None:
        if any(trial.outcome is None for trial in self.trials):
            return None
        mode = "human"
        if self.watch:
            mode = "mixed_watch" if any(trial.manual_moves for trial in self.trials) else "ai_watch"
        conditions = {
            trial.condition: {
                "outcome": trial.outcome,
                "steps": trial.steps,
                "collisions": trial.collisions,
                "pushes": trial.pushes,
                "preview_requests": trial.previews,
            }
            for trial in self.trials
        }
        result: dict[str, object] = {
            "mode": mode,
            "seed": self.seed,
            "maze": self.maze_kind,
            "maze_size": self.maze_size,
            "max_steps": self.max_steps,
            "shortest_steps": self.best,
            "conditions": conditions,
        }
        if self.watch:
            result["exploration"] = "untried_then_nearest_branch"
            for trial in self.trials:
                conditions[trial.condition]["manual_moves"] = trial.manual_moves
                conditions[trial.condition]["revisits"] = trial.revisits
            if self.audio_hints is not None:
                learning: dict[str, object] = {
                    "practice_moves": self.audio_hints.listener.training_moves,
                    "swapped_tones": self.audio_hints.swapped,
                    "held_out_goal_probability": self.audio_hints.practice_scores,
                }
                if self.audio_hints.listener.relative_pitch:
                    learning.update(
                        practice_root_midi=PRACTICE_ROOTS, test_root_midi=TEST_ROOTS, comparison_root_midi=TEST_ROOTS[0],
                    )
                result["audio_learning"] = learning
        else:
            result.update(order=self.order, interleaved=self.interleaved)
        return result


def draw_comparison(
    screen: pygame.Surface, title_font: pygame.font.Font, font: pygame.font.Font,
    pair: Comparison, *, saved: bool, paused: bool = False, settings_available: bool = False,
) -> None:
    screen.fill("#101823")
    foreground = "#edf2f9"
    secondary = "#b7c6d9"
    title = "AI move comparison" if pair.watch else "Sound hint comparison"
    screen.blit(title_font.render(title, True, foreground), (MARGIN, 16))
    maze = MAZE_LABELS[pair.maze_kind]
    subtitle = f"{maze} {pair.maze_size}x{pair.maze_size}    Seed {pair.seed}    Shortest {pair.best}    Limit {pair.max_steps}"
    if pair.audio_hints is not None and pair.audio_hints.practice_scores:
        subtitle += f"    Unseen chords {pair.audio_hints.practice_scores[-1]:.0%}"
    screen.blit(font.render(subtitle, True, secondary), (MARGIN, 53))
    if pair.maze_kind == "switch_maze":
        instruction = "Park the orange box on the purple switch to open the door."
        screen.blit(font.render(instruction, True, secondary), (MARGIN, 72))
    for index, trial in enumerate(pair.trials):
        x = MARGIN + index * (BOARD_SIZE + GAP)
        active = index == pair.active
        if pair.watch and not paused:
            active = trial.outcome is None
        border = "#71d9c6" if active else "#34455a"
        label_color = border if active else foreground
        screen.blit(font.render(LABELS[trial.condition], True, label_color), (x, 90))
        frame = trial.env.render()
        assert frame is not None
        board = pygame.surfarray.make_surface(frame.swapaxes(0, 1))
        rect = board.get_rect(center=(x + BOARD_SIZE // 2, 117 + BOARD_SIZE // 2))
        screen.blit(board, rect)
        pygame.draw.rect(screen, border, rect.inflate(4, 4), 2)
        status = {
            "goal": "Goal reached", "step_limit": "Step limit", "exploration_exhausted": "Exploration done",
        }.get(trial.outcome)
        counts = f"Steps {trial.steps}   Hits {trial.collisions}   Pushes {trial.pushes}   Previews {trial.previews}"
        if pair.watch:
            action = trial.last_action.name if trial.last_action is not None else "-"
            current = "Manual control" if paused and active else "Paused" if paused else "Playing"
            status = f"{status or current}   Last move {action}"
            counts = f"Steps {trial.steps}   Hits {trial.collisions}   Pushes {trial.pushes}   Revisits {trial.revisits}"
        else:
            status = status or ("Active" if active else "Waiting")
        if trial.env.state.door is not None:
            status += "   Door open" if trial.env.state.door_open else "   Door closed"
        screen.blit(font.render(counts, True, foreground), (x, 452))
        screen.blit(font.render(status, True, border if active else secondary), (x, 477))
    help_text = "Arrows Move   Shift+Arrows Preview   Tab Switch   B Box   C Control   O First   R Retry   N New"
    if saved:
        help_text = "Pair saved.   N Next maze   O Change starting side   C Change control   R Retry   Esc Exit"
    if pair.watch:
        if saved:
            help_text = "Pair saved.   B Box   N Next maze   R Retry   Esc Exit"
        elif paused:
            help_text = "Arrows Move   Tab Switch side   Shift+Arrows Preview   Space Resume both   Esc Exit"
        else:
            help_text = "Space Pause & take control   B Box   R Retry both   N Next maze   Esc Exit"
    if pair.maze_size != 9:
        help_text = help_text.replace("B Box   ", "")
    if settings_available:
        help_text = "F1 Settings   " + help_text
    screen.blit(font.render(help_text, True, secondary), (MARGIN, 506))
    pygame.display.flip()


def _load_planner(checkpoint: Path) -> RandomShootingPlanner:
    if not checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint not found at {checkpoint}")

    from models.state_mlp import load_checkpoint
    from planning import RandomShootingPlanner

    model, codec, _ = load_checkpoint(checkpoint)
    if (codec.width, codec.height) != (9, 9):
        raise ValueError("watch checkpoint dimensions must match the 9x9 comparison maze")
    return RandomShootingPlanner(model, codec, horizon=1, candidates=len(Action))


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare directional audio cues on the same maze")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, help="limit per side (default: 200, or 800 for 25x25)")
    parser.add_argument("--control", choices=("silent", "neutral"), default="silent")
    parser.add_argument("--first", choices=("control", "hint"), default="control")
    maze_options = parser.add_mutually_exclusive_group()
    maze_options.add_argument("--box-gate", action="store_true", help="use a maze with a one-push box gate")
    maze_options.add_argument("--box-puzzle", action="store_true", help="use a maze with a three-push box gate")
    maze_options.add_argument("--switch-maze", action="store_true", help="park the box on a switch to open the door")
    parser.add_argument("--watch", action="store_true", help="watch both AIs move together")
    parser.add_argument("--listen", action="store_true", help="let the right AI choose from sounds learned in practice")
    parser.add_argument("--from-scratch", action="store_true", help="show the right AI learn from an empty memory")
    parser.add_argument("--maze-size", type=int, choices=(9, 25), default=9)
    parser.add_argument("--practice-moves", type=int, help="visible practice moves (default: 32, or 64 for 25x25)")
    parser.add_argument("--swap-tones", action="store_true", help="swap the major and minor signals before learning")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT, help="model used by both AIs")
    parser.add_argument("--step-ms", type=int, default=350, help="milliseconds between AI moves")
    parser.add_argument("--output", type=Path, help="JSONL path for completed pairs")
    args = parser.parse_args()
    large = args.maze_size == 25
    max_steps = args.max_steps if args.max_steps is not None else (800 if large else 200)
    practice_moves = args.practice_moves if args.practice_moves is not None else (64 if large else 32)
    if args.seed < 0 or min(max_steps, args.step_ms, practice_moves) < 1:
        parser.error("--seed must be non-negative and step limits, timing and practice moves must be positive")
    if args.listen and not args.watch:
        parser.error("--listen requires --watch")
    if args.from_scratch and not args.listen:
        parser.error("--from-scratch requires --watch --listen")
    if large and any((args.box_gate, args.box_puzzle, args.switch_maze)):
        parser.error("--maze-size 25 uses the standard generated maze")
    if args.swap_tones and not args.listen:
        parser.error("--swap-tones requires --listen")
    if args.watch and (args.control != "silent" or args.first != "control"):
        parser.error("--control and --first apply to human trials")
    output = args.output or (WATCH_OUTPUT if args.watch else DEFAULT_OUTPUT)
    maze_kind: MazeKind = "standard"
    if args.box_gate:
        maze_kind = "box_gate"
    elif args.box_puzzle:
        maze_kind = "box_puzzle"
    elif args.switch_maze:
        maze_kind = "switch_maze"
    settings = LearningSettings(
        args.maze_size, maze_kind, practice_moves, args.step_ms, args.seed, max_steps, args.swap_tones,
    )

    planner = None
    if args.watch and not large and not args.from_scratch and maze_kind != "switch_maze":
        try:
            planner = _load_planner(args.checkpoint)
        except FileNotFoundError as exc:
            parser.error(f"{exc}. Train a model with python -m experiments.one_step for --watch.")
        except (OSError, TypeError, ValueError, RuntimeError) as exc:
            parser.error(f"could not load AI player: {exc}")

    pygame.mixer.pre_init(44100, -16, 2, 512, allowedchanges=0)
    pygame.init()
    try:
        audio = pygame.mixer.get_init()
        if audio is None or audio[1] != -16:
            parser.error("the comparison requires an available 16-bit audio output")
        sample_rate, _, channels = audio
        channel = pygame.mixer.Channel(0)
        screen = pygame.display.set_mode((WIDTH, HEIGHT))
        waveforms = {cue: cue_pcm(cue, sample_rate, channels) for cue in PITCHES}
        sounds = {cue: pygame.sndarray.make_sound(pcm) for cue, pcm in waveforms.items()}
        comparison_caption = f"{APP_NAME} | Sound Hint Comparison"
        learning_caption = f"{APP_NAME} | Audio Learning"
        learning_planner = None
        tried_learning_checkpoint = False

        def trial_audio(swapped: bool) -> tuple[dict[Cue, np.ndarray], dict[Cue, pygame.mixer.Sound]]:
            if not swapped:
                return waveforms, sounds
            return (
                waveforms | {"closer": waveforms["farther"], "farther": waveforms["closer"]},
                sounds | {"closer": sounds["farther"], "farther": sounds["closer"]},
            )

        def start_learning(selected: LearningSettings) -> LearningSettings | None:
            nonlocal planner, audio_hints, active_sounds, learning_planner, tried_learning_checkpoint
            pygame.display.set_caption(learning_caption)
            while True:
                result = run_practice(
                    screen, channel, sample_rate, channels,
                    seed=selected.seed, swapped=selected.swap_tones, total=selected.practice_moves,
                    step_ms=selected.step_ms, maze_size=25 if selected.maze_size == 25 else 5,
                    edit_settings=lambda: show_settings(screen, selected),
                )
                if isinstance(result, LearningSettings):
                    selected = result
                    continue
                if result is None:
                    return None
                audio_hints = result
                active_sounds = {cue: pygame.sndarray.make_sound(pcm) for cue, pcm in result.waveforms.items()}
                break
            channel.stop()
            if selected.maze_size == 9 and selected.maze_kind != "switch_maze" and not tried_learning_checkpoint:
                tried_learning_checkpoint = True
                try:
                    learning_planner = _load_planner(args.checkpoint)
                except (OSError, TypeError, ValueError, RuntimeError) as exc:
                    print(f"Using a baseline explorer: {exc}", file=sys.stderr)
            planner = (
                learning_planner
                if selected.maze_size == 9 and selected.maze_kind != "switch_maze"
                else None
            )
            pygame.display.set_caption(comparison_caption)
            return selected

        audio_hints = None
        active_sounds = sounds
        if args.from_scratch:
            pygame.display.set_caption(learning_caption)
            selected = show_settings(screen, settings)
            if not isinstance(selected, LearningSettings):
                return
            learned = start_learning(selected)
            if learned is None:
                return
            settings = learned
        elif args.listen:
            practice_waveforms, active_sounds = trial_audio(settings.swap_tones)
            audio_hints = AudioHints(practice_waveforms, sample_rate, swapped=settings.swap_tones)
            print(f"Learned sound rewards from {audio_hints.listener.training_moves} practice moves")
        pygame.display.set_caption(comparison_caption)
        title_font = pygame.font.Font(None, 38)
        font = pygame.font.Font(None, 21)
        clock = pygame.time.Clock()

        def new_pair(config: LearningSettings, control: Control, first: int) -> Comparison:
            return Comparison(
                config.seed, config.max_steps, control, first, watch=args.watch, maze_kind=config.maze_kind,
                audio_hints=audio_hints, maze_size=config.maze_size, use_model=planner is not None,
            )

        pair = new_pair(settings, args.control, int(args.first == "hint"))
        saved = False
        paused = False
        next_move = pygame.time.get_ticks() + settings.step_ms
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("a", encoding="utf-8") as log:
            print(f"Completed pairs will be saved to {output}")
            while True:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT or (
                        event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
                    ):
                        return
                    if event.type != pygame.KEYDOWN:
                        continue
                    key = event.key
                    if args.from_scratch and key == pygame.K_F1:
                        channel.stop()
                        selected = show_settings(screen, settings)
                        if selected is MenuExit.QUIT:
                            return
                        if isinstance(selected, LearningSettings):
                            learned = start_learning(selected)
                            if learned is None:
                                return
                            settings = learned
                            pair = new_pair(settings, pair.control, pair.first)
                            saved = False
                            paused = False
                        next_move = pygame.time.get_ticks() + settings.step_ms
                        break
                    elif args.watch and key == pygame.K_SPACE:
                        paused = not paused
                        channel.stop()
                        next_move = pygame.time.get_ticks() + settings.step_ms
                    elif (paused or not args.watch) and key == pygame.K_TAB:
                        pair.active = 1 - pair.active
                        channel.stop()
                    elif key in (pygame.K_r, pygame.K_n, pygame.K_c, pygame.K_o, pygame.K_b):
                        if args.watch and key in (pygame.K_c, pygame.K_o):
                            continue
                        if settings.maze_size == 25 and key == pygame.K_b:
                            continue
                        seed = pair.seed + int(key == pygame.K_n)
                        control = pair.control
                        if key == pygame.K_c:
                            control = "neutral" if control == "silent" else "silent"
                        first = 1 - pair.first if key == pygame.K_o else pair.first
                        maze_kind = pair.maze_kind
                        if key == pygame.K_b:
                            maze_kind = MAZE_KINDS[(MAZE_KINDS.index(maze_kind) + 1) % len(MAZE_KINDS)]
                        settings = replace(settings, seed=seed, maze_kind=maze_kind)
                        pair = new_pair(settings, control, first)
                        saved = False
                        paused = False
                        next_move = pygame.time.get_ticks() + settings.step_ms
                        channel.stop()
                    elif (paused or not args.watch) and key in ARROWS:
                        preview = bool(event.mod & pygame.KMOD_SHIFT)
                        cue = pair.apply(ARROWS[key], preview=preview)
                        if cue is not None:
                            channel.play(active_sounds[cue])
                if pair.watch and not paused and not saved:
                    now = pygame.time.get_ticks()
                    if now >= next_move:
                        cue = pair.advance_ai(planner)
                        if cue is not None:
                            channel.play(active_sounds[cue])
                        next_move = now + settings.step_ms
                if not saved:
                    result = pair.result()
                    if result is not None:
                        if planner is not None and pair.model_planner_enabled:
                            result["checkpoint"] = str(args.checkpoint)
                        log.write(json.dumps(result) + "\n")
                        log.flush()
                        saved = True
                draw_comparison(
                    screen, title_font, font, pair, saved=saved, paused=paused,
                    settings_available=args.from_scratch,
                )
                clock.tick(30)
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
