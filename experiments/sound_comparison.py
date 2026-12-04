"""Play paired sound trials or watch two AI policies on the same maze."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
import pygame

from game import Action, NeuralWorldEnv
from game._version import APP_NAME
from game.layouts import generate_box_maze, generate_maze
from game.physics import shortest_solution_steps
from music.direction_cues import PITCHES, Cue, cue_for_action, cue_pcm

if TYPE_CHECKING:
    from planning import RandomShootingPlanner

Control = Literal["silent", "neutral"]
Condition = Literal["silent", "neutral", "hint", "model", "model_with_hint"]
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
LABELS = {
    "silent": "Silent control", "neutral": "Neutral tone control", "hint": "Directional hints",
    "model": "Model only", "model_with_hint": "Model + route hints",
}


@dataclass
class Trial:
    env: NeuralWorldEnv
    condition: Condition
    collisions: int = 0
    pushes: int = 0
    previews: int = 0
    outcome: str | None = None
    last_action: Action | None = None

    @property
    def steps(self) -> int:
        return self.env.state.step_count

    def move(self, action: Action) -> None:
        _, _, terminated, truncated, info = self.env.step(action)
        self.last_action = action
        self.collisions += info["collided"]
        self.pushes += info["pushed"]
        if terminated:
            self.outcome = "goal"
        elif truncated:
            self.outcome = "step_limit"


class Comparison:
    """A pair of independent trials using one maze and one step limit."""

    def __init__(
        self, seed: int, max_steps: int, control: Control, first: int, *,
        box_gate: bool = False, watch: bool = False,
    ) -> None:
        self.seed = seed
        self.max_steps = max_steps
        self.control = control
        self.first = first
        self.active = first
        self.box_gate = box_gate
        self.watch = watch
        layout = generate_box_maze(seed) if box_gate else generate_maze(seed)
        conditions = ("model", "model_with_hint") if watch else (control, "hint")
        self.trials = tuple(
            Trial(
                NeuralWorldEnv(
                    layout=layout, max_steps=max_steps, tile_size=TILE_SIZE, render_mode="rgb_array",
                ),
                condition,
            )
            for condition in conditions
        )
        for trial in self.trials:
            trial.env.reset(seed=seed)
        self.best = shortest_solution_steps(self.trials[0].env.state)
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
            return None
        trial.previews += 1
        if trial.condition == "silent":
            return None
        if trial.condition == "neutral":
            return "neutral"
        return cue_for_action(trial.env.state, action)

    def advance_ai(self, planner: RandomShootingPlanner) -> Cue | None:
        """Advance each unfinished side once and return the right side's cue."""
        cue = None
        for trial, rng in zip(self.trials, self.rngs):
            if trial.outcome is not None:
                continue
            env = trial.env
            observation = env.state.observation(width=env.width, height=env.height)
            action = planner.select_action(observation, rng)
            if trial.condition == "model_with_hint":
                cue = cue_for_action(env.state, action)
                if cue != "closer":
                    for alternative in ARROWS.values():
                        if alternative != action and cue_for_action(env.state, alternative) == "closer":
                            action, cue = alternative, "closer"
                            break
            trial.move(action)
        return cue

    def result(self) -> dict[str, object] | None:
        if any(trial.outcome is None for trial in self.trials):
            return None
        result: dict[str, object] = {
            "mode": "ai_watch" if self.watch else "human",
            "seed": self.seed,
            "maze": "box_gate" if self.box_gate else "standard",
            "max_steps": self.max_steps,
            "shortest_steps": self.best,
            "conditions": {
                trial.condition: {
                    "outcome": trial.outcome,
                    "steps": trial.steps,
                    "collisions": trial.collisions,
                    "pushes": trial.pushes,
                    "preview_requests": trial.previews,
                }
                for trial in self.trials
            },
        }
        if not self.watch:
            result.update(order=self.order, interleaved=self.interleaved)
        return result


def draw_comparison(
    screen: pygame.Surface, title_font: pygame.font.Font, font: pygame.font.Font,
    pair: Comparison, *, saved: bool, paused: bool = False,
) -> None:
    screen.fill("#101823")
    foreground = "#edf2f9"
    secondary = "#b7c6d9"
    title = "AI move comparison" if pair.watch else "Sound hint comparison"
    screen.blit(title_font.render(title, True, foreground), (MARGIN, 16))
    maze = "Box gate" if pair.box_gate else "Standard maze"
    subtitle = f"{maze}    Seed {pair.seed}    Shortest {pair.best}    Limit {pair.max_steps}"
    screen.blit(font.render(subtitle, True, secondary), (MARGIN, 53))
    for index, trial in enumerate(pair.trials):
        x = MARGIN + index * (BOARD_SIZE + GAP)
        active = trial.outcome is None and not paused if pair.watch else index == pair.active
        border = "#71d9c6" if active else "#34455a"
        label_color = border if active else foreground
        screen.blit(font.render(LABELS[trial.condition], True, label_color), (x, 90))
        frame = trial.env.render()
        assert frame is not None
        board = pygame.surfarray.make_surface(frame.swapaxes(0, 1))
        screen.blit(board, (x, 117))
        pygame.draw.rect(screen, border, (x - 2, 115, BOARD_SIZE + 4, BOARD_SIZE + 4), 2)
        status = {"goal": "Goal reached", "step_limit": "Step limit"}.get(trial.outcome)
        counts = f"Steps {trial.steps}   Hits {trial.collisions}   Pushes {trial.pushes}   Previews {trial.previews}"
        if pair.watch:
            action = trial.last_action.name if trial.last_action is not None else "-"
            status = f"{status or ('Paused' if paused else 'Playing')}   Last move {action}"
            counts = f"Steps {trial.steps}   Hits {trial.collisions}   Pushes {trial.pushes}"
        else:
            status = status or ("Active" if active else "Waiting")
        screen.blit(font.render(counts, True, foreground), (x, 452))
        screen.blit(font.render(status, True, border if active else secondary), (x, 477))
    help_text = "Arrows Move   Shift+Arrows Preview   Tab Switch   B Box   C Control   O First   R Retry   N New"
    if saved:
        help_text = "Pair saved.   N Next maze   O Change starting side   C Change control   R Retry   Esc Exit"
    if pair.watch:
        help_text = (
            "Pair saved.   B Box   N Next maze   R Retry   Esc Exit" if saved
            else "Space Pause/Resume   B Box   R Retry both   N Next maze   Esc Exit"
        )
    screen.blit(font.render(help_text, True, secondary), (MARGIN, 506))
    pygame.display.flip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare directional audio cues on the same maze")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--control", choices=("silent", "neutral"), default="silent")
    parser.add_argument("--first", choices=("control", "hint"), default="control")
    parser.add_argument("--box-gate", action="store_true", help="use a maze that requires pushing the box")
    parser.add_argument("--watch", action="store_true", help="watch both AIs move together")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT, help="model used by both AIs")
    parser.add_argument("--step-ms", type=int, default=350, help="milliseconds between AI moves")
    parser.add_argument("--output", type=Path, help="JSONL path for completed pairs")
    args = parser.parse_args()
    if args.seed < 0 or args.max_steps < 1 or args.step_ms < 1:
        parser.error("--seed must be non-negative, and --max-steps and --step-ms must be positive")
    if args.watch and (args.control != "silent" or args.first != "control"):
        parser.error("--control and --first apply to human trials")
    output = args.output or (WATCH_OUTPUT if args.watch else DEFAULT_OUTPUT)

    planner = None
    if args.watch:
        from models.state_mlp import load_checkpoint
        from planning import RandomShootingPlanner

        try:
            model, codec, _ = load_checkpoint(args.checkpoint)
            planner = RandomShootingPlanner(model, codec, horizon=1, candidates=len(Action))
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
        sounds = {cue: pygame.sndarray.make_sound(cue_pcm(cue, sample_rate, channels)) for cue in PITCHES}
        channel = pygame.mixer.Channel(0)
        screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption(f"{APP_NAME} | Sound Hint Comparison")
        title_font = pygame.font.Font(None, 38)
        font = pygame.font.Font(None, 21)
        clock = pygame.time.Clock()
        pair = Comparison(
            args.seed, args.max_steps, args.control, int(args.first == "hint"),
            box_gate=args.box_gate, watch=args.watch,
        )
        if planner is not None and (planner.codec.width, planner.codec.height) != (9, 9):
            parser.error("watch checkpoint dimensions must match the 9x9 comparison maze")
        saved = False
        paused = False
        next_move = pygame.time.get_ticks() + args.step_ms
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
                    if args.watch and key == pygame.K_SPACE:
                        paused = not paused
                        next_move = pygame.time.get_ticks() + args.step_ms
                    elif not args.watch and key == pygame.K_TAB:
                        pair.active = 1 - pair.active
                        channel.stop()
                    elif key in (pygame.K_r, pygame.K_n, pygame.K_c, pygame.K_o, pygame.K_b):
                        if args.watch and key in (pygame.K_c, pygame.K_o):
                            continue
                        seed = pair.seed + int(key == pygame.K_n)
                        control = pair.control
                        if key == pygame.K_c:
                            control = "neutral" if control == "silent" else "silent"
                        first = 1 - pair.first if key == pygame.K_o else pair.first
                        box_gate = not pair.box_gate if key == pygame.K_b else pair.box_gate
                        pair = Comparison(
                            seed, pair.max_steps, control, first, box_gate=box_gate, watch=args.watch,
                        )
                        saved = False
                        paused = False
                        next_move = pygame.time.get_ticks() + args.step_ms
                        channel.stop()
                    elif not args.watch and key in ARROWS:
                        preview = bool(event.mod & pygame.KMOD_SHIFT)
                        cue = pair.apply(ARROWS[key], preview=preview)
                        if cue is not None:
                            channel.play(sounds[cue])
                if planner is not None and not paused and not saved:
                    now = pygame.time.get_ticks()
                    if now >= next_move:
                        cue = pair.advance_ai(planner)
                        if cue is not None:
                            channel.play(sounds[cue])
                        next_move = now + args.step_ms
                if not saved:
                    result = pair.result()
                    if result is not None:
                        if args.watch:
                            result["checkpoint"] = str(args.checkpoint)
                        log.write(json.dumps(result) + "\n")
                        log.flush()
                        saved = True
                draw_comparison(screen, title_font, font, pair, saved=saved, paused=paused)
                clock.tick(30)
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
