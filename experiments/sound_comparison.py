"""Play matched maze trials with and without directional audio cues."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pygame

from game import Action, NeuralWorldEnv
from game._version import APP_NAME
from game.layouts import generate_box_maze, generate_maze
from game.physics import shortest_solution_steps
from music.direction_cues import PITCHES, Cue, cue_for_action, cue_pcm

Control = Literal["silent", "neutral"]
Condition = Literal["silent", "neutral", "hint"]
DEFAULT_OUTPUT = Path("artifacts/sound_comparison/results.jsonl")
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
LABELS = {"silent": "Silent control", "neutral": "Neutral tone control", "hint": "Directional hints"}


@dataclass
class Trial:
    env: NeuralWorldEnv
    condition: Condition
    collisions: int = 0
    pushes: int = 0
    previews: int = 0
    outcome: str | None = None

    @property
    def steps(self) -> int:
        return self.env.state.step_count

    def move(self, action: Action) -> None:
        _, _, terminated, truncated, info = self.env.step(action)
        self.collisions += info["collided"]
        self.pushes += info["pushed"]
        if terminated:
            self.outcome = "goal"
        elif truncated:
            self.outcome = "step_limit"


class Comparison:
    """A pair of independent trials using one maze and one step limit."""

    def __init__(
        self, seed: int, max_steps: int, control: Control, first: int, *, box_gate: bool = False,
    ) -> None:
        self.seed = seed
        self.max_steps = max_steps
        self.control = control
        self.first = first
        self.active = first
        self.box_gate = box_gate
        layout = generate_box_maze(seed) if box_gate else generate_maze(seed)
        self.trials = tuple(
            Trial(
                NeuralWorldEnv(
                    layout=layout, max_steps=max_steps, tile_size=TILE_SIZE, render_mode="rgb_array",
                ),
                condition,
            )
            for condition in (control, "hint")
        )
        for trial in self.trials:
            trial.env.reset(seed=seed)
        self.best = shortest_solution_steps(self.trials[0].env.state)
        self.order: list[Condition] = []
        self.interleaved = False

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

    def result(self) -> dict[str, object] | None:
        if any(trial.outcome is None for trial in self.trials):
            return None
        return {
            "seed": self.seed,
            "maze": "box_gate" if self.box_gate else "standard",
            "max_steps": self.max_steps,
            "shortest_steps": self.best,
            "order": self.order,
            "interleaved": self.interleaved,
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


def draw_comparison(
    screen: pygame.Surface, title_font: pygame.font.Font, font: pygame.font.Font,
    pair: Comparison, *, saved: bool,
) -> None:
    screen.fill("#101823")
    foreground = "#edf2f9"
    secondary = "#b7c6d9"
    screen.blit(title_font.render("Sound hint comparison", True, foreground), (MARGIN, 16))
    maze = "Box gate" if pair.box_gate else "Standard maze"
    subtitle = f"{maze}    Seed {pair.seed}    Shortest {pair.best}    Limit {pair.max_steps}"
    screen.blit(font.render(subtitle, True, secondary), (MARGIN, 53))
    for index, trial in enumerate(pair.trials):
        x = MARGIN + index * (BOARD_SIZE + GAP)
        border = "#71d9c6" if index == pair.active else "#34455a"
        label_color = border if index == pair.active else foreground
        screen.blit(font.render(LABELS[trial.condition], True, label_color), (x, 90))
        frame = trial.env.render()
        assert frame is not None
        board = pygame.surfarray.make_surface(frame.swapaxes(0, 1))
        screen.blit(board, (x, 117))
        pygame.draw.rect(screen, border, (x - 2, 115, BOARD_SIZE + 4, BOARD_SIZE + 4), 2)
        status = {"goal": "Goal reached", "step_limit": "Step limit"}.get(trial.outcome)
        status = status or ("Active" if index == pair.active else "Waiting")
        counts = f"Steps {trial.steps}   Hits {trial.collisions}   Pushes {trial.pushes}   Previews {trial.previews}"
        screen.blit(font.render(counts, True, foreground), (x, 452))
        screen.blit(font.render(status, True, border if index == pair.active else secondary), (x, 477))
    help_text = "Arrows Move   Shift+Arrows Preview   Tab Switch   B Box   C Control   O First   R Retry   N New"
    if saved:
        help_text = "Pair saved.   N Next maze   O Change starting side   C Change control   R Retry   Esc Exit"
    screen.blit(font.render(help_text, True, secondary), (MARGIN, 506))
    pygame.display.flip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare directional audio cues on the same maze")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--control", choices=("silent", "neutral"), default="silent")
    parser.add_argument("--first", choices=("control", "hint"), default="control")
    parser.add_argument("--box-gate", action="store_true", help="use a maze that requires pushing the box")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.seed < 0 or args.max_steps < 1:
        parser.error("--seed must be non-negative and --max-steps must be positive")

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
            args.seed, args.max_steps, args.control, int(args.first == "hint"), box_gate=args.box_gate,
        )
        saved = False
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("a", encoding="utf-8") as log:
            print(f"Completed pairs will be saved to {args.output}")
            while True:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT or (
                        event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
                    ):
                        return
                    if event.type != pygame.KEYDOWN:
                        continue
                    key = event.key
                    if key == pygame.K_TAB:
                        pair.active = 1 - pair.active
                        channel.stop()
                    elif key in (pygame.K_r, pygame.K_n, pygame.K_c, pygame.K_o, pygame.K_b):
                        seed = pair.seed + int(key == pygame.K_n)
                        control = pair.control
                        if key == pygame.K_c:
                            control = "neutral" if control == "silent" else "silent"
                        first = 1 - pair.first if key == pygame.K_o else pair.first
                        box_gate = not pair.box_gate if key == pygame.K_b else pair.box_gate
                        pair = Comparison(seed, pair.max_steps, control, first, box_gate=box_gate)
                        saved = False
                        channel.stop()
                    elif key in ARROWS:
                        preview = bool(event.mod & pygame.KMOD_SHIFT)
                        cue = pair.apply(ARROWS[key], preview=preview)
                        if cue is not None:
                            channel.play(sounds[cue])
                        if not saved:
                            result = pair.result()
                            if result is not None:
                                log.write(json.dumps(result) + "\n")
                                log.flush()
                                saved = True
                draw_comparison(screen, title_font, font, pair, saved=saved)
                clock.tick(30)
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
