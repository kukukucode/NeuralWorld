"""In-game settings for a new audio learning run."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum, auto
from typing import Literal

import pygame

MazeKind = Literal["standard", "box_gate", "box_puzzle", "switch_maze"]
MAZE_LABELS: dict[MazeKind, str] = {
    "standard": "Standard maze",
    "box_gate": "Box gate",
    "box_puzzle": "Box puzzle (3 pushes)",
    "switch_maze": "Box & switch",
}
MAZE_KINDS = tuple(MAZE_LABELS)


@dataclass(frozen=True, slots=True)
class LearningSettings:
    maze_size: int
    maze_kind: MazeKind
    practice_moves: int
    step_ms: int
    seed: int
    max_steps: int
    swap_tones: bool


class MenuExit(Enum):
    CANCEL = auto()
    QUIT = auto()


_ROWS = (
    ("Maze size", "25x25 also uses a large practice maze"),
    ("Maze type", "Box and switch puzzles are 9x9"),
    ("Practice moves", "Moves from empty audio memory"),
    ("Move delay", "Time between steps"),
    ("Seed", "Reproduce the maze and practice"),
    ("Step limit", "Maximum moves per side after practice"),
    ("Audio mapping", "Swap which tone helps the learner"),
)


def adjust_setting(settings: LearningSettings, row: int, direction: int, *, fine: bool) -> LearningSettings:
    if row == 0:
        size = 25 if settings.maze_size == 9 else 9
        old_default = 200 if settings.maze_size == 9 else 800
        max_steps = settings.max_steps
        if max_steps == old_default:
            max_steps = 800 if size == 25 else 200
        return replace(settings, maze_size=size, maze_kind="standard", max_steps=max_steps)
    if row == 1:
        if settings.maze_size == 25:
            return settings
        index = MAZE_KINDS.index(settings.maze_kind)
        return replace(settings, maze_kind=MAZE_KINDS[(index + direction) % len(MAZE_KINDS)])
    if row == 6:
        return replace(settings, swap_tones=not settings.swap_tones)
    name, amount, minimum = {
        2: ("practice_moves", 8, 1),
        3: ("step_ms", 50, 1),
        4: ("seed", 1, 0),
        5: ("max_steps", 50, 1),
    }[row]
    value = max(minimum, getattr(settings, name) + (1 if fine else amount) * direction)
    return replace(settings, **{name: value})


def show_settings(screen: pygame.Surface, initial: LearningSettings) -> LearningSettings | MenuExit:
    """Edit a draft; canceling leaves the active run untouched."""
    settings, selected = initial, 0
    clock = pygame.time.Clock()
    title, label, small = (pygame.font.Font(None, size) for size in (38, 24, 19))
    rows = [pygame.Rect(24, 92 + index * 49, 676, 45) for index in range(len(_ROWS))]
    minus = [pygame.Rect(425, row.y + 7, 34, 30) for row in rows]
    plus = [pygame.Rect(651, row.y + 7, 34, 30) for row in rows]
    start = pygame.Rect(478, 451, 222, 40)
    back = pygame.Rect(24, 451, 137, 40)

    def text(value: str, at: tuple[int, int], *, font: pygame.font.Font = label, color: str = "#edf2f9") -> None:
        screen.blit(font.render(value, True, color), at)

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return MenuExit.QUIT
            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_F1):
                    return MenuExit.CANCEL
                if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                    return settings
                if event.key in (pygame.K_UP, pygame.K_DOWN):
                    offset = 1 if event.key == pygame.K_DOWN else -1
                    selected = (selected + offset) % len(rows)
                if event.key in (pygame.K_LEFT, pygame.K_RIGHT):
                    direction = 1 if event.key == pygame.K_RIGHT else -1
                    settings = adjust_setting(settings, selected, direction, fine=bool(event.mod & pygame.KMOD_SHIFT))
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if start.collidepoint(event.pos):
                    return settings
                if back.collidepoint(event.pos):
                    return MenuExit.CANCEL
                for index, row in enumerate(rows):
                    if row.collidepoint(event.pos):
                        selected = index
                        if minus[index].collidepoint(event.pos):
                            settings = adjust_setting(settings, selected, -1, fine=False)
                        elif plus[index].collidepoint(event.pos):
                            settings = adjust_setting(settings, selected, 1, fine=False)
                        break

        screen.fill("#101823")
        text("Learning settings", (24, 17), font=title)
        text("Start applies these settings and clears the audio memory.", (24, 60), color="#b7c6d9")
        values = (
            f"{settings.maze_size} x {settings.maze_size}", MAZE_LABELS[settings.maze_kind],
            str(settings.practice_moves), f"{settings.step_ms} ms", str(settings.seed),
            str(settings.max_steps), "Swapped tones" if settings.swap_tones else "Standard tones",
        )
        for index, (row, (name, description), value) in enumerate(zip(rows, _ROWS, values)):
            pygame.draw.rect(screen, "#223345" if index == selected else "#182433", row, border_radius=6)
            if index == selected:
                pygame.draw.rect(screen, "#71d9c6", row, 1, border_radius=6)
            text(name, (row.x + 12, row.y + 5))
            text(description, (row.x + 12, row.y + 25), font=small, color="#b7c6d9")
            rendered = label.render(value, True, "#edf2f9")
            screen.blit(rendered, rendered.get_rect(center=(555, row.centery)))
            disabled = index == 1 and settings.maze_size == 25
            for button, symbol in ((minus[index], "-"), (plus[index], "+")):
                pygame.draw.rect(screen, "#233041" if disabled else "#334a60", button, border_radius=5)
                glyph = label.render(symbol, True, "#63788c" if disabled else "#edf2f9")
                screen.blit(glyph, glyph.get_rect(center=button.center))
        pygame.draw.rect(screen, "#334a60", back, border_radius=6)
        pygame.draw.rect(screen, "#71d9c6", start, border_radius=6)
        text("Esc  Back", (back.x + 18, back.y + 12))
        text("Enter  Start new run", (start.x + 23, start.y + 12), color="#101823")
        text("Arrows select and change   Shift adjusts by 1   Click - or + to change",
             (24, 508), font=small, color="#b7c6d9")
        pygame.display.flip()
        clock.tick(30)
