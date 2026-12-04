"""Watch an empty audio reward memory learn from successive moves."""

from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np
import pygame

from experiments.audio_hints import MOVES, PRACTICE_MAZE, AudioHints, maze_orientations
from experiments.learning_settings import LearningSettings, MenuExit
from game import NeuralWorldEnv
from game.layouts import generate_maze, maze_distances, parse_layout
from game.objects import Coordinate
from music.direction_cues import Cue

_TEST_MAZES = (
    ("#####", "#B..#", "#GP.#", "#...#", "#####"),
    ("#####", "#..B#", "#.PG#", "#.#.#", "#####"),
)


def _near_goal(
    layout: tuple[str, ...], distance: int, rng: np.random.Generator,
) -> tuple[tuple[str, ...], dict[Coordinate, int]]:
    state, _, _ = parse_layout(layout)
    distances = maze_distances(state)
    starts = sorted(cell for cell, steps in distances.items() if steps == distance)
    x, y = starts[int(rng.integers(len(starts)))]
    px, py = state.player
    rows = [list(row) for row in layout]
    rows[py][px] = "."
    rows[y][x] = "P"
    return tuple("".join(row) for row in rows), distances


class AudioPractice:
    """Learn from played moves and evaluate on a separate set of forks."""

    def __init__(
        self, waveforms: Mapping[Cue, np.ndarray], sample_rate: int, *, seed: int, swapped: bool,
        maze_size: int = 5,
    ) -> None:
        self.audio = AudioHints(waveforms, sample_rate, swapped=swapped, automatic_practice=False)
        self.rng = np.random.default_rng(seed)
        self.maze_size = maze_size
        self.large = maze_size > 5
        if self.large:
            self.layouts = tuple(generate_maze(seed + 2**64 + i, size=maze_size) for i in range(4))
        else:
            self.layouts = maze_orientations(PRACTICE_MAZE)
        self.env = NeuralWorldEnv(
            layout=self.layouts[0], max_steps=8 if self.large else 1,
            tile_size=300 // maze_size, render_mode="rgb_array",
        )
        self.last_move: str | None = None
        self.last_reward = 0.0
        self.goals = 0
        self.moves = 0
        self.episodes = 0
        self.start_distance = 1
        self._needs_reset = True
        self._episode: list[tuple[np.ndarray, float]] = []
        self._distances: dict[Coordinate, int] | None = None
        self._reset_episode()
        self.tests: list[tuple[list[np.ndarray], list[int]]] = []
        if self.large:
            test_layouts = (
                _near_goal(generate_maze(seed + 2**65 + i, size=maze_size), 1, self.rng)
                for i in range(8)
            )
        else:
            test_layouts = ((layout, None) for base in _TEST_MAZES for layout in maze_orientations(base))
        for layout, distances in test_layouts:
            with NeuralWorldEnv(layout=layout, max_steps=1) as test_env:
                test_env.reset()
                clips = self.audio.clips(self.audio.previews(test_env.state, static_distances=distances))
                correct = []
                for index, action in enumerate(MOVES):
                    test_env.reset()
                    _, _, goal, _, _ = test_env.step(action)
                    if goal:
                        correct.append(index)
                self.tests.append((clips, correct))
        self.audio.practice_scores.append(self.test_score())

    def _reset_episode(self) -> None:
        layout = self.layouts[self.episodes % len(self.layouts)]
        if self.large:
            self.start_distance = min(4, 1 + self.goals // 3)
            layout, self._distances = _near_goal(layout, self.start_distance, self.rng)
        self.env.reset(options={"layout": layout})
        self._needs_reset = False

    def _learn_episode(self) -> None:
        outcome = 0.0
        for clip, reward in reversed(self._episode):
            outcome = reward + 0.80 * outcome
            self.audio.listener.learn(clip, outcome)
        self._episode.clear()
        self.episodes += 1
        self._needs_reset = True

    def test_score(self) -> float:
        """Expected success under the current policy on fixed, held-out forks."""
        success = [
            self.audio.listener.practice_probabilities(clips)[correct].sum()
            for clips, correct in self.tests
        ]
        return float(np.mean(success))

    def step(self, *, finish: bool = False) -> Cue:
        if self._needs_reset:
            self._reset_episode()
        cues = self.audio.previews(self.env.state, static_distances=self._distances)
        clips = self.audio.clips(cues)
        probabilities = self.audio.listener.practice_probabilities(clips)
        index = int(self.rng.choice(len(MOVES), p=probabilities))
        action = MOVES[index]
        _, reward, goal, truncated, _ = self.env.step(action)
        self._episode.append((clips[index], reward))
        if goal or truncated or finish:
            self._learn_episode()
        self.moves += 1
        self.last_move = action.name
        self.last_reward = reward
        self.goals += int(goal)
        self.audio.practice_scores.append(self.test_score())
        return cues[action]


def draw_practice(
    screen: pygame.Surface, practice: AudioPractice, total: int,
    title: pygame.font.Font, font: pygame.font.Font, *, paused: bool, settings_available: bool = False,
) -> None:
    screen.fill("#101823")
    muted, text, accent = "#b7c6d9", "#edf2f9", "#71d9c6"

    def label(value: str, position: tuple[int, int], *, color: str = text) -> None:
        screen.blit(font.render(value, True, color), position)

    history = practice.audio.practice_scores
    moves = practice.moves
    best = max(history)
    screen.blit(title.render("Learning from sound", True, text), (24, 16))
    label(f"Practice {moves}/{total}    Goals {practice.goals}", (24, 56), color=muted)
    if practice.large:
        label(f"{practice.maze_size}x{practice.maze_size} maze   Start {practice.start_distance} moves away", (24, 90))
    else:
        label("Practice maze", (24, 90))
    frame = practice.env.render()
    assert frame is not None
    screen.blit(pygame.surfarray.make_surface(frame.swapaxes(0, 1)), (24, 117))
    if practice.last_move is None:
        label("Empty memory   |   No moves yet", (24, 434), color=muted)
    else:
        label(f"Last move {practice.last_move}   Reward {practice.last_reward:+.2f}", (24, 434), color=muted)

    label("Held-out choice score", (362, 90))
    screen.blit(title.render(f"{history[-1]:.0%}", True, accent), (362, 119))
    label(f"Start {history[0]:.0%}    Best {best:.0%}", (475, 131), color=muted)
    left, right, top, bottom = 405, 689, 185, 386
    for fraction in (0, .25, .5, .75, 1):
        y = round(bottom - fraction * (bottom - top))
        pygame.draw.line(screen, "#34455a", (left, y), (right, y))
        label(f"{fraction:.0%}", (362, y - 8), color=muted)
    points = [
        (round(left + index * (right - left) / total), round(bottom - score * (bottom - top)))
        for index, score in enumerate(history)
    ]
    if len(points) > 1:
        pygame.draw.lines(screen, accent, False, points, 3)
    pygame.draw.circle(screen, accent, points[-1], 5)
    label("0", (left, 399), color=muted)
    label(str(total), (right - 20, 399), color=muted)
    label("Practice moves", (505, 399), color=muted)
    label("Chance of choosing the goal in one move", (362, 434), color=muted)
    if moves >= total:
        footer = "Practice complete   Enter Watch both AIs   R Start from zero   Esc Exit"
    elif paused:
        footer = "Paused   Space Resume   R Start from zero   Esc Exit"
    else:
        footer = "Space Pause   R Start from zero   Esc Exit"
    if settings_available:
        footer = "F1 Settings   " + footer
    label(footer, (24, 504), color=muted)
    pygame.display.flip()


def run_practice(
    screen: pygame.Surface, channel: pygame.mixer.Channel, sounds: Mapping[Cue, pygame.mixer.Sound],
    waveforms: Mapping[Cue, np.ndarray], sample_rate: int, *,
    seed: int, swapped: bool, total: int, step_ms: int, maze_size: int = 5,
    edit_settings: Callable[[], LearningSettings | MenuExit] | None = None,
) -> AudioHints | LearningSettings | None:
    practice = AudioPractice(waveforms, sample_rate, seed=seed, swapped=swapped, maze_size=maze_size)
    paused = False
    next_move = pygame.time.get_ticks() + step_ms
    clock = pygame.time.Clock()
    title, font = pygame.font.Font(None, 38), pygame.font.Font(None, 22)
    try:
        while True:
            done = practice.moves >= total
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return None
                if event.type != pygame.KEYDOWN:
                    continue
                if event.key == pygame.K_ESCAPE:
                    return None
                if event.key == pygame.K_F1 and edit_settings is not None:
                    channel.stop()
                    edited = edit_settings()
                    if edited is MenuExit.QUIT:
                        return None
                    if isinstance(edited, LearningSettings):
                        return edited
                    next_move = pygame.time.get_ticks() + step_ms
                    break
                if event.key == pygame.K_RETURN and done:
                    return practice.audio
                if event.key == pygame.K_r:
                    practice.env.close()
                    practice = AudioPractice(waveforms, sample_rate, seed=seed, swapped=swapped, maze_size=maze_size)
                    paused, done = False, False
                    channel.stop()
                    next_move = pygame.time.get_ticks() + step_ms
                if event.key == pygame.K_SPACE:
                    paused = not paused
                    next_move = pygame.time.get_ticks() + step_ms
            now = pygame.time.get_ticks()
            if not paused and not done and now >= next_move:
                channel.play(sounds[practice.step(finish=practice.moves + 1 == total)])
                next_move = now + step_ms
            draw_practice(screen, practice, total, title, font, paused=paused, settings_available=edit_settings is not None)
            clock.tick(30)
    finally:
        practice.env.close()
