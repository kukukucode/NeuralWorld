"""Watch an empty audio reward memory learn from successive moves."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pygame

from experiments.audio_hints import MOVES, PRACTICE_MAZE, AudioHints, maze_orientations
from game import NeuralWorldEnv
from music.direction_cues import Cue

_TEST_MAZES = (
    ("#####", "#B..#", "#GP.#", "#...#", "#####"),
    ("#####", "#..B#", "#.PG#", "#.#.#", "#####"),
)


class AudioPractice:
    """Learn by sampling one move per maze, and evaluate without learning."""

    def __init__(
        self, waveforms: Mapping[Cue, np.ndarray], sample_rate: int, *, seed: int, swapped: bool,
    ) -> None:
        self.audio = AudioHints(waveforms, sample_rate, swapped=swapped, automatic_practice=False)
        self.rng = np.random.default_rng(seed)
        self.layouts = maze_orientations(PRACTICE_MAZE)
        self.env = NeuralWorldEnv(layout=self.layouts[0], max_steps=1, tile_size=60, render_mode="rgb_array")
        self.env.reset()
        self.last_move: str | None = None
        self.last_reward = 0.0
        self.goals = 0
        self.tests: list[tuple[list[np.ndarray], list[int]]] = []
        for base in _TEST_MAZES:
            for layout in maze_orientations(base):
                with NeuralWorldEnv(layout=layout, max_steps=1) as test_env:
                    test_env.reset()
                    clips = self.audio.clips(self.audio.previews(test_env.state))
                    correct = []
                    for index, action in enumerate(MOVES):
                        test_env.reset()
                        _, _, goal, _, _ = test_env.step(action)
                        if goal:
                            correct.append(index)
                    self.tests.append((clips, correct))
        self.audio.practice_scores.append(self.test_score())

    def test_score(self) -> float:
        """Expected success under the current policy on fixed, held-out forks."""
        success = [
            self.audio.listener.practice_probabilities(clips)[correct].sum()
            for clips, correct in self.tests
        ]
        return float(np.mean(success))

    def step(self) -> Cue:
        count = self.audio.listener.training_moves
        self.env.reset(options={"layout": self.layouts[count % len(self.layouts)]})
        cues = self.audio.previews(self.env.state)
        clips = self.audio.clips(cues)
        probabilities = self.audio.listener.practice_probabilities(clips)
        index = int(self.rng.choice(len(MOVES), p=probabilities))
        action = MOVES[index]
        _, reward, goal, _, _ = self.env.step(action)
        self.audio.listener.learn(clips[index], reward)
        self.last_move = action.name
        self.last_reward = reward
        self.goals += int(goal)
        self.audio.practice_scores.append(self.test_score())
        return cues[action]


def draw_practice(
    screen: pygame.Surface, practice: AudioPractice, total: int,
    title: pygame.font.Font, font: pygame.font.Font, *, paused: bool,
) -> None:
    screen.fill("#101823")
    muted, text, accent = "#b7c6d9", "#edf2f9", "#71d9c6"

    def label(value: str, position: tuple[int, int], *, color: str = text) -> None:
        screen.blit(font.render(value, True, color), position)

    history = practice.audio.practice_scores
    moves = practice.audio.listener.training_moves
    best = max(history)
    screen.blit(title.render("Learning from sound", True, text), (24, 16))
    label(f"Practice {moves}/{total}    Goals {practice.goals}", (24, 56), color=muted)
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
    label(footer, (24, 504), color=muted)
    pygame.display.flip()


def run_practice(
    screen: pygame.Surface, channel: pygame.mixer.Channel, sounds: Mapping[Cue, pygame.mixer.Sound],
    waveforms: Mapping[Cue, np.ndarray], sample_rate: int, *,
    seed: int, swapped: bool, total: int, step_ms: int,
) -> AudioHints | None:
    practice = AudioPractice(waveforms, sample_rate, seed=seed, swapped=swapped)
    paused = False
    next_move = pygame.time.get_ticks() + step_ms
    clock = pygame.time.Clock()
    title, font = pygame.font.Font(None, 38), pygame.font.Font(None, 22)
    try:
        while True:
            done = practice.audio.listener.training_moves >= total
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return None
                if event.type != pygame.KEYDOWN:
                    continue
                if event.key == pygame.K_ESCAPE:
                    return None
                if event.key == pygame.K_RETURN and done:
                    return practice.audio
                if event.key == pygame.K_r:
                    practice.env.close()
                    practice = AudioPractice(waveforms, sample_rate, seed=seed, swapped=swapped)
                    paused, done = False, False
                    channel.stop()
                    next_move = pygame.time.get_ticks() + step_ms
                if event.key == pygame.K_SPACE:
                    paused = not paused
                    next_move = pygame.time.get_ticks() + step_ms
            now = pygame.time.get_ticks()
            if not paused and not done and now >= next_move:
                channel.play(sounds[practice.step()])
                next_move = now + step_ms
            draw_practice(screen, practice, total, title, font, paused=paused)
            clock.tick(30)
    finally:
        practice.env.close()
