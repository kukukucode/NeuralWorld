from __future__ import annotations

from collections import deque

import pytest

from game import Action, NeuralWorldEnv
from game.layouts import CHALLENGE_LAYOUTS, generate_box_maze, generate_maze, maze_distances, parse_layout, switch_maze
from game.objects import ACTION_DELTAS, GameState
from game.physics import apply_action, shortest_solution_steps


def test_layout_requires_closed_boundary() -> None:
    with pytest.raises(ValueError, match="boundary"):
        parse_layout(("#P###", "#B.G#", "#...#", "#...#", "##.##"))


def test_layout_requires_one_of_each_object() -> None:
    with pytest.raises(ValueError, match="exactly one goal"):
        parse_layout(("#####", "#P..#", "#B..#", "#...#", "#####"))


@pytest.mark.parametrize(
    ("name", "route", "pushes"),
    [
        ("maze", "RDDDDDDRRUUUUUURRR", 0),
        ("box-gate", "DDRRRRUUURR", 3),
    ],
)
def test_challenge_layout_can_be_solved(name: str, route: str, pushes: int) -> None:
    actions = {"R": Action.RIGHT, "D": Action.DOWN, "U": Action.UP}
    env = NeuralWorldEnv(layout=CHALLENGE_LAYOUTS[name])
    try:
        observation, _ = env.reset(seed=42)
        assert observation["walls"].shape == (9, 9)
        pushed = 0
        for index, move in enumerate(route):
            _, _, terminated, truncated, info = env.step(actions[move])
            assert not info["collided"]
            assert not truncated
            assert terminated == (index == len(route) - 1)
            pushed += info["pushed"]
        assert pushed == pushes
    finally:
        env.close()


def test_generated_maze_seed_is_reproducible_and_varies() -> None:
    first = generate_maze(42)
    assert first == generate_maze(42)
    assert first != generate_maze(43)


def test_generated_mazes_have_a_path_without_moving_the_box() -> None:
    for seed in range(100):
        state, width, height = parse_layout(generate_maze(seed))
        assert (width, height) == (9, 9)
        blocked = state.walls | {state.box}
        reachable = {state.player}
        pending = deque([state.player])
        while pending:
            x, y = pending.popleft()
            for dx, dy in ACTION_DELTAS.values():
                neighbor = (x + dx, y + dy)
                if neighbor not in blocked and neighbor not in reachable:
                    reachable.add(neighbor)
                    pending.append(neighbor)
        assert state.goal in reachable, f"seed {seed}"
        assert len(reachable) == width * height - len(blocked), f"seed {seed}"


def test_generated_box_gates_have_a_route_that_requires_a_push() -> None:
    assert generate_box_maze(42) == generate_box_maze(42)
    assert generate_box_maze(42) != generate_box_maze(43)
    for seed in range(100):
        state, width, height = parse_layout(generate_box_maze(seed))
        assert (width, height) == (9, 9)
        assert state.player not in maze_distances(state), f"seed {seed} can bypass the box"
        assert shortest_solution_steps(state) is not None, f"seed {seed} has no solution"


def _minimum_pushes(initial: GameState) -> int | None:
    """Use a zero-one search to count pushes independently of movement steps."""
    pending = deque([(initial, 0)])
    costs = {(initial.player, initial.box): 0}
    while pending:
        state, pushes = pending.popleft()
        if pushes != costs[(state.player, state.box)]:
            continue
        if state.player == state.goal:
            return pushes
        for action in Action:
            move = apply_action(state, action)
            positions = (move.state.player, move.state.box)
            cost = pushes + int(move.pushed)
            if positions not in costs or cost < costs[positions]:
                costs[positions] = cost
                enqueue = pending.append if move.pushed else pending.appendleft
                enqueue((move.state, cost))
    return None


def test_box_puzzle_moves_the_box_back_and_requires_three_pushes() -> None:
    assert generate_box_maze(42, hard=True) == generate_box_maze(42, hard=True)
    assert generate_box_maze(42, hard=True) != generate_box_maze(42)
    for seed in range(30):
        state, _, _ = parse_layout(generate_box_maze(seed, hard=True))
        assert _minimum_pushes(state) == 3, f"seed {seed}"


def test_switch_and_door_must_appear_as_a_pair() -> None:
    with pytest.raises(ValueError, match="one switch"):
        parse_layout(("#####", "#PBS#", "#..G#", "#####"))


def test_switch_mazes_require_box_movement_on_both_axes() -> None:
    assert len({switch_maze(seed) for seed in range(16)}) == 16
    for seed in range(16):
        state, width, height = parse_layout(switch_maze(seed))
        assert (width, height) == (9, 9)
        assert state.switch is not None and state.door is not None
        assert all(box != switch for box, switch in zip(state.box, state.switch))
        assert state.player not in maze_distances(state)
        assert shortest_solution_steps(state) in (24, 28)


def test_large_generated_maze_is_reproducible_and_reachable() -> None:
    layout = generate_maze(0, size=25)
    assert layout == generate_maze(0, size=25)
    state, width, height = parse_layout(layout)
    assert (width, height) == (25, 25)
    distances = maze_distances(state)
    assert distances[state.player] == shortest_solution_steps(state) == 202
    assert len(distances) == width * height - len(state.walls) - 1

