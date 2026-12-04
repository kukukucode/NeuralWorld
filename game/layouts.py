"""Layouts for experiments and player challenges."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from random import Random

from game.objects import Coordinate, GameState

LAYOUTS: tuple[tuple[str, ...], ...] = (
    (
        "#########",
        "#P......#",
        "#..##...#",
        "#..B....#",
        "#.......#",
        "#...#...#",
        "#......G#",
        "#.......#",
        "#########",
    ),
    (
        "#########",
        "#......G#",
        "#.#.....#",
        "#.#.B...#",
        "#.#.....#",
        "#...###.#",
        "#P......#",
        "#.......#",
        "#########",
    ),
    (
        "#########",
        "#P......#",
        "#...#...#",
        "#...#...#",
        "#...B...#",
        "#.......#",
        "#.###...#",
        "#G......#",
        "#########",
    ),
)

# Explicit choices for play. A separate catalog keeps seeded experiments reproducible.
CHALLENGE_LAYOUTS: dict[str, tuple[str, ...]] = {
    "maze": (
        "#########",
        "#P.#...G#",
        "#..#.#..#",
        "##.#.#..#",
        "#..#.#.##",
        "#..#.#..#",
        "#..#.##.#",
        "#....#B.#",
        "#########",
    ),
    "box-gate": (
        "#########",
        "#..##..G#",
        "#P.##.#.#",
        "#.###.#.#",
        "#..B...##",
        "#..##.#.#",
        "#..##...#",
        "#..##...#",
        "#########",
    ),
}


_SWITCH_MAZES = (
    (
        "#########",
        "#P....#G#",
        "#.#...#.#",
        "#.B...#.#",
        "#...#.#.#",
        "#...S.D.#",
        "#.#...#.#",
        "#.....#.#",
        "#########",
    ),
    (
        "#########",
        "#..#..#G#",
        "#..#B.#.#",
        "#.....#.#",
        "#..#..#.#",
        "#S....D.#",
        "#..##.#.#",
        "#P....#.#",
        "#########",
    ),
)


def switch_maze(seed: int) -> tuple[str, ...]:
    """Select and orient one of the compact box-and-switch puzzles."""
    orientation, index = divmod(seed, len(_SWITCH_MAZES))
    rows = _SWITCH_MAZES[index]
    if orientation % 2:
        rows = tuple(row[::-1] for row in rows)
    for _ in range(orientation // 2 % 4):
        rows = tuple("".join(column) for column in zip(*reversed(rows)))
    return rows


def _neighbors(cell: Coordinate, step: int = 1) -> tuple[Coordinate, ...]:
    x, y = cell
    return ((x + step, y), (x - step, y), (x, y + step), (x, y - step))


def _farthest_cell(grid: list[list[str]], start: Coordinate) -> Coordinate:
    pending = deque([start])
    seen = {start}
    farthest = start
    while pending:
        farthest = pending.popleft()
        for x, y in _neighbors(farthest):
            cell = (x, y)
            if grid[y][x] == "." and cell not in seen:
                seen.add(cell)
                pending.append(cell)
    return farthest


def generate_maze(seed: int, *, size: int = 9) -> tuple[str, ...]:
    """Carve an odd-sized seeded maze with the box in an immovable corner."""
    if size < 9 or size % 2 == 0:
        raise ValueError("maze size must be odd and at least 9")
    rng = Random(seed)
    grid = [["#"] * size for _ in range(size)]
    rooms = [(x, y) for y in range(1, size, 2) for x in range(1, size, 2)]
    box = rng.choice(((1, 1), (1, size - 2), (size - 2, 1), (size - 2, size - 2)))
    rooms.remove(box)
    start = rng.choice(rooms)
    remaining = set(rooms) - {start}
    grid[start[1]][start[0]] = "."
    trail = [start]
    # Each newly visited room gets exactly one passage to the existing maze.
    while trail:
        x, y = trail[-1]
        choices = [room for room in _neighbors((x, y), 2) if room in remaining]
        if not choices:
            trail.pop()
            continue
        nx, ny = rng.choice(choices)
        grid[(y + ny) // 2][(x + nx) // 2] = "."
        grid[ny][nx] = "."
        remaining.remove((nx, ny))
        trail.append((nx, ny))

    # The two farthest-point searches find the ends of a longest path in the tree.
    player = _farthest_cell(grid, start)
    goal = _farthest_cell(grid, player)
    grid[player[1]][player[0]] = "P"
    grid[goal[1]][goal[0]] = "G"

    # Attach the reserved corner as a dead end so the box cannot block the solution.
    bx, by = box
    nx, ny = rng.choice([room for room in _neighbors(box, 2) if room in rooms])
    grid[(by + ny) // 2][(bx + nx) // 2] = "."
    grid[by][bx] = "B"
    return tuple("".join(row) for row in grid)


def maze_distances(state: GameState) -> dict[Coordinate, int]:
    """Return goal distances through free cells, treating the box as blocked."""
    blocked = state.blocking_walls | {state.box}
    pending = deque([state.goal])
    distances = {state.goal: 0}
    while pending:
        cell = pending.popleft()
        for neighbor in _neighbors(cell):
            if neighbor not in blocked and neighbor not in distances:
                distances[neighbor] = distances[cell] + 1
                pending.append(neighbor)
    return distances


def shortest_maze_steps(state: GameState) -> int:
    """Count the shortest route in a generated maze."""
    try:
        return maze_distances(state)[state.player]
    except KeyError:
        raise ValueError("generated maze has no route to its goal") from None


def generate_box_maze(seed: int, *, hard: bool = False) -> tuple[str, ...]:
    """Put a movable box across a required turn, with a pocket to push it into."""
    rng = Random(seed)
    pushes = 3 if hard else 1
    for attempt in range(32):
        rows = generate_maze(seed if attempt == 0 else rng.getrandbits(64))
        state, width, height = parse_layout(rows)
        distances = maze_distances(state)
        route = [state.player]
        while route[-1] != state.goal:
            cell = route[-1]
            route.append(next(
                neighbor for neighbor in _neighbors(cell)
                if distances.get(neighbor) == distances[cell] - 1
            ))

        gates = []
        for index, gate in enumerate(route[pushes:-1], start=pushes):
            x, y = gate
            dx, dy = x - route[index - 1][0], y - route[index - 1][1]
            # A longer straight approach lets the box start farther from the pocket.
            if route[index - pushes] != (x - pushes * dx, y - pushes * dy):
                continue
            box = (x - (pushes - 1) * dx, y - (pushes - 1) * dy)
            pocket = (x + dx, y + dy)
            px, py = pocket
            if pocket not in state.walls:
                continue
            if not (0 < px < width - 1 and 0 < py < height - 1):
                continue
            far_room = (2 * px - x, 2 * py - y)
            # Seal an unused leaf to make the pocket a dead end instead of opening a shortcut.
            if far_room in route or far_room in state.walls:
                continue
            if sum(cell not in state.walls for cell in _neighbors(far_room)) == 1:
                gates.append((box, pocket, far_room))

        if gates:
            (x, y), (px, py), (fx, fy) = rng.choice(gates)
            grid = [list(row) for row in rows]
            bx, by = state.box
            grid[by][bx] = "."
            grid[y][x] = "B"
            grid[py][px] = "."
            grid[fy][fx] = "#"
            return tuple("".join(row) for row in grid)
    return CHALLENGE_LAYOUTS["box-gate"]


def parse_layout(rows: Sequence[str]) -> tuple[GameState, int, int]:
    """Validate and parse an ASCII layout into an initial game state."""

    if not rows:
        raise ValueError("A layout must contain at least one row")
    width = len(rows[0])
    if width == 0 or any(len(row) != width for row in rows):
        raise ValueError("All layout rows must have the same non-zero width")

    found: dict[str, list[Coordinate]] = {tile: [] for tile in "PBGSD"}
    walls: set[Coordinate] = set()
    valid = {"#", ".", *found}
    for y, row in enumerate(rows):
        for x, tile in enumerate(row):
            if tile not in valid:
                raise ValueError(f"Unknown layout tile {tile!r} at ({x}, {y})")
            if tile == "#":
                walls.add((x, y))
            elif tile in found:
                found[tile].append((x, y))

    for tile, name in (("P", "player"), ("B", "box"), ("G", "goal")):
        if len(found[tile]) != 1:
            raise ValueError(f"Layout must contain exactly one {name} ({tile})")
    if len(found["S"]) != len(found["D"]) or len(found["S"]) > 1:
        raise ValueError("Layout must contain one switch (S) and one door (D), or neither")

    height = len(rows)
    boundary = (
        {(x, 0) for x in range(width)}
        | {(x, height - 1) for x in range(width)}
        | {(0, y) for y in range(height)}
        | {(width - 1, y) for y in range(height)}
    )
    if not boundary.issubset(walls):
        raise ValueError("The layout boundary must be entirely enclosed by walls")

    state = GameState(
        player=found["P"][0],
        box=found["B"][0],
        goal=found["G"][0],
        walls=frozenset(walls),
        switch=found["S"][0] if found["S"] else None,
        door=found["D"][0] if found["D"] else None,
    )
    return state, width, height

