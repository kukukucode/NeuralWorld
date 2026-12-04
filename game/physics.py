"""Pure deterministic movement and collision rules."""

from __future__ import annotations

from collections import deque

from dataclasses import dataclass, replace

from game.objects import ACTION_DELTAS, Action, GameState


@dataclass(frozen=True, slots=True)
class MovementResult:
    """Outcome of applying one action to the ground-truth state."""

    state: GameState
    moved: bool
    pushed: bool
    collided: bool


def _add(left: tuple[int, int], right: tuple[int, int]) -> tuple[int, int]:
    return left[0] + right[0], left[1] + right[1]


def apply_action(state: GameState, action: Action) -> MovementResult:
    """Apply an action without randomness or side effects."""
    step_count = state.step_count + 1
    if action is Action.NOOP:
        return MovementResult(replace(state, step_count=step_count), moved=False, pushed=False, collided=False)
    delta = ACTION_DELTAS[action]
    destination = _add(state.player, delta)
    pushed = destination == state.box
    next_box = _add(state.box, delta) if pushed else state.box
    walls = state.blocking_walls
    # Moving the box off the switch closes the door during the push.
    box_blocked = pushed and (next_box in walls or next_box == state.door)
    if destination in walls or box_blocked:
        return MovementResult(replace(state, step_count=step_count), moved=False, pushed=False, collided=True)

    return MovementResult(
        state=replace(state, player=destination, box=next_box, step_count=step_count),
        moved=True,
        pushed=pushed,
        collided=False,
    )


def shortest_solution_steps(initial: GameState) -> int | None:
    """Find the fewest legal moves to the goal, including any box pushes."""
    pending = deque([(initial, 0)])
    seen = {(initial.player, initial.box)}
    while pending:
        state, steps = pending.popleft()
        if state.player == state.goal:
            return steps
        for action in (Action.UP, Action.DOWN, Action.LEFT, Action.RIGHT):
            next_state = apply_action(state, action).state
            positions = (next_state.player, next_state.box)
            if positions not in seen:
                seen.add(positions)
                pending.append((next_state, steps + 1))
    return None

