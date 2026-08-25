"""Planning-mode finite state machine for dynamic obstacle handling.

The state machine deliberately does not inspect geometry itself.  Its caller
supplies an obstacle clearance and whether a proposed overtake corridor has
already been verified as safe by the costmap/planner.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import inf, isfinite
from typing import Any


class PlannerState(str, Enum):
    """High-level behavior modes used by the local planner."""

    CRUISE = "Cruise"
    YIELD = "Yield"
    OVERTAKE = "Overtake"


@dataclass(frozen=True)
class FSMThresholds:
    """Distance thresholds for finite-state transitions, in metres.

    ``clear_distance`` is intentionalStep 4: src/algorithms/state_machine.py (The Logic)

Create a finite state machine class with states (Cruise, Yield, Overtake) that dictates the current planning behavior based on obstacle proximity.ly larger than ``yield_enter_distance``.
    This hysteresis prevents rapid Cruise/Yield switching when a noisy obstacle
    estimate lies near one threshold.
    """

    minimum_overtake_distance: float = 4.0
    yield_enter_distance: float = 18.0
    clear_distance: float = 24.0

    def __post_init__(self) -> None:
        minimum_overtake = _valid_distance(
            self.minimum_overtake_distance, "minimum_overtake_distance"
        )
        yield_enter = _valid_distance(
            self.yield_enter_distance, "yield_enter_distance"
        )
        clear = _valid_distance(self.clear_distance, "clear_distance")

        if not minimum_overtake < yield_enter < clear:
            raise ValueError(
                "Thresholds must satisfy "
                "minimum_overtake_distance < yield_enter_distance < clear_distance"
            )

        object.__setattr__(self, "minimum_overtake_distance", minimum_overtake)
        object.__setattr__(self, "yield_enter_distance", yield_enter)
        object.__setattr__(self, "clear_distance", clear)


class FiniteStateMachine:
    """Select Cruise, Yield, or Overtake from obstacle-proximity inputs.

    The expected ``obstacle_distance`` is the clearance from the ego footprint
    to a confirmed relevant, forward/path-blocking obstacle.  Obstacle tracking
    or the orchestrator must establish relevance before calling this class.

    Transition policy:

    * ``Cruise -> Yield`` when a relevant obstacle is within the yield range.
    * ``Yield -> Overtake`` only when a checked corridor is safe and the
      obstacle is not dangerously close.
    * ``Yield -> Cruise`` when the obstacle is clear.
    * ``Overtake -> Cruise`` only after the caller confirms a safe rejoin.
    * ``Overtake -> Yield`` immediately if the corridor is no longer safe or
      the obstacle becomes too close.
    """

    def __init__(self, thresholds: FSMThresholds | None = None) -> None:
        self.thresholds = FSMThresholds() if thresholds is None else thresholds
        if not isinstance(self.thresholds, FSMThresholds):
            raise TypeError("thresholds must be an FSMThresholds instance")
        self._state = PlannerState.CRUISE
        self._emergency_stop_required = False

    @property
    def state(self) -> PlannerState:
        """The planner mode selected after the latest update."""

        return self._state

    @property
    def current_state(self) -> PlannerState:
        """Explicit alias for :attr:`state`."""

        return self._state

    @property
    def emergency_stop_required(self) -> bool:
        """Whether the latest update reported zero obstacle clearance.

        The requested FSM has no separate emergency state.  The orchestrator
        must use this signal to command braking or invoke its safety layer.
        """

        return self._emergency_stop_required

    def reset(self) -> PlannerState:
        """Return the machine to normal cruising behavior."""

        self._state = PlannerState.CRUISE
        self._emergency_stop_required = False
        return self._state

    def update(
        self,
        obstacle_distance: float | None,
        *,
        obstacle_ahead: bool = True,
        overtake_safe: bool = False,
        overtake_complete: bool = False,
    ) -> PlannerState:
        """Update and return the planning state.

        Parameters
        ----------
        obstacle_distance:
            Non-negative clearance in metres.  ``None`` or positive infinity
            means no relevant obstacle is detected.
        obstacle_ahead:
            Set ``False`` when the closest obstacle is behind or alongside the
            vehicle.  Such an obstacle must not trigger Yield or Overtake.
        overtake_safe:
            ``True`` only after the corridor planner/costmap verifies that a
            shoulder or oncoming-space bypass is collision-free.
        overtake_complete:
            ``True`` only after the vehicle has passed the obstacle and a safe
            return to the nominal path has been verified.  This prevents an
            active Overtake from ending merely because the obstacle is now
            alongside or behind the ego vehicle.
        """

        distance = _normalise_obstacle_distance(obstacle_distance)
        obstacle_ahead = _require_bool(obstacle_ahead, "obstacle_ahead")
        overtake_safe = _require_bool(overtake_safe, "overtake_safe")
        overtake_complete = _require_bool(overtake_complete, "overtake_complete")
        obstacle_relevant = obstacle_ahead and distance is not None
        self._emergency_stop_required = obstacle_relevant and distance == 0.0

        if self._state is PlannerState.OVERTAKE:
            if overtake_complete:
                self._state = PlannerState.CRUISE
            elif obstacle_relevant and (
                not overtake_safe
                or distance <= self.thresholds.minimum_overtake_distance
            ):
                self._state = PlannerState.YIELD
            # With no relevant forward obstacle, retain Overtake until a safe
            # rejoin is explicitly confirmed.  The passed obstacle is often
            # behind before the vehicle is ready to return to its nominal path.
            return self._state

        if not obstacle_relevant:
            self._state = PlannerState.CRUISE
            return self._state

        if self._state is PlannerState.CRUISE:
            if distance <= self.thresholds.yield_enter_distance:
                self._state = PlannerState.YIELD

        elif self._state is PlannerState.YIELD:
            if distance >= self.thresholds.clear_distance:
                self._state = PlannerState.CRUISE
            elif (
                overtake_safe
                and distance <= self.thresholds.yield_enter_distance
                and distance > self.thresholds.minimum_overtake_distance
            ):
                self._state = PlannerState.OVERTAKE

        return self._state

    # Common planner terminology for a state-machine update.
    transition = update


def _valid_distance(value: Any, name: str) -> float:
    """Return a positive finite threshold distance."""

    if isinstance(value, bool):
        raise ValueError(f"{name} must be numeric, not boolean")
    try:
        distance = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc

    if not isfinite(distance) or distance <= 0.0:
        raise ValueError(f"{name} must be a positive finite distance")
    return distance


def _normalise_obstacle_distance(obstacle_distance: float | None) -> float | None:
    """Validate sensor clearance and map no-obstacle values to ``None``."""

    if obstacle_distance is None:
        return None

    if isinstance(obstacle_distance, bool):
        raise ValueError("obstacle_distance must be numeric or None, not boolean")
    try:
        distance = float(obstacle_distance)
    except (TypeError, ValueError) as exc:
        raise ValueError("obstacle_distance must be numeric or None") from exc

    if distance == inf:
        return None
    if not isfinite(distance) or distance < 0.0:
        raise ValueError("obstacle_distance must be a non-negative finite distance")
    return distance


def _require_bool(value: Any, name: str) -> bool:
    """Reject ambiguous truthy values for safety-critical FSM flags."""

    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool")
    return value


# Short aliases make integration ergonomic without obscuring the explicit API.
StateMachine = FiniteStateMachine
State = PlannerState


__all__ = [
    "FSMThresholds",
    "FiniteStateMachine",
    "PlannerState",
    "State",
    "StateMachine",
]
