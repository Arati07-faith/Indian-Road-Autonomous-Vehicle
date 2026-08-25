"""Kinematic bicycle model used to validate local planner trajectories.

The model is deliberately small: it captures the vehicle's non-holonomic
motion and steering limits without introducing dynamics that the local planner
does not yet model (such as tyre slip or a full powertrain).
"""

from __future__ import annotations

from dataclasses import dataclass
from math import atan, cos, inf, isfinite, pi, sin, tan
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import yaml


DEFAULT_VEHICLE_CONFIG = (
    Path(__file__).resolve().parents[2] / "config" / "vehicle_params.yaml"
)
_STRAIGHT_STEERING_EPSILON = 1e-9


def _require_finite(value: float, name: str) -> float:
    """Convert *value* to ``float`` and reject non-finite inputs."""

    try:
        numeric_value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric value") from exc

    if not isfinite(numeric_value):
        raise ValueError(f"{name} must be finite")
    return numeric_value


@dataclass(frozen=True)
class VehicleParameters:
    """Geometry and operational limits required by the bicycle model.

    All values use SI units: metres, seconds, radians, and metres per second.
    """

    length: float
    width: float
    wheelbase: float
    max_speed: float
    max_steering: float

    def __post_init__(self) -> None:
        for field_name in ("length", "width", "wheelbase", "max_speed"):
            value = _require_finite(getattr(self, field_name), field_name)
            if value <= 0.0:
                raise ValueError(f"{field_name} must be greater than zero")
            object.__setattr__(self, field_name, value)

        steering = _require_finite(self.max_steering, "max_steering")
        if not 0.0 < steering < (pi / 2.0):
            raise ValueError("max_steering must be between 0 and pi/2 radians")
        object.__setattr__(self, "max_steering", steering)

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "VehicleParameters":
        """Create parameters from the ``vehicle`` section of a YAML file."""

        required = ("length", "width", "wheelbase", "max_speed", "max_steering")
        missing = [key for key in required if key not in values]
        if missing:
            raise ValueError(
                "Vehicle configuration is missing required keys: " + ", ".join(missing)
            )

        return cls(**{key: values[key] for key in required})

    @classmethod
    def from_yaml(cls, config_path: str | Path = DEFAULT_VEHICLE_CONFIG) -> "VehicleParameters":
        """Load and validate the ``vehicle`` section from a YAML configuration."""

        path = Path(config_path)
        try:
            with path.open("r", encoding="utf-8") as config_file:
                config = yaml.safe_load(config_file)
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"Vehicle configuration was not found: {path}") from exc
        except yaml.YAMLError as exc:
            raise ValueError(f"Vehicle configuration is not valid YAML: {path}") from exc

        if not isinstance(config, Mapping):
            raise ValueError("Vehicle configuration must contain a top-level mapping")

        vehicle = config.get("vehicle")
        if not isinstance(vehicle, Mapping):
            raise ValueError("Vehicle configuration must contain a 'vehicle' mapping")

        return cls.from_mapping(vehicle)


@dataclass(frozen=True)
class VehicleState:
    """Planar vehicle state at the rear axle centre.

    ``yaw`` is measured counter-clockwise from the Cartesian x-axis and
    ``speed`` is forward speed in metres per second.
    """

    x: float
    y: float
    yaw: float
    speed: float

    def __post_init__(self) -> None:
        for field_name in ("x", "y", "yaw", "speed"):
            object.__setattr__(
                self,
                field_name,
                _require_finite(getattr(self, field_name), field_name),
            )

    @property
    def velocity(self) -> float:
        """Compatibility alias for callers that use ``velocity`` terminology."""

        return self.speed


@dataclass(frozen=True)
class ControlInput:
    """A single bicycle-model control command.

    ``acceleration`` is in m/s² and ``steering_angle`` is the front-wheel
    steering angle in radians.
    """

    acceleration: float
    steering_angle: float

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "acceleration", _require_finite(self.acceleration, "acceleration")
        )
        object.__setattr__(
            self,
            "steering_angle",
            _require_finite(self.steering_angle, "steering_angle"),
        )


class KinematicBicycleModel:
    """Forward kinematic bicycle model constrained by vehicle parameters.

    The model uses an explicit Euler integration step.  It is appropriate for
    the short planning horizon and small time steps used by a local planner.
    Steering and speed commands are clipped to the configured feasible range.
    """

    def __init__(self, parameters: VehicleParameters | None = None) -> None:
        self.parameters = parameters or VehicleParameters.from_yaml()
        # ``params`` is intentionally kept as a concise alias for planner code.
        self.params = self.parameters

    @classmethod
    def from_yaml(
        cls, config_path: str | Path = DEFAULT_VEHICLE_CONFIG
    ) -> "KinematicBicycleModel":
        """Build a model using parameters read from ``config_path``."""

        return cls(VehicleParameters.from_yaml(config_path))

    @property
    def max_curvature(self) -> float:
        """Largest magnitude curvature the vehicle can follow, in 1/metres."""

        return tan(self.parameters.max_steering) / self.parameters.wheelbase

    @property
    def minimum_turning_radius(self) -> float:
        """Smallest achievable (positive) turning radius, in metres."""

        return 1.0 / self.max_curvature

    @property
    def min_turning_radius(self) -> float:
        """Short alias for :attr:`minimum_turning_radius`."""

        return self.minimum_turning_radius

    def clamp_speed(self, speed: float) -> float:
        """Restrict a forward speed command to the configured speed interval."""

        speed = _require_finite(speed, "speed")
        return min(max(speed, 0.0), self.parameters.max_speed)

    def clamp_steering(self, steering_angle: float) -> float:
        """Restrict a front-wheel steering command to the configured bounds."""

        steering_angle = _require_finite(steering_angle, "steering_angle")
        limit = self.parameters.max_steering
        return min(max(steering_angle, -limit), limit)

    def curvature_from_steering(self, steering_angle: float) -> float:
        """Return signed path curvature for a (clipped) steering angle."""

        steering_angle = self.clamp_steering(steering_angle)
        return tan(steering_angle) / self.parameters.wheelbase

    def steering_from_curvature(self, curvature: float) -> float:
        """Return the feasible steering angle closest to ``curvature``."""

        curvature = _require_finite(curvature, "curvature")
        return self.clamp_steering(atan(curvature * self.parameters.wheelbase))

    def turning_radius(self, steering_angle: float) -> float:
        """Return the signed radius for ``steering_angle``; straight is infinity."""

        curvature = self.curvature_from_steering(steering_angle)
        if abs(curvature) < _STRAIGHT_STEERING_EPSILON:
            return inf
        return 1.0 / curvature

    def is_curvature_feasible(self, curvature: float) -> bool:
        """Whether a requested signed curvature can be generated by the vehicle."""

        curvature = _require_finite(curvature, "curvature")
        return abs(curvature) <= self.max_curvature

    def is_state_feasible(self, state: VehicleState) -> bool:
        """Check whether a state respects the forward-speed constraint."""

        return 0.0 <= state.speed <= self.parameters.max_speed

    def step(
        self,
        state: VehicleState,
        acceleration: float,
        steering_angle: float,
        dt: float,
    ) -> VehicleState:
        """Advance ``state`` by one time step using bounded controls.

        The pose is integrated with the current speed; acceleration updates the
        speed for the following time step.  This avoids an unphysical position
        jump when a stopped vehicle receives a positive acceleration command.
        """

        if not isinstance(state, VehicleState):
            raise TypeError("state must be a VehicleState")

        dt = _require_finite(dt, "dt")
        if dt <= 0.0:
            raise ValueError("dt must be greater than zero")

        acceleration = _require_finite(acceleration, "acceleration")
        speed = self.clamp_speed(state.speed)
        curvature = self.curvature_from_steering(steering_angle)
        yaw_rate = speed * curvature

        next_state = VehicleState(
            x=state.x + speed * cos(state.yaw) * dt,
            y=state.y + speed * sin(state.yaw) * dt,
            # Keep heading continuous.  Frenet sampling can then differentiate
            # it without an artificial discontinuity at +/- pi.
            yaw=state.yaw + yaw_rate * dt,
            speed=self.clamp_speed(speed + acceleration * dt),
        )
        return next_state

    # ``propagate`` reads naturally at planner call sites and is kept as the
    # public semantic alias of ``step``.
    propagate = step

    def rollout(
        self,
        initial_state: VehicleState,
        controls: Iterable[ControlInput | Sequence[float]],
        dt: float,
    ) -> list[VehicleState]:
        """Simulate a sequence of controls and return the inclusive state path.

        Each control may be a :class:`ControlInput` or a two-item sequence of
        ``(acceleration, steering_angle)``.
        """

        states = [initial_state]
        state = initial_state
        for control in controls:
            if isinstance(control, ControlInput):
                acceleration = control.acceleration
                steering_angle = control.steering_angle
            else:
                try:
                    acceleration, steering_angle = control
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        "Each control must contain acceleration and steering_angle"
                    ) from exc

            state = self.step(state, acceleration, steering_angle, dt)
            states.append(state)
        return states

__all__ = [
    "DEFAULT_VEHICLE_CONFIG",
    "ControlInput",
    "KinematicBicycleModel",
    "VehicleParameters",
    "VehicleState",
]
