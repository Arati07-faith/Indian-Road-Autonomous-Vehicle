"""Occupancy-grid and polygon collision utilities for local path planning.

The grid provides fast spatial lookups, while exact Shapely geometries are
retained for collision checks.  This avoids the false negatives that can occur
when a narrow obstacle is represented only by occupancy-cell centres.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping, Sequence
from math import floor, isfinite
from typing import Any

import numpy as np
from shapely.affinity import rotate, translate
from shapely.geometry import Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.prepared import prep

from .kinematics import VehicleParameters, VehicleState


GeometryInput = BaseGeometry | Sequence[Sequence[float]]
PoseInput = VehicleState | Sequence[float]


def _finite_float(value: Any, name: str) -> float:
    """Convert ``value`` to a finite float with a helpful validation error."""

    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if not isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _positive_integer(value: Any, name: str) -> int:
    """Validate a positive whole-number grid dimension."""

    number = _finite_float(value, name)
    if number <= 0.0 or not number.is_integer():
        raise ValueError(f"{name} must be a positive integer")
    return int(number)


def _grid_integer(value: Any, name: str) -> int:
    """Validate an integer grid index."""

    number = _finite_float(value, name)
    if not number.is_integer():
        raise ValueError(f"{name} must be an integer")
    return int(number)


class CostmapManager:
    """Maintain an occupancy grid and exact polygons for local obstacles.

    Parameters
    ----------
    width, height:
        Number of grid columns and rows, respectively.  The resulting NumPy
        grid has shape ``(height, width)`` and is indexed as ``(row, col)``.
    resolution:
        Size of one square cell in metres.
    origin:
        Cartesian coordinates of the grid's lower-left corner, in metres.
    vehicle_params:
        Geometry used to construct an ego-vehicle footprint.  If omitted, it
        is loaded from ``config/vehicle_params.yaml`` through Step 2's model.
    safety_margin:
        Non-negative clearance, in metres, added around vehicle footprints.

    A point outside the grid is treated as occupied.  This conservative policy
    prevents the local planner from selecting trajectories beyond known space.
    """

    FREE = False
    OCCUPIED = True

    def __init__(
        self,
        width: int,
        height: int,
        resolution: float,
        origin: Sequence[float] = (0.0, 0.0),
        vehicle_params: VehicleParameters | None = None,
        safety_margin: float = 0.0,
    ) -> None:
        self.width = _positive_integer(width, "width")
        self.height = _positive_integer(height, "height")

        self.resolution = _finite_float(resolution, "resolution")
        if self.resolution <= 0.0:
            raise ValueError("resolution must be greater than zero")

        self.origin = self._as_point(origin, "origin")
        self.vehicle_params = vehicle_params or VehicleParameters.from_yaml()
        if not isinstance(self.vehicle_params, VehicleParameters):
            raise TypeError("vehicle_params must be a VehicleParameters instance")

        self.safety_margin = _finite_float(safety_margin, "safety_margin")
        if self.safety_margin < 0.0:
            raise ValueError("safety_margin must not be negative")

        # Separate static and dynamic layers so updating sensor obstacles never
        # accidentally clears a cell explicitly marked occupied by a caller.
        self._static_grid = np.zeros((self.height, self.width), dtype=bool)
        self._obstacle_grid = np.zeros((self.height, self.width), dtype=bool)
        self.occupancy_grid = np.zeros((self.height, self.width), dtype=bool)
        self._obstacles: dict[Hashable, BaseGeometry] = {}
        self._next_obstacle_id = 0
        self._map_polygon = box(
            self.origin[0],
            self.origin[1],
            self.origin[0] + self.width * self.resolution,
            self.origin[1] + self.height * self.resolution,
        )

    @property
    def shape(self) -> tuple[int, int]:
        """Grid shape as ``(rows, columns)``."""

        return self.occupancy_grid.shape

    @property
    def map_width(self) -> float:
        """Physical width of the grid in metres."""

        return self.width * self.resolution

    @property
    def map_height(self) -> float:
        """Physical height of the grid in metres."""

        return self.height * self.resolution

    @property
    def obstacles(self) -> tuple[BaseGeometry, ...]:
        """Exact obstacle geometries, suitable for distance or APF queries."""

        return tuple(self._obstacles.values())

    def clear(self) -> None:
        """Remove all static occupancy and all dynamic obstacle geometries."""

        self._static_grid.fill(self.FREE)
        self._obstacle_grid.fill(self.FREE)
        self.occupancy_grid.fill(self.FREE)
        self._obstacles.clear()
        self._next_obstacle_id = 0

    def clear_obstacles(self) -> None:
        """Remove only dynamic obstacle geometry and its rasterized layer."""

        self._obstacles.clear()
        self._obstacle_grid.fill(self.FREE)
        self._refresh_occupancy_grid()

    def in_bounds(self, row: int, col: int) -> bool:
        """Return whether a grid index lies within the occupancy grid."""

        row = _grid_integer(row, "row")
        col = _grid_integer(col, "col")
        return 0 <= row < self.height and 0 <= col < self.width

    def world_to_grid(self, x: float, y: float) -> tuple[int, int] | None:
        """Convert world coordinates to ``(row, col)``, or ``None`` if outside."""

        x = _finite_float(x, "x")
        y = _finite_float(y, "y")
        col = floor((x - self.origin[0]) / self.resolution)
        row = floor((y - self.origin[1]) / self.resolution)
        if not self.in_bounds(row, col):
            return None
        return row, col

    def grid_to_world(
        self, row: int, col: int, *, cell_center: bool = True
    ) -> tuple[float, float]:
        """Convert a valid ``(row, col)`` index to world coordinates.

        By default the returned position is the centre of the grid cell.  Set
        ``cell_center=False`` to obtain its lower-left corner.
        """

        row = _grid_integer(row, "row")
        col = _grid_integer(col, "col")
        if not self.in_bounds(row, col):
            raise ValueError(f"Grid index ({row}, {col}) is outside the costmap")

        offset = 0.5 if cell_center else 0.0
        return (
            self.origin[0] + (col + offset) * self.resolution,
            self.origin[1] + (row + offset) * self.resolution,
        )

    def set_cell(self, row: int, col: int, occupied: bool = True) -> None:
        """Set static occupancy for one grid cell."""

        row = _grid_integer(row, "row")
        col = _grid_integer(col, "col")
        if not self.in_bounds(row, col):
            raise ValueError(f"Grid index ({row}, {col}) is outside the costmap")
        self._static_grid[row, col] = bool(occupied)
        self._refresh_occupancy_grid()

    def set_occupied(self, x: float, y: float, occupied: bool = True) -> None:
        """Set static occupancy for the cell containing a world-space point."""

        grid_index = self.world_to_grid(x, y)
        if grid_index is None:
            raise ValueError("Cannot set occupancy outside the costmap")
        self.set_cell(*grid_index, occupied=occupied)

    def is_occupied(self, x: float, y: float) -> bool:
        """Return occupancy at a world-space point; outside-grid is occupied."""

        grid_index = self.world_to_grid(x, y)
        if grid_index is None:
            return self.OCCUPIED
        return bool(self.occupancy_grid[grid_index])

    def set_obstacles(
        self, obstacles: Iterable[GeometryInput] | Mapping[Hashable, GeometryInput]
    ) -> None:
        """Replace dynamic obstacles and rebuild their occupancy-grid layer.

        A mapping preserves caller-supplied obstacle identifiers.  With an
        iterable, integer identifiers are assigned in sequence.
        """

        if isinstance(obstacles, Mapping):
            entries = obstacles.items()
        else:
            entries = enumerate(obstacles)

        parsed_obstacles: dict[Hashable, BaseGeometry] = {}
        for obstacle_id, obstacle in entries:
            if not isinstance(obstacle_id, Hashable):
                raise TypeError("obstacle identifiers must be hashable")
            if obstacle_id in parsed_obstacles:
                raise ValueError(f"Duplicate obstacle identifier: {obstacle_id!r}")
            parsed_obstacles[obstacle_id] = self._as_polygon(obstacle, "obstacle")

        self._obstacles = parsed_obstacles
        self._rebuild_obstacle_grid()

    def add_obstacle(
        self, obstacle: GeometryInput, obstacle_id: Hashable | None = None
    ) -> Hashable:
        """Add or replace one dynamic obstacle and return its identifier."""

        if obstacle_id is None:
            obstacle_id = self._new_obstacle_id()
        if not isinstance(obstacle_id, Hashable):
            raise TypeError("obstacle_id must be hashable")

        self._obstacles[obstacle_id] = self._as_polygon(obstacle, "obstacle")
        self._rebuild_obstacle_grid()
        return obstacle_id

    def add_obstacle_box(
        self,
        min_x: float,
        min_y: float,
        max_x: float,
        max_y: float,
        obstacle_id: Hashable | None = None,
    ) -> Hashable:
        """Add an axis-aligned obstacle bounding box in world coordinates."""

        min_x = _finite_float(min_x, "min_x")
        min_y = _finite_float(min_y, "min_y")
        max_x = _finite_float(max_x, "max_x")
        max_y = _finite_float(max_y, "max_y")
        if min_x >= max_x or min_y >= max_y:
            raise ValueError("Bounding-box minima must be smaller than maxima")
        return self.add_obstacle(box(min_x, min_y, max_x, max_y), obstacle_id)

    def remove_obstacle(self, obstacle_id: Hashable) -> bool:
        """Remove a dynamic obstacle and return whether it was present."""

        if obstacle_id not in self._obstacles:
            return False
        del self._obstacles[obstacle_id]
        self._rebuild_obstacle_grid()
        return True

    def vehicle_polygon(
        self,
        pose: PoseInput,
        *,
        length: float | None = None,
        width: float | None = None,
        safety_margin: float | None = None,
    ) -> Polygon:
        """Build the ego footprint for a rear-axle pose.

        The YAML contains length and wheelbase but not overhangs.  Therefore,
        the model assumes equal front and rear overhangs.  The pose used by
        :class:`VehicleState` is the rear-axle centre, not the vehicle centre.
        """

        x, y, yaw = self._as_pose(pose)
        length = self.vehicle_params.length if length is None else _finite_float(
            length, "length"
        )
        width = self.vehicle_params.width if width is None else _finite_float(
            width, "width"
        )
        if length <= 0.0 or width <= 0.0:
            raise ValueError("Vehicle length and width must be greater than zero")
        if length < self.vehicle_params.wheelbase:
            raise ValueError("Vehicle length cannot be shorter than its wheelbase")

        margin = self.safety_margin if safety_margin is None else _finite_float(
            safety_margin, "safety_margin"
        )
        if margin < 0.0:
            raise ValueError("safety_margin must not be negative")

        rear_overhang = (length - self.vehicle_params.wheelbase) / 2.0
        front_extent = length - rear_overhang
        half_width = width / 2.0
        footprint = Polygon(
            [
                (-rear_overhang, -half_width),
                (front_extent, -half_width),
                (front_extent, half_width),
                (-rear_overhang, half_width),
            ]
        )
        footprint = rotate(footprint, yaw, origin=(0.0, 0.0), use_radians=True)
        footprint = translate(footprint, xoff=x, yoff=y)
        return footprint.buffer(margin) if margin > 0.0 else footprint

    @staticmethod
    def polygons_intersect(first: GeometryInput, second: GeometryInput) -> bool:
        """Return whether two polygons touch or overlap.

        ``intersects`` deliberately counts boundary contact as a collision.
        """

        first_polygon = CostmapManager._as_polygon(first, "first polygon")
        second_polygon = CostmapManager._as_polygon(second, "second polygon")
        return first_polygon.intersects(second_polygon)

    def check_collision(
        self,
        vehicle: BaseGeometry | PoseInput,
        obstacles: Iterable[GeometryInput] | BaseGeometry | None = None,
        *,
        include_grid: bool = True,
        safety_margin: float | None = None,
    ) -> bool:
        """Check a vehicle footprint or pose against obstacles and occupancy.

        ``vehicle`` may be a Shapely polygon or a rear-axle pose of the form
        ``VehicleState`` or ``(x, y, yaw)``.  If ``obstacles`` is omitted, the
        manager's currently stored dynamic obstacles are used.
        """

        if isinstance(vehicle, BaseGeometry):
            vehicle_polygon = self._as_polygon(vehicle, "vehicle polygon")
            vehicle_polygon = self._with_safety_margin(vehicle_polygon, safety_margin)
        else:
            vehicle_polygon = self.vehicle_polygon(vehicle, safety_margin=safety_margin)

        # Leaving known map space is unsafe even if no obstacle is reported.
        if include_grid and not self._map_polygon.covers(vehicle_polygon):
            return True

        obstacle_geometries: Iterable[GeometryInput]
        if obstacles is None:
            obstacle_geometries = self._obstacles.values()
        elif isinstance(obstacles, BaseGeometry):
            obstacle_geometries = (obstacles,)
        else:
            obstacle_geometries = obstacles

        for obstacle in obstacle_geometries:
            if self.polygons_intersect(vehicle_polygon, obstacle):
                return True

        # Dynamic obstacles were already checked exactly above.  Query only the
        # explicitly set static layer here; the rasterized dynamic layer is
        # intentionally conservative and could otherwise create false positives.
        return include_grid and self._polygon_hits_occupied_cell(
            vehicle_polygon, self._static_grid
        )

    # Concise alias for planners that read more naturally with a predicate.
    is_collision = check_collision

    def path_in_collision(
        self,
        poses: Iterable[BaseGeometry | PoseInput],
        *,
        safety_margin: float | None = None,
    ) -> bool:
        """Return whether any sampled vehicle pose in a path is in collision."""

        return any(
            self.check_collision(pose, safety_margin=safety_margin) for pose in poses
        )

    def path_is_collision_free(
        self,
        poses: Iterable[BaseGeometry | PoseInput],
        *,
        safety_margin: float | None = None,
    ) -> bool:
        """Return whether every sampled vehicle pose is collision-free."""

        return not self.path_in_collision(poses, safety_margin=safety_margin)

    def distance_to_nearest_obstacle(
        self,
        vehicle: BaseGeometry | PoseInput,
        obstacles: Iterable[GeometryInput] | BaseGeometry | None = None,
        *,
        safety_margin: float | None = None,
    ) -> float:
        """Return exact distance from the vehicle footprint to an obstacle.

        The result is ``numpy.inf`` when no polygonal obstacles are present.
        Occupied cells without a corresponding polygon are intentionally not
        used here because their geometry is only a conservative rasterization.
        """

        if isinstance(vehicle, BaseGeometry):
            vehicle_polygon = self._as_polygon(vehicle, "vehicle polygon")
            vehicle_polygon = self._with_safety_margin(vehicle_polygon, safety_margin)
        else:
            vehicle_polygon = self.vehicle_polygon(vehicle, safety_margin=safety_margin)

        if obstacles is None:
            obstacle_geometries = self._obstacles.values()
        elif isinstance(obstacles, BaseGeometry):
            obstacle_geometries = (obstacles,)
        else:
            obstacle_geometries = obstacles

        distances = [
            vehicle_polygon.distance(self._as_polygon(obstacle, "obstacle"))
            for obstacle in obstacle_geometries
        ]
        return min(distances, default=float(np.inf))

    def _refresh_occupancy_grid(self) -> None:
        np.logical_or(self._static_grid, self._obstacle_grid, out=self.occupancy_grid)

    def _rebuild_obstacle_grid(self) -> None:
        self._obstacle_grid.fill(self.FREE)
        for obstacle in self._obstacles.values():
            self._rasterize_polygon(obstacle, self._obstacle_grid)
        self._refresh_occupancy_grid()

    def _rasterize_polygon(self, polygon: BaseGeometry, target_grid: np.ndarray) -> None:
        """Conservatively mark every cell that intersects ``polygon``."""

        grid_window = self._grid_window_for_bounds(polygon.bounds)
        if grid_window is None:
            return

        min_row, max_row, min_col, max_col = grid_window
        prepared_polygon = prep(polygon)
        for row in range(min_row, max_row + 1):
            cell_min_y = self.origin[1] + row * self.resolution
            cell_max_y = cell_min_y + self.resolution
            for col in range(min_col, max_col + 1):
                cell_min_x = self.origin[0] + col * self.resolution
                cell_max_x = cell_min_x + self.resolution
                if prepared_polygon.intersects(
                    box(cell_min_x, cell_min_y, cell_max_x, cell_max_y)
                ):
                    target_grid[row, col] = self.OCCUPIED

    def _polygon_hits_occupied_cell(
        self, polygon: BaseGeometry, grid: np.ndarray
    ) -> bool:
        """Check exact footprint intersection against occupied cells in ``grid``."""

        grid_window = self._grid_window_for_bounds(polygon.bounds)
        if grid_window is None:
            return False

        min_row, max_row, min_col, max_col = grid_window
        occupied_local = np.argwhere(
            grid[min_row : max_row + 1, min_col : max_col + 1]
        )
        if occupied_local.size == 0:
            return False

        prepared_vehicle = prep(polygon)
        for local_row, local_col in occupied_local:
            row = min_row + int(local_row)
            col = min_col + int(local_col)
            if prepared_vehicle.intersects(self._cell_polygon(row, col)):
                return True
        return False

    def _grid_window_for_bounds(
        self, bounds: tuple[float, float, float, float]
    ) -> tuple[int, int, int, int] | None:
        """Return the inclusive grid window overlapping a geometry bounding box."""

        min_x, min_y, max_x, max_y = bounds
        map_min_x, map_min_y = self.origin
        map_max_x = map_min_x + self.map_width
        map_max_y = map_min_y + self.map_height
        # Strict comparisons preserve cells for geometries that only touch a
        # map boundary, matching the collision policy used by ``intersects``.
        if max_x < map_min_x or min_x > map_max_x:
            return None
        if max_y < map_min_y or min_y > map_max_y:
            return None

        min_col = min(
            self.width - 1,
            max(0, floor((min_x - self.origin[0]) / self.resolution)),
        )
        max_col = min(
            self.width - 1,
            max(0, floor((max_x - self.origin[0]) / self.resolution)),
        )
        min_row = min(
            self.height - 1,
            max(0, floor((min_y - self.origin[1]) / self.resolution)),
        )
        max_row = min(
            self.height - 1,
            max(0, floor((max_y - self.origin[1]) / self.resolution)),
        )
        if min_row > max_row or min_col > max_col:
            return None
        return min_row, max_row, min_col, max_col

    def _cell_polygon(self, row: int, col: int) -> Polygon:
        """Return the world-space square represented by one grid cell."""

        min_x = self.origin[0] + col * self.resolution
        min_y = self.origin[1] + row * self.resolution
        return box(min_x, min_y, min_x + self.resolution, min_y + self.resolution)

    def _new_obstacle_id(self) -> str:
        """Return a generated obstacle ID that cannot overwrite an existing one."""

        while True:
            obstacle_id = f"obstacle_{self._next_obstacle_id}"
            self._next_obstacle_id += 1
            if obstacle_id not in self._obstacles:
                return obstacle_id

    def _with_safety_margin(
        self, polygon: BaseGeometry, safety_margin: float | None
    ) -> BaseGeometry:
        """Apply the configured or supplied non-negative footprint margin."""

        margin = self.safety_margin if safety_margin is None else _finite_float(
            safety_margin, "safety_margin"
        )
        if margin < 0.0:
            raise ValueError("safety_margin must not be negative")
        return polygon.buffer(margin) if margin > 0.0 else polygon

    @staticmethod
    def _as_point(point: Sequence[float], name: str) -> tuple[float, float]:
        try:
            x, y = point
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must contain exactly two coordinates") from exc
        return _finite_float(x, f"{name}[0]"), _finite_float(y, f"{name}[1]")

    @staticmethod
    def _as_pose(pose: PoseInput) -> tuple[float, float, float]:
        if isinstance(pose, VehicleState):
            return pose.x, pose.y, pose.yaw
        if isinstance(pose, (str, bytes)):
            raise ValueError("pose must contain x, y, and yaw")
        try:
            x, y, yaw = pose[0], pose[1], pose[2]
        except (IndexError, KeyError, TypeError) as exc:
            raise ValueError("pose must contain x, y, and yaw") from exc
        return (
            _finite_float(x, "pose x"),
            _finite_float(y, "pose y"),
            _finite_float(yaw, "pose yaw"),
        )

    @staticmethod
    def _as_polygon(geometry: GeometryInput, name: str) -> BaseGeometry:
        if isinstance(geometry, BaseGeometry):
            polygon = geometry
        else:
            try:
                polygon = Polygon(geometry)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{name} must be a Shapely polygon or Nx2 coordinates") from exc

        if polygon.is_empty:
            raise ValueError(f"{name} must not be empty")
        if not polygon.is_valid:
            raise ValueError(f"{name} must be a valid polygon")
        if polygon.geom_type not in {"Polygon", "MultiPolygon"}:
            raise ValueError(f"{name} must be polygonal, not {polygon.geom_type}")
        return polygon


__all__ = ["CostmapManager", "GeometryInput", "PoseInput"]
