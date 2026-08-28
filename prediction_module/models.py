"""
models.py
---------
Data structures and contracts for the Prediction module.
Defines input contract (from Perception) and output contract (for Path Planning / MATLAB Integration).
"""

from dataclasses import dataclass, field, asdict
import json
from typing import List, Tuple, Optional, Dict, Any


@dataclass
class TrackedObject:
    """
    Input contract from Perception module.
    
    Attributes:
        id: Unique object identifier (e.g., "obj_001")
        obj_class: Class label (e.g., "cow", "auto_rickshaw", "pedestrian", "cyclist", "car", "bus", "pothole", "cart")
        position: Bird's-eye-view position (x, y) in meters relative to ego or world frame
        timestamp: Time of observation in seconds
        history: Past positions list of (x, y, t) recorded over past 1-2 seconds
    """
    id: str
    obj_class: str
    position: Tuple[float, float]
    timestamp: float
    history: List[Tuple[float, float, float]] = field(default_factory=list)


@dataclass
class DangerBubble:
    """
    Predicted spatial uncertainty region for a single future timestep.
    
    For circular bubbles (STATIC / ERRATIC):
        radius is used; major_axis and minor_axis default to radius, heading defaults to 0.0.
    For elliptical bubbles (LINEAR):
        major_axis (semi-major along velocity) and minor_axis (semi-minor lateral) describe the ellipse,
        and heading specifies the rotation angle (radians).
    
    Attributes:
        t: Time offset ahead in seconds (e.g., 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
        x: Predicted center X position in meters
        y: Predicted center Y position in meters
        radius: Equivalent isotropic bounding radius in meters
        major_axis: Semi-major axis length (meters) if elliptical, else None
        minor_axis: Semi-minor axis length (meters) if elliptical, else None
        heading: Heading angle (radians) of major axis if elliptical, else None
    """
    t: float
    x: float
    y: float
    radius: float
    major_axis: Optional[float] = None
    minor_axis: Optional[float] = None
    heading: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "t": round(self.t, 2),
            "x": round(self.x, 3),
            "y": round(self.y, 3),
            "radius": round(self.radius, 3),
            "major_axis": round(self.major_axis, 3) if self.major_axis is not None else round(self.radius, 3),
            "minor_axis": round(self.minor_axis, 3) if self.minor_axis is not None else round(self.radius, 3),
            "heading": round(self.heading, 4) if self.heading is not None else 0.0,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DangerBubble":
        return cls(
            t=float(data["t"]),
            x=float(data["x"]),
            y=float(data["y"]),
            radius=float(data["radius"]),
            major_axis=float(data["major_axis"]) if data.get("major_axis") is not None else float(data["radius"]),
            minor_axis=float(data["minor_axis"]) if data.get("minor_axis") is not None else float(data["radius"]),
            heading=float(data["heading"]) if data.get("heading") is not None else 0.0,
        )


@dataclass
class ObjectPrediction:
    """
    Complete trajectory and danger-bubble prediction for a single object.
    
    Attributes:
        id: Object identifier matching TrackedObject.id
        obj_class: Object class label
        category: Behavior classification ("STATIC", "ERRATIC", or "LINEAR")
        speed: Estimated current speed in m/s
        heading: Estimated current heading in radians
        predictions: List of DangerBubble forecasts at future timesteps
    """
    id: str
    obj_class: str
    category: str
    speed: float
    heading: float
    predictions: List[DangerBubble] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "obj_class": self.obj_class,
            "category": self.category,
            "speed": round(self.speed, 3),
            "heading": round(self.heading, 4),
            "predictions": [p.to_dict() for p in self.predictions],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ObjectPrediction":
        return cls(
            id=data["id"],
            obj_class=data.get("obj_class", "unknown"),
            category=data["category"],
            speed=float(data.get("speed", 0.0)),
            heading=float(data.get("heading", 0.0)),
            predictions=[DangerBubble.from_dict(p) for p in data.get("predictions", [])],
        )


@dataclass
class PredictionFrame:
    """
    Prediction frame output containing predictions for all tracked objects at a specific frame timestamp.
    
    Provides JSON serialization for MATLAB RoadRunner simulation and integration.
    """
    timestamp: float
    objects: List[ObjectPrediction] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": round(self.timestamp, 3),
            "objects": [obj.to_dict() for obj in self.objects],
        }

    def to_json(self, indent: Optional[int] = 2) -> str:
        """Serialize frame predictions to JSON string for MATLAB / disk export."""
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PredictionFrame":
        return cls(
            timestamp=float(data["timestamp"]),
            objects=[ObjectPrediction.from_dict(o) for o in data.get("objects", [])],
        )

    @classmethod
    def from_json(cls, json_str: str) -> "PredictionFrame":
        """Deserialize from JSON string."""
        return cls.from_dict(json.loads(json_str))

    def save_json(self, filepath: str) -> None:
        """Save predictions to JSON file readable by MATLAB jsondecode()."""
        with open(filepath, "w") as f:
            f.write(self.to_json())

    @classmethod
    def load_json(cls, filepath: str) -> "PredictionFrame":
        """Load predictions from JSON file."""
        with open(filepath, "r") as f:
            return cls.from_json(f.read())
