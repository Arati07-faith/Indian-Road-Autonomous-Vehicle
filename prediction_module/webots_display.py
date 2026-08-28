"""
webots_display.py
-----------------
Live Bird's-Eye-View (BEV) Radar HUD for Webots simulation Display device.

Renders real-time vehicle surroundings, obstacle positions, velocity vectors,
and multi-horizon spatial uncertainty "Danger Bubbles" directly in the Webots
simulation window.
"""

import math
from typing import Optional, List, Tuple, Any
from .models import PredictionFrame, DangerBubble, TrackedObject
from .classifier import BehaviorCategory


class WebotsRadarDisplay:
    """
    Renders 2D Radar HUD of Danger Bubbles onto a Webots Display device.
    """

    # Color Palette (RGB integer format 0xRRGGBB)
    COLOR_BG = 0x0F172A          # Slate 900 (Dark background)
    COLOR_GRID = 0x1E293B        # Slate 800 (Grid lines)
    COLOR_GRID_TEXT = 0x64748B   # Slate 500 (Grid distance labels)
    COLOR_EGO = 0x38BDF8         # Sky Blue (Ego vehicle)
    COLOR_STATIC = 0x22C55E      # Emerald Green (Static obstacles)
    COLOR_LINEAR = 0xF59E0B      # Amber (Linear moving vehicles)
    COLOR_ERRATIC = 0xEF4444     # Crimson Red (Erratic actors)
    COLOR_TEXT = 0xF8FAFC        # White text

    def __init__(
        self,
        display_device: Optional[Any] = None,
        width: int = 400,
        height: int = 400,
        range_x: Tuple[float, float] = (-15.0, 15.0),
        range_y: Tuple[float, float] = (-5.0, 45.0),
    ):
        """
        Args:
            display_device: Webots Display device instance (or None for headless testing).
            width: Width of display canvas in pixels.
            height: Height of display canvas in pixels.
            range_x: (min_x, max_x) lateral span in meters.
            range_y: (min_y, max_y) longitudinal span in meters.
        """
        self.display = display_device
        self.width = width
        self.height = height
        self.range_x = range_x
        self.range_y = range_y

    def world_to_screen(self, x: float, y: float) -> Tuple[int, int]:
        """Convert metric BEV coordinate (x, y) to screen pixel coordinate (px, py)."""
        x_min, x_max = self.range_x
        y_min, y_max = self.range_y

        # Screen X: mapped from x_min..x_max to 0..width
        sx = int(((x - x_min) / max(0.001, (x_max - x_min))) * self.width)
        # Screen Y: mapped from y_max..y_min to 0..height (up is forward/positive Y)
        sy = int(((y_max - y) / max(0.001, (y_max - y_min))) * self.height)
        return sx, sy

    def meters_to_pixels(self, radius_m: float) -> int:
        """Convert radius in meters to radius in pixels."""
        x_span = self.range_x[1] - self.range_x[0]
        scale = self.width / max(0.001, x_span)
        return max(2, int(radius_m * scale))

    def render_frame(
        self,
        prediction_frame: PredictionFrame,
        ego_pos: Tuple[float, float] = (0.0, 0.0),
    ) -> None:
        """
        Render a full prediction frame onto the Webots Display.
        
        Args:
            prediction_frame: PredictionFrame containing classified objects and danger bubbles.
            ego_pos: (x, y) position of ego vehicle.
        """
        if self.display is None:
            return  # Headless mode

        # 1. Clear background
        self.display.setColor(self.COLOR_BG)
        self.display.fillRectangle(0, 0, self.width, self.height)

        # 2. Draw Distance Grid
        self.display.setColor(self.COLOR_GRID)
        cx, cy = self.world_to_screen(ego_pos[0], ego_pos[1])

        # Distance Rings: 10m, 20m, 30m, 40m
        for dist in [10.0, 20.0, 30.0, 40.0]:
            r_px = self.meters_to_pixels(dist)
            self.display.drawOval(cx, cy, r_px, r_px)

        # Crosshairs
        self.display.drawLine(cx, 0, cx, self.height)
        self.display.drawLine(0, cy, self.width, cy)

        # 3. Draw Ego Vehicle
        self.display.setColor(self.COLOR_EGO)
        ego_w, ego_h = 10, 16
        self.display.fillRectangle(cx - ego_w // 2, cy - ego_h // 2, ego_w, ego_h)

        # 4. Draw Danger Bubbles for each object
        for obj in prediction_frame.objects:
            color = self.COLOR_STATIC
            if obj.category == BehaviorCategory.LINEAR:
                color = self.COLOR_LINEAR
            elif obj.category == BehaviorCategory.ERRATIC:
                color = self.COLOR_ERRATIC

            # Draw trajectory horizon bubbles
            self.display.setColor(color)
            for bubble in obj.predictions:
                bx, by = self.world_to_screen(bubble.x, bubble.y)
                
                # Check bounds
                if not (0 <= bx < self.width and 0 <= by < self.height):
                    continue

                if bubble.major_axis and bubble.minor_axis and bubble.major_axis != bubble.minor_axis:
                    # Elliptical bubble
                    rx = self.meters_to_pixels(bubble.major_axis)
                    ry = self.meters_to_pixels(bubble.minor_axis)
                    self.display.drawOval(bx, by, rx, ry)
                else:
                    # Circular bubble
                    r_px = self.meters_to_pixels(bubble.radius)
                    self.display.drawOval(bx, by, r_px, r_px)

            # Draw current position dot
            if obj.predictions:
                cur_x, cur_y = self.world_to_screen(obj.predictions[0].x, obj.predictions[0].y)
                self.display.fillOval(cur_x, cur_y, 4, 4)

        # 5. Draw HUD Header text
        self.display.setColor(self.COLOR_TEXT)
        info_text = f"t={prediction_frame.timestamp:.2f}s | Objs: {len(prediction_frame.objects)}"
        self.display.drawText(info_text, 10, 10)
        self.display.drawText("GREEN: Static  AMBER: Linear  RED: Erratic", 10, self.height - 20)
