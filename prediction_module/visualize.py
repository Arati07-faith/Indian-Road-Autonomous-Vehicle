"""
visualize.py
------------
Bird's-Eye View (BEV) visualizer and animation generator for the Prediction module.
Renders tracked objects, past histories, predicted trajectory centers, and danger bubbles.

Supports:
1. Matplotlib plotting & animated GIF generation.
2. Graceful ASCII terminal fallback if matplotlib/pillow are not installed.
"""

import math
from typing import List, Optional, Tuple, Dict, Any
from .models import PredictionFrame, TrackedObject, ObjectPrediction, DangerBubble

try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    from matplotlib.animation import FuncAnimation
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


CATEGORY_COLORS = {
    "STATIC": {"face": "#2980b9", "edge": "#1f618d", "line": "#3498db"},   # Blue
    "ERRATIC": {"face": "#e74c3c", "edge": "#922b21", "line": "#ec7063"},  # Red
    "LINEAR": {"face": "#27ae60", "edge": "#1e8449", "line": "#2ecc71"},   # Green
}

CATEGORY_MARKERS = {
    "STATIC": "s",    # Square
    "ERRATIC": "o",   # Circle
    "LINEAR": "^",    # Triangle
}


def render_ascii_bev(
    prediction_frame: PredictionFrame,
    tracked_objects: List[TrackedObject],
    x_range: Tuple[float, float] = (-2.0, 30.0),
    y_range: Tuple[float, float] = (-6.0, 6.0),
    grid_size: Tuple[int, int] = (25, 60),
) -> str:
    """
    Renders an ASCII Bird's-Eye View (BEV) grid representation of the road frame.
    Useful when running in headless terminal environments without graphics backends.
    """
    rows, cols = grid_size
    min_x, max_x = x_range
    min_y, max_y = y_range

    # Initialize empty grid
    grid = [[" " for _ in range(cols)] for _ in range(rows)]

    def to_grid(x: float, y: float) -> Tuple[int, int]:
        c = int((x - min_x) / (max_x - min_x) * (cols - 1))
        r = int((max_y - y) / (max_y - min_y) * (rows - 1))
        c = max(0, min(cols - 1, c))
        r = max(0, min(rows - 1, r))
        return r, c

    # Draw Ego vehicle at (0, 0)
    er, ec = to_grid(0.0, 0.0)
    grid[er][ec] = "E"

    # Draw tracked objects and danger bubbles
    obj_symbols = {"STATIC": "S", "ERRATIC": "*", "LINEAR": ">"}

    for pred in prediction_frame.objects:
        sym = obj_symbols.get(pred.category, "O")

        # Future predicted trajectory points
        for b in pred.predictions:
            br, bc = to_grid(b.x, b.y)
            if grid[br][bc] == " ":
                grid[br][bc] = "."

        # Current object location
        matching_obj = next((o for o in tracked_objects if o.id == pred.id), None)
        if matching_obj:
            curr_x, curr_y = matching_obj.position
            cr, cc = to_grid(curr_x, curr_y)
            grid[cr][cc] = sym

    # Format output box
    header = f"+{'=' * cols}+\n| BEV RADAR GRID (E=Ego, S=Static, *=Erratic, >=Linear, .=Bubble) {' ' * max(0, cols - 65)}|\n+{'=' * cols}+"
    lines = [header]
    for row in grid:
        lines.append(f"|{''.join(row)}|")
    lines.append(f"+{'=' * cols}+")

    return "\n".join(lines)


def plot_prediction_frame(
    prediction_frame: PredictionFrame,
    tracked_objects: List[TrackedObject],
    ego_position: Tuple[float, float] = (0.0, 0.0),
    title: Optional[str] = None,
    ax: Optional[Any] = None,
    show_legend: bool = True,
    save_path: Optional[str] = None,
) -> Optional[Any]:
    """
    Renders a Bird's-Eye-View plot of a single prediction frame.
    Falls back to ASCII grid if matplotlib is not available.
    """
    if not HAS_MATPLOTLIB:
        print("\n[Notice] Matplotlib is not installed. Rendering ASCII BEV Grid:")
        print(render_ascii_bev(prediction_frame, tracked_objects))
        return None

    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 8))
    else:
        fig = ax.get_figure()

    # Set up dark clean roadway background styling
    ax.set_facecolor("#1e272c")
    ax.grid(True, color="#34495e", linestyle="--", alpha=0.5)

    # Plot Ego Vehicle at origin
    ego_x, ego_y = ego_position
    ego_box = patches.Rectangle(
        (ego_x - 1.0, ego_y - 0.9),
        2.5,
        1.8,
        linewidth=2,
        edgecolor="#f1c40f",
        facecolor="#f39c12",
        alpha=0.9,
        zorder=10,
        label="Ego Vehicle",
    )
    ax.add_patch(ego_box)
    ax.text(
        ego_x + 0.25,
        ego_y,
        "EGO",
        color="#ffffff",
        weight="bold",
        fontsize=9,
        ha="center",
        va="center",
        zorder=11,
    )

    # Map tracked objects by ID
    obj_dict = {obj.id: obj for obj in tracked_objects}

    # Plot each predicted object
    for pred in prediction_frame.objects:
        cat = pred.category
        color_info = CATEGORY_COLORS.get(cat, CATEGORY_COLORS["STATIC"])
        marker = CATEGORY_MARKERS.get(cat, "o")

        tracked = obj_dict.get(pred.id)
        if tracked:
            # 1. Plot past motion history
            if tracked.history:
                hist_x = [pt[0] for pt in tracked.history] + [tracked.position[0]]
                hist_y = [pt[1] for pt in tracked.history] + [tracked.position[1]]
                ax.plot(
                    hist_x,
                    hist_y,
                    color="#bdc3c7",
                    linestyle=":",
                    linewidth=1.8,
                    alpha=0.7,
                    zorder=3,
                )
                ax.scatter(
                    hist_x[:-1],
                    hist_y[:-1],
                    color="#95a5a6",
                    s=15,
                    alpha=0.5,
                    zorder=3,
                )

            # 2. Plot current position
            curr_x, curr_y = tracked.position
            ax.scatter(
                curr_x,
                curr_y,
                color=color_info["line"],
                edgecolors="#ffffff",
                marker=marker,
                s=120,
                linewidth=1.5,
                zorder=7,
            )
            label_text = f"{pred.id}\n({pred.obj_class} | {cat})"
            ax.text(
                curr_x + 0.4,
                curr_y + 0.4,
                label_text,
                color="#ecf0f1",
                fontsize=8,
                weight="bold",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#2c3e50", alpha=0.7),
                zorder=8,
            )

        # 3. Plot future danger bubbles and predicted trajectory centers
        pred_x_pts = [b.x for b in pred.predictions]
        pred_y_pts = [b.y for b in pred.predictions]

        # Draw trajectory center line
        if tracked:
            traj_x = [tracked.position[0]] + pred_x_pts
            traj_y = [tracked.position[1]] + pred_y_pts
        else:
            traj_x = pred_x_pts
            traj_y = pred_y_pts

        ax.plot(
            traj_x,
            traj_y,
            color=color_info["line"],
            linestyle="--",
            linewidth=1.8,
            alpha=0.85,
            zorder=4,
        )

        # Draw danger bubbles per timestep with fading transparency
        num_bubbles = len(pred.predictions)
        for idx, bubble in enumerate(pred.predictions):
            alpha_step = 0.35 * (1.0 - 0.7 * (idx / max(1, num_bubbles - 1)))

            if cat == "LINEAR" and bubble.major_axis and bubble.minor_axis:
                # Elliptical Danger Bubble
                heading_deg = math.degrees(bubble.heading or 0.0)
                ellipse = patches.Ellipse(
                    (bubble.x, bubble.y),
                    width=2 * bubble.major_axis,
                    height=2 * bubble.minor_axis,
                    angle=heading_deg,
                    facecolor=color_info["face"],
                    edgecolor=color_info["edge"],
                    linestyle="--",
                    linewidth=1.2,
                    alpha=alpha_step,
                    zorder=5,
                )
                ax.add_patch(ellipse)
            else:
                # Circular Danger Bubble
                circle = patches.Circle(
                    (bubble.x, bubble.y),
                    radius=bubble.radius,
                    facecolor=color_info["face"],
                    edgecolor=color_info["edge"],
                    linestyle="--",
                    linewidth=1.2,
                    alpha=alpha_step,
                    zorder=5,
                )
                ax.add_patch(circle)

            # Timestep marker tag (e.g., +1.0s)
            ax.text(
                bubble.x,
                bubble.y,
                f"+{bubble.t:.1f}s",
                color="#ffffff",
                fontsize=6.5,
                ha="center",
                va="center",
                alpha=0.75,
                zorder=6,
            )

    # Configure plot axes limits and titles
    ax.set_xlim(-2, 35)
    ax.set_ylim(-8, 8)
    ax.set_xlabel("BEV Forward Distance X (meters)", color="#ecf0f1", fontsize=11, weight="bold")
    ax.set_ylabel("BEV Lateral Distance Y (meters)", color="#ecf0f1", fontsize=11, weight="bold")
    
    plot_title = title or f"Indian Road Prediction Module — Danger Bubbles (t = {prediction_frame.timestamp:.1f}s)"
    ax.set_title(plot_title, color="#ffffff", fontsize=13, weight="bold", pad=12)
    ax.tick_params(colors="#ecf0f1")

    # Legend construction
    if show_legend:
        legend_patches = [
            patches.Patch(color=CATEGORY_COLORS["STATIC"]["face"], alpha=0.7, label="STATIC (Cow, Parked, Pothole)"),
            patches.Patch(color=CATEGORY_COLORS["ERRATIC"]["face"], alpha=0.7, label="ERRATIC (Pedestrian, Swerving Auto)"),
            patches.Patch(color=CATEGORY_COLORS["LINEAR"]["face"], alpha=0.7, label="LINEAR (Car, Bus, Truck)"),
            patches.Patch(color="#f39c12", alpha=0.9, label="Ego Vehicle"),
        ]
        ax.legend(
            handles=legend_patches,
            loc="upper right",
            facecolor="#2c3e50",
            edgecolor="#7f8c8d",
            labelcolor="#ecf0f1",
            fontsize=9,
        )

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())

    return ax


def create_animated_gif(
    frames_data: List[Tuple[PredictionFrame, List[TrackedObject]]],
    gif_path: str = "prediction_demo.gif",
    fps: int = 4,
) -> None:
    """
    Generates an animated GIF demonstrating real-time perception input and 3.0s danger-bubble forecasts.
    """
    if not HAS_MATPLOTLIB:
        print("[Notice] Matplotlib is not installed. Skipping GIF generation.")
        return

    fig, ax = plt.subplots(figsize=(12, 8))

    def update(frame_idx: int):
        ax.clear()
        pred_frame, tracked_objs = frames_data[frame_idx]
        title = f"Autonomous Road Prediction Demo — Step {frame_idx+1}/{len(frames_data)} (t = {pred_frame.timestamp:.1f}s)"
        plot_prediction_frame(
            prediction_frame=pred_frame,
            tracked_objects=tracked_objs,
            title=title,
            ax=ax,
            show_legend=True,
        )

    anim = FuncAnimation(fig, update, frames=len(frames_data), interval=1000 // fps)
    anim.save(gif_path, writer="pillow", fps=fps, dpi=120)
    plt.close(fig)
