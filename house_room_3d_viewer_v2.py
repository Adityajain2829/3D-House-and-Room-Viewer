"""3D House and Room Viewer - hand-written graphics pipeline (v2).

Everything between the model and the pixels is implemented here with NumPy.
Matplotlib is used ONLY as a 2D canvas that fills the finished screen-space
polygons (a ``PolyCollection``); it does no 3D math, projection or sorting.

Pipeline, per frame:

1. MODEL      local vertices -> house space (T @ Rz @ Ry @ Rx @ S per part)
              then the global house transform from the sliders.
2. VIEW       world -> camera space with a hand-built look-at matrix.
3. CULL       back-face test n . (eye - centroid) > 0 using the REAL eye
              position (perspective) or view direction (orthographic).
4. CLIP       polygons crossing the near plane are clipped
              (Sutherland-Hodgman against z = -near).
5. PROJECT    perspective or orthographic projection matrix, perspective
              divide by w, then a viewport matrix to screen coordinates.
6. SORT       painter's algorithm: far -> near by view-space centroid depth.
7. SHADE      flat Lambert shading: ambient + diffuse * max(0, n . L).
8. DRAW       fill the sorted 2D polygons.

Controls: left-drag orbits, mouse wheel zooms, buttons set camera presets,
sliders move/rotate/scale the whole house and change the field of view.
The live Model / View / Projection matrices are shown in the side panel.

Run the viewer with::

    python house_room_3d_viewer_v2.py

Run a headless self-test with::

    python house_room_3d_viewer_v2.py --smoke-test

Only NumPy and Matplotlib are required.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Sequence

import numpy as np

import matplotlib

if "--smoke-test" in sys.argv:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.widgets import Button, CheckButtons, Slider


EPSILON = 1.0e-9
NEAR_PLANE = 0.1
FAR_PLANE = 200.0

MIN_FRAME_INTERVAL = 1.0 / 60.0  # throttle mouse-driven redraws

VIEW_W, VIEW_H = 1000.0, 720.0  # logical viewport size (screen units)

CAMERA_TARGET = np.array([0.0, 0.0, 2.6], dtype=float)
DEFAULT_DISTANCE = 14.0

LIGHT_DIRECTION = np.array([-0.45, -0.55, 0.70], dtype=float)
LIGHT_DIRECTION /= np.linalg.norm(LIGHT_DIRECTION)
AMBIENT, DIFFUSE = 0.42, 0.58

GROUND_Z = -0.06
GROUND_HALF = 5.75
GROUND_QUAD = np.array(
    [
        (-GROUND_HALF, -GROUND_HALF, GROUND_Z),
        (GROUND_HALF, -GROUND_HALF, GROUND_Z),
        (GROUND_HALF, GROUND_HALF, GROUND_Z),
        (-GROUND_HALF, GROUND_HALF, GROUND_Z),
    ],
    dtype=float,
)


# ---------------------------------------------------------------------------
# PART 1 - Matrices: model, view, projection, viewport
# ---------------------------------------------------------------------------


def translation_matrix(tx: float, ty: float, tz: float) -> np.ndarray:
    """4x4 homogeneous translation."""

    matrix = np.eye(4, dtype=float)
    matrix[:3, 3] = [tx, ty, tz]
    return matrix


def scaling_matrix(sx: float, sy: float, sz: float) -> np.ndarray:
    """4x4 homogeneous non-uniform scaling."""

    matrix = np.eye(4, dtype=float)
    matrix[0, 0], matrix[1, 1], matrix[2, 2] = sx, sy, sz
    return matrix


def rotation_matrix_x(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array(
        [[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]], dtype=float
    )


def rotation_matrix_y(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array(
        [[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1]], dtype=float
    )


def rotation_matrix_z(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array(
        [[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float
    )


def transform_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Apply a 4x4 matrix to ``(N, 3)`` points (column vectors) with w-divide."""

    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape (N, 3)")
    homogeneous = np.column_stack((points, np.ones(len(points))))
    transformed = (np.asarray(matrix, dtype=float) @ homogeneous.T).T
    w = transformed[:, 3:4]
    if np.any(np.abs(w) < EPSILON):
        raise ValueError("homogeneous transform produced a point at infinity")
    return transformed[:, :3] / w


def compose_component_transform(
    center: Sequence[float],
    size: Sequence[float],
    rotations: Sequence[float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    """Build ``T @ Rz @ Ry @ Rx @ S`` (scale first, translate last)."""

    rx, ry, rz = rotations
    sx, sy, sz = size
    cx, cy, cz = center
    return (
        translation_matrix(cx, cy, cz)
        @ rotation_matrix_z(rz)
        @ rotation_matrix_y(ry)
        @ rotation_matrix_x(rx)
        @ scaling_matrix(sx, sy, sz)
    )


def look_at_matrix(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    """View matrix: camera at ``eye`` looking at ``target``.

    Builds an orthonormal camera basis (right, true-up, back) and returns the
    world -> camera transform. The camera looks down its own -z axis.
    """

    forward = target - eye
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, up)
    right = right / np.linalg.norm(right)
    true_up = np.cross(right, forward)

    matrix = np.eye(4, dtype=float)
    matrix[0, :3] = right
    matrix[1, :3] = true_up
    matrix[2, :3] = -forward
    matrix[:3, 3] = -matrix[:3, :3] @ eye
    return matrix


def perspective_matrix(fov_y_degrees: float, aspect: float, near: float, far: float) -> np.ndarray:
    """OpenGL-style perspective projection (maps the frustum to NDC [-1, 1])."""

    f = 1.0 / np.tan(np.deg2rad(fov_y_degrees) / 2.0)
    return np.array(
        [
            [f / aspect, 0.0, 0.0, 0.0],
            [0.0, f, 0.0, 0.0],
            [0.0, 0.0, (far + near) / (near - far), 2.0 * far * near / (near - far)],
            [0.0, 0.0, -1.0, 0.0],
        ],
        dtype=float,
    )


def orthographic_matrix(half_height: float, aspect: float, near: float, far: float) -> np.ndarray:
    """Orthographic projection for a view volume ``half_height`` tall."""

    half_width = half_height * aspect
    return np.array(
        [
            [1.0 / half_width, 0.0, 0.0, 0.0],
            [0.0, 1.0 / half_height, 0.0, 0.0],
            [0.0, 0.0, -2.0 / (far - near), -(far + near) / (far - near)],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=float,
    )


def viewport_matrix(width: float, height: float) -> np.ndarray:
    """Map NDC [-1, 1] to screen coordinates [0, width] x [0, height]."""

    return np.array(
        [
            [width / 2.0, 0.0, 0.0, width / 2.0],
            [0.0, height / 2.0, 0.0, height / 2.0],
            [0.0, 0.0, 0.5, 0.5],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=float,
    )


def project_to_screen(view_points: np.ndarray, projection: np.ndarray, viewport: np.ndarray) -> np.ndarray:
    """Camera-space points -> clip space -> divide by w -> screen ``(N, 2)``."""

    homogeneous = np.column_stack((view_points, np.ones(len(view_points))))
    clip = homogeneous @ projection.T
    w = clip[:, 3:4]
    w = np.where(np.abs(w) < EPSILON, EPSILON, w)
    ndc = clip[:, :3] / w
    screen = np.column_stack((ndc, np.ones(len(ndc)))) @ viewport.T
    return screen[:, :2]


def clip_polygon_near(view_polygon: np.ndarray, near: float) -> np.ndarray | None:
    """Sutherland-Hodgman clip of a camera-space polygon to the plane z = -near.

    The camera looks down -z, so a point is visible when ``z <= -near``.
    Returns the clipped polygon, or ``None`` if nothing is left.
    """

    clipped: list[np.ndarray] = []
    count = len(view_polygon)
    for index in range(count):
        a = view_polygon[index]
        b = view_polygon[(index + 1) % count]
        da = -near - a[2]
        db = -near - b[2]
        a_inside, b_inside = da >= 0.0, db >= 0.0
        if a_inside:
            clipped.append(a)
        if a_inside != b_inside:
            t = da / (da - db)
            clipped.append(a + t * (b - a))
    if len(clipped) < 3:
        return None
    return np.array(clipped)


def project_segments(
    world_a: np.ndarray,
    world_b: np.ndarray,
    view: np.ndarray,
    projection: np.ndarray,
    viewport: np.ndarray,
) -> np.ndarray:
    """Near-clip and project many world-space line segments at once.

    Returns an array of shape ``(M, 2, 2)`` of screen-space segments.
    """

    a = world_a @ view[:3, :3].T + view[:3, 3]
    b = world_b @ view[:3, :3].T + view[:3, 3]
    da = -NEAR_PLANE - a[:, 2]
    db = -NEAR_PLANE - b[:, 2]
    a_in, b_in = da >= 0.0, db >= 0.0
    keep = a_in | b_in
    crossing = a_in ^ b_in
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(crossing, da / (da - db), 0.0)
    hit = a + t[:, None] * (b - a)
    a = np.where((crossing & ~a_in)[:, None], hit, a)[keep]
    b = np.where((crossing & ~b_in)[:, None], hit, b)[keep]
    if len(a) == 0:
        return np.zeros((0, 2, 2))
    return np.stack(
        (
            project_to_screen(a, projection, viewport),
            project_to_screen(b, projection, viewport),
        ),
        axis=1,
    )


# ---------------------------------------------------------------------------
# Polygonal primitives
# ---------------------------------------------------------------------------


def unit_box() -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    """Unit cuboid centered at the origin; faces wound counter-clockwise
    when seen from outside (outward normals via the right-hand rule)."""

    vertices = np.array(
        [
            (-0.5, -0.5, -0.5), (0.5, -0.5, -0.5), (0.5, 0.5, -0.5), (-0.5, 0.5, -0.5),
            (-0.5, -0.5, 0.5), (0.5, -0.5, 0.5), (0.5, 0.5, 0.5), (-0.5, 0.5, 0.5),
        ],
        dtype=float,
    )
    faces = tuple(
        np.asarray(face, dtype=int)
        for face in (
            (0, 3, 2, 1),  # bottom
            (4, 5, 6, 7),  # top
            (0, 1, 5, 4),  # front (-y)
            (1, 2, 6, 5),  # right (+x)
            (2, 3, 7, 6),  # back (+y)
            (3, 0, 4, 7),  # left (-x)
        )
    )
    return vertices, faces


def unit_four_sided_pyramid() -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    """Square-based pyramid (apex at z=+0.5)."""

    vertices = np.array(
        [
            (-0.5, -0.5, -0.5), (0.5, -0.5, -0.5), (0.5, 0.5, -0.5), (-0.5, 0.5, -0.5),
            (0.0, 0.0, 0.5),
        ],
        dtype=float,
    )
    faces = tuple(
        np.asarray(face, dtype=int)
        for face in ((0, 3, 2, 1), (0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4))
    )
    return vertices, faces


def unit_triangular_prism() -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    """Triangular prism for the gable roof (x/z triangle extruded along y)."""

    vertices = np.array(
        [
            (-0.5, -0.5, -0.5), (0.5, -0.5, -0.5), (0.0, -0.5, 0.5),
            (-0.5, 0.5, -0.5), (0.5, 0.5, -0.5), (0.0, 0.5, 0.5),
        ],
        dtype=float,
    )
    faces = tuple(
        np.asarray(face, dtype=int)
        for face in ((0, 3, 4, 1), (0, 1, 2), (3, 5, 4), (0, 2, 5, 3), (1, 4, 5, 2))
    )
    return vertices, faces


BOX_MESH = unit_box()
PYRAMID_MESH = unit_four_sided_pyramid()
PRISM_MESH = unit_triangular_prism()


# ---------------------------------------------------------------------------
# PART 2 - House model assembly and room contents
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Component:
    """One immutable primitive placed in the house."""

    name: str
    vertices: np.ndarray
    faces: tuple[np.ndarray, ...]
    local_to_house: np.ndarray
    face_color: str
    edge_color: str
    alpha: float = 1.0
    linewidth: float = 0.8
    group: str = "body"  # "roof" parts can be hidden with the roof toggle


def _add(
    components: list[Component],
    mesh: tuple[np.ndarray, tuple[np.ndarray, ...]],
    name: str,
    center: Sequence[float],
    size: Sequence[float],
    face_color: str,
    edge_color: str,
    *,
    rotations: Sequence[float] = (0.0, 0.0, 0.0),
    alpha: float = 1.0,
    linewidth: float = 0.8,
    group: str = "body",
) -> None:
    """Scale/rotate/translate a unit mesh and append it as a component."""

    vertices, faces = mesh
    components.append(
        Component(
            name, vertices, faces,
            compose_component_transform(center, size, rotations),
            face_color, edge_color, alpha, linewidth, group,
        )
    )


def _add_box(components, *args, **kwargs) -> None:
    _add(components, BOX_MESH, *args, **kwargs)


def _add_pyramid(components, *args, **kwargs) -> None:
    _add(components, PYRAMID_MESH, *args, **kwargs)


def _add_prism(components, *args, **kwargs) -> None:
    _add(components, PRISM_MESH, *args, **kwargs)


def _add_tiled_box(
    components: list[Component],
    name: str,
    center: Sequence[float],
    size: Sequence[float],
    tiles: tuple[int, int],
    face_color: str,
    edge_color: str,
) -> None:
    """Large flat slab as a grid of small boxes (centroid sorting works
    much better on small polygons)."""

    nx, ny = tiles
    cx, cy, cz = center
    sx, sy, sz = size
    tx, ty = sx / nx, sy / ny
    for i in range(nx):
        for j in range(ny):
            _add_box(
                components, f"{name}_{i}_{j}",
                (cx - sx / 2 + tx * (i + 0.5), cy - sy / 2 + ty * (j + 0.5), cz),
                (tx, ty, sz), face_color, edge_color,
            )


def build_house_components() -> list[Component]:
    """Construct the cutaway house and its room furniture.

    Coordinates: x = width, y = depth, z = up. The open (cutaway) front is at
    y = -2.5. The ground plane and grid are separate world objects.
    """

    components: list[Component] = []

    wall, wall_edge = "#d8a15d", "#6b3e27"
    trim, trim_edge = "#f0d7a2", "#8b5c34"
    floor, floor_edge = "#9a704d", "#5d3c2a"
    roof, roof_edge = "#a84239", "#5b211d"
    door, door_edge = "#553322", "#2a1911"
    glass, glass_edge = "#66c9e8", "#144b64"
    furniture, furniture_edge = "#8b5a3c", "#4d2d1d"
    rug, rug_edge = "#c88962", "#6e3d35"

    width, depth, wall_height = 6.0, 5.0, 3.2
    front_y, back_y = -depth / 2.0, depth / 2.0
    wt = 0.18  # wall thickness

    # Floor (tiled) and an inset rug.
    _add_tiled_box(components, "floor", (0.0, 0.0, 0.03), (width, depth, 0.18), (3, 3), floor, floor_edge)
    _add_box(components, "rug", (-0.15, -0.15, 0.135), (3.5, 2.55, 0.035), rug, rug_edge, linewidth=0.55)

    # Left wall intact; right wall split around a real window opening.
    _add_box(components, "left_wall", (-width / 2 + wt / 2, 0.0, wall_height / 2), (wt, depth, wall_height), wall, wall_edge)

    wy0, wy1 = -1.30, 0.30
    wb, wtop = 1.35, 2.55
    rx = width / 2 - wt / 2
    _add_box(components, "right_wall_front_pier", (rx, (front_y + wy0) / 2, wall_height / 2), (wt, wy0 - front_y, wall_height), wall, wall_edge)
    _add_box(components, "right_wall_back_pier", (rx, (wy1 + back_y) / 2, wall_height / 2), (wt, back_y - wy1, wall_height), wall, wall_edge)
    _add_box(components, "right_wall_window_sill", (rx, (wy0 + wy1) / 2, wb / 2), (wt, wy1 - wy0, wb), wall, wall_edge)
    _add_box(components, "right_wall_window_header", (rx, (wy0 + wy1) / 2, (wtop + wall_height) / 2), (wt, wy1 - wy0, wall_height - wtop), wall, wall_edge)

    # Rear wall split around a door opening.
    dx0, dx1 = -1.80, -0.50
    dcx = (dx0 + dx1) / 2
    dtop = 2.50
    _add_box(components, "back_wall_left_of_door", (-width / 2 + (dx0 + width / 2) / 2, back_y - wt / 2, wall_height / 2), (dx0 + width / 2, wt, wall_height), wall, wall_edge)
    _add_box(components, "back_wall_right_of_door", ((dx1 + width / 2) / 2, back_y - wt / 2, wall_height / 2), (width / 2 - dx1, wt, wall_height), wall, wall_edge)
    _add_box(components, "back_wall_door_header", (dcx, back_y - wt / 2, (dtop + wall_height) / 2), (dx1 - dx0, wt, wall_height - dtop), wall, wall_edge)
    _add_box(components, "door_panel", (dcx, back_y - wt - 0.035, dtop / 2), (dx1 - dx0 - 0.08, 0.07, dtop - 0.08), door, door_edge, linewidth=1.0)
    _add_box(components, "door_knob", (dx1 - 0.18, back_y - wt - 0.09, 1.25), (0.12, 0.08, 0.12), "#e5c16a", "#7c5b25", linewidth=0.55)

    # Window glass and trim.
    wcy, wcz = (wy0 + wy1) / 2, (wb + wtop) / 2
    _add_box(components, "window_glass", (width / 2 + 0.015, wcy, wcz), (0.045, wy1 - wy0 - 0.12, wtop - wb - 0.12), glass, glass_edge, alpha=0.38, linewidth=1.0)
    fx, fw = width / 2 + 0.055, 0.09
    _add_box(components, "window_frame_bottom", (fx, wcy, wb), (fw, wy1 - wy0 + 0.12, 0.10), trim, trim_edge)
    _add_box(components, "window_frame_top", (fx, wcy, wtop), (fw, wy1 - wy0 + 0.12, 0.10), trim, trim_edge)
    _add_box(components, "window_frame_front", (fx, wy0, wcz), (fw, 0.10, wtop - wb + 0.10), trim, trim_edge)
    _add_box(components, "window_frame_back", (fx, wy1, wcz), (fw, 0.10, wtop - wb + 0.10), trim, trim_edge)
    _add_box(components, "window_mullion", (fx + 0.005, wcy, wcz), (fw + 0.015, 0.075, wtop - wb - 0.02), trim, trim_edge, linewidth=0.55)

    # Cutaway front: two corner posts and a header only.
    _add_box(components, "front_left_corner_post", (-width / 2 + wt / 2, front_y + wt / 2, wall_height / 2), (wt, wt, wall_height), trim, trim_edge)
    _add_box(components, "front_right_corner_post", (width / 2 - wt / 2, front_y + wt / 2, wall_height / 2), (wt, wt, wall_height), trim, trim_edge)
    _add_box(components, "front_cutaway_header", (0.0, front_y + wt / 2, wall_height - 0.14), (width, wt, 0.28), trim, trim_edge)

    # Gable roof (triangular prism), chimney, and pyramid chimney cap.
    roof_height = 2.0
    _add_prism(components, "pitched_roof", (0.0, 0.0, wall_height + roof_height / 2), (6.6, 5.5, roof_height), roof, roof_edge, linewidth=1.1, group="roof")
    _add_box(components, "chimney", (1.45, 0.75, 4.60), (0.62, 0.62, 1.20), "#b86d56", "#65372b", group="roof")
    _add_pyramid(components, "chimney_cap_pyramid", (1.45, 0.75, 5.30), (0.78, 0.78, 0.28), "#6f332c", "#381713", linewidth=0.9, group="roof")

    # Table: top plus four legs.
    tx, ty, ttz = -0.25, -0.10, 1.58
    _add_box(components, "table_top", (tx, ty, ttz), (1.85, 1.10, 0.16), furniture, furniture_edge)
    for k, (dx, dy) in enumerate(((-0.76, -0.40), (0.76, -0.40), (-0.76, 0.40), (0.76, 0.40)), start=1):
        _add_box(components, f"table_leg_{k}", (tx + dx, ty + dy, 0.80), (0.14, 0.14, 1.50), furniture, furniture_edge, linewidth=0.55)

    # Chair, turned slightly about z to show a component rotation.
    cx, cy = 1.35, -0.55
    turn = (0.0, 0.0, np.deg2rad(-8.0))
    _add_box(components, "chair_seat", (cx, cy, 0.88), (0.88, 0.82, 0.15), "#b87545", furniture_edge, rotations=turn)
    for k, (dx, dy) in enumerate(((-0.32, -0.28), (0.32, -0.28), (-0.32, 0.28), (0.32, 0.28)), start=1):
        _add_box(components, f"chair_leg_{k}", (cx + dx, cy + dy, 0.43), (0.12, 0.12, 0.75), "#a86a40", furniture_edge, rotations=turn, linewidth=0.5)
    _add_box(components, "chair_back", (cx, cy + 0.32, 1.52), (0.12, 0.78, 1.28), "#a86a40", furniture_edge, rotations=turn)

    return components


# ---------------------------------------------------------------------------
# PART 3 - Camera
# ---------------------------------------------------------------------------


def camera_unit_vector(elev: float, azim: float) -> np.ndarray:
    """Unit vector from the scene target toward the camera.

    azim -90 = camera in front (at -y), azim 0 = camera at +x,
    elev 90 = camera directly above.
    """

    e, a = np.deg2rad(elev), np.deg2rad(azim)
    vector = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], dtype=float)
    return vector / np.linalg.norm(vector)


# ---------------------------------------------------------------------------
# PART 4 - Viewer: interactive controls and the rendering pipeline
# ---------------------------------------------------------------------------


class HouseViewer:
    """Owns the model, the camera, the Matplotlib canvas and the widgets."""

    def __init__(self) -> None:
        self.components = build_house_components()
        self._build_cache()

        self.culling_enabled = True
        self.wireframe_enabled = False
        self.show_roof = True
        self.show_axes = True  # ground grid + world axes
        self.projection = "perspective"
        self.elevation = 30.0
        self.azimuth = -60.0
        self.distance = DEFAULT_DISTANCE
        self.camera_name = "Isometric"
        self.viewport = viewport_matrix(VIEW_W, VIEW_H)

        self._interacting = False
        self._drag: tuple[float, float] | None = None
        self.sliders: dict[str, Slider] = {}
        self._widget_refs: list[object] = []
        self._last: dict = {}
        self._background = None  # cached canvas pixels for blitting
        self._last_frame = 0.0
        self._settle_timer = None

        self.figure = plt.figure(figsize=(12.0, 8.2), facecolor="#f6f3ee")
        self.ax = self.figure.add_axes([0.03, 0.22, 0.69, 0.72])
        self._configure_canvas()
        self._create_artists()
        self._build_widgets()

        # Blitting: the 3D view artists are "animated", so the slow static
        # parts (widgets, labels, title) are drawn once and cached as pixels.
        # While dragging, only the cached pixels + the view are redrawn.
        self._animated = [self.ground, self.grid, self.house, *self.axis_lines, *self.axis_labels]
        for artist in self._animated:
            artist.set_animated(True)

        canvas = self.figure.canvas
        canvas.mpl_connect("draw_event", self._on_draw)
        canvas.mpl_connect("button_press_event", self._on_press)
        canvas.mpl_connect("motion_notify_event", self._on_motion)
        canvas.mpl_connect("button_release_event", self._on_release)
        canvas.mpl_connect("scroll_event", self._on_scroll)

        self._redraw()

    # -- setup --------------------------------------------------------------

    def _build_cache(self) -> None:
        """Flatten all polygon faces into shared arrays, once.

        Each part's local->house matrix is applied here a single time.
        Afterwards a frame only needs the global model, view and projection.
        """

        points, starts, lengths = [], [], []
        face_colors, edge_colors, linewidths, groups = [], [], [], []
        offset = 0
        for component in self.components:
            vertices = transform_points(component.vertices, component.local_to_house)
            face_rgba = to_rgba(component.face_color, alpha=component.alpha)
            edge_rgba = to_rgba(component.edge_color, alpha=1.0)
            for face in component.faces:
                points.append(vertices[face])
                starts.append(offset)
                lengths.append(len(face))
                offset += len(face)
                face_colors.append(face_rgba)
                edge_colors.append(edge_rgba)
                linewidths.append(component.linewidth)
                groups.append(component.group)

        self._points = np.vstack(points)
        self._starts = np.asarray(starts, dtype=int)
        self._lengths = np.asarray(lengths, dtype=int)
        self._face_colors = np.asarray(face_colors, dtype=float)
        self._edge_colors = np.asarray(edge_colors, dtype=float)
        self._linewidths = np.asarray(linewidths, dtype=float)
        self._is_roof = np.asarray([g == "roof" for g in groups], dtype=bool)

    def _configure_canvas(self) -> None:
        self.ax.set_facecolor("#eaf2f4")
        self.ax.set_xlim(0.0, VIEW_W)
        self.ax.set_ylim(0.0, VIEW_H)
        self.ax.set_aspect("equal", adjustable="box")
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        self.ax.set_title(
            "3D House and Room Viewer\n"
            "hand-written pipeline: model \u2192 view \u2192 projection \u2192 viewport",
            fontsize=12,
            color="#3d3026",
        )

    def _create_artists(self) -> None:
        self.ground = PolyCollection(
            [], facecolors="#b9cba5", edgecolors="#718564", linewidths=0.9, zorder=1
        )
        self.grid = LineCollection([], colors="#7f9873", linewidths=0.6, zorder=2)
        self.house = PolyCollection([], zorder=3)
        for artist in (self.ground, self.grid, self.house):
            self.ax.add_collection(artist)

        axis_specs = (("X", "#d33b3b"), ("Y", "#2f9e44"), ("Z", "#2f6fd3"))
        self.axis_lines = []
        self.axis_labels = []
        for label, color in axis_specs:
            line = Line2D([], [], color=color, linewidth=2.2, zorder=4)
            self.ax.add_line(line)
            self.axis_lines.append(line)
            self.axis_labels.append(
                self.ax.text(
                    0, 0, label, color=color, fontsize=9, fontweight="bold",
                    ha="center", va="center", zorder=5,
                )
            )

        # World-axes gizmo origin (a corner of the ground) and a ground grid.
        self._gizmo_origin = np.array([-5.4, -5.4, GROUND_Z + 0.01])
        ticks = np.linspace(-5.0, 5.0, 11)
        z = GROUND_Z + 0.005
        grid_a = [(x, -GROUND_HALF, z) for x in ticks] + [(-GROUND_HALF, y, z) for y in ticks]
        grid_b = [(x, GROUND_HALF, z) for x in ticks] + [(GROUND_HALF, y, z) for y in ticks]
        self._grid_a = np.asarray(grid_a, dtype=float)
        self._grid_b = np.asarray(grid_b, dtype=float)

    def _make_button(self, rect: Sequence[float], label: str, callback: Callable[[object], None]) -> Button:
        axis = self.figure.add_axes(rect)
        button = Button(axis, label, color="#e6ddd0", hovercolor="#c9b69f")
        button.on_clicked(callback)
        self._widget_refs.append(button)
        return button

    def _make_slider(
        self, key: str, rect: Sequence[float], label: str,
        lo: float, hi: float, init: float, step: float,
    ) -> Slider:
        axis = self.figure.add_axes(rect, facecolor="#eee8df")
        slider = Slider(axis, label, lo, hi, valinit=init, valstep=step, valfmt="%1.2f", color="#9f6b4f")
        slider.on_changed(self._on_slider)
        self.sliders[key] = slider
        self._widget_refs.append(slider)
        return slider

    def _build_widgets(self) -> None:
        fig = self.figure
        heading = dict(fontsize=9.5, fontweight="bold", color="#4c3b2d", va="top")
        note = dict(fontsize=8, color="#5c5046", va="top", linespacing=1.3)

        fig.text(0.755, 0.955, "CAMERA PRESETS", **heading)
        self._make_button([0.755, 0.885, 0.102, 0.045], "Front", lambda _e: self._set_camera("Front", 0.0, -90.0))
        self._make_button([0.868, 0.885, 0.102, 0.045], "Side", lambda _e: self._set_camera("Side", 0.0, 0.0))
        self._make_button([0.755, 0.830, 0.102, 0.045], "Top-down", lambda _e: self._set_camera("Top-down", 90.0, -90.0))
        self._make_button([0.868, 0.830, 0.102, 0.045], "Isometric", lambda _e: self._set_camera("Isometric", 30.0, -60.0))

        self.projection_button = self._make_button(
            [0.755, 0.775, 0.215, 0.045], "Projection: Perspective", lambda _e: self._toggle_projection()
        )
        self._make_button([0.755, 0.722, 0.215, 0.043], "Reset Transform", lambda _e: self._reset_transform())

        fig.text(0.755, 0.706, "OPTIONS", **heading)
        check_axis = fig.add_axes([0.755, 0.565, 0.215, 0.115], facecolor="#eee8df")
        self.check_buttons = CheckButtons(
            check_axis,
            ["Back-face culling", "Wireframe", "Show roof", "Grid + axes"],
            [self.culling_enabled, self.wireframe_enabled, self.show_roof, self.show_axes],
        )
        self.check_buttons.on_clicked(self._on_check)
        self._widget_refs.append(self.check_buttons)

        fig.text(
            0.755, 0.552,
            "Cull: n \u00b7 (eye \u2212 centroid) > 0\n"
            "Sort: far \u2192 near by view-space depth\n"
            "Shade: ambient + diffuse * max(0, n \u00b7 L)",
            **note,
        )

        fig.text(0.04, 0.195, "GLOBAL HOUSE TRANSFORM  (T @ Rz @ Ry @ Rx @ S)", **heading)
        x, w = 0.10, 0.62
        self._make_slider("tx", [x, 0.160, w, 0.020], "Translate X", -2.5, 2.5, 0.0, 0.05)
        self._make_slider("ty", [x, 0.130, w, 0.020], "Translate Y", -2.5, 2.5, 0.0, 0.05)
        self._make_slider("tz", [x, 0.100, w, 0.020], "Translate Z", -1.5, 1.5, 0.0, 0.05)
        self._make_slider("rx", [x, 0.070, w, 0.020], "Rotate X (deg)", -35.0, 35.0, 0.0, 1.0)
        self._make_slider("ry", [x, 0.040, w, 0.020], "Rotate Y (deg)", -35.0, 35.0, 0.0, 1.0)
        self._make_slider("rz", [x, 0.010, w, 0.020], "Rotate Z (deg)", -180.0, 180.0, 0.0, 1.0)
        self._make_slider("scale", [0.845, 0.440, 0.100, 0.020], "Scale", 0.65, 1.35, 1.0, 0.01)
        self._make_slider("fov", [0.845, 0.405, 0.100, 0.020], "FOV (deg)", 25.0, 100.0, 50.0, 1.0)

        self.status_text = fig.text(0.755, 0.372, "", fontsize=8.5, color="#3b3028", linespacing=1.4, va="top")
        self.matrix_text = fig.text(
            0.755, 0.205, "", fontsize=6.0, family="monospace", color="#3b3028", linespacing=1.3, va="top"
        )

    # -- matrices -----------------------------------------------------------

    def _current_global_transform(self) -> np.ndarray:
        """The MODEL matrix of the whole house, from the sliders."""

        s = self.sliders
        k = s["scale"].val
        return compose_component_transform(
            (s["tx"].val, s["ty"].val, s["tz"].val),
            (k, k, k),
            tuple(np.deg2rad(s[name].val) for name in ("rx", "ry", "rz")),
        )

    def _camera_eye(self) -> np.ndarray:
        return CAMERA_TARGET + self.distance * camera_unit_vector(self.elevation, self.azimuth)

    def _camera_up(self) -> np.ndarray:
        """World up vector, switched when looking straight up/down."""

        if abs(np.cos(np.deg2rad(self.elevation))) < 1.0e-3:
            azimuth = np.deg2rad(self.azimuth)
            sign = -1.0 if self.elevation > 0 else 1.0
            return np.array([sign * np.cos(azimuth), sign * np.sin(azimuth), 0.0])
        return np.array([0.0, 0.0, 1.0])

    def _camera_matrices(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(eye, view_matrix, projection_matrix)``."""

        eye = self._camera_eye()
        view = look_at_matrix(eye, CAMERA_TARGET, self._camera_up())
        fov = self.sliders["fov"].val if "fov" in self.sliders else 50.0
        aspect = VIEW_W / VIEW_H
        if self.projection == "perspective":
            projection = perspective_matrix(fov, aspect, NEAR_PLANE, FAR_PLANE)
        else:
            half_height = self.distance * np.tan(np.deg2rad(fov) / 2.0)
            projection = orthographic_matrix(half_height, aspect, NEAR_PLANE, FAR_PLANE)
        return eye, view, projection

    # -- the pipeline -------------------------------------------------------

    def _render_faces(self, model: np.ndarray, eye: np.ndarray, view: np.ndarray, projection: np.ndarray) -> dict:
        """Run the whole polygon pipeline and return draw-ready arrays.

        Returns a dict with the sorted screen-space ``polygons`` (far -> near),
        their ``face_ids``, ``depths`` (descending), and shaded RGBA colours.
        """

        starts, lengths = self._starts, self._lengths
        orthographic = self.projection != "perspective"

        # 1. MODEL: all vertices to world space with one multiply.
        world = self._points @ model[:3, :3].T + model[:3, 3]

        # Face normals (right-hand rule) and centroids in world space.
        v0, v1, v2 = world[starts], world[starts + 1], world[starts + 2]
        normals = np.cross(v1 - v0, v2 - v0)
        normal_length = np.linalg.norm(normals, axis=1)
        valid = normal_length > EPSILON
        normals = normals / np.maximum(normal_length, EPSILON)[:, None]
        centroids = np.add.reduceat(world, starts, axis=0) / lengths[:, None]

        # 2. CULL with the real eye (perspective) or view direction (ortho).
        if orthographic:
            direction = eye - CAMERA_TARGET
            to_camera = np.broadcast_to(direction / np.linalg.norm(direction), centroids.shape)
        else:
            to_camera = eye - centroids
        facing = np.einsum("ij,ij->i", normals, to_camera)
        keep = valid.copy()
        if self.culling_enabled:
            keep &= facing > EPSILON
        if not self.show_roof:
            keep &= ~self._is_roof

        # 3. VIEW: world -> camera space.
        view_points = world @ view[:3, :3].T + view[:3, 3]
        view_z = view_points[:, 2]
        inside = view_z <= -NEAR_PLANE  # in front of the near plane
        inside_count = np.add.reduceat(inside.astype(int), starts)
        fully_in = inside_count == lengths
        partly_in = (inside_count > 0) & (inside_count < lengths)

        # 4. PROJECT every vertex once (used by fully visible faces).
        screen = project_to_screen(view_points, projection, self.viewport)

        face_ids: list[int] = []
        polygons: list[np.ndarray] = []
        for i in np.flatnonzero(keep & fully_in):
            face_ids.append(int(i))
            polygons.append(screen[starts[i]:starts[i] + lengths[i]])
        # Faces crossing the near plane are clipped first, then projected.
        for i in np.flatnonzero(keep & partly_in):
            clipped = clip_polygon_near(view_points[starts[i]:starts[i] + lengths[i]], NEAR_PLANE)
            if clipped is not None:
                face_ids.append(int(i))
                polygons.append(project_to_screen(clipped, projection, self.viewport))

        ids = np.asarray(face_ids, dtype=int)

        # 5. PAINTER'S ALGORITHM: far -> near by view-space centroid depth.
        face_depth = -np.add.reduceat(view_z, starts) / lengths  # bigger = farther
        order = np.argsort(-face_depth[ids], kind="stable")
        ids = ids[order]
        polygons = [polygons[k] for k in order]

        # 6. FLAT SHADING (two-sided so culling-off views still look right).
        sign = np.where(facing < 0.0, -1.0, 1.0)
        lambert = np.clip(sign * (normals @ LIGHT_DIRECTION), 0.0, 1.0)
        shade = AMBIENT + DIFFUSE * lambert
        face_colors = self._face_colors[ids].copy()
        face_colors[:, :3] = np.clip(face_colors[:, :3] * shade[ids, None], 0.0, 1.0)
        if self.wireframe_enabled:
            face_colors[:, 3] = 0.0

        return {
            "polygons": polygons,
            "face_ids": ids,
            "depths": face_depth[ids],
            "face_colors": face_colors,
            "edge_colors": self._edge_colors[ids],
            "linewidths": self._linewidths[ids],
        }

    def _update_world_helpers(self, eye: np.ndarray, view: np.ndarray, projection: np.ndarray) -> None:
        """Project the static ground quad, grid and world-axes gizmo."""

        above_ground = eye[2] > GROUND_Z

        quad_view = GROUND_QUAD @ view[:3, :3].T + view[:3, 3]
        clipped = clip_polygon_near(quad_view, NEAR_PLANE)
        if above_ground and clipped is not None:
            self.ground.set_verts([project_to_screen(clipped, projection, self.viewport)])
            self.ground.set_visible(True)
        else:
            self.ground.set_visible(False)

        show = self.show_axes and above_ground
        self.grid.set_visible(show)
        if show:
            self.grid.set_segments(
                project_segments(self._grid_a, self._grid_b, view, projection, self.viewport)
            )

        origin = self._gizmo_origin
        tips = origin + 2.2 * np.eye(3)
        for line, label, tip in zip(self.axis_lines, self.axis_labels, tips):
            segment = project_segments(origin[None, :], tip[None, :], view, projection, self.viewport)
            tip_in_front = (view[:3, :3] @ tip + view[:3, 3])[2] <= -NEAR_PLANE
            if show and len(segment):
                line.set_data(segment[0, :, 0], segment[0, :, 1])
                line.set_visible(True)
                label.set_visible(bool(tip_in_front))
                label.set_position(tuple(segment[0, 1]))
            else:
                line.set_visible(False)
                label.set_visible(False)

    @staticmethod
    def _format_matrix(name: str, matrix: np.ndarray) -> str:
        rows = "\n".join(" ".join(f"{value:7.2f}" for value in row) for row in matrix)
        return f"{name}\n{rows}"

    def _update_scene(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Run the pipeline and push the result into the view artists."""

        model = self._current_global_transform()
        eye, view, projection = self._camera_matrices()

        result = self._render_faces(model, eye, view, projection)
        self._last = result

        polygons = result["polygons"]
        self.house.set_verts(polygons)
        self.house.set_facecolor(result["face_colors"] if polygons else "none")
        self.house.set_edgecolor(result["edge_colors"] if polygons else "none")
        self.house.set_linewidth(result["linewidths"] if len(polygons) else 0.8)
        # Fast preview while dragging (no antialiasing); crisp when released.
        self.house.set_antialiased(not self._interacting)

        self._update_world_helpers(eye, view, projection)
        return model, eye, view, projection

    def _update_texts(self, model, eye, view, projection) -> None:
        self.status_text.set_text(
            f"Camera: {self.camera_name}\n"
            f"Projection: {self.projection.title()}\n"
            f"Eye: ({eye[0]:.1f}, {eye[1]:.1f}, {eye[2]:.1f})\n"
            f"Culling: {'ON' if self.culling_enabled else 'OFF'}   "
            f"Wireframe: {'ON' if self.wireframe_enabled else 'OFF'}\n"
            f"Visible polygons: {len(self._last['polygons'])}"
        )
        self.matrix_text.set_text(
            self._format_matrix("MODEL", model)
            + "\n"
            + self._format_matrix("VIEW", view)
            + "\n"
            + self._format_matrix("PROJECTION", projection)
        )

    def _draw_animated(self) -> None:
        for artist in self._animated:
            self.ax.draw_artist(artist)

    def _on_draw(self, _event) -> None:
        """After every full draw: cache the pixels, then draw the view on top."""

        canvas = self.figure.canvas
        if hasattr(canvas, "copy_from_bbox"):
            self._background = canvas.copy_from_bbox(self.ax.bbox)
        self._draw_animated()

    def _redraw(self, fast: bool = False) -> None:
        """Run one frame. ``fast=True`` only repaints the 3D view (blitting)."""

        state = self._update_scene()
        canvas = self.figure.canvas
        if fast and self._background is not None:
            canvas.restore_region(self._background)
            self._draw_animated()
            canvas.blit(self.ax.bbox)
            return
        self._update_texts(*state)
        canvas.draw_idle()

    def _schedule_settle(self) -> None:
        """After mouse-wheel zooming stops, draw one full crisp frame."""

        if self._settle_timer is None:
            try:
                self._settle_timer = self.figure.canvas.new_timer(interval=200)
                self._settle_timer.single_shot = True
                self._settle_timer.add_callback(self._settle)
            except Exception:
                return
        self._settle_timer.stop()
        self._settle_timer.start()

    def _settle(self) -> None:
        self._interacting = False
        self._redraw()

    # -- callbacks ----------------------------------------------------------