"""Geometry for surveyed pit boundaries, in the navigation map frame."""

import math

from shapely.geometry import LineString, Point, Polygon


def perimeter(boundary: list[list[float]], clearance: float, margin: float):
    """Return the forbidden region and a closed lap outside it.

    Coordinates and distances are metres. The caller must establish that the
    polygon came from an operator survey in the active navigation frame.
    """
    if any(type(v) not in (float, int) or not 0 < v <= 100 for v in (clearance, margin)):
        raise ValueError("clearance and margin must be positive and finite")
    if not isinstance(boundary, (list, tuple)) or not 3 <= len(boundary) <= 1000 or any(
        not isinstance(p, (list, tuple)) or len(p) != 2
        or any(type(v) not in (float, int) or not abs(v) <= 10000 for v in p)
        for p in boundary
    ):
        raise ValueError("boundary must contain at least three finite XY coordinates")
    corners = [tuple(p) for p in boundary]
    if corners[-1] == corners[0]:
        corners.pop()
    if len(corners) < 3 or len(set(corners)) != len(corners):
        raise ValueError("survey corners must be distinct")
    polygon = Polygon(boundary)
    if not polygon.is_valid or polygon.is_empty or polygon.area <= 0 or polygon.interiors:
        raise ValueError("boundary must be a valid simple polygon")
    forbidden = polygon.buffer(clearance, join_style=2)
    outer = polygon.buffer(clearance + margin, join_style=2)
    if outer.geom_type != "Polygon" or forbidden.geom_type != "Polygon":
        raise ValueError("boundary does not produce one perimeter")
    lap = list(outer.exterior.coords)
    if not LineString(lap).disjoint(forbidden):
        raise ValueError("perimeter intersects the forbidden region")
    return forbidden, lap


def safe_path(forbidden, points: list[tuple[float, float]]) -> bool:
    """Reject even touching the forbidden region, including between points."""
    if len(points) < 2 or any(
        not isinstance(p, (list, tuple)) or len(p) != 2
        or any(isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v) for v in p)
        for p in points
    ):
        return False
    if all(point == points[0] for point in points[1:]):
        return Point(points[0]).disjoint(forbidden)
    return LineString(points).disjoint(forbidden)
