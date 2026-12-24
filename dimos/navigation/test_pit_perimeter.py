import pytest

from dimos.navigation.pit_perimeter import perimeter, safe_path


def test_perimeter_is_closed_and_rejects_shortcuts():
    forbidden, lap = perimeter([[0, 0], [4, 0], [4, 3], [0, 3]], 1, 0.5)
    assert lap[0] == lap[-1]
    assert safe_path(forbidden, lap)
    assert not safe_path(forbidden, [(-2, 1), (6, 1)])
    assert not safe_path(forbidden, [(-1, 0), (-1, 3)])


def test_invalid_geometry_is_rejected():
    for boundary, clearance in [([[0, 0], [1, 1], [0, 1], [1, 0]], 1), ([[0, 0], [1, 0], [0, 1]], 0)]:
        with pytest.raises(ValueError):
            perimeter(boundary, clearance, 0.5)


@pytest.mark.parametrize("point", [None, [True, 1], [10**500, 1], [float("nan"), 0], [4, 0]])
def test_invalid_or_duplicate_survey_corner(point):
    with pytest.raises(ValueError):
        perimeter([[0, 0], [4, 0], point, [4, 3], [0, 3]], 1, 0.5)


def test_explicit_closure_and_malformed_paths():
    forbidden, lap = perimeter([[0, 0], [4, 0], [4, 3], [0, 3], [0, 0]], 1, 0.5)
    assert safe_path(forbidden, lap)
    assert not safe_path(forbidden, [lap[0], None])
    assert not safe_path(forbidden, [lap[0], (False, 5)])


def test_drawer_survey_allows_detours_without_allowing_shortcuts() -> None:
    from dimos.agents.skills.drawer_patrol import recorded_route

    stations = [[2.19, 0.47], [2.19, -1.23], [0.33, -1.14], [0.34, 0.11]]
    saved = (-0.14, -0.52)
    start = (-0.13, -0.57)
    forbidden, center, route, labels = recorded_route(
        stations, saved, start, 0.35, 0.40, 0.15
    )
    assert center == pytest.approx((1.120760935, -0.455524137))
    assert labels == "DABCS"
    assert route == [tuple(stations[i]) for i in (3, 0, 1, 2)] + [saved]
    d, a, b, c, _ = route
    assert not safe_path(forbidden, [d, a])
    assert not safe_path(forbidden, [b, c])
    assert safe_path(forbidden, [start, d, (0.34, 0.7), (2.19, 0.7), a, b,
                                 (2.19, -1.6), (0.33, -1.6), c, saved])


def test_drawer_survey_rejects_station_inside_keepout() -> None:
    from dimos.agents.skills.drawer_patrol import recorded_route

    stations = [[-2, 2], [0.5, 0.5], [2, -2], [-2, -2]]
    with pytest.raises(ValueError, match="站位 B"):
        recorded_route(stations, (0, -2), (0, -2), 0.35, 0.40, 0.15)


def test_recorded_stations_preserve_order_and_use_diagonal_crossing() -> None:
    import math
    from dimos.agents.skills.drawer_patrol import plan_drawer_lap

    # Trapezoid: AC and BD intersect at (0, -0.4), not at the centroid.
    stations = [[-3, 2], [3, 2], [2, -2], [-2, -2]]
    for points in (stations, stations[::-1]):
        for scale in (1.0, 1.2):
            saved = (0., -2.0 * scale, math.pi / 2, "id")
            forbidden, plan = plan_drawer_lap("map", saved, saved[:2], points, .45, .4, .2)
            assert plan.center == pytest.approx((0, -.4))
            assert plan.route[-1] == saved[:2] and len(plan.route) == 5
            assert plan.labels == ("DABCS" if points == stations else "BCDAS")
            assert not safe_path(forbidden, [plan.route[0], plan.route[2]])
            for i, label in enumerate(plan.labels[:4]):
                x, y = plan.route[i]
                assert [x, y] == points["ABCD".index(label)]
                assert plan.yaw(i) == pytest.approx(math.atan2(-.4-y, -x))
            assert plan.yaw(4) == saved[2]
            assert safe_path(forbidden, [saved[:2], *plan.route])


@pytest.mark.parametrize("fault", [
    "wrong_order", "duplicate", "concave", "missing", "nan", "bool", "radius",
    "yaw", "wrong_start", "inside", "too_narrow", "near_station", "entry",
])
def test_recorded_drawer_route_rejects_invalid_or_unsafe_surveys(fault: str) -> None:
    import math
    from dimos.agents.skills.drawer_patrol import plan_drawer_lap

    stations = [[-2, 2], [2, 2], [2, -2], [-2, -2]]
    if fault == "wrong_order":
        stations[1], stations[2] = stations[2], stations[1]
    if fault == "duplicate":
        stations[1] = stations[0]
    if fault == "concave":
        stations[1] = [-.5, -.5]
    if fault == "missing":
        stations.pop()
    if fault == "nan":
        stations[0][0] = float("nan")
    if fault == "bool":
        stations[2][0] = True
    x, y = {"inside": (0, -.4), "near_station": (-1.8, -2), "entry": (0, -1.06)}.get(fault, (0, -2))
    start = {"wrong_start": (0, -1.6), "entry": (0, -.95)}.get(fault, (x, y))
    yaw = 0 if fault == "yaw" else math.atan2(-y, -x)
    radius = {"radius": -1., "too_narrow": 1.5}.get(fault, .45)
    with pytest.raises(ValueError):
        plan_drawer_lap("map", (x, y, yaw, "id"), start, stations, radius, .4, .2)
