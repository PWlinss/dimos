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


def test_drawer_lap_checks_survey_start_direction_and_return() -> None:
    import math
    import pytest
    from dimos.agents.skills.drawer_patrol import plan_drawer_lap
    from dimos.navigation.pit_perimeter import perimeter

    corners = [[2, 1], [3, 1], [3, 2], [2, 2]]
    forbidden, loop = perimeter(corners, .65, .6)
    for x, y, yaw in [(0.5, 1.5, 0), (4.5, 1.5, math.pi), (2.5, 3.5, -math.pi/2), (2.5, -.5, math.pi/2)]:
        saved = (x, y, yaw, "id")
        plan = plan_drawer_lap("map", saved, (x, y), corners, forbidden, loop)
        assert plan.route[0] == plan.route[8] and plan.route[9] == (x, y)
        assert plan.yaw(9) == yaw
        with pytest.raises(ValueError):
            plan_drawer_lap("map", saved, (x + .3, y), corners, forbidden, loop)
        with pytest.raises(ValueError):
            plan_drawer_lap("map", (x, y, yaw + math.pi, "id"), (x, y), corners, forbidden, loop)
    with pytest.raises(ValueError):
        plan_drawer_lap("map", (1.7, 1.5, 0, "id"), (1.7, 1.5), corners, forbidden, loop)
