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
