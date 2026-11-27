"""Fresh input gate tests; all commands stay in process."""
from threading import RLock
from types import SimpleNamespace

from dimos.core.global_config import GlobalConfig
from dimos.msgs.geometry_msgs import Twist
from dimos.navigation.replanning_a_star.module import ReplanningAStarPlanner


def test_output_gate_uses_fresh_matching_inputs(monkeypatch):
    monkeypatch.setattr("dimos.navigation.replanning_a_star.module.time.monotonic", lambda: 10.0)
    output = []
    module = object.__new__(ReplanningAStarPlanner)
    module._global_config = GlobalConfig(planner_require_fresh_inputs=True)
    module._planner = SimpleNamespace(
        _lock=RLock(), _current_odom=SimpleNamespace(frame_id="map"),
        _navigation_map=SimpleNamespace(binary_costmap=SimpleNamespace(frame_id="map")),
        _odom_received=10.0, _map_received=10.0, _known_free_only=False,
        _current_goal=SimpleNamespace(frame_id="map"),
    )
    module.cmd_vel = SimpleNamespace(publish=output.append)
    cmd = Twist(linear=(0.4, 0, 0))
    module._publish_cmd_vel(cmd)
    assert output[-1] is cmd
    for field, value in (("_odom_received", 9.0), ("_map_received", 6.0)):
        old = getattr(module._planner, field)
        setattr(module._planner, field, value)
        module._publish_cmd_vel(cmd)
        assert output[-1].linear.x == 0 and output[-1].angular.z == 0
        setattr(module._planner, field, old)
    module._planner._current_odom.frame_id = "odom"
    module._publish_cmd_vel(cmd)
    assert output[-1].linear.x == 0
    module._global_config.planner_require_fresh_inputs = False
    module._publish_cmd_vel(cmd)
    assert output[-1] is cmd
    module._planner._known_free_only = True
    module._publish_cmd_vel(cmd)
    assert output[-1].linear.x == 0
    module._planner._current_odom.frame_id = "map"
    module._publish_cmd_vel(cmd)
    assert output[-1] is cmd
    module._planner._map_received = 6.0
    module._publish_cmd_vel(cmd)
    assert output[-1].linear.x == 0
    module._planner._map_received = 10.0
    module._planner._current_goal.frame_id = "other"
    module._publish_cmd_vel(cmd)
    assert output[-1].linear.x == 0


def test_forbidden_region_stops_nearby_motion(monkeypatch):
    from shapely.geometry import box
    from dimos.msgs.geometry_msgs import PoseStamped, Vector3
    monkeypatch.setattr("dimos.navigation.replanning_a_star.module.time.monotonic", lambda: 10.0)
    output = []
    module = object.__new__(ReplanningAStarPlanner)
    module._global_config = GlobalConfig(planner_require_fresh_inputs=True)
    module._planner = SimpleNamespace(
        _lock=RLock(), _current_odom=PoseStamped(frame_id="map", position=Vector3(0, 0, 0)),
        _navigation_map=SimpleNamespace(binary_costmap=SimpleNamespace(frame_id="map")),
        _odom_received=10.0, _map_received=10.0, _known_free_only=True,
        _current_goal=SimpleNamespace(frame_id="map"), _forbidden_polygon=box(1, -1, 2, 1),
    )
    module.cmd_vel = SimpleNamespace(publish=output.append)
    module._publish_cmd_vel(Twist(linear=(0.6, 0, 0)))
    assert output[-1].linear.x == 0
    module._publish_cmd_vel(Twist(linear=(0.1, 0, 0)))
    assert output[-1].linear.x == 0.1
