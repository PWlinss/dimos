"""Corrected navigation wiring checks without connecting to the robot."""
import os
import subprocess
import sys


def test_corrected_navigation_blueprint():
    env = os.environ.copy()
    env.update(DIMOS_NX_CORRECTED_NAV="1", DIMOS_NX_LOOP_CLOSURE="1")
    for key in ("DIMOS_NX_SCENE_MAP", "DIMOS_NX_SCENE_MEMORY", "DIMOS_NX_LOOP_REFERENCE"):
        env.pop(key, None)
    script = '''
import tempfile
from pathlib import Path
import dimos.mapping.nx_scenes as scenes
scenes.SCENE_ROOT = Path(tempfile.mkdtemp())
from dimos.robot.unitree.go2.blueprints.agentic.unitree_go2_nx_closed_loop import unitree_go2_nx_closed_loop as bp, NXClosedLoopWebModule
from dimos.mapping.nx_loop_shadow import NXLoopShadowMapper
from dimos.mapping.odom_pointcloud_transform import OdomPointCloudTransformer
from dimos.mapping.voxels import VoxelGridMapper
from dimos.mapping.odom_tf_relay import OdomTFRelay
from dimos.perception.spatial_perception import SpatialMemory
from dimos.navigation.nx_visual_goal_module import NxVisualGoalModule
from dimos.agents.skills.nx_closed_loop import NXClosedLoopNavigationSkillContainer
from dimos.msgs.geometry_msgs import PoseStamped
from dimos.msgs.sensor_msgs import PointCloud2
from dimos.spec.utils import spec_structural_compliance
bp._verify_no_name_conflicts()
atoms = {a.module:a for a in bp._active_blueprints}
assert VoxelGridMapper not in atoms
assert atoms[NXLoopShadowMapper].kwargs['publish_navigation'] is True
assert atoms[SpatialMemory].kwargs['world_frame_id'] == 'map'
assert atoms[OdomTFRelay].kwargs['world_frame_id'] == 'map'
assert atoms[NxVisualGoalModule].kwargs['world_frame_id'] == 'map'
assert atoms[NXClosedLoopNavigationSkillContainer].kwargs['goal_frame_id'] == 'map'
assert atoms[NXClosedLoopWebModule].kwargs['goal_frame_id'] == 'map'
for module, old, new in [
    (OdomPointCloudTransformer, 'odom', 'nx_raw_odom'),
    (OdomPointCloudTransformer, 'world_lidar', 'nx_raw_registered_lidar'),
    (NXLoopShadowMapper, 'odom', 'nx_raw_odom'),
    (NXLoopShadowMapper, 'lidar', 'nx_raw_registered_lidar'),
    (NXLoopShadowMapper, 'navigation_odom', 'odom'),
    (NXLoopShadowMapper, 'navigation_lidar', 'lidar'),
    (NXLoopShadowMapper, 'shadow_global_map', 'global_map'),
]:
    assert bp.remapping_map[module, old] == new
assert bp.transport_map['odom', PoseStamped].topic.topic == '/nx_corrected_odom'
assert bp.transport_map['lidar', PointCloud2].topic.topic == '/nx_corrected_lidar'
for atom in atoms.values():
    for ref in atom.module_refs:
        candidates = [other.module for other in atoms.values() if other.module is not atom.module and spec_structural_compliance(other.module, ref.spec)]
        assert len(candidates) == 1, (atom.module, ref, candidates)
'''
    subprocess.run([sys.executable, "-c", script], env=env, check=True)
    env["DIMOS_NX_SCENE_MAP"] = "legacy.npz"
    result = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True)
    assert result.returncode != 0 and "new empty scene" in result.stderr
