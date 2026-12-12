"""
Custom MuJoCo ALOHA Bimanual Environment: Pick Up -> Mid-Air Handover -> Place Into Green Box.

Provides:
- `make_ee_sim_env()`: End-effector mocap IK environment for scripted expert demonstration generation.
- `make_sim_env()`: Joint-space position-controlled environment for realistic replay, VLA training & eval.

5-Stage Reward:
  0: No task progress
  1: Right gripper touches red cube
  2: Right gripper lifts red cube off table
  3: Left gripper touches red cube (handover contact)
  4: Left gripper holds red cube off table (handover complete)
  5: Red cube settled cleanly inside the green target box (x=-0.17, y=0.52) after release (SUCCESS)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from dm_control import mujoco
from dm_control.rl import control

from gym_aloha.constants import DT, START_ARM_POSE
from gym_aloha.tasks.sim import BimanualViperXTask
from gym_aloha.tasks.sim_end_effector import BimanualViperXEndEffectorTask

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
XML_JOINT = str(ASSETS_DIR / "bimanual_viperx_handover_box.xml")
XML_EE = str(ASSETS_DIR / "bimanual_viperx_end_effector_handover_box.xml")

TARGET_BOX_XY = np.array([-0.17, 0.52], dtype=np.float64)
TARGET_BOX_HALF_INNER = 0.071  # Inner half-width of green box (walls at +-0.075)

CUBE_POSE_HOLDER = [None]


def sample_cube_pose(seed: int | None = None) -> np.ndarray:
    """Sample a randomized red cube pose on the right side of the workspace."""
    rng = np.random.RandomState(seed)
    x = rng.uniform(0.06, 0.20)
    y = rng.uniform(0.43, 0.57)
    z = 0.05
    return np.array([x, y, z, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)


def compute_handover_box_reward(physics) -> int:
    """Compute staged reward (0..5) where 5 = red cube cleanly placed inside green target box."""
    contact_pairs = set()
    for i in range(physics.data.ncon):
        g1 = physics.model.id2name(physics.data.contact[i].geom1, "geom")
        g2 = physics.model.id2name(physics.data.contact[i].geom2, "geom")
        contact_pairs.add((g1, g2))
        contact_pairs.add((g2, g1))

    touch_right = (
        ("red_box", "vx300s_right/10_right_gripper_finger") in contact_pairs
        or ("red_box", "vx300s_right/10_left_gripper_finger") in contact_pairs
    )
    touch_left = (
        ("red_box", "vx300s_left/10_left_gripper_finger") in contact_pairs
        or ("red_box", "vx300s_left/10_right_gripper_finger") in contact_pairs
    )
    touch_table = ("red_box", "table") in contact_pairs
    touch_box_floor = ("red_box", "target_box_floor") in contact_pairs

    cube_pos = physics.data.qpos[16:19]
    in_box_xy = (
        abs(float(cube_pos[0]) - float(TARGET_BOX_XY[0])) < TARGET_BOX_HALF_INNER
        and abs(float(cube_pos[1]) - float(TARGET_BOX_XY[1])) < TARGET_BOX_HALF_INNER
    )
    in_box_z = 0.005 <= float(cube_pos[2]) <= 0.065

    # Stage 5: Red cube settled inside the green box and released by both grippers
    if in_box_xy and in_box_z and touch_box_floor and (not touch_left) and (not touch_right):
        return 5

    reward = 0
    if touch_right:
        reward = 1
    if touch_right and not touch_table:
        reward = 2
    if touch_left:
        reward = 3
    if touch_left and not touch_table:
        reward = 4
    return reward


class HandoverToBoxJointTask(BimanualViperXTask):
    def __init__(self, random=None):
        super().__init__(random=random)
        self.max_reward = 5

    def initialize_episode(self, physics):
        with physics.reset_context():
            physics.named.data.qpos[:16] = START_ARM_POSE
            np.copyto(physics.data.ctrl, START_ARM_POSE)
            assert CUBE_POSE_HOLDER[0] is not None, "Set CUBE_POSE_HOLDER[0] before reset()"
            physics.named.data.qpos[16:23] = CUBE_POSE_HOLDER[0]
        super().initialize_episode(physics)

    @staticmethod
    def get_env_state(physics):
        return physics.data.qpos.copy()[16:23]

    def get_reward(self, physics):
        return compute_handover_box_reward(physics)


class HandoverToBoxEndEffectorTask(BimanualViperXEndEffectorTask):
    def __init__(self, random=None):
        super().__init__(random=random)
        self.max_reward = 5

    def initialize_episode(self, physics):
        self.initialize_robots(physics)
        cube_pose = CUBE_POSE_HOLDER[0] if CUBE_POSE_HOLDER[0] is not None else sample_cube_pose()
        physics.named.data.qpos[16:23] = cube_pose
        super().initialize_episode(physics)

    @staticmethod
    def get_env_state(physics):
        return physics.data.qpos.copy()[16:23]

    def get_reward(self, physics):
        return compute_handover_box_reward(physics)


def make_sim_env() -> control.Environment:
    physics = mujoco.Physics.from_xml_path(XML_JOINT)
    task = HandoverToBoxJointTask(random=False)
    return control.Environment(
        physics, task, time_limit=20, control_timestep=DT, n_sub_steps=None, flat_observation=False
    )


def make_ee_sim_env() -> control.Environment:
    physics = mujoco.Physics.from_xml_path(XML_EE)
    task = HandoverToBoxEndEffectorTask(random=False)
    return control.Environment(
        physics, task, time_limit=20, control_timestep=DT, n_sub_steps=None, flat_observation=False
    )
