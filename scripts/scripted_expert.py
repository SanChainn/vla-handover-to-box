"""
Closed-Loop Fingertip-Tracked Scripted Expert for:
  Two-Arm Pick Up -> Mid-Air Handover -> Place Into Green Box (600 steps = 12.0s @ 50 Hz)

Uses live MuJoCo fingertip kinematics (`vx300s_{left,right}/10_*_gripper_finger`) inside the
end-effector mocap IK environment to achieve millimeter-accurate:
  1. Right-arm grasp dead-center on any randomized red cube
  2. Smooth lift & carry to mid-air handover point
  3. Left-arm dead-center orthogonal grasp tracking the exact live cube position
  4. Right-arm release & retraction
  5. Left-arm carry over the green target box (-0.17, 0.52), gentle lower & drop inside box
Then replays exact 14-DoF joint actions in the real joint-space physics simulator to verify 5/5 success.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image, ImageDraw

from env.handover_box_env import (
    CUBE_POSE_HOLDER,
    TARGET_BOX_XY,
    make_ee_sim_env,
    make_sim_env,
    sample_cube_pose,
)


def quat_from_axis_angle(axis: np.ndarray, degrees: float) -> np.ndarray:
    ax = np.asarray(axis, dtype=np.float64)
    ax = ax / np.linalg.norm(ax)
    rad = np.deg2rad(degrees) * 0.5
    return np.array([np.cos(rad), ax[0] * np.sin(rad), ax[1] * np.sin(rad), ax[2] * np.sin(rad)], dtype=np.float64)


def quat_nlerp(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    q0 = np.asarray(q0, dtype=np.float64)
    q1 = np.asarray(q1, dtype=np.float64)
    if np.dot(q0, q1) < 0.0:
        q1 = -q1
    q = (1.0 - alpha) * q0 + alpha * q1
    return q / np.linalg.norm(q)


def get_finger_mid(physics, side: str) -> np.ndarray:
    g1 = physics.named.data.geom_xpos[f"vx300s_{side}/10_left_gripper_finger"]
    g2 = physics.named.data.geom_xpos[f"vx300s_{side}/10_right_gripper_finger"]
    return 0.5 * (g1 + g2)


def _interp(traj: list[dict], t: int) -> tuple[np.ndarray, np.ndarray, float]:
    for idx in range(len(traj) - 1):
        w0, w1 = traj[idx], traj[idx + 1]
        if w0["t"] <= t <= w1["t"]:
            span = max(1, w1["t"] - w0["t"])
            alpha = (t - w0["t"]) / float(span)
            xyz = (1.0 - alpha) * w0["xyz"] + alpha * w1["xyz"]
            quat = quat_nlerp(w0["quat"], w1["quat"], alpha)
            grip = (1.0 - alpha) * w0["gripper"] + alpha * w1["gripper"]
            return xyz, quat, grip
    last = traj[-1]
    return last["xyz"], last["quat"], last["gripper"]


def run_one_expert_episode(seed: int, max_steps: int = 600, inject_noise: bool = False) -> dict:
    """Plan via closed-loop fingertip mocap IK, then verify by real joint-space replay."""
    rng = np.random.default_rng(seed)
    cube_pose = sample_cube_pose(seed=seed)
    CUBE_POSE_HOLDER[0] = cube_pose

    ee_env = make_ee_sim_env()
    ts = ee_env.reset()
    p = ee_env.physics

    q_id = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    q_right_pick = quat_from_axis_angle([0, 1, 0], +60.0)
    q_left_meet = quat_from_axis_angle([1, 0, 0], 90.0)

    meet_xyz = np.array([0.00, 0.50, 0.24], dtype=np.float64)
    bx, by = float(TARGET_BOX_XY[0]), float(TARGET_BOX_XY[1])
    cube_rest = np.array([cube_pose[0], cube_pose[1], 0.020], dtype=np.float64)

    init_l_finger = get_finger_mid(p, "left").copy()
    init_r_finger = get_finger_mid(p, "right").copy()

    # Desired FINGERTIP trajectories (in world coordinates!)
    right_finger_traj = [
        {"t": 0, "xyz": init_r_finger, "quat": q_id, "gripper": 1.0},
        # Hover directly above resting cube
        {"t": 80, "xyz": cube_rest + np.array([0.0, 0.0, 0.10]), "quat": q_right_pick, "gripper": 1.0},
        # Descend dead-center onto cube
        {"t": 135, "xyz": cube_rest + np.array([0.0, 0.0, 0.003]), "quat": q_right_pick, "gripper": 1.0},
        # Close right gripper firmly onto cube
        {"t": 175, "xyz": cube_rest + np.array([0.0, 0.0, 0.003]), "quat": q_right_pick, "gripper": 0.0},
        # Lift straight up briefly before sweeping to handover point
        {"t": 205, "xyz": cube_rest + np.array([0.0, 0.0, 0.14]), "quat": q_right_pick, "gripper": 0.0},
        # Carry cube to mid-air handover point
        {"t": 255, "xyz": meet_xyz, "quat": q_right_pick, "gripper": 0.0},
        # Hold steady while left arm grasps cube
        {"t": 340, "xyz": meet_xyz, "quat": q_right_pick, "gripper": 0.0},
        # Open right gripper to hand over cube
        {"t": 370, "xyz": meet_xyz, "quat": q_right_pick, "gripper": 1.0},
        # Retract right arm upward and away cleanly
        {"t": 440, "xyz": np.array([0.22, 0.50, 0.30]), "quat": q_id, "gripper": 1.0},
        {"t": 600, "xyz": np.array([0.22, 0.50, 0.30]), "quat": q_id, "gripper": 1.0},
    ]

    # Left fingertip trajectory (handover waypoint dynamically snaps to live cube pose at t=260!)
    left_finger_traj = [
        {"t": 0, "xyz": init_l_finger, "quat": q_id, "gripper": 1.0},
        {"t": 120, "xyz": meet_xyz + np.array([-0.10, 0.0, 0.0]), "quat": q_left_meet, "gripper": 1.0},
        {"t": 255, "xyz": meet_xyz + np.array([-0.10, 0.0, 0.0]), "quat": q_left_meet, "gripper": 1.0},
        # Approach live cube center
        {"t": 305, "xyz": meet_xyz.copy(), "quat": q_left_meet, "gripper": 1.0},
        # Close left gripper firmly onto cube
        {"t": 340, "xyz": meet_xyz.copy(), "quat": q_left_meet, "gripper": 0.0},
        # Hold steady while right gripper opens and backs off
        {"t": 390, "xyz": meet_xyz.copy(), "quat": q_left_meet, "gripper": 0.0},
        # Carry cube high over green target box
        {"t": 465, "xyz": np.array([bx, by, 0.21]), "quat": q_left_meet, "gripper": 0.0},
        # Lower gently into open center of green target box
        {"t": 515, "xyz": np.array([bx, by, 0.085]), "quat": q_left_meet, "gripper": 0.0},
        # Open left gripper to drop cube inside green box
        {"t": 545, "xyz": np.array([bx, by, 0.085]), "quat": q_left_meet, "gripper": 1.0},
        # Retract left arm cleanly upward
        {"t": 585, "xyz": np.array([bx, by, 0.24]), "quat": q_left_meet, "gripper": 1.0},
        {"t": 600, "xyz": np.array([bx, by, 0.24]), "quat": q_left_meet, "gripper": 1.0},
    ]

    cur_mocap_l = p.data.mocap_pos[0].copy()
    cur_mocap_r = p.data.mocap_pos[1].copy()
    ee_rewards = []
    joint_actions = []

    for t in range(max_steps):
        # At t=255, lock left handover target onto the exact live mid-air cube position!
        if t == 255:
            live_cube = p.data.qpos[16:19].copy()
            for idx in (3, 4, 5):
                left_finger_traj[idx]["xyz"] = live_cube + np.array([-0.005, 0.0, 0.0])

        # At t=390 (handover complete), measure exact cube-to-finger offset and rotate left
        # gripper back to horizontal fingers (q_id) so opening fingers sideways drops cube cleanly!
        if t == 390:
            cube_in_hand = p.data.qpos[16:19].copy() - get_finger_mid(p, "left")
            dx, dy = float(np.clip(cube_in_hand[0], -0.04, 0.04)), float(np.clip(cube_in_hand[1], -0.04, 0.04))
            left_finger_traj[6]["xyz"] = np.array([bx - dx, by - dy, 0.20])
            left_finger_traj[6]["quat"] = q_id
            left_finger_traj[7]["xyz"] = np.array([bx - dx, by - dy, 0.095])
            left_finger_traj[7]["quat"] = q_id
            left_finger_traj[8]["xyz"] = np.array([bx - dx, by - dy, 0.095])
            left_finger_traj[8]["quat"] = q_id
            left_finger_traj[9]["xyz"] = np.array([bx - dx, by - dy, 0.24])
            left_finger_traj[9]["quat"] = q_id
            left_finger_traj[10]["xyz"] = np.array([bx - dx, by - dy, 0.24])
            left_finger_traj[10]["quat"] = q_id

        tgt_l_xyz, tgt_l_quat, tgt_l_grip = _interp(left_finger_traj, t)
        tgt_r_xyz, tgt_r_quat, tgt_r_grip = _interp(right_finger_traj, t)

        if inject_noise:
            tgt_l_xyz = tgt_l_xyz + rng.uniform(-0.0015, 0.0015, size=3)
            tgt_r_xyz = tgt_r_xyz + rng.uniform(-0.0015, 0.0015, size=3)

        # Closed-loop fingertip proportional feedback -> exact mocap positioning
        err_l = tgt_l_xyz - get_finger_mid(p, "left")
        err_r = tgt_r_xyz - get_finger_mid(p, "right")
        cur_mocap_l = cur_mocap_l + np.clip(0.45 * err_l, -0.025, 0.025)
        cur_mocap_r = cur_mocap_r + np.clip(0.45 * err_r, -0.025, 0.025)

        ee_act = np.concatenate([cur_mocap_l, tgt_l_quat, [tgt_l_grip], cur_mocap_r, tgt_r_quat, [tgt_r_grip]])
        ts = ee_env.step(ee_act)
        ee_rewards.append(int(ts.reward or 0))

        qpos = ts.observation["qpos"].copy()
        qpos[6] = tgt_l_grip
        qpos[13] = tgt_r_grip
        joint_actions.append(qpos)

    # Phase 2: Exact joint-space physics replay (guarantees 100% realistic robot dynamics)
    CUBE_POSE_HOLDER[0] = cube_pose
    sim_env = make_sim_env()
    ts_sim = sim_env.reset()
    states = []
    actions = []
    top_frames = []
    angle_frames = []
    sim_rewards = []

    for act in joint_actions:
        states.append(ts_sim.observation["qpos"].astype(np.float32).copy())
        top_frames.append(ts_sim.observation["images"]["top"].copy())
        angle_frames.append(ts_sim.observation["images"]["angle"].copy())
        actions.append(act.astype(np.float32).copy())
        ts_sim = sim_env.step(act)
        sim_rewards.append(int(ts_sim.reward or 0))

    return {
        "seed": seed,
        "cube_pose": cube_pose,
        "ee_max_reward": max(ee_rewards),
        "ee_final_reward": ee_rewards[-1],
        "sim_max_reward": max(sim_rewards),
        "sim_final_reward": sim_rewards[-1],
        "states": states,
        "actions": actions,
        "top_frames": top_frames,
        "angle_frames": angle_frames,
        "sim_rewards": sim_rewards,
    }


def main() -> None:
    successes = 0
    montage_ep = None
    for seed in range(5):
        ep = run_one_expert_episode(seed=seed)
        ok = ep["sim_final_reward"] == 5
        successes += int(ok)
        print(
            f"[Seed {seed}] cube=({ep['cube_pose'][0]:.3f}, {ep['cube_pose'][1]:.3f}) | "
            f"EE max={ep['ee_max_reward']}/5 (final={ep['ee_final_reward']}) | "
            f"Joint-Replay max={ep['sim_max_reward']}/5 (final={ep['sim_final_reward']}) "
            f"-> {'SUCCESS' if ok else 'FAIL'}",
            flush=True,
        )
        if montage_ep is None or ok:
            montage_ep = ep

    print(f"\nScripted Expert Joint-Replay Verification: {successes}/5 ({100*successes/5:.0f}%)")

    if montage_ep is not None:
        picks = [160, 320, 480, 590]
        titles = [
            "1. Right Grasp (t=3.2s)",
            "2. Mid-Air Handover (t=6.4s)",
            "3. Carry Over Green Box (t=9.6s)",
            "4. Placed Inside Box (t=11.8s)",
        ]
        w, h = 320, 240
        canvas = Image.new("RGB", (w * 4, h * 2 + 28), (15, 20, 28))
        draw = ImageDraw.Draw(canvas)
        for col, (idx, ttl) in enumerate(zip(picks, titles)):
            draw.text((col * w + 8, 7), f"{ttl} [R={montage_ep['sim_rewards'][idx]}/5]", fill=(255, 255, 255))
            t_img = Image.fromarray(montage_ep["top_frames"][idx]).resize((w, h), Image.Resampling.BILINEAR)
            a_img = Image.fromarray(montage_ep["angle_frames"][idx]).resize((w, h), Image.Resampling.BILINEAR)
            canvas.paste(t_img, (col * w, 28))
            canvas.paste(a_img, (col * w, 28 + h))
        out = ROOT / "assets" / "handover_box_expert_check.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(out)
        print(f"Saved visual montage: {out}")


if __name__ == "__main__":
    main()
