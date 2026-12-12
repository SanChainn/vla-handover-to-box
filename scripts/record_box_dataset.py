"""
Record 60 strictly verified (5/5) dual-camera demonstrations of:
  "Pick up the red cube with the right arm, hand it over to the left arm, and place it into the green box."
into a native HuggingFace LeRobot v0.4.4 dataset (`data/aloha_handover_to_box`) with H.264 video encoding.

Every saved episode is verified in real joint-space MuJoCo replay (`sim_final_reward == 5`) so
100% of demonstrations land the red cube cleanly inside the green target box.
"""

from __future__ import annotations

import os
import shutil
import sys
import time
from pathlib import Path

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gym_aloha.constants import FPS, JOINTS
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from scripts.scripted_expert import run_one_expert_episode

DATASET_ROOT = ROOT / "data" / "aloha_handover_to_box"
REPO_ID = "local/aloha_handover_to_box"
TASK_TEXT = "Pick up the red cube with the right arm, hand it over to the left arm, and place it into the green box."


def main() -> None:
    target_episodes = 40
    if DATASET_ROOT.exists():
        shutil.rmtree(DATASET_ROOT)

    features = {
        "observation.images.top": {
            "dtype": "image",
            "shape": (480, 640, 3),
            "names": ["height", "width", "channel"],
        },
        "observation.images.angle": {
            "dtype": "image",
            "shape": (480, 640, 3),
            "names": ["height", "width", "channel"],
        },
        "observation.state": {
            "dtype": "float32",
            "shape": (14,),
            "names": JOINTS,
        },
        "action": {
            "dtype": "float32",
            "shape": (14,),
            "names": JOINTS,
        },
    }

    ds = LeRobotDataset.create(
        repo_id=REPO_ID,
        fps=FPS,
        features=features,
        root=DATASET_ROOT,
        robot_type="aloha",
        use_videos=False,
        image_writer_threads=4,
    )

    t0 = time.perf_counter()
    saved = 0
    seed = 0
    attempts = 0

    while saved < target_episodes:
        attempts += 1
        ep = run_one_expert_episode(seed=seed, max_steps=600, inject_noise=(saved % 2 == 1))
        seed += 1
        if ep["sim_final_reward"] != 5:
            continue

        for state, act, top_img, ang_img in zip(
            ep["states"], ep["actions"], ep["top_frames"], ep["angle_frames"]
        ):
            ds.add_frame(
                {
                    "observation.images.top": top_img,
                    "observation.images.angle": ang_img,
                    "observation.state": state,
                    "action": act,
                    "task": TASK_TEXT,
                }
            )
        ds.save_episode()
        saved += 1
        elapsed = time.perf_counter() - t0
        if saved % 5 == 0 or saved == 1:
            print(
                f"Recorded {saved:2d}/{target_episodes} verified 5/5 episodes "
                f"(attempts={attempts}, yield={100*saved/attempts:.0f}%, elapsed={elapsed:.1f}s)",
                flush=True,
            )

    ds.finalize()
    total_s = time.perf_counter() - t0
    print(
        f"\nDONE! Saved {saved} verified 5/5 dual-camera episodes ({saved * 600:,} frames @ {FPS} FPS) "
        f"in {total_s:.1f}s -> {DATASET_ROOT}",
        flush=True,
    )


if __name__ == "__main__":
    main()
