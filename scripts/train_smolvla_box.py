"""
Dual-Camera SmolVLA Fine-Tuning Trainer for:
  Two-Arm Pick Up -> Mid-Air Handover -> Place Into Green Box (`vla_handover_to_box`)

Features:
- Automatically binds SmolVLA (450M) to BOTH `observation.images.top` and `observation.images.angle`
  for true 3D multi-view manipulation depth perception.
- Applies balanced GPU visual domain randomization (50% clean / 50% randomized exposure, noise,
  blur & cutout applied consistently to both cameras) + 12 disjoint training prompt paraphrases
  (strictly holding out the evaluation paraphrase for honest zero-shot verification).
- Windows-safe checkpoint saving + live exact-step CSV metric logger.
"""

from __future__ import annotations

import csv
import logging
import math
import os
import random
import re
import sys
from pathlib import Path

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from torchvision.io import decode_image

import lerobot.scripts.lerobot_train as lt
import lerobot.utils.train_utils as tu

CANONICAL_PROMPT = (
    "Pick up the red cube with the right arm, hand it over to the left arm, and place it into the green box."
)

# Strictly disjoint from the held-out evaluation paraphrase:
#   "Grasp the red block with the right gripper, transfer it to the left gripper, and drop it inside the green container."
TRAIN_PARAPHRASES = [
    "Use the right arm to pick up the red cube, pass it to the left arm, and put it in the green box.",
    "Lift the red cube with the right robot arm, hand it to the left arm, and place it inside the green tray.",
    "Take the red cube on the right, move it to the left hand, and set it down in the green box.",
    "Pick the red cube off the table with the right arm, give it to the left arm, and drop it in the green bin.",
    "Grab the small red cube using the right manipulator, hand it off to the left arm, and put it into the green box.",
    "Have the right arm lift the red cube, pass it across to the left arm, and deposit it in the green box.",
    "Use both robot arms to pick up the red cube on the right and place it inside the green box on the left.",
    "Collect the red cube with the right arm, relay it to the left arm, and lower it into the green box.",
    "Pick up the red target cube with the right arm, hand it to the left arm, and release it into the green bin.",
    "Lift the red cube using the right arm, pass it mid-air to the left arm, and put it into the green box.",
    "Acquire the red cube with the right arm, transfer it across to the left arm, and place it in the green box.",
    "Move the right arm to grab the red cube, hand it to the left arm, and set it inside the green box.",
]


def _windows_safe_update_last_checkpoint(checkpoint_dir: Path) -> None:
    (checkpoint_dir.parent / "last_checkpoint.txt").write_text(str(checkpoint_dir.resolve()), encoding="utf-8")
    try:
        last_dir = checkpoint_dir.parent / "last"
        if last_dir.is_symlink():
            last_dir.unlink()
        if not last_dir.exists():
            last_dir.symlink_to(checkpoint_dir.relative_to(checkpoint_dir.parent))
    except OSError:
        pass


class _CSVMetricHandler(logging.Handler):
    _PATTERN = re.compile(
        r"step:(?P<step>[0-9.KkMm]+)\s+smpl:(?P<smpl>[0-9.KkMm]+)\s+ep:(?P<ep>[0-9.KkMm]+)\s+"
        r"epch:(?P<epch>[0-9.]+)\s+loss:(?P<loss>[0-9.eE+-]+)\s+grdn:(?P<grdn>[0-9.eE+-]+)\s+"
        r"lr:(?P<lr>[0-9.eE+-]+)\s+updt_s:(?P<updt_s>[0-9.]+)\s+data_s:(?P<data_s>[0-9.]+)"
    )

    def __init__(self, csv_path: Path, log_freq: int = 50, batch_size: int = 32):
        super().__init__()
        self.log_freq = log_freq
        self.batch_size = batch_size
        self._row_idx = 0
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(csv_path, "w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(["step", "samples", "epoch", "loss", "grad_norm", "lr", "updt_s", "data_s"])
        self._file.flush()

    def emit(self, record: logging.LogRecord) -> None:
        m = self._PATTERN.search(record.getMessage())
        if m:
            self._row_idx += 1
            step = self._row_idx * self.log_freq
            self._writer.writerow(
                [
                    step,
                    step * self.batch_size,
                    float(m.group("epch")),
                    float(m.group("loss")),
                    float(m.group("grdn")),
                    float(m.group("lr")),
                    float(m.group("updt_s")),
                    float(m.group("data_s")),
                ]
            )
            self._file.flush()

    def close(self) -> None:
        try:
            self._file.close()
        finally:
            super().close()


def augment_dual_cam_gpu(top: torch.Tensor, angle: torch.Tensor, clean_prob: float = 0.50):
    """Apply consistent per-sample GPU domain randomization across both camera views (4D or 5D)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    orig_shape = top.shape
    if top.ndim == 5:
        b0, t0, c, h, w = top.shape
        xt = top.reshape(b0 * t0, c, h, w).to(device=device, dtype=torch.float32, non_blocking=True).clone()
        xa = angle.reshape(b0 * t0, c, h, w).to(device=device, dtype=torch.float32, non_blocking=True).clone()
    elif top.ndim == 4:
        xt = top.to(device=device, dtype=torch.float32, non_blocking=True).clone()
        xa = angle.to(device=device, dtype=torch.float32, non_blocking=True).clone()
    else:
        return top, angle
    b, _, h, w = xt.shape

    for i in range(b):
        if random.random() < clean_prob:
            continue
        st, sa = xt[i : i + 1], xa[i : i + 1]
        applied = False

        if random.random() < 0.50:
            scale = random.uniform(0.55, 1.55)
            st = torch.clamp(st * scale, 0.0, 1.0)
            sa = torch.clamp(sa * scale, 0.0, 1.0)
            applied = True

        if random.random() < 0.35:
            k = random.choice((3, 5, 7))
            pad = k // 2
            st = F.avg_pool2d(F.pad(st, (pad, pad, 0, 0), mode="replicate"), (1, k), stride=1)
            sa = F.avg_pool2d(F.pad(sa, (pad, pad, 0, 0), mode="replicate"), (1, k), stride=1)
            applied = True

        if random.random() < 0.35:
            sigma = random.uniform(0.01, 0.045)
            st = torch.clamp(st + torch.randn_like(st) * sigma, 0.0, 1.0)
            sa = torch.clamp(sa + torch.randn_like(sa) * sigma, 0.0, 1.0)
            applied = True

        if random.random() < 0.35 or not applied:
            # Small random cutout on one of the two views (teaches multi-view redundancy!)
            area_frac = random.uniform(0.015, 0.045)
            side = math.sqrt(area_frac)
            ph, pw = max(4, int(round(h * side))), max(4, int(round(w * side)))
            y0 = random.randint(int(h * 0.18), max(int(h * 0.18) + 1, int(h * 0.82) - ph))
            x0 = random.randint(int(w * 0.18), max(int(w * 0.18) + 1, int(w * 0.82) - pw))
            if random.random() < 0.5:
                st[:, :, y0 : y0 + ph, x0 : x0 + pw] = 0.0
            else:
                sa[:, :, y0 : y0 + ph, x0 : x0 + pw] = 0.0

        xt[i : i + 1], xa[i : i + 1] = st, sa

    return xt.reshape(orig_shape), xa.reshape(orig_shape)


class _DualCamRobustPreprocessor:
    def __init__(self, base_preprocessor):
        self._base = base_preprocessor
        self._logged = False

    def __call__(self, batch: dict):
        if "task" in batch and isinstance(batch["task"], list):
            batch["task"] = [
                t if random.random() < 0.40 else random.choice(TRAIN_PARAPHRASES) for t in batch["task"]
            ]
        if "observation.images.top" in batch and "observation.images.angle" in batch:
            t_img, a_img = augment_dual_cam_gpu(
                batch["observation.images.top"], batch["observation.images.angle"], clean_prob=0.50
            )
            batch["observation.images.top"] = t_img
            batch["observation.images.angle"] = a_img
        if not self._logged:
            self._logged = True
            logging.info("Dual-camera Handover-to-Box augmentation active (50%% clean / 50%% DR + 12 paraphrases)")
        return self._base(batch)

    def __getattr__(self, name: str):
        return getattr(self._base, name)


class _RAMCachedBoxDataset(torch.utils.data.Dataset):
    """
    Zero-disk-I/O RAM-resident dataset wrapper for local Parquet LeRobot datasets.
    Loads compressed PNG bytes + states/actions directly into RAM (~1.5 GB) once at startup,
    eliminating random Parquet disk seeks on Windows (~200x faster DataLoader throughput).
    """

    def __init__(self, base_ds, chunk_size: int = 50):
        self._base = base_ds
        self.chunk_size = chunk_size
        data_dir = Path(base_ds.root) / "data"
        parquet_files = sorted(data_dir.rglob("*.parquet"))
        logging.info(f"Preloading {len(parquet_files)} Parquet shard(s) into RAM for fast training...")

        top_bytes: list[bytes] = []
        ang_bytes: list[bytes] = []
        states_list: list[np.ndarray] = []
        actions_list: list[np.ndarray] = []
        ep_list: list[np.ndarray] = []
        frame_list: list[np.ndarray] = []
        ts_list: list[np.ndarray] = []

        for pf in parquet_files:
            tbl = pq.read_table(
                pf,
                columns=[
                    "observation.images.top",
                    "observation.images.angle",
                    "observation.state",
                    "action",
                    "episode_index",
                    "frame_index",
                    "timestamp",
                ],
            )
            for item in tbl["observation.images.top"].to_pylist():
                top_bytes.append(item["bytes"] if isinstance(item, dict) else item)
            for item in tbl["observation.images.angle"].to_pylist():
                ang_bytes.append(item["bytes"] if isinstance(item, dict) else item)
            states_list.append(np.asarray(tbl["observation.state"].to_pylist(), dtype=np.float32))
            actions_list.append(np.asarray(tbl["action"].to_pylist(), dtype=np.float32))
            ep_list.append(np.asarray(tbl["episode_index"].to_pylist(), dtype=np.int64))
            frame_list.append(np.asarray(tbl["frame_index"].to_pylist(), dtype=np.int64))
            ts_list.append(np.asarray(tbl["timestamp"].to_pylist(), dtype=np.float32))

        self.top_bytes = top_bytes
        self.ang_bytes = ang_bytes
        self.states = torch.from_numpy(np.concatenate(states_list, axis=0))
        self.actions = torch.from_numpy(np.concatenate(actions_list, axis=0))
        self.ep_idx = np.concatenate(ep_list, axis=0)
        self.frame_idx = np.concatenate(frame_list, axis=0)
        self.timestamps = np.concatenate(ts_list, axis=0)

        # Compute per-episode end boundaries for exact action-chunk slicing & padding
        self.ep_end = np.zeros_like(self.ep_idx)
        n = len(self.ep_idx)
        start = 0
        while start < n:
            e = self.ep_idx[start]
            end = start
            while end < n and self.ep_idx[end] == e:
                end += 1
            self.ep_end[start:end] = end
            start = end

        logging.info(f"Preloaded {n:,} dual-camera frames into RAM cleanly!")

    def __len__(self) -> int:
        return len(self.top_bytes)

    def __getitem__(self, idx: int) -> dict:
        t_buf = torch.from_numpy(np.frombuffer(self.top_bytes[idx], dtype=np.uint8).copy())
        a_buf = torch.from_numpy(np.frombuffer(self.ang_bytes[idx], dtype=np.uint8).copy())
        top_t = decode_image(t_buf).float() / 255.0
        ang_t = decode_image(a_buf).float() / 255.0

        end = int(self.ep_end[idx])
        avail = min(self.chunk_size, end - idx)
        act_chunk = torch.empty((self.chunk_size, 14), dtype=torch.float32)
        act_chunk[:avail] = self.actions[idx : idx + avail]
        is_pad = torch.zeros(self.chunk_size, dtype=torch.bool)
        if avail < self.chunk_size:
            act_chunk[avail:] = self.actions[end - 1]
            is_pad[avail:] = True

        return {
            "observation.images.top": top_t,
            "observation.images.angle": ang_t,
            "observation.state": self.states[idx],
            "action": act_chunk,
            "action_is_pad": is_pad,
            "timestamp": torch.tensor(self.timestamps[idx], dtype=torch.float32),
            "frame_index": torch.tensor(self.frame_idx[idx], dtype=torch.int64),
            "episode_index": torch.tensor(self.ep_idx[idx], dtype=torch.int64),
            "index": torch.tensor(idx, dtype=torch.int64),
            "task_index": torch.tensor(0, dtype=torch.int64),
            "task": CANONICAL_PROMPT,
        }

    def __getattr__(self, name: str):
        return getattr(self._base, name)


def main() -> None:
    tu.update_last_checkpoint = _windows_safe_update_last_checkpoint
    lt.update_last_checkpoint = _windows_safe_update_last_checkpoint

    orig_make_ds = lt.make_dataset

    def _wrapped_make_ds(cfg):
        base_ds = orig_make_ds(cfg)
        return _RAMCachedBoxDataset(base_ds, chunk_size=int(getattr(cfg.policy, "chunk_size", 50)))

    lt.make_dataset = _wrapped_make_ds

    orig_make = lt.make_pre_post_processors

    def _wrapped_make(*args, **kwargs):
        prep, post = orig_make(*args, **kwargs)
        return _DualCamRobustPreprocessor(prep), post

    lt.make_pre_post_processors = _wrapped_make

    job_name = "smolvla_handover_box"
    log_freq = 50
    batch_size = 32
    for arg in sys.argv[1:]:
        if arg.startswith("--job_name="):
            job_name = arg.split("=", 1)[1].strip()
        elif arg.startswith("--log_freq="):
            log_freq = int(arg.split("=", 1)[1].strip())
        elif arg.startswith("--batch_size="):
            batch_size = int(arg.split("=", 1)[1].strip())

    csv_path = ROOT / "results" / f"train_log_{job_name}.csv"
    handler = _CSVMetricHandler(csv_path, log_freq=log_freq, batch_size=batch_size)
    orig_init = lt.init_logging

    def _wrapped_init(*args, **kwargs):
        res = orig_init(*args, **kwargs)
        root = logging.getLogger()
        if handler not in root.handlers:
            root.addHandler(handler)
        return res

    lt.init_logging = _wrapped_init
    logging.getLogger().addHandler(handler)
    try:
        lt.main()
    finally:
        logging.getLogger().removeHandler(handler)
        handler.close()
        print(f"Box training metrics CSV saved to: {csv_path}")


if __name__ == "__main__":
    main()
