"""
Live MuJoCo Evaluation & Longer HD Dual-View Showcase Video Renderer for:
  Two-Arm Pick Up -> Mid-Air Handover -> Place Into Green Box (`SmolVLA-Box`)

Evaluates 20 unseen random cube poses (seeds 2000..2019, 600 steps = 12s each) across:
  1. Clean Canonical Prompt
  2. Strictly Held-Out Unseen Paraphrase ("Grasp the red block with the right gripper, ...")
  3. Low-Light Illumination (0.60x brightness)
  4. Fast 5-Step Flow-Matching Denoising (clean)

Exports a ~45-60s HD Dual-View (Overhead Top + 3D Angled View side-by-side) MP4 showcase
video (`assets/handover_to_box_vla_demo.mp4`) plus a clean 300-DPI results figure.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import av
import numpy as np
import torch
from PIL import Image, ImageDraw

import lerobot.policies.smolvla.configuration_smolvla  # noqa: F401
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import get_policy_class, make_pre_post_processors

from env.handover_box_env import CUBE_POSE_HOLDER, make_sim_env, sample_cube_pose

CKPT_DIR = str(ROOT / "outputs/train/smolvla_handover_box/checkpoints/004000/pretrained_model")
RESULTS_DIR = ROOT / "results"
ASSETS_DIR = ROOT / "assets"

CANONICAL_PROMPT = (
    "Pick up the red cube with the right arm, hand it over to the left arm, and place it into the green box."
)
HELD_OUT_PROMPT = (
    "Grasp the red block with the right gripper, transfer it to the left gripper, and drop it inside the green container."
)


def load_smolvla(ckpt_dir: str, num_steps: int = 10):
    cfg = PreTrainedConfig.from_pretrained(ckpt_dir)
    cfg.device = "cuda"
    cfg.num_steps = int(num_steps)
    policy_cls = get_policy_class(cfg.type)
    policy = policy_cls.from_pretrained(ckpt_dir, config=cfg).to("cuda").eval()
    prep, post = make_pre_post_processors(
        policy_cfg=cfg,
        pretrained_path=ckpt_dir,
        preprocessor_overrides={
            "device_processor": {"device": "cuda"},
            "rename_observations_processor": {"rename_map": {}},
        },
    )
    return policy, prep, post


def compose_dual_view(top_rgb: np.ndarray, ang_rgb: np.ndarray, title: str, prompt: str, step: int, reward: int, max_r: int) -> np.ndarray:
    w_half, h_img = 480, 360
    bar1, bar2 = 30, 26
    canvas = Image.new("RGB", (w_half * 2, bar1 + bar2 + h_img), (14, 18, 26))
    draw = ImageDraw.Draw(canvas)

    status = "PLACED IN BOX (5/5)" if max_r >= 5 else f"Stage {max_r}/5"
    bg = (26, 102, 54) if max_r >= 5 else (18, 38, 70)
    draw.rectangle([(0, 0), (w_half * 2, bar1)], fill=bg)
    draw.rectangle([(0, bar1), (w_half * 2, bar1 + bar2)], fill=(22, 26, 36))

    draw.text((12, 8), f"{title}  |  t={step * 0.02:4.1f}s / 12.0s  |  Reward: {reward}/5 ({status})", fill=(255, 255, 255))
    short_p = prompt if len(prompt) <= 106 else prompt[:103] + "..."
    draw.text((12, bar1 + 6), f"VLA Prompt: \"{short_p}\"   [Left: Overhead Camera  |  Right: 3D Angled Camera]", fill=(215, 230, 248))

    t_im = Image.fromarray(top_rgb).resize((w_half, h_img), Image.Resampling.BILINEAR)
    a_im = Image.fromarray(ang_rgb).resize((w_half, h_img), Image.Resampling.BILINEAR)
    canvas.paste(t_im, (0, bar1 + bar2))
    canvas.paste(a_im, (w_half, bar1 + bar2))
    draw.line([(w_half, bar1 + bar2), (w_half, bar1 + bar2 + h_img)], fill=(200, 210, 225), width=2)
    return np.asarray(canvas)


def evaluate_condition(
    policy,
    prep,
    post,
    cond_name: str,
    prompt: str,
    brightness: float = 1.0,
    n_episodes: int = 20,
    start_seed: int = 2000,
    max_steps: int = 600,
    record_best_k: int = 0,
) -> tuple[dict, list[list[np.ndarray]]]:
    sim_env = make_sim_env()
    amp_ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    episodes = []
    recorded_clips: list[tuple[int, list[np.ndarray]]] = []

    for ep_idx in range(n_episodes):
        seed = start_seed + ep_idx
        CUBE_POSE_HOLDER[0] = sample_cube_pose(seed=seed)
        policy.reset()
        ts = sim_env.reset()

        max_r = 0
        final_r = 0
        step_ms = []
        ep_frames = []
        capture = record_best_k > 0 and ep_idx < 8

        for step in range(max_steps):
            top_rgb = ts.observation["images"]["top"].copy()
            ang_rgb = ts.observation["images"]["angle"].copy()
            if brightness != 1.0:
                top_rgb = np.clip(top_rgb.astype(np.float32) * brightness, 0, 255).astype(np.uint8)
                ang_rgb = np.clip(ang_rgb.astype(np.float32) * brightness, 0, 255).astype(np.uint8)

            top_t = torch.from_numpy(top_rgb).permute(2, 0, 1).unsqueeze(0).float() / 255.0
            ang_t = torch.from_numpy(ang_rgb).permute(2, 0, 1).unsqueeze(0).float() / 255.0
            state_t = torch.from_numpy(ts.observation["qpos"]).unsqueeze(0).float()

            batch = prep(
                {
                    "observation.images.top": top_t,
                    "observation.images.angle": ang_t,
                    "observation.state": state_t,
                    "task": [prompt],
                }
            )

            t0 = time.perf_counter()
            with torch.inference_mode(), amp_ctx:
                action = policy.select_action(batch)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            step_ms.append((t1 - t0) * 1000.0)

            action_np = post(action).squeeze(0).detach().float().cpu().numpy()
            ts = sim_env.step(action_np)
            r = int(ts.reward or 0)
            final_r = r
            if r > max_r:
                max_r = r

            if capture and (step % 2 == 0):
                ep_frames.append(compose_dual_view(top_rgb, ang_rgb, f"SmolVLA-Box ({cond_name} | Seed {seed})", prompt, step, r, max_r))

        is_success = bool(max_r >= 5)
        episodes.append(
            {
                "episode": ep_idx,
                "seed": seed,
                "max_reward": max_r,
                "final_reward": final_r,
                "success": is_success,
                "mean_step_ms": round(float(np.mean(step_ms)), 3),
            }
        )
        if capture:
            # Add 25 freeze frames (1.0s) at end so viewer clearly sees final red cube inside green box!
            if ep_frames:
                ep_frames.extend([ep_frames[-1]] * 25)
            recorded_clips.append((1 if is_success else 0, ep_frames))

    succ_pct = 100.0 * float(np.mean([e["success"] for e in episodes]))
    mean_max = float(np.mean([e["max_reward"] for e in episodes]))
    mean_ms = float(np.mean([e["mean_step_ms"] for e in episodes]))
    eff_hz = 1000.0 / mean_ms if mean_ms > 0 else 0.0

    summary = {
        "condition": cond_name,
        "prompt": prompt,
        "brightness": brightness,
        "n_episodes": n_episodes,
        "success_rate_pct": round(succ_pct, 2),
        "mean_max_reward": round(mean_max, 3),
        "mean_step_ms": round(mean_ms, 3),
        "effective_hz": round(eff_hz, 2),
        "episodes": episodes,
    }
    print(
        f"[SmolVLA-Box | {cond_name:20s}] placed_in_box={succ_pct:5.1f}% | "
        f"mean_stage={mean_max:.2f}/5.0 | {mean_ms:.2f} ms ({eff_hz:.1f} Hz)",
        flush=True,
    )

    recorded_clips.sort(key=lambda x: x[0], reverse=True)
    selected_clips = [c[1] for c in recorded_clips[:record_best_k]]
    return summary, selected_clips


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    pol10, prep10, post10 = load_smolvla(CKPT_DIR, num_steps=10)
    all_results = []
    showcase_clips: list[list[np.ndarray]] = []

    res_clean, clips_clean = evaluate_condition(
        pol10, prep10, post10, "clean_canonical", CANONICAL_PROMPT, brightness=1.0, n_episodes=20, record_best_k=2
    )
    all_results.append(res_clean)
    showcase_clips.extend(clips_clean)

    res_para, clips_para = evaluate_condition(
        pol10, prep10, post10, "held_out_paraphrase", HELD_OUT_PROMPT, brightness=1.0, n_episodes=20, record_best_k=1
    )
    all_results.append(res_para)
    showcase_clips.extend(clips_para)

    res_low, clips_low = evaluate_condition(
        pol10, prep10, post10, "low_light_0.60x", CANONICAL_PROMPT, brightness=0.60, n_episodes=20, record_best_k=1
    )
    all_results.append(res_low)
    showcase_clips.extend(clips_low)
    del pol10
    torch.cuda.empty_cache()

    pol5, prep5, post5 = load_smolvla(CKPT_DIR, num_steps=5)
    res_s5, _ = evaluate_condition(
        pol5, prep5, post5, "clean_fast_5steps", CANONICAL_PROMPT, brightness=1.0, n_episodes=20, record_best_k=0
    )
    all_results.append(res_s5)
    del pol5
    torch.cuda.empty_cache()

    out_json = RESULTS_DIR / "eval_smolvla_handover_box.json"
    out_json.write_text(json.dumps(all_results, indent=2), encoding="utf-8")

    # Encode longer ~52-second HD Dual-View Showcase MP4 (4 full 12s+1s episodes @ 25 FPS)
    out_mp4 = ASSETS_DIR / "handover_to_box_vla_demo.mp4"
    container = av.open(str(out_mp4), mode="w")
    stream = container.add_stream("libx264", rate=25)
    stream.width = 960
    stream.height = 416
    stream.pix_fmt = "yuv420p"
    stream.options = {"crf": "20", "preset": "medium"}

    total_frames = 0
    for idx_c, clip in enumerate(showcase_clips):
        for f_idx, frame_arr in enumerate(clip):
            if idx_c == 0 and f_idx == len(clip) - 5:
                Image.fromarray(frame_arr).save(ASSETS_DIR / "handover_box_final_frame.png")
            for pkt in stream.encode(av.VideoFrame.from_ndarray(frame_arr, format="rgb24")):
                container.mux(pkt)
            total_frames += 1

    for pkt in stream.encode():
        container.mux(pkt)
    container.close()
    mb = out_mp4.stat().st_size / (1024 * 1024)
    print(f"\nSaved {out_json}")
    print(f"Saved {out_mp4} ({total_frames} frames, {total_frames/25.0:.1f}s @ 25 FPS, {mb:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
