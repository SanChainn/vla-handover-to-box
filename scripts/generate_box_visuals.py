"""
Generate GitHub-ready visuals for `vla_handover_to_box`:
1. assets/fig1_handover_box_results.png  - 300-DPI 2-panel convergence + evaluation summary
2. assets/demo_handover_box_preview.gif  - Compact inline dual-view animated GIF for GitHub README
"""

from __future__ import annotations

import json
from pathlib import Path

import av
import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
ASSETS = ROOT / "assets"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    }
)


def make_results_figure() -> None:
    df = pd.read_csv(RES / "train_log_smolvla_handover_box.csv")
    eval_data = json.loads((RES / "eval_smolvla_handover_box.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.5), dpi=300)

    # Panel A: Training Loss Convergence
    axes[0].plot(df["step"], df["loss"], color="#1f4e79", lw=2.3, label="Dual-Camera SmolVLA (450M)")
    axes[0].set_title("Dual-Camera SmolVLA Training Loss (RTX 4090)", fontweight="bold", pad=10)
    axes[0].set_xlabel("Optimization Step (batch_size=32, 50% Visual DR + 12 Paraphrases)")
    axes[0].set_ylabel("Flow-Matching Loss")
    axes[0].annotate(
        f"Final: {df['loss'].iloc[-1]:.3f}",
        xy=(df["step"].iloc[-1], df["loss"].iloc[-1]),
        xytext=(2950, 0.28),
        arrowprops={"arrowstyle": "->", "color": "#1f4e79", "lw": 1.3},
        fontsize=9,
        fontweight="bold",
        color="#1f4e79",
    )
    axes[0].legend(frameon=False, loc="upper right")

    # Panel B: Live Evaluation Success Rate & Mean Stage
    lbl_map = {
        "clean_canonical": "Clean\nCanonical\n(S=10)",
        "held_out_paraphrase": "Held-Out\nParaphrase\n(Unseen)",
        "low_light_0.60x": "Low-Light\nDim Room\n(0.60x)",
        "clean_fast_5steps": "Fast 5-Step\nDenoising\n(224 Hz)",
    }
    x = np.arange(len(eval_data))
    succ = [r["success_rate_pct"] for r in eval_data]
    stages = [r["mean_max_reward"] for r in eval_data]
    colors = ["#1f4e79", "#2e75b6", "#1d7a46", "#c55a11"]

    bars = axes[1].bar(x, succ, width=0.52, color=colors, alpha=0.92)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([lbl_map.get(r["condition"], r["condition"]) for r in eval_data], fontsize=8.8)
    axes[1].set_ylabel("Placed Inside Green Box Rate (%)")
    axes[1].set_ylim(0, 114)
    axes[1].set_title("Live Evaluation Across 80 Unseen MuJoCo Episodes (n=20 each)", fontweight="bold", pad=10)
    for bar, stg in zip(bars, stages):
        h = bar.get_height()
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            h + 2.2,
            f"{h:.0f}%\n({stg:.2f}/5)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    fig.tight_layout(w_pad=3.0)
    out = ASSETS / "fig1_handover_box_results.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def make_preview_gif() -> None:
    mp4_path = ASSETS / "handover_to_box_vla_demo.mp4"
    gif_path = ASSETS / "demo_handover_box_preview.gif"
    container = av.open(str(mp4_path))
    frames = []
    # Extract Episode 1 (first 325 frames @ 25 FPS = 13.0s) sampled every 3rd frame -> ~108 frames @ 9 FPS
    for i, frame in enumerate(container.decode(video=0)):
        if i >= 325:
            break
        if i % 3 == 0:
            im = frame.to_image().resize((640, 278), Image.Resampling.BILINEAR)
            frames.append(np.asarray(im))
    container.close()
    imageio.mimsave(str(gif_path), frames, fps=9, loop=0)
    mb = gif_path.stat().st_size / (1024 * 1024)
    print(f"Saved {gif_path} ({len(frames)} frames, {mb:.2f} MB)")


if __name__ == "__main__":
    make_results_figure()
    make_preview_gif()
