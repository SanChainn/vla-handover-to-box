# Dual-Camera SmolVLA: Bimanual Pick Up, Handover, and Box Placement

This project extends the MuJoCo ALOHA bimanual simulator with a custom open-top green target box, generates joint-verified demonstration trajectories with a closed-loop fingertip IK controller, and fine-tunes [SmolVLA](https://huggingface.co/lerobot/smolvla_base) (450M) using both overhead (`top`) and 3D angled (`angle`) cameras.

![Dual-Camera SmolVLA Pick Up, Handover, and Box Placement Demo](assets/demo_handover_box_preview.gif)

*Live evaluation rollout (`top` camera on the left, `angle` camera on the right): the right arm picks up a randomly placed red cube, hands it mid-air to the left arm, and drops it inside the green box (`Stage 5/5`). A full 52-second MP4 covering 4 consecutive episodes is in [`assets/handover_to_box_vla_demo.mp4`](assets/handover_to_box_vla_demo.mp4).*

---

## What Was Built

1. **Custom MuJoCo task (`env/assets/bimanual_viperx_handover_box.xml`, `env/handover_box_env.py`):**
   Added a fixed `15 cm x 15 cm` open-top green bin (floor + 4 collision walls) on the left side of the table (`x = -0.17, y = 0.52`) and a 5-stage reward:
   - `1`: right gripper touches the red cube
   - `2`: right gripper lifts the cube off the table
   - `3`: left gripper makes contact during handover
   - `4`: left gripper holds the cube in the air
   - `5`: cube rests inside the green box floor after both grippers release it

2. **Closed-loop scripted expert & dataset recording (`scripts/scripted_expert.py`, `scripts/record_box_dataset.py`):**
   Using MuJoCo's mocap IK scene, the scripted policy tracks live fingertip positions, snaps the left arm to the real mid-air cube position at handover, and compensates for the in-hand cube offset before opening sideways over the box. Every trajectory is replayed in the real joint-space environment, keeping only `5/5` episodes (40 verified episodes, 24,000 dual-camera frames at 50 Hz, 80% replay yield).

3. **Dual-camera SmolVLA fine-tuning (`scripts/train_smolvla_box.py`):**
   - Uses both `observation.images.top` and `observation.images.angle` so the policy can judge both `(x, y)` alignment and height above the cube and box walls.
   - Preloads the local Parquet image shards into RAM once at startup, cutting data-loading time on Windows from `3.18 s/step` to `0.14 s/step` (~35 min total for 4,000 steps on an RTX 4090, flow-matching loss `1.190 -> 0.025`).
   - Applies GPU image augmentations to 50% of batches (exposure jitter, blur, sensor noise, single-view cutout) and samples from 12 paraphrased training instructions while holding out the test paraphrase.

---

## Evaluation Results

Tested on 20 unseen random cube seeds (`2000..2019`, 600 steps / 12 seconds per episode) per condition:

| Condition | Placed Inside Box (`5/5`) | Mean Max Stage | Amortized Speed (RTX 4090) |
| :--- | :---: | :---: | :---: |
| Clean, canonical prompt (`S = 10`) | **95.0%** (`19/20`) | **4.85 / 5.0** | 133.7 Hz (`7.48 ms/step`) |
| Held-out unseen paraphrase (`S = 10`) | **95.0%** (`19/20`) | **4.95 / 5.0** | 150.4 Hz (`6.65 ms/step`) |
| Low-light (`0.60x` brightness, `S = 10`) | **95.0%** (`19/20`) | **4.95 / 5.0** | 158.5 Hz (`6.31 ms/step`) |
| Clean, fast 5-step denoising (`S = 5`) | **85.0%** (`17/20`) | **4.85 / 5.0** | **224.0 Hz** (`4.46 ms/step`) |

- **Canonical prompt:** `"Pick up the red cube with the right arm, hand it over to the left arm, and place it into the green box."`
- **Held-out test prompt (never seen in training):** `"Grasp the red block with the right gripper, transfer it to the left gripper, and drop it inside the green container."`

![Training Loss and Live Evaluation Results](assets/fig1_handover_box_results.png)

---

## How to Run

### Setup

```bash
conda create -n vla_env python=3.11 -y
conda activate vla_env
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

### Generate Demos, Train, and Evaluate

```bash
# 1. Sanity-check the custom green-box environment and scripted IK expert (5 seeds)
python scripts/scripted_expert.py

# 2. Record 40 joint-verified 5/5 dual-camera episodes (24,000 frames)
python scripts/record_box_dataset.py

# 3. Fine-tune dual-camera SmolVLA (requires local SmolVLA base with empty feature schema)
python scripts/train_smolvla_box.py \
  --policy.path=../vla_robot_benchmark/data/smolvla_base_aloha \
  --dataset.repo_id=local/aloha_handover_to_box \
  --dataset.root=data/aloha_handover_to_box \
  --batch_size=32 --steps=4000 --eval_freq=-1 --save_freq=2000 --log_freq=50 \
  --num_workers=0 --policy.use_amp=true --policy.optimizer_lr=1e-4 \
  --policy.scheduler_warmup_steps=200 --policy.scheduler_decay_steps=4000 \
  --policy.scheduler_decay_lr=2.5e-6 \
  --output_dir=outputs/train/smolvla_handover_box --job_name=smolvla_handover_box \
  --policy.device=cuda --policy.push_to_hub=false --wandb.enable=false --seed=42

# 4. Run 80 unseen evaluation episodes and render the 52s dual-view MP4 + plots
python scripts/eval_and_render_box.py
python scripts/generate_box_visuals.py
```

---

## Author

San Chain Tun ([github.com/SanChainn](https://github.com/SanChainn))  
Ph.D. Candidate, Graduate School of Engineering, University of Miyazaki
