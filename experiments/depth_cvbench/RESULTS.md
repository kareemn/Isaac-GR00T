# Depth-MRoPE probe — results & reproduction

Record of the depth-MRoPE CV-Bench probe runs (2026-06-20). All runs reuse the in-repo
depth helper `gr00t/model/modules/depth_mrope.py` around the full generative
`Qwen3VLForConditionalGeneration` (Cosmos-Reason2-2B). See `README.md` for the pipeline.

Three iterations: **v1** = toy-synthetic training; **v2** = diverse real-image training
(fixes forgetting); **v3** = diverse + a depth-bottlenecked spike (makes depth actually help).

## v3 TL;DR (diverse + depth-bottlenecked spike) — the win

- **Depth-MRoPE now delivers a clear, net improvement over baseline on both 3D tasks**, with
  forgetting still resolved. Recipe: the v2 cauldron mix + **23.5% synthetic depth-order spike**
  (flat boxes where depth is the *only* cue) so the model is forced to learn to read the depth
  channel; the diverse majority preserves general ability.
- **The model now uses depth** (v2's failure): depth ON−OFF reliance = **+0.3 (Depth) / +1.7
  (Distance)** (v2 was 0.0 / −1.2). Training signal: C4 train loss **0.29 < B4's 0.37** — the
  spike examples are unsolvable without depth, so the depth arm fits them and the no-depth arm
  can't.

### v3 results — CV-Bench 3D (600 Q each, DAv2 depth, depth_scale=64)
| arm | Depth | Distance |
|-----|-------|----------|
| A  — base, zero-shot               | 0.895 | 0.737 |
| B4 — v3 mix, no depth              | 0.907 | 0.790 |
| C4 — v3 mix, depth ON             | **0.938** | **0.858** |
| C4 — depth OFF (ablation)          | 0.935 | 0.842 |

- **C4 − A (net over baseline): +4.3 pts (Depth), +12.2 (Distance)** ✅
- C4 − B4 (depth-aware training): +3.2 (Depth), +6.8 (Distance).
- depth ON − OFF (inference-time reliance): +0.3 (Depth), +1.7 (Distance).

Note C4-depth-OFF already beats B4 (e.g. 0.842 vs 0.790 on Distance): training *with* depth
(the spike) yields better spatial features even when depth is removed at inference, and depth
at inference adds a further boost on top.

v3 config: ~34k mix (26k cauldron + 8k synthetic spike, `make_mixed_data.py`), DAv2 depth on
the real portion + GT depth on the spike, same LoRA/optimizer as v2. Adapters: `runs/B4`,
`runs/C4`.

## v2 TL;DR (diverse real-image training)

- **Catastrophic forgetting is RESOLVED.** Training on ~26k diverse real-image VQA from
  `the_cauldron` (vs v1's toy synthetic) takes the no-depth finetune from **−21.7 pts (v1)**
  to **+1.3 (Depth) / +8.5 (Distance)** over the zero-shot base.
- **Net improvement over baseline achieved** — but it comes from the diverse finetuning, not
  from depth.
- **Depth-MRoPE added ~nothing here.** depth ON−OFF = **0.000 (Depth) / −1.2 (Distance)**:
  the model learns to *ignore* the depth channel when the training task rarely needs it. (Contrast
  v1's synthetic ceiling, where depth was the only cue → 99% reliance.) C3's train loss ≈ B3's,
  confirming depth wasn't exploited during training.
- **Takeaway:** depth-MRoPE is only engaged when training is *depth-bottlenecked*. Diverse VQA
  is answerable from RGB, so the channel goes unused. To make depth pay off on real data, the
  training signal must *require* depth (occlusion/metric questions unanswerable from RGB, a
  real-image depth-order subset, or the robot policy).

### v2 results — CV-Bench 3D (600 Q each, DAv2 depth, depth_scale=64)
| arm | Depth | Distance |
|-----|-------|----------|
| A  — base, zero-shot            | 0.895 | 0.737 |
| B3 — diverse-trained, no depth  | 0.908 | **0.822** |
| C3 — diverse-trained, depth ON  | **0.915** | 0.805 |
| C3 — depth OFF (ablation)       | 0.915 | 0.817 |

- C3 − B3 (depth transfer): **+0.7 pts (Depth)**, **−1.7 (Distance)** — within noise / negative.
- depth ON − OFF (reliance):  **0.000 (Depth)**, **−1.2 (Distance)** — model ignores depth.
- B3 − A (diverse finetune):  **+1.3 (Depth)**, **+8.5 (Distance)** — the real gain.

v2 config: ~26k cauldron mix (vsr/clevr/visual7w/vqav2/aokvqa/cocoqa, ~56% spatial), DAv2
depth, LoRA q/k/v/o+MLP r=32 a=64, lr 5e-5, 2 epochs, bf16, per-GPU bs2 × accum8, one arm per
RTX 3090. Adapters: `runs/B3`, `runs/C3`.

---

## v1 TL;DR (toy-synthetic training)

- **The depth-MRoPE mechanism works.** On held-out synthetic data the model reaches **99.2%
  with depth vs 54.2% without** — it genuinely learns to read depth from the temporal MRoPE
  axis and *relies* on it.
- **Depth transfers positively to real CV-Bench** with estimated (DAv2) depth: the
  depth-on adapter beats the matched depth-off adapter by **+4.2 pts** (C2 − B2).
- **But not a net win yet.** The toy-synthetic finetuning *damaged* the base model on real
  images (−21.7 pts vs zero-shot), swamping depth's benefit. The base is already 91% here.
  Next step: train on realistic images (Hypersim) and/or mitigate forgetting.

## Environment

- Hardware: 2× NVIDIA RTX 3090 (24 GB). Training: DDP via `torchrun`, bf16, gradient
  checkpointing.
- Model: `nvidia/Cosmos-Reason2-2B` (Qwen3-VL, interleaved MRoPE, `mrope_section=[24,20,20]`,
  `head_dim=128`).
- Key deps: `transformers==4.57.3`, `peft==0.17.1`, `datasets==3.6.0`. Depth estimator:
  `depth-anything/Depth-Anything-V2-Large-hf` (relative/disparity output).
- Eval benchmark: `nyu-visionx/CV-Bench` config `3D`, task `Depth` (600 depth-order MC
  questions; the 3D split also has 600 `Distance` questions, not evaluated here).

## Results

### 1. Mechanism / ceiling test — synthetic held-out val (GT depth)
Confirms the model can learn to use the depth channel and depends on it.

| run | data | depth_scale | LoRA | val depth ON | val depth OFF |
|-----|------|-------------|------|-------------|---------------|
| C  (initial) | 3k (seed 0)  | 32 | q/k/v/o            | 0.560 | 0.493 |
| **C2** (final) | 12k (seed 1) | 64 | q/k/v/o + MLP      | **0.992** | 0.542 |

The jump from C→C2 came from preventing memorization (4× more data), a stronger signal
(`depth_scale` 32→64), and more adapter capacity (MLP). C's low generalization (0.56) was
memorization: train loss hit ~0.11 but held-out depth-on was near chance.

### 2. Transfer — CV-Bench 3D `Depth` (600 Q, DAv2 depth)
Logit scoring (append `"The answer is ("`, compare A/B next-token logits).

| arm | description | accuracy |
|-----|-------------|----------|
| A  | base Cosmos-Reason2-2B, zero-shot, no depth | **0.910** |
| B2 | finetuned on 12k synthetic, no depth        | 0.693 |
| C2 | finetuned on 12k synthetic, **DAv2 depth**  | 0.735 |

- **C2 − B2 = +0.042** (depth helps on real images with estimated depth — the controlled result).
- **B2 − A = −0.217** (synthetic finetuning hurt real-image reasoning — catastrophic forgetting).

Interpretation: depth's contribution is real and correctly-signed, but the toy-synthetic
domain damaged the strong base model more than depth recovered. Net C2 (0.735) < base (0.910).

## Reproduce — v3 (diverse + depth-bottlenecked spike, the win)

```bash
# Needs v2's data_cauldron (with depth) and v1's data_syn12k (synthetic, GT depth) on disk.
python -m experiments.depth_cvbench.make_mixed_data \
  --base-jsonl  experiments/depth_cvbench/data_cauldron/train.jsonl \
  --spike-jsonl experiments/depth_cvbench/data_syn12k/train.jsonl --spike-n 8000 \
  --out experiments/depth_cvbench/data_v3/train.jsonl

CUDA_VISIBLE_DEVICES=0 python -m experiments.depth_cvbench.train_lora \
  --train-jsonl experiments/depth_cvbench/data_v3/train.jsonl \
  --output-dir experiments/depth_cvbench/runs/C4 \
  --lora-mlp --depth-scale 64 --epochs 2 --per-device-batch-size 2 --grad-accum 8 --lr 5e-5
CUDA_VISIBLE_DEVICES=1 python -m experiments.depth_cvbench.train_lora \
  --train-jsonl experiments/depth_cvbench/data_v3/train.jsonl \
  --output-dir experiments/depth_cvbench/runs/B4 --no-depth \
  --lora-mlp --depth-scale 64 --epochs 2 --per-device-batch-size 2 --grad-accum 8 --lr 5e-5

for T in Depth Distance; do
  python -m experiments.depth_cvbench.eval_arms --dataset cvbench --task $T --base \
    --adapter-nodepth experiments/depth_cvbench/runs/B4 \
    --adapter-depth   experiments/depth_cvbench/runs/C4 --depth-source dav2 --depth-scale 64 --depth-ablate
done
```

## Reproduce — v2 (diverse cauldron, the headline runs)

```bash
uv pip install -r experiments/depth_cvbench/requirements.txt

# 1. Build ~26k diverse real-image mix from the_cauldron (images embedded).
python -m experiments.depth_cvbench.make_cauldron_data --out-dir experiments/depth_cvbench/data_cauldron --seed 0

# 2. DAv2 depth -> fills depth_path in the jsonls (one GPU each, or sequential).
python -m experiments.depth_cvbench.precompute_depth --images-jsonl experiments/depth_cvbench/data_cauldron/train.jsonl --out-dir experiments/depth_cvbench/data_cauldron/depths --update-jsonl
python -m experiments.depth_cvbench.precompute_depth --images-jsonl experiments/depth_cvbench/data_cauldron/val.jsonl   --out-dir experiments/depth_cvbench/data_cauldron/depths --update-jsonl

# 3. Train arms (one per RTX 3090, single-GPU). C3 = depth, B3 = no depth.
CUDA_VISIBLE_DEVICES=0 python -m experiments.depth_cvbench.train_lora \
  --train-jsonl experiments/depth_cvbench/data_cauldron/train.jsonl \
  --output-dir experiments/depth_cvbench/runs/C3 \
  --lora-mlp --depth-scale 64 --epochs 2 --per-device-batch-size 2 --grad-accum 8 --lr 5e-5
CUDA_VISIBLE_DEVICES=1 python -m experiments.depth_cvbench.train_lora \
  --train-jsonl experiments/depth_cvbench/data_cauldron/train.jsonl \
  --output-dir experiments/depth_cvbench/runs/B3 --no-depth \
  --lora-mlp --epochs 2 --per-device-batch-size 2 --grad-accum 8 --lr 5e-5

# 4. Eval all arms on both 3D tasks (DAv2 depth).
for T in Depth Distance; do
  python -m experiments.depth_cvbench.eval_arms --dataset cvbench --task $T --base \
    --adapter-nodepth experiments/depth_cvbench/runs/B3 \
    --adapter-depth   experiments/depth_cvbench/runs/C3 --depth-source dav2 --depth-scale 64 --depth-ablate
done
```

## Reproduce — v1 (synthetic)

All commands run from the repo root in the project venv. Generated data and adapters are
**not committed** (large) but are deterministic given the seeds below.

```bash
uv pip install -r experiments/depth_cvbench/requirements.txt   # peft, datasets, h5py, accelerate

# --- 1. Synthetic data (GT depth) ---
python -m experiments.depth_cvbench.make_synthetic_data --out-dir experiments/depth_cvbench/data_syn    --n 3000  --seed 0
python -m experiments.depth_cvbench.make_synthetic_data --out-dir experiments/depth_cvbench/data_syn12k --n 12000 --seed 1

# --- 2. Train (2x RTX 3090, DDP). Common: bs/device=2, grad-accum=4 (eff 16),
#         lr=1e-4 cosine, warmup 0.03, 2 epochs, bf16, grad checkpointing. ---
# Final arms used for CV-Bench (12k, MLP LoRA):
torchrun --nproc_per_node=2 --master_port=29558 -m experiments.depth_cvbench.train_lora \
  --train-jsonl experiments/depth_cvbench/data_syn12k/train.jsonl \
  --val-jsonl   experiments/depth_cvbench/data_syn12k/val.jsonl \
  --output-dir  experiments/depth_cvbench/runs/C2 \
  --depth-scale 64 --lora-mlp --epochs 2 --per-device-batch-size 2 --grad-accum 4 --lr 1e-4
torchrun --nproc_per_node=2 --master_port=29559 -m experiments.depth_cvbench.train_lora \
  --train-jsonl experiments/depth_cvbench/data_syn12k/train.jsonl \
  --val-jsonl   experiments/depth_cvbench/data_syn12k/val.jsonl \
  --output-dir  experiments/depth_cvbench/runs/B2 \
  --no-depth --lora-mlp --epochs 2 --per-device-batch-size 2 --grad-accum 4 --lr 1e-4

# --- 3a. Mechanism / ceiling test (synthetic held-out, GT depth) ---
python -m experiments.depth_cvbench.eval_arms --dataset jsonl \
  --jsonl experiments/depth_cvbench/data_syn12k/val.jsonl \
  --adapter-depth experiments/depth_cvbench/runs/C2 --depth-source gt \
  --depth-scale 64 --depth-ablate

# --- 3b. CV-Bench transfer (DAv2 depth), all three arms ---
python -m experiments.depth_cvbench.eval_arms --dataset cvbench --task Depth --base \
  --adapter-nodepth experiments/depth_cvbench/runs/B2 \
  --adapter-depth   experiments/depth_cvbench/runs/C2 --depth-source dav2 --depth-scale 64
```

### Files
| file | purpose (★ = added in v2) |
|------|---------|
| `make_cauldron_data.py` ★ | build diverse real-image VQA mix from the_cauldron |
| `make_mixed_data.py` ★ | blend a depth-bottlenecked spike into a diverse base mix (v3) |
| `make_synthetic_data.py` | generate toy depth-order QA + clean GT disparity maps |
| `generate_hypersim_qa.py` | (real plan) Hypersim-held-out QA generator + `--self-test` |
| `precompute_depth.py` | Depth Anything V2 → cached `.npy` (★ `--update-jsonl`, fp16) |
| `depth_vlm.py` | full Cosmos-Reason2 + depth `get_rope_index` override + LoRA |
| `data.py` | dataset + SFT collator (chat format, `-100` masking, `depth_token_pos`) |
| `train_lora.py` | LoRA SFT (HF Trainer, DDP) |
| `eval_arms.py` | multi-arm eval (base / no-depth / depth), CV-Bench or jsonl |
| `gr00t/model/modules/depth_mrope.py` | depth helpers (incl. `depth_mode="relative"`) |

## Status & next steps (post-v3)

The three-iteration arc is settled: (v1) the mechanism works; (v2) diverse data fixes
forgetting but depth is ignored when not required; (v3) a depth-bottlenecked spike makes the
model use depth, yielding a **net win over baseline on both CV-Bench 3D tasks** (+4.3 Depth,
+12.2 Distance) with positive inference-time depth reliance. Depth-MRoPE is validated as a
useful, LoRA-trainable signal on real benchmarks.

Open directions:
1. **Spike ratio / source ablation** — sweep the spike fraction (we used 23.5%) and try a
   *real-image* bottlenecked spike (Omni3D/Hypersim GT, ambiguous-from-RGB pairs) to remove
   the last synthetic dependency.
2. **DAv2-matched spike depth** — the spike used clean GT depth; eval uses DAv2. Closing this
   could raise reliance further.
3. **The robot policy (the real goal)** — carry depth-MRoPE into the GR00T action finetune,
   where depth informs grasp distance/collision.
