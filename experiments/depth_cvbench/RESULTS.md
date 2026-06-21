# Depth-MRoPE probe — results & reproduction

Record of the depth-MRoPE CV-Bench probe runs (2026-06-20). All runs reuse the in-repo
depth helper `gr00t/model/modules/depth_mrope.py` around the full generative
`Qwen3VLForConditionalGeneration` (Cosmos-Reason2-2B). See `README.md` for the pipeline.

Two iterations: **v1** = toy-synthetic training (below, "v1"); **v2** = diverse real-image
training to fix forgetting (`make_cauldron_data.py`).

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
| `make_synthetic_data.py` | generate toy depth-order QA + clean GT disparity maps |
| `generate_hypersim_qa.py` | (real plan) Hypersim-held-out QA generator + `--self-test` |
| `precompute_depth.py` | Depth Anything V2 → cached `.npy` (★ `--update-jsonl`, fp16) |
| `depth_vlm.py` | full Cosmos-Reason2 + depth `get_rope_index` override + LoRA |
| `data.py` | dataset + SFT collator (chat format, `-100` masking, `depth_token_pos`) |
| `train_lora.py` | LoRA SFT (HF Trainer, DDP) |
| `eval_arms.py` | multi-arm eval (base / no-depth / depth), CV-Bench or jsonl |
| `gr00t/model/modules/depth_mrope.py` | depth helpers (incl. `depth_mode="relative"`) |

## Recommended next steps (post-v2)

v2 settled two of the three questions: forgetting is fixable (diverse data) and we can beat
baseline — but **depth only helps when the training task requires it**. The open problem is
making the model *use* the depth channel on data that doesn't strictly need it. Options:

1. **Depth-bottlenecked supervision** — mix in questions unanswerable from RGB alone (heavy
   occlusion depth-order, metric distance, "which is physically closer" on near-tie pairs),
   so gradient pressure forces the depth channel to be read. A real-image depth-order subset
   (Omni3D/Hypersim GT labels, ambiguous-from-RGB cases) blended into the cauldron mix.
2. **Curriculum / mixing ratio** — start depth-heavy (like the synthetic ceiling, which hit
   99% reliance) then anneal in diverse data, so the depth circuit forms before broad VQA
   teaches the model it can ignore depth.
3. **Larger depth signal / capacity** — higher `depth_scale`, or unfreeze attention more, to
   make depth cheaper to use than to ignore.
4. **The robot policy (the real goal)** — depth genuinely informs grasp distance/collision;
   the action loss may engage depth where VQA accuracy didn't.
