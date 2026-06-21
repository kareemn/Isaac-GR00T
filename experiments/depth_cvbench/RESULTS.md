# Depth-MRoPE probe — results & reproduction

Record of the depth-MRoPE CV-Bench probe runs (2026-06-20). All runs reuse the in-repo
depth helper `gr00t/model/modules/depth_mrope.py` around the full generative
`Qwen3VLForConditionalGeneration` (Cosmos-Reason2-2B). See `README.md` for the pipeline.

## TL;DR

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

## Reproduce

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
| file | purpose |
|------|---------|
| `make_synthetic_data.py` | generate toy depth-order QA + clean GT disparity maps |
| `generate_hypersim_qa.py` | (real plan) Hypersim-held-out QA generator + `--self-test` |
| `precompute_depth.py` | Depth Anything V2 → cached `.npy` |
| `depth_vlm.py` | full Cosmos-Reason2 + depth `get_rope_index` override + LoRA |
| `data.py` | dataset + SFT collator (chat format, `-100` masking, `depth_token_pos`) |
| `train_lora.py` | LoRA SFT (HF Trainer, DDP) |
| `eval_arms.py` | multi-arm eval (base / no-depth / depth), CV-Bench or jsonl |
| `gr00t/model/modules/depth_mrope.py` | depth helpers (incl. `depth_mode="relative"`) |

## Recommended next steps
1. **Realistic training images (Hypersim)** — the original plan; should avoid the forgetting
   that toy images caused, letting depth's benefit land on a maintained base.
2. **Train depth input on DAv2** (not GT) to close the train/eval depth-distribution gap
   (this run trained on GT, eval on DAv2 — likely cost some of the +4.2).
3. **Mitigate forgetting**: lower LR / fewer steps / mix general VQA / smaller LoRA.
4. **Higher-headroom target** — base is already 91% on CV-Bench Depth; the robot policy
   (the real goal) or the `Distance` task have more room to show depth's value.
