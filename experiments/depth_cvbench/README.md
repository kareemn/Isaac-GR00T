# Depth-MRoPE probe on CV-Bench 3D

A small, standalone experiment to test whether feeding estimated depth through the
**depth-aware MRoPE** (`gr00t/model/modules/depth_mrope.py`) improves the Cosmos-Reason2-2B
VLM's depth reasoning, measured on **CV-Bench 3D** (depth-order multiple-choice).

It runs around the *full* generative `Qwen3VLForConditionalGeneration` (the GR00T action
pipeline truncates the LLM and can't do VQA), reusing only the depth helpers from the repo.

## Ablation arms

| Arm | Model | Depth | Isolates |
|-----|-------|-------|----------|
| A | base Cosmos-Reason2-2B | off | pretrained baseline |
| B | + LoRA finetune | off | effect of finetuning on depth-order QA |
| C | + LoRA finetune | on  | **effect of depth** (headline = C − B) |

## Setup

```bash
uv pip install -r experiments/depth_cvbench/requirements.txt
# Requires HF access to nvidia/Cosmos-Reason2-2B and a local Hypersim download.
```

## Pipeline

1. **Generate training QA** (Hypersim held-out, disjoint from CV-Bench):
   ```bash
   python -m experiments.depth_cvbench.generate_hypersim_qa \
       --hypersim-root /data/hypersim --out-dir data/ --max-examples 12000
   # Sanity-check the generic logic with no data: --self-test --out-dir /tmp/st
   ```
2. **Precompute Depth Anything V2 depth** for train + (optionally) CV-Bench images:
   ```bash
   python -m experiments.depth_cvbench.precompute_depth \
       --images-jsonl data/train.jsonl --out-dir data/depths/
   # then fill each row's depth_path (stem.npy in --out-dir).
   ```
3. **Train LoRA** on 2× RTX 3090 (run twice — arm B with `--no-depth`, arm C without):
   ```bash
   torchrun --nproc_per_node=2 -m experiments.depth_cvbench.train_lora \
       --train-jsonl data/train.jsonl --val-jsonl data/val.jsonl \
       --output-dir runs/C            # arm C (depth on)
   torchrun --nproc_per_node=2 -m experiments.depth_cvbench.train_lora \
       --train-jsonl data/train.jsonl --val-jsonl data/val.jsonl \
       --output-dir runs/B --no-depth # arm B (depth off)
   ```
4. **Evaluate** each arm on CV-Bench 3D:
   ```bash
   python -m experiments.depth_cvbench.eval_cvbench --no-depth                       # A
   python -m experiments.depth_cvbench.eval_cvbench --adapter runs/B --no-depth      # B
   python -m experiments.depth_cvbench.eval_cvbench --adapter runs/C                 # C
   # add --method generative for the reasoning-faithful eval (slower)
   ```

## Notes & knobs

- **Depth is relative** (Depth Anything V2 disparity) → `--depth-mode relative` (per-image
  min-max). Use `inverse`/`metric` only for metric-depth estimators.
- **LoRA capacity:** defaults target `q/k/v/o` at `r=32, alpha=64` so the model can both
  perceive and *route* the new depth signal. `lm_head` LoRA is **off** by default — Cosmos-
  Reason2 has tied embeddings, so adapting `lm_head` entangles the input embeddings and bloats
  the adapter (`--lora-on-lm-head` to re-enable). If eval shows C ≈ B (depth ignored),
  escalate per the plan: raise `--depth-scale`, add MLP targets, raise rank, or unfreeze top
  decoder layers.
- **2× RTX 3090 (24 GB):** DDP via `torchrun`, bf16, gradient checkpointing, small
  per-device batch + grad accumulation. The 2B model fits per-GPU (no ZeRO-3 needed).
- **vLLM** cannot serve the depth-injected model (custom RoPE), so eval is HF-based.
- The Hypersim adapter in `generate_hypersim_qa.py` assumes the standard Hypersim layout —
  verify paths against your copy.
