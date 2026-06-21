# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Multi-arm evaluation for the depth-MRoPE probe (reproduces the reported numbers).

Scores depth-order multiple-choice accuracy via the logit method (append "The answer is ("
and compare next-token A/B logits — fast, matches the SFT target format, and lets depth flow
through a single prefill forward). Evaluates any subset of:
  - base        : zero-shot Cosmos-Reason2-2B, no depth          (--base)
  - no-depth    : a LoRA adapter, depth off                       (--adapter-nodepth DIR)
  - depth       : a LoRA adapter, depth on                        (--adapter-depth DIR)
With --depth-ablate the depth adapter is also scored with depth OFF (reliance check).

Datasets:
  --dataset cvbench    CV-Bench 3D, filtered to --task (default Depth); depth via DAv2.
  --dataset jsonl      a {image_path, depth_path, prompt, answer} jsonl; depth via
                       --depth-source gt (from depth_path) or dav2.

Examples (the exact runs behind RESULTS.md):
  # Synthetic held-out ceiling test (GT depth), with reliance ablation:
  python -m experiments.depth_cvbench.eval_arms --dataset jsonl \
      --jsonl experiments/depth_cvbench/data_syn12k/val.jsonl \
      --adapter-depth experiments/depth_cvbench/runs/C2 --depth-source gt \
      --depth-scale 64 --depth-ablate

  # CV-Bench transfer (DAv2 depth), all three arms:
  python -m experiments.depth_cvbench.eval_arms --dataset cvbench --task Depth --base \
      --adapter-nodepth experiments/depth_cvbench/runs/B2 \
      --adapter-depth experiments/depth_cvbench/runs/C2 --depth-source dav2 --depth-scale 64
"""

import argparse
import json

from gr00t.model.modules.depth_mrope import build_depth_token_pos
import numpy as np
from PIL import Image
import torch
from transformers import Qwen3VLProcessor

from experiments.depth_cvbench.data import build_messages
from experiments.depth_cvbench.depth_vlm import load_depth_vlm


def normalize_letter(ans: str) -> str:
    return "".join(c for c in str(ans).upper() if c in "AB")[:1]


def load_rows(args):
    if args.dataset == "cvbench":
        from datasets import load_dataset

        ds = load_dataset("nyu-visionx/CV-Bench", "3D", split="test")
        ds = ds.filter(lambda r: r["task"] == args.task)
        rows = [
            {
                "image": r["image"].convert("RGB"),
                "prompt": r["prompt"],
                "gold": normalize_letter(r["answer"]),
                "depth_path": None,
            }
            for r in ds
        ]
    else:
        rows = []
        for line in open(args.jsonl):
            if not line.strip():
                continue
            r = json.loads(line)
            rows.append(
                {
                    "image": Image.open(r["image_path"]).convert("RGB"),
                    "prompt": r["prompt"],
                    "gold": normalize_letter(r["answer"]),
                    "depth_path": r.get("depth_path"),
                }
            )
    if args.limit > 0:
        rows = rows[: args.limit]
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["cvbench", "jsonl"], required=True)
    ap.add_argument("--jsonl", default=None)
    ap.add_argument("--task", default="Depth")
    ap.add_argument("--limit", type=int, default=-1)
    ap.add_argument("--model-name", default="nvidia/Cosmos-Reason2-2B")
    ap.add_argument("--base", action="store_true", help="Include zero-shot base arm")
    ap.add_argument("--adapter-nodepth", default=None)
    ap.add_argument("--adapter-depth", default=None)
    ap.add_argument("--depth-source", choices=["gt", "dav2"], default="dav2")
    ap.add_argument("--depth-scale", type=float, default=64.0)
    ap.add_argument("--depth-mode", default="relative")
    ap.add_argument(
        "--depth-ablate",
        action="store_true",
        help="Also score the depth adapter with depth OFF (reliance check)",
    )
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    proc = Qwen3VLProcessor.from_pretrained(args.model_name)
    merge = getattr(proc.image_processor, "merge_size", 2)
    idA = proc.tokenizer("A", add_special_tokens=False).input_ids[0]
    idB = proc.tokenizer("B", add_special_tokens=False).input_ids[0]

    rows = load_rows(args)
    print(f"dataset={args.dataset} rows={len(rows)}", flush=True)

    # Precompute depth maps once (DAv2 or GT), shared across arms.
    depths = [None] * len(rows)
    need_depth = args.adapter_depth is not None
    if need_depth and args.depth_source == "gt":
        depths = [np.load(r["depth_path"]) if r["depth_path"] else None for r in rows]
    elif need_depth and args.depth_source == "dav2":
        from experiments.depth_cvbench.precompute_depth import (
            DEFAULT_MODEL,
            estimate_depth,
            load_estimator,
        )

        est = load_estimator(DEFAULT_MODEL, args.device)
        depths = [estimate_depth(est[0], est[1], r["image"], args.device) for r in rows]
        del est
        torch.cuda.empty_cache()
        print("DAv2 depth precomputed", flush=True)

    base = load_depth_vlm(args.model_name, use_lora=False, gradient_checkpointing=False)
    base = base.to(args.device).eval()

    @torch.no_grad()
    def evaluate(model, use_depth):
        correct = 0
        for r, dmap in zip(rows, depths):
            text = (
                proc.apply_chat_template(
                    build_messages(r["prompt"], r["image"]),
                    tokenize=False,
                    add_generation_prompt=True,
                )
                + "The answer is ("
            )
            inp = proc(text=[text], images=[r["image"]], return_tensors="pt").to(args.device)
            dp = None
            if use_depth and dmap is not None:
                dp = build_depth_token_pos(
                    [dmap],
                    inp["image_grid_thw"],
                    spatial_merge_size=merge,
                    depth_min=0.2,
                    depth_max=5.0,
                    depth_scale=args.depth_scale,
                    mode=args.depth_mode,
                ).to(args.device)
            base.set_depth(dp)
            lg = model(**inp).logits[0, -1]
            correct += int(("A" if lg[idA] > lg[idB] else "B") == r["gold"])
        return correct / max(len(rows), 1)

    results = {}
    if args.base:
        results["base (no depth)"] = evaluate(base, use_depth=False)

    if args.adapter_nodepth or args.adapter_depth:
        from peft import PeftModel

        first = args.adapter_nodepth or args.adapter_depth
        model = PeftModel.from_pretrained(base, first, adapter_name="a0")
        names = {first: "a0"}
        for d in (args.adapter_nodepth, args.adapter_depth):
            if d and d not in names:
                nm = f"a{len(names)}"
                model.load_adapter(d, adapter_name=nm)
                names[d] = nm
        model = model.to(args.device).eval()

        if args.adapter_nodepth:
            model.set_adapter(names[args.adapter_nodepth])
            results["adapter (no depth)"] = evaluate(model, use_depth=False)
        if args.adapter_depth:
            model.set_adapter(names[args.adapter_depth])
            results["adapter (depth ON)"] = evaluate(model, use_depth=True)
            if args.depth_ablate:
                results["adapter (depth OFF)"] = evaluate(model, use_depth=False)

    print("\n=== results ===")
    for k, v in results.items():
        print(f"{k:24s} {v:.4f}")
    if "adapter (depth ON)" in results and "adapter (no depth)" in results:
        print(
            f"\nC - B (depth transfer)  = {results['adapter (depth ON)'] - results['adapter (no depth)']:+.4f}"
        )
    if "adapter (depth ON)" in results and "adapter (depth OFF)" in results:
        print(
            f"depth ON - OFF (reliance) = {results['adapter (depth ON)'] - results['adapter (depth OFF)']:+.4f}"
        )
    if "adapter (no depth)" in results and "base (no depth)" in results:
        print(
            f"B - A (finetune effect) = {results['adapter (no depth)'] - results['base (no depth)']:+.4f}"
        )


if __name__ == "__main__":
    main()
