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

"""Evaluate depth-MRoPE Cosmos-Reason2 on CV-Bench 3D (Depth task).

Runs one ablation arm per invocation:
  (A) base, no adapter, no depth:           --no-depth
  (B) finetuned, depth off:    --adapter R  --no-depth
  (C) finetuned, depth on:     --adapter R
The headline result is accuracy(C) − accuracy(B).

Two scoring methods (both HF-based; vLLM cannot serve the depth-injected model):
  --method logit       fast: append "The answer is (" and compare next-token A/B logits.
  --method generative  faithful for a reasoning model: generate, then parse the letter.
"""

import argparse
import re
import string

from gr00t.model.modules.depth_mrope import build_depth_token_pos
import torch
from transformers import Qwen3VLProcessor

from experiments.depth_cvbench.data import build_messages
from experiments.depth_cvbench.depth_vlm import load_depth_vlm


def normalize_letter(ans: str) -> str:
    m = re.search(r"[A-Z]", ans.upper())
    return m.group(0) if m else ""


def parse_generated_letter(text: str, n_choices: int) -> str:
    letters = string.ascii_uppercase[:n_choices]
    # Prefer an explicit "(X)" near the end, else the last standalone letter.
    matches = re.findall(rf"\(([{letters}])\)", text)
    if matches:
        return matches[-1]
    matches = re.findall(rf"\b([{letters}])\b", text)
    return matches[-1] if matches else ""


def depth_for(image, depth_dir, idx, estimator, device):
    import os

    import numpy as np

    if depth_dir:
        p = os.path.join(depth_dir, f"{idx}.npy")
        if os.path.exists(p):
            return np.load(p)
    if estimator is None:
        return None
    from experiments.depth_cvbench.precompute_depth import estimate_depth

    return estimate_depth(estimator[0], estimator[1], image, device)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-name", default="nvidia/Cosmos-Reason2-2B")
    ap.add_argument("--adapter", default=None, help="LoRA adapter dir (omit for arm A)")
    ap.add_argument("--no-depth", action="store_true", help="Disable depth injection")
    ap.add_argument("--method", default="logit", choices=["logit", "generative"])
    ap.add_argument("--depth-dir", default=None, help="Precomputed depth .npy by idx")
    ap.add_argument("--depth-scale", type=float, default=32.0)
    ap.add_argument("--depth-mode", default="relative")
    ap.add_argument("--limit", type=int, default=-1)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    from datasets import load_dataset

    ds = load_dataset("nyu-visionx/CV-Bench", "3D", split="test")
    ds = ds.filter(lambda r: r["task"] == "Depth")
    if args.limit > 0:
        ds = ds.select(range(min(args.limit, len(ds))))

    processor = Qwen3VLProcessor.from_pretrained(args.model_name)
    merge = getattr(processor.image_processor, "merge_size", 2)
    model = load_depth_vlm(args.model_name, use_lora=False, gradient_checkpointing=False)
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter)
    model = model.to(args.device).eval()

    estimator = None
    if not args.no_depth and not args.depth_dir:
        from experiments.depth_cvbench.precompute_depth import DEFAULT_MODEL, load_estimator

        estimator = load_estimator(DEFAULT_MODEL, args.device)

    base = model.base_model.model if args.adapter else model  # unwrap peft for set_depth

    correct = 0
    total = 0
    for i, row in enumerate(ds):
        image = row["image"].convert("RGB")
        prompt = row["prompt"]
        gold = normalize_letter(row["answer"])
        n_choices = len(row["choices"])
        depth_pos = None

        text = processor.apply_chat_template(
            build_messages(prompt, image), tokenize=False, add_generation_prompt=True
        )
        if args.method == "logit":
            text = text + "The answer is ("
        inputs = processor(text=[text], images=[image], return_tensors="pt").to(args.device)

        if not args.no_depth:
            dmap = depth_for(image, args.depth_dir, row.get("idx", i), estimator, args.device)
            if dmap is not None:
                depth_pos = build_depth_token_pos(
                    [dmap],
                    inputs["image_grid_thw"],
                    spatial_merge_size=merge,
                    depth_min=0.2,
                    depth_max=5.0,
                    depth_scale=args.depth_scale,
                    mode=args.depth_mode,
                ).to(args.device)
        base.set_depth(depth_pos)

        if args.method == "logit":
            out = model(**inputs)
            logits = out.logits[0, -1]
            letters = string.ascii_uppercase[:n_choices]
            ids = [processor.tokenizer(L, add_special_tokens=False).input_ids[0] for L in letters]
            pred = letters[int(torch.argmax(logits[ids]))]
        else:
            gen = model.generate(**inputs, max_new_tokens=256, do_sample=False)
            text_out = processor.tokenizer.decode(
                gen[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True
            )
            pred = parse_generated_letter(text_out, n_choices)

        correct += int(pred == gold)
        total += 1

    acc = correct / max(total, 1)
    arm = "A" if not args.adapter else ("B" if args.no_depth else "C")
    print(
        f"arm={arm} method={args.method} depth={'off' if args.no_depth else 'on'} "
        f"acc={acc:.4f} ({correct}/{total})"
    )


if __name__ == "__main__":
    main()
