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

"""LoRA SFT of depth-MRoPE Cosmos-Reason2 on depth-order QA.

Uses a standard ``transformers.Trainer`` (causal-LM CE loss) with peft LoRA and our
multimodal+depth collator. This is the same objective TRL's ``SFTTrainer`` wraps; we use the
base Trainer directly because our collator already produces multimodal inputs, labels, and
``depth_token_pos`` (TRL's dataset preparation would get in the way).

Run mode (B) baseline with ``--no-depth`` (depth pathway off) and mode (C) treatment with
depth on; everything else identical so eval (C)−(B) attributes gains to depth.

Multi-GPU (2× RTX 3090):
    torchrun --nproc_per_node=2 -m experiments.depth_cvbench.train_lora \
        --train-jsonl data/train.jsonl --val-jsonl data/val.jsonl --output-dir runs/depthC
"""

import argparse

import torch
from transformers import Qwen3VLProcessor, Trainer, TrainingArguments

from experiments.depth_cvbench.data import DepthQACollator, DepthQADataset
from experiments.depth_cvbench.depth_vlm import load_depth_vlm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-jsonl", required=True)
    ap.add_argument("--val-jsonl", default=None)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--model-name", default="nvidia/Cosmos-Reason2-2B")
    # Depth
    ap.add_argument("--no-depth", action="store_true", help="Mode (B): disable depth pathway")
    ap.add_argument("--depth-scale", type=float, default=32.0)
    ap.add_argument("--depth-mode", default="relative", choices=["relative", "inverse", "metric"])
    # LoRA
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--lora-on-lm-head", action="store_true",
                    help="Also LoRA lm_head (off by default: tied embeddings entangle it)")
    ap.add_argument("--lora-mlp", action="store_true",
                    help="Extend LoRA to the MLP (gate/up/down_proj) for more capacity")
    # Optimization
    ap.add_argument("--per-device-batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--warmup-ratio", type=float, default=0.03)
    ap.add_argument("--save-steps", type=int, default=200)
    ap.add_argument("--logging-steps", type=int, default=10)
    args = ap.parse_args()

    processor = Qwen3VLProcessor.from_pretrained(args.model_name)
    from experiments.depth_cvbench.depth_vlm import DEFAULT_LORA_TARGETS

    lora_targets = list(DEFAULT_LORA_TARGETS)
    if args.lora_mlp:
        lora_targets += ["gate_proj", "up_proj", "down_proj"]
    model = load_depth_vlm(
        args.model_name,
        use_lora=True,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        lora_targets=lora_targets,
        lora_on_lm_head=args.lora_on_lm_head,
        torch_dtype=torch.bfloat16,
        gradient_checkpointing=True,
    )

    collator = DepthQACollator(
        processor,
        inject_depth=not args.no_depth,
        depth_scale=args.depth_scale,
        depth_mode=args.depth_mode,
    )
    train_ds = DepthQADataset(args.train_jsonl)
    val_ds = DepthQADataset(args.val_jsonl) if args.val_jsonl else None

    targs = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.per_device_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type="cosine",
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=3,
        # Custom collator needs the raw dataset columns (image/depth/prompt/answer).
        remove_unused_columns=False,
        report_to=[],
        ddp_find_unused_parameters=False,
    )

    trainer = Trainer(
        model=model,
        args=targs,
        data_collator=collator,
        train_dataset=train_ds,
        eval_dataset=val_ds,
    )
    trainer.train()
    trainer.save_model(args.output_dir)  # saves the LoRA adapter
    processor.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()
